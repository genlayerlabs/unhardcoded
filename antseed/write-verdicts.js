'use strict';
// Reads the model verification verdicts that AntSeed's auditors publish on Base and
// stores the live ones, one row per seller and advertised service, in seller_verdicts.
// Runs from the sidecar's poll loop, never on the request path: the router only
// reads the table. See "Published verdicts" in docs/PROVIDERS.md.
//
// The contract is read with Multicall3: `agentStatus` first (the counts of live SAME
// and DIFF verdicts), then `serviceStatus` for the services of the sellers that have
// any. A read that fails, in whole or for one seller, writes nothing for that seller:
// its earlier rows and read time stay, and the router stops using them after 24 hours.
const { keccak256 } = require('./keccak.js');

const VERIFICATION_RESULTS = '0x139ab1722a62a23371f491220902c460e9faeab2';
const MULTICALL3 = '0xcA11bde05977b3631167028862bE2a173976CA11';
const BASE_CHAIN_ID = 8453;
const VERDICT = { 1: 'SAME', 2: 'DIFF' };            // 0 NONE and 3 UNDETERMINED have no effect

const BATCH = 100;                                   // calls per multicall
const MAX_AGENTS = 200;                              // sellers per poll, oldest read first
const MAX_SERVICE_CALLS = 400;                       // serviceStatus calls per poll
const RPC_TIMEOUT_MS = 10_000;
const POLL_TIMEOUT_MS = 90_000;
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const WINDOW_MS = Number(process.env.ANTSEED_PEER_WINDOW_MS || 15 * 60 * 1000);
const KEEP_MS = 48 * 3600 * 1000;                    // rows older than this are pruned

// What may be logged of an error: a short code or its class, never its message. A
// client error can carry the RPC URL, which holds a provider key, and the response body.
function safeError(e) {
  const code = e && (e.code ?? e.name);
  return typeof code === 'string' && /^[A-Za-z0-9_]{1,40}$/.test(code) ? code : 'error';
}

// ---- ABI ------------------------------------------------------------------------
const selector = sig => keccak256(Buffer.from(sig)).subarray(0, 4);
const SEL = {
  currentEpoch: selector('currentEpoch()'),
  agentStatus: selector('agentStatus(uint256)'),
  serviceStatus: selector('serviceStatus(uint256,bytes32)'),
  aggregate3: selector('aggregate3((address,bool,bytes)[])'),
};
const word = n => { const b = Buffer.alloc(32); b.writeBigUInt64BE(BigInt(n), 24); return b; };
const addressWord = a => Buffer.concat([Buffer.alloc(12), Buffer.from(a.slice(2), 'hex')]);

// serviceHash = keccak256(utf8(lowercase(trim(service)))) of the name as announced
const serviceHash = service => keccak256(Buffer.from(String(service).trim().toLowerCase(), 'utf8'));

const callCurrentEpoch = () => Buffer.from(SEL.currentEpoch);
const callAgentStatus = id => Buffer.concat([SEL.agentStatus, word(id)]);
const callServiceStatus = (id, service) => Buffer.concat([SEL.serviceStatus, word(id), serviceHash(service)]);

// aggregate3((address target, bool allowFailure, bytes callData)[]) calldata
function encodeAggregate3(target, calls) {
  const tuples = calls.map(data => {
    const padded = Buffer.alloc(Math.ceil(data.length / 32) * 32);
    data.copy(padded);
    return Buffer.concat([addressWord(target), word(1), word(96), word(data.length), padded]);
  });
  const offsets = [];
  let at = 32 * tuples.length;
  for (const t of tuples) { offsets.push(word(at)); at += t.length; }
  return Buffer.concat([SEL.aggregate3, word(32), word(tuples.length), ...offsets, ...tuples]);
}

// -> [{ ok, data }] from the (bool success, bytes returnData)[] aggregate3 returns
function decodeAggregate3(hex) {
  const buf = Buffer.from(String(hex).replace(/^0x/, ''), 'hex');
  const num = at => {
    if (at < 0 || at + 32 > buf.length) throw new RangeError('short');
    const n = buf.readBigUInt64BE(at + 24);
    if (buf.subarray(at, at + 24).some(b => b)) throw new RangeError('large');
    return Number(n);
  };
  const base = num(0);
  const count = num(base);
  if (count > 4 * BATCH) throw new RangeError('large');
  const out = [];
  for (let i = 0; i < count; i++) {
    const tuple = base + 32 + num(base + 32 + 32 * i);
    const ok = num(tuple) === 1;
    const bytes = tuple + num(tuple + 32);
    const length = num(bytes);
    if (bytes + 32 + length > buf.length) throw new RangeError('short');
    out.push({ ok, data: buf.subarray(bytes + 32, bytes + 32 + length) });
  }
  return out;
}

const uint = (data, i) => {
  if (data.length < 32 * (i + 1)) throw new RangeError('short');
  return data.readBigUInt64BE(32 * i + 24);
};

// agentStatus -> (uint16 verifiedCount, uint16 diffCount)
function decodeAgentStatus(data) { return { same: Number(uint(data, 0)), diff: Number(uint(data, 1)) }; }

// serviceStatus -> (bytes32 modelHash, uint8 verdict, uint64 updatedAt, uint64 epoch,
// address audit, uint64 validUntilEpoch)
function decodeServiceStatus(data) {
  return { verdict: Number(uint(data, 1)), validUntilEpoch: uint(data, 5) };
}

// ---- RPC ------------------------------------------------------------------------
// A JSON-RPC client over fetch: no redirects, a timeout, a bounded response.
function rpcClient(url, fetchImpl = fetch) {
  return async (method, params) => {
    const response = await fetchImpl(url, {
      method: 'POST', redirect: 'error', headers: { 'content-type': 'application/json' },
      signal: AbortSignal.timeout(RPC_TIMEOUT_MS),
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }),
    });
    if (!response.ok) throw new Error('RPC request failed');
    const chunks = [];
    let size = 0;
    for await (const chunk of response.body) {
      size += chunk.length;
      if (size > MAX_RESPONSE_BYTES) throw new Error('RPC response too large');
      chunks.push(chunk);
    }
    const data = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if (data.error || data.id !== 1 || typeof data.result !== 'string') throw new Error('invalid RPC response');
    return data.result;
  };
}

// The RPC URL is the one the AntSeed config holds, as write-channels.js reads its client.
async function configuredRpcUrl() {
  const { loadConfig } = await import('@antseed/cli/dist/config/loader.js');
  const { requireCryptoConfig } = await import('@antseed/cli/dist/cli/payment-utils.js');
  const crypto = requireCryptoConfig(await loadConfig(process.env.ANTSEED_CONFIG || '~/.antseed/config.json'));
  if (!URL.canParse(crypto.rpcUrl)) throw new Error('no RPC URL');
  return crypto.rpcUrl;
}

// One multicall, with the epoch read in the same call: -> { epoch, results }.
async function multicall(rpc, calls) {
  const all = [callCurrentEpoch(), ...calls];
  const hex = await rpc('eth_call', [{ to: MULTICALL3,
    data: '0x' + encodeAggregate3(VERIFICATION_RESULTS, all).toString('hex') }, 'latest']);
  const results = decodeAggregate3(hex);
  if (results.length !== all.length || !results[0].ok) throw new Error('epoch');
  return { epoch: uint(results[0].data, 0), results: results.slice(1) };
}

// ---- the poll -------------------------------------------------------------------
// sellers: [{ peerId, agentId, services: [..], readAt }]. Returns the verdicts to
// write, one entry per seller whose read was complete: { peerId, agentId, rows },
// each row { service, verdict, validUntilEpoch, epoch }. A seller whose read failed
// in any part is left out, so what is stored for it stays as it was.
async function readVerdicts(rpc, sellers) {
  const queue = [...sellers].sort((a, b) => (a.readAt ?? 0) - (b.readAt ?? 0)).slice(0, MAX_AGENTS);
  const started = Date.now();
  const done = new Map();
  for (let i = 0; i < queue.length; i += BATCH) {
    if (Date.now() - started > POLL_TIMEOUT_MS) break;
    const chunk = queue.slice(i, i + BATCH);
    let status;
    try { status = await multicall(rpc, chunk.map(s => callAgentStatus(s.agentId))); }
    catch (e) { process.stderr.write(`write-verdicts: agent status: ${safeError(e)}\n`); continue; }
    chunk.forEach((s, k) => {
      const r = status.results[k];
      try {
        if (!r.ok) return;
        const { same, diff } = decodeAgentStatus(r.data);
        done.set(s.peerId, { peerId: s.peerId, agentId: s.agentId, rows: [], epoch: status.epoch,
          services: same + diff > 0 ? s.services : [] });
      } catch { /* left out: read again next poll */ }
    });
  }
  // services of the sellers that have live verdicts, within the per-poll limit
  let budget = MAX_SERVICE_CALLS;
  const wanted = [];
  for (const entry of done.values()) {
    if (!entry.services.length) continue;
    if (entry.services.length > budget) { done.delete(entry.peerId); continue; }
    budget -= entry.services.length;
    wanted.push(...entry.services.map(service => ({ entry, service })));
  }
  const failed = new Set();
  for (let i = 0; i < wanted.length; i += BATCH) {
    const chunk = wanted.slice(i, i + BATCH);
    let read;
    try {
      if (Date.now() - started > POLL_TIMEOUT_MS) throw new Error('poll timeout');
      read = await multicall(rpc, chunk.map(w => callServiceStatus(w.entry.agentId, w.service)));
    } catch (e) {
      process.stderr.write(`write-verdicts: service status: ${safeError(e)}\n`);
      chunk.forEach(w => failed.add(w.entry.peerId));
      continue;
    }
    chunk.forEach((w, k) => {
      const r = read.results[k];
      try {
        if (!r.ok) throw new Error('call');
        const s = decodeServiceStatus(r.data);
        // live only while currentEpoch < validUntilEpoch; others have no effect
        if (VERDICT[s.verdict] && read.epoch < s.validUntilEpoch) {
          w.entry.rows.push({ service: w.service, verdict: VERDICT[s.verdict],
            validUntilEpoch: Number(s.validUntilEpoch), epoch: Number(read.epoch) });
        }
      } catch { failed.add(w.entry.peerId); }
    });
  }
  return [...done.values()].filter(e => !failed.has(e.peerId))
    .map(({ peerId, agentId, rows }) => ({ peerId, agentId, rows }));
}

// ---- the store ------------------------------------------------------------------
const SELLERS = `SELECT o.peer_id, o.agent_id, o.service, r.read_at
  FROM peer_offers o LEFT JOIN seller_verdict_reads r ON r.peer_id = o.peer_id
  WHERE o.observed_at >= $1 AND o.agent_id IS NOT NULL`;

function groupSellers(rows) {
  const by = new Map();
  for (const r of rows) {
    const key = `${r.peer_id}\n${r.agent_id}`;
    const s = by.get(key) ?? { peerId: r.peer_id, agentId: String(r.agent_id),
      services: [], readAt: r.read_at === null ? null : Number(r.read_at) };
    s.services.push(r.service);
    by.set(key, s);
  }
  return [...by.values()];
}

// One transaction per seller: its earlier rows go, those of this read come, so a
// verdict that was cleared or expired is gone, and the read time moves with it.
async function writeSeller(client, result, now) {
  await client.query('BEGIN');
  try {
    await client.query('DELETE FROM seller_verdicts WHERE peer_id = $1', [result.peerId]);
    for (const r of result.rows) {
      await client.query(`INSERT INTO seller_verdicts
        (peer_id, service, verdict, valid_until_epoch, epoch, read_at) VALUES ($1,$2,$3,$4,$5,$6)`,
        [result.peerId, r.service, r.verdict, r.validUntilEpoch, r.epoch, now]);
    }
    await client.query(`INSERT INTO seller_verdict_reads (peer_id, agent_id, read_at) VALUES ($1,$2,$3)
      ON CONFLICT (peer_id) DO UPDATE SET agent_id=EXCLUDED.agent_id, read_at=EXCLUDED.read_at`,
      [result.peerId, result.agentId, now]);
    await client.query('COMMIT');
  } catch (e) {
    await client.query('ROLLBACK').catch(() => {});
    throw e;
  }
}

async function poll(client, rpc, now = Date.now()) {
  const sellers = groupSellers((await client.query(SELLERS, [now - WINDOW_MS])).rows);
  if (!sellers.length) return 0;
  const results = await readVerdicts(rpc, sellers);
  for (const result of results) await writeSeller(client, result, now);
  await client.query('DELETE FROM seller_verdicts WHERE read_at < $1', [now - KEEP_MS]);
  await client.query('DELETE FROM seller_verdict_reads WHERE read_at < $1', [now - KEEP_MS]);
  return results.length;
}

async function main() {
  const { Client } = require('pg');
  const { pgConfig } = require('./db.js');
  const client = new Client({ ...pgConfig(process.env.DATABASE_URL),
    connectionTimeoutMillis: 5000, query_timeout: 5000 });
  try {
    const rpc = rpcClient(await configuredRpcUrl());
    // an RPC for another chain would read another contract's data
    const chain = Number(await rpc('eth_chainId', []));
    if (chain !== BASE_CHAIN_ID) throw new Error('chain');
    await client.connect();
    await poll(client, rpc);
  } catch (e) {
    process.stderr.write(`write-verdicts: ${safeError(e)}\n`);
    process.exitCode = 4;
  } finally {
    await client.end().catch(() => {});
  }
}

module.exports = { VERIFICATION_RESULTS, MULTICALL3, MAX_AGENTS, MAX_SERVICE_CALLS, BATCH, safeError, serviceHash,
  encodeAggregate3, decodeAggregate3, callAgentStatus, callServiceStatus, callCurrentEpoch,
  rpcClient, multicall, readVerdicts, groupSellers, poll, SEL };
if (require.main === module) main();
