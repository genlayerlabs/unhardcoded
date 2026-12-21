'use strict';
// Reads the model verification verdicts that AntSeed's auditors publish on Base and
// stores what it finds, one row per seller and service name, in seller_verdicts.
// Runs from the sidecar's poll loop, never on the request path: the router only
// reads the table. See "Published verdicts" in docs/PROVIDERS.md.
//
// The contract is read with Multicall3: `agentStatus` first (the counts of live SAME
// and DIFF verdicts), then `serviceStatus` for the services that need it, bounded per
// poll with progress that survives between polls (see readVerdicts). A read that fails
// writes nothing for what it did not finish: the earlier row and its read time stay,
// and the router stops using it after 24 hours.
const { keccak256 } = require('./keccak.js');

const VERIFICATION_RESULTS = '0x139ab1722a62a23371f491220902c460e9faeab2';
const MULTICALL3 = '0xcA11bde05977b3631167028862bE2a173976CA11';
const BASE_CHAIN_ID = 8453;
const VERDICT = { 1: 'SAME', 2: 'DIFF', 3: 'UNDETERMINED' };   // 0 is NONE; UNDETERMINED is shown, with no effect

const BATCH = 100;                                   // calls per multicall
const MAX_AGENTS = 200;                              // sellers per poll, oldest read first
const MAX_SERVICE_CALLS = 1000;                      // serviceStatus calls per poll
const RESERVED_CALLS = 200;                          // of them, for services not flagged and without live counts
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
// sellers: [{ peerId, agentId, readAt, services: [{ service, verdict, readAt }] }]: the
// services each seller advertises now plus those that carry a stored verdict, with
// what the store holds of each. Returns { reads, rows }:
//   reads: [{ peerId, agentId }] the sellers whose status was read, and
//   rows:  [{ peerId, service, verdict, validUntilEpoch, epoch }] the services read,
//          verdict being SAME, DIFF, UNDETERMINED or NONE (nothing live).
// A seller or service whose read failed is in neither, so what is stored for it, and
// the time it was read, stay as they were.
//
// Order of work, within MAX_SERVICE_CALLS per poll: the names already flagged (to see
// them cleared, changed or expired, also when the seller no longer advertises the name;
// the counts cover SAME and DIFF only, so they cannot tell a transition to UNDETERMINED);
// then every service of a seller whose counts show a live SAME or DIFF; then the rest.
// Each group is taken never read first and then the longest unread, and each of the
// last two keeps RESERVED_CALLS of the budget whatever the first group holds, so that a
// new DIFF, a seller with more services than one poll can read, and the search for
// UNDETERMINED results all make progress. `epoch` is the latest the poll
// observed, which the caller applies to every stored verdict, read this poll or not.
async function readVerdicts(rpc, sellers) {
  const queue = [...sellers].sort((a, b) => (a.readAt ?? 0) - (b.readAt ?? 0)).slice(0, MAX_AGENTS);
  const started = Date.now();
  const statuses = [];
  let epoch = 0n;       // the latest observed by any successful call, whatever its results
  for (let i = 0; i < queue.length; i += BATCH) {
    if (Date.now() - started > POLL_TIMEOUT_MS) break;
    const chunk = queue.slice(i, i + BATCH);
    let status;
    try { status = await multicall(rpc, chunk.map(s => callAgentStatus(s.agentId))); }
    catch (e) { process.stderr.write(`write-verdicts: agent status: ${safeError(e)}\n`); continue; }
    if (status.epoch > epoch) epoch = status.epoch;
    chunk.forEach((seller, k) => {
      try {
        if (!status.results[k].ok) return;
        statuses.push({ seller, epoch: status.epoch, ...decodeAgentStatus(status.results[k].data) });
      } catch { /* left out: read again next poll */ }
    });
  }
  const out = { reads: statuses.map(({ seller }) => ({ peerId: seller.peerId, agentId: seller.agentId })), rows: [], epoch };
  const work = [];
  for (const st of statuses) {
    const live = st.same + st.diff > 0;
    for (const svc of st.seller.services) {
      const flagged = Boolean(svc.verdict) && svc.verdict !== 'NONE';
      work.push({ st, svc, priority: flagged ? 0 : live ? 1 : 2 });
    }
  }
  work.sort((a, b) => a.priority - b.priority || (a.svc.readAt ?? 0) - (b.svc.readAt ?? 0)
    || (a.svc.service < b.svc.service ? -1 : a.svc.service > b.svc.service ? 1 : 0));
  const [flagged, live, rest] = [0, 1, 2].map(n => work.filter(w => w.priority === n));
  const keepLive = Math.min(live.length, RESERVED_CALLS), keepRest = Math.min(rest.length, RESERVED_CALLS);
  const wanted = flagged.slice(0, MAX_SERVICE_CALLS - keepLive - keepRest);
  wanted.push(...live.slice(0, MAX_SERVICE_CALLS - wanted.length - keepRest));
  wanted.push(...rest.slice(0, MAX_SERVICE_CALLS - wanted.length));
  for (let i = 0; i < wanted.length; i += BATCH) {
    if (Date.now() - started > POLL_TIMEOUT_MS) break;
    const chunk = wanted.slice(i, i + BATCH);
    let read;
    try { read = await multicall(rpc, chunk.map(w => callServiceStatus(w.st.seller.agentId, w.svc.service))); }
    catch (e) { process.stderr.write(`write-verdicts: service status: ${safeError(e)}\n`); continue; }
    if (read.epoch > out.epoch) out.epoch = read.epoch;
    chunk.forEach((w, k) => {
      try {
        if (!read.results[k].ok) return;
        const s = decodeServiceStatus(read.results[k].data);
        // live only while currentEpoch < validUntilEpoch
        const live = VERDICT[s.verdict] && read.epoch < s.validUntilEpoch;
        out.rows.push({ peerId: w.st.seller.peerId, service: w.svc.service,
          verdict: live ? VERDICT[s.verdict] : 'NONE', validUntilEpoch: live ? Number(s.validUntilEpoch) : 0,
          epoch: Number(read.epoch) });
      } catch { /* left out */ }
    });
  }
  return out;
}

// ---- the store ------------------------------------------------------------------
const SELLERS = `SELECT s.peer_id, s.agent_id, s.service, v.verdict, v.read_at AS service_read_at, r.read_at
  FROM (SELECT peer_id, agent_id, service FROM peer_offers WHERE observed_at >= $1 AND agent_id IS NOT NULL
        UNION
        SELECT f.peer_id, g.agent_id, f.service FROM seller_verdicts f
          JOIN seller_verdict_reads g ON g.peer_id = f.peer_id WHERE f.verdict <> 'NONE') s
  LEFT JOIN seller_verdicts v ON v.peer_id = s.peer_id AND v.service = s.service
  LEFT JOIN seller_verdict_reads r ON r.peer_id = s.peer_id
  LIMIT 20000`;

function groupSellers(rows) {
  const by = new Map();
  for (const r of rows) {
    const key = `${r.peer_id}\n${r.agent_id}`;
    const s = by.get(key) ?? { peerId: r.peer_id, agentId: String(r.agent_id),
      readAt: r.read_at == null ? null : Number(r.read_at), services: [] };
    s.services.push({ service: r.service, verdict: r.verdict ?? null,
      readAt: r.service_read_at == null ? null : Number(r.service_read_at) });
    by.set(key, s);
  }
  return [...by.values()];
}

const UPSERT_VERDICT = `INSERT INTO seller_verdicts (peer_id, service, verdict, valid_until_epoch, epoch, read_at)
  VALUES ($1,$2,$3,$4,$5,$6) ON CONFLICT (peer_id, service) DO UPDATE SET verdict=EXCLUDED.verdict,
  valid_until_epoch=EXCLUDED.valid_until_epoch, epoch=EXCLUDED.epoch, read_at=EXCLUDED.read_at`;
const UPSERT_READ = `INSERT INTO seller_verdict_reads (peer_id, agent_id, read_at) VALUES ($1,$2,$3)
  ON CONFLICT (peer_id) DO UPDATE SET agent_id=EXCLUDED.agent_id, read_at=EXCLUDED.read_at`;

const UPSERT_EPOCH = `INSERT INTO seller_verdict_epoch (id, epoch, observed_at) VALUES (TRUE, $1, $2)
  ON CONFLICT (id) DO UPDATE SET epoch=GREATEST(seller_verdict_epoch.epoch, EXCLUDED.epoch), observed_at=EXCLUDED.observed_at`;
const EXPIRE = `UPDATE seller_verdicts SET verdict='NONE', valid_until_epoch=0, read_at=$2
  WHERE verdict <> 'NONE' AND valid_until_epoch <= $1`;

// One transaction per poll: a service read replaces its row (a cleared or expired
// verdict becomes NONE) and carries its own read time.
async function writeReads(client, result, now) {
  await client.query('BEGIN');
  try {
    // The latest epoch seen only moves forward, and ends every verdict that expired by
    // it, whether its service was read in this poll or not.
    if (result.epoch > 0n) {
      await client.query(UPSERT_EPOCH, [String(result.epoch), now]);
      await client.query(EXPIRE, [String(result.epoch), now]);
    }
    for (const r of result.rows) {
      await client.query(UPSERT_VERDICT, [r.peerId, r.service, r.verdict, r.validUntilEpoch, r.epoch, now]);
    }
    for (const r of result.reads) await client.query(UPSERT_READ, [r.peerId, r.agentId, now]);
    await client.query('COMMIT');
  } catch (e) {
    await client.query('ROLLBACK').catch(() => {});
    throw e;
  }
}

async function poll(client, rpc, now = Date.now()) {
  const sellers = groupSellers((await client.query(SELLERS, [now - WINDOW_MS])).rows);
  if (!sellers.length) return 0;
  const result = await readVerdicts(rpc, sellers);
  if (result.reads.length || result.rows.length || result.epoch > 0n) await writeReads(client, result, now);
  await client.query('DELETE FROM seller_verdicts WHERE read_at < $1', [now - KEEP_MS]);
  await client.query('DELETE FROM seller_verdict_reads WHERE read_at < $1', [now - KEEP_MS]);
  return result.rows.length;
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

module.exports = { RESERVED_CALLS, VERIFICATION_RESULTS, MULTICALL3, MAX_AGENTS, MAX_SERVICE_CALLS, BATCH, safeError, serviceHash,
  encodeAggregate3, decodeAggregate3, callAgentStatus, callServiceStatus, callCurrentEpoch,
  rpcClient, multicall, readVerdicts, groupSellers, poll, SEL, SELLERS };
if (require.main === module) main();
