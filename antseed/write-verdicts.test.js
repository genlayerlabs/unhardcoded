'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { keccak256 } = require('./keccak.js');
const v = require('./write-verdicts.js');

const word = n => { const b = Buffer.alloc(32); b.writeBigUInt64BE(BigInt(n), 24); return b; };
const hex = b => '0x' + Buffer.from(b).toString('hex');

test('keccak256 is the Ethereum hash, not NIST SHA3', () => {
  assert.equal(keccak256(Buffer.from('')).toString('hex'), 'c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470');
  assert.equal(keccak256(Buffer.from('abc')).toString('hex'), '4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45');
  assert.equal(keccak256(Buffer.alloc(200, 97)).toString('hex'), '96ea54061def936c4be90b518992fdc6f12f535068a256229aca54267b4d084d');
});

test('the service hash is of the lowercased, trimmed name', () => {
  const expected = '0bc7b380e222ef661416caece4ad0ba76698442e5384b5e9d4830d7c2105d5c9';
  assert.equal(v.serviceHash('claude-sonnet-5.5').toString('hex'), expected);
  assert.equal(v.serviceHash(' Claude-Sonnet-5.5 ').toString('hex'), expected);
  assert.notEqual(v.serviceHash('claude-sonnet-5-5').toString('hex'), expected);
});

test('the calls are encoded as the contract and Multicall3 expect', () => {
  assert.equal(hex(v.SEL.currentEpoch), '0x76671808');
  assert.equal(hex(v.SEL.agentStatus), '0xa6549484');
  assert.equal(hex(v.SEL.serviceStatus), '0x305407ed');
  // cross-checked against ethers v6
  const data = v.encodeAggregate3(v.VERIFICATION_RESULTS, [v.callCurrentEpoch(), v.callAgentStatus(1238386),
    v.callServiceStatus(1236738, 'claude-sonnet-5.5')]);
  assert.equal(hex(data), '0x82ad56cb000000000000000000000000000000000000000000000000000000000000002000000000000000000000000000000000000000000000000000000000000000030000000000000000000000000000000000000000000000000000000000000060000000000000000000000000000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000000000001c0000000000000000000000000139ab1722a62a23371f491220902c460e9faeab20000000000000000000000000000000000000000000000000000000000000001000000000000000000000000000000000000000000000000000000000000006000000000000000000000000000000000000000000000000000000000000000047667180800000000000000000000000000000000000000000000000000000000000000000000000000000000139ab1722a62a23371f491220902c460e9faeab2000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000000000000600000000000000000000000000000000000000000000000000000000000000024a6549484000000000000000000000000000000000000000000000000000000000012e57200000000000000000000000000000000000000000000000000000000000000000000000000000000139ab1722a62a23371f491220902c460e9faeab2000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000000000000600000000000000000000000000000000000000000000000000000000000000044305407ed000000000000000000000000000000000000000000000000000000000012df020bc7b380e222ef661416caece4ad0ba76698442e5384b5e9d4830d7c2105d5c900000000000000000000000000000000000000000000000000000000');
});

// ---- a fake chain behind the RPC ---------------------------------------------------
// Reads the calls out of an aggregate3 request and answers from `chain`.
function parseAggregate3(hexData) {
  const b = Buffer.from(hexData.slice(2), 'hex').subarray(4);
  const n = Number(b.readBigUInt64BE(32 + 24));
  const start = 64;
  return Array.from({ length: n }, (_, i) => {
    const tuple = start + Number(b.readBigUInt64BE(start + 32 * i + 24));
    const at = tuple + 96;
    const len = Number(b.readBigUInt64BE(at + 24));
    return b.subarray(at + 32, at + 32 + len);
  });
}
function encodeResults(results) {
  const tuples = results.map(([ok, data]) => {
    const padded = Buffer.alloc(Math.ceil(data.length / 32) * 32);
    data.copy(padded);
    return Buffer.concat([word(ok ? 1 : 0), word(64), word(data.length), padded]);
  });
  const offsets = [];
  let at = 32 * tuples.length;
  for (const t of tuples) { offsets.push(word(at)); at += t.length; }
  return hex(Buffer.concat([word(32), word(tuples.length), ...offsets, ...tuples]));
}
// chain: { epoch, agents: { id: [same, diff] }, services: { 'id/name': [verdict, validUntil] }, broken: Set }
function fakeRpc(chain, seen = []) {
  return async (method, params) => {
    if (method !== 'eth_call') throw new Error('unexpected ' + method);
    if (chain.down) throw Object.assign(new Error('fetch failed https://base-mainnet.example/KEY'), { name: 'TypeError' });
    const calls = parseAggregate3(params[0].data);
    seen.push(calls.length);
    return encodeResults(calls.map(c => {
      const sel = hex(c.subarray(0, 4));
      if (sel === hex(v.SEL.currentEpoch)) return [true, word(chain.epoch)];
      const id = String(c.readBigUInt64BE(4 + 24));
      if (chain.broken?.has(id)) return [false, Buffer.alloc(0)];
      if (sel === hex(v.SEL.agentStatus)) {
        const [same, diff] = chain.agents[id] ?? [0, 0];
        return [true, Buffer.concat([word(same), word(diff)])];
      }
      const name = Object.keys(chain.services).find(k => k.startsWith(id + '/')
        && v.serviceHash(k.slice(id.length + 1)).equals(c.subarray(36, 68)));
      const [verdict, until] = chain.services[name] ?? [0, 0];
      return [true, Buffer.concat([Buffer.alloc(32), word(verdict), word(0), word(0), Buffer.alloc(32), word(until)])];
    }));
  };
}
const seller = (peerId, agentId, services, readAt = null) => ({ peerId, agentId: String(agentId), services, readAt });

test('SAME and DIFF count while live; UNDETERMINED, none and expired do not', async () => {
  const chain = { epoch: 36, agents: { 1: [1, 1], 2: [0, 0], 3: [0, 1] }, services: {
    '1/mimo-v2.6-pro': [1, 38], '1/claude-sonnet-5.5': [2, 38], '1/claude-sonnet-5-5': [3, 38],
    '1/gpt-x': [0, 0],
    '3/claude-opus-5.5': [2, 36],            // valid until the current epoch: expired
  } };
  const out = await v.readVerdicts(fakeRpc(chain), [
    seller('a', 1, ['mimo-v2.6-pro', 'claude-sonnet-5.5', 'claude-sonnet-5-5', 'gpt-x']),
    seller('b', 2, ['mimo-v2.6-pro']),
    seller('c', 3, ['claude-opus-5.5'])]);
  const by = Object.fromEntries(out.map(r => [r.peerId, r.rows]));
  assert.deepEqual(by.a, [
    { service: 'mimo-v2.6-pro', verdict: 'SAME', validUntilEpoch: 38, epoch: 36 },
    { service: 'claude-sonnet-5.5', verdict: 'DIFF', validUntilEpoch: 38, epoch: 36 }]);
  assert.deepEqual(by.b, []);            // read completely, nothing live: stored rows are cleared
  assert.deepEqual(by.c, []);
});

test('services are asked only for sellers with a live verdict', async () => {
  const seen = [];
  const chain = { epoch: 1, agents: { 1: [0, 0], 2: [1, 0] }, services: {} };
  await v.readVerdicts(fakeRpc(chain, seen), [seller('a', 1, ['x', 'y', 'z']), seller('b', 2, ['x'])]);
  assert.deepEqual(seen, [3, 2]);        // epoch + 2 agents, then epoch + 1 service
});

test('a failed read leaves a seller out, so what is stored for it stays', async () => {
  const chain = { epoch: 36, agents: { 1: [1, 0], 2: [1, 0], 3: [1, 0] }, services: { '1/m': [1, 38], '2/m': [1, 38] },
    broken: new Set(['3']) };
  const rpc = fakeRpc(chain);
  let out = await v.readVerdicts(rpc, [seller('a', 1, ['m']), seller('c', 3, ['m'])]);
  assert.deepEqual(out.map(r => r.peerId), ['a']);
  // a service call that fails leaves only its seller out
  const flaky = async (m, p) => {
    const calls = parseAggregate3(p[0].data);
    const raw = await rpc(m, p);
    if (!calls.some(c => hex(c.subarray(0, 4)) === hex(v.SEL.serviceStatus))) return raw;
    const results = v.decodeAggregate3(raw).map(r => [r.ok, r.data]);
    results[2] = [false, Buffer.alloc(0)];        // the second service call, after the epoch
    return encodeResults(results);
  };
  out = await v.readVerdicts(flaky, [seller('a', 1, ['m']), seller('b', 2, ['m'])]);
  assert.deepEqual(out.map(r => r.peerId), ['a']);
});

test('an RPC that is down gives nothing, and its URL is not logged', async () => {
  const written = [];
  const orig = process.stderr.write;
  process.stderr.write = s => { written.push(String(s)); return true; };
  try {
    const out = await v.readVerdicts(fakeRpc({ down: true }), [seller('a', 1, ['m'])]);
    assert.deepEqual(out, []);
  } finally { process.stderr.write = orig; }
  assert.ok(written.length > 0);
  assert.ok(written.every(s => !/example|KEY|https?:/.test(s)), written.join());
  assert.equal(v.safeError(new Error('https://x/KEY')), 'Error');
  assert.equal(v.safeError(Object.assign(new Error('x'), { code: 'ECONNRESET' })), 'ECONNRESET');
});

test('a poll reads a bounded number of sellers, the longest unread first, in batches', async () => {
  const sellers = Array.from({ length: v.MAX_AGENTS + 50 }, (_, i) => seller('p' + i, i + 1, ['m'], i < 50 ? 1000 + i : null));
  const seen = [];
  const out = await v.readVerdicts(fakeRpc({ epoch: 1, agents: {}, services: {} }, seen), sellers);
  assert.equal(out.length, v.MAX_AGENTS);
  assert.ok(seen.every(n => n <= v.BATCH + 1));
  // the 50 already read are the ones left for the next poll
  assert.equal(out.filter(r => Number(r.peerId.slice(1)) < 50).length, 0);
});

test('a seller with more services than a poll may read is left for later', async () => {
  const names = Array.from({ length: v.MAX_SERVICE_CALLS + 1 }, (_, i) => 's' + i);
  const out = await v.readVerdicts(fakeRpc({ epoch: 1, agents: { 1: [1, 0], 2: [0, 0] }, services: {} }),
    [seller('big', 1, names), seller('small', 2, ['m'])]);
  assert.deepEqual(out.map(r => r.peerId), ['small']);
});

test('the sellers to read are grouped from the browsed offers', () => {
  const rows = [{ peer_id: 'a', agent_id: '7', service: 'x', read_at: '5' }, { peer_id: 'a', agent_id: '7', service: 'y', read_at: '5' },
    { peer_id: 'b', agent_id: '8', service: 'x', read_at: null }];
  assert.deepEqual(v.groupSellers(rows), [seller('a', 7, ['x', 'y'], 5), seller('b', 8, ['x'], null)]);
});

test('a poll replaces a seller\'s rows in one transaction and writes nothing when the read failed', async () => {
  const queries = [];
  const client = { async query(sql, params) {
    queries.push([sql.trim().split(/\s+/).slice(0, sql.includes('seller_verdict') ? 3 : 1).join(' ').replace(/^(BEGIN|COMMIT|ROLLBACK).*/, '$1'), params]);
    return { rows: sql.includes('FROM peer_offers') ? [
      { peer_id: 'a', agent_id: '1', service: 'm', read_at: null }] : [] };
  } };
  const chain = { epoch: 36, agents: { 1: [1, 0] }, services: { '1/m': [1, 38] } };
  assert.equal(await v.poll(client, fakeRpc(chain), 5000), 1);
  const verbs = queries.map(q => q[0]);
  assert.deepEqual(verbs.slice(1, 6), ['BEGIN', 'DELETE FROM seller_verdicts', 'INSERT INTO seller_verdicts',
    'INSERT INTO seller_verdict_reads', 'COMMIT']);
  assert.deepEqual(queries.find(q => q[0] === 'INSERT INTO seller_verdicts')[1], ['a', 'm', 'SAME', 38, 36, 5000]);

  queries.length = 0;
  const orig = process.stderr.write; process.stderr.write = () => true;
  try { assert.equal(await v.poll(client, fakeRpc({ down: true }), 6000), 0); } finally { process.stderr.write = orig; }
  assert.ok(!queries.some(q => /BEGIN|DELETE FROM seller_verdicts WHERE peer_id|INSERT/.test(q[0] + ' ' + q[0])), JSON.stringify(queries));
});
