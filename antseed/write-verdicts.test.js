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
// A seller as the poll builds it: services are names, or { service, verdict, readAt }.
const seller = (peerId, agentId, services, readAt = null) => ({ peerId, agentId: String(agentId), readAt,
  services: services.map(x => typeof x === 'string' ? { service: x, verdict: null, readAt: null } : x) });
const rowsOf = out => Object.fromEntries(out.rows.map(r => [r.peerId + '/' + r.service, r.verdict]));

// What the store would hold after a poll, to build the next one from.
function applied(sellers, out) {
  const stored = new Map(sellers.flatMap(s => s.services.map(x => [s.peerId + '/' + x.service, x])));
  const state = new Map();
  for (const s of sellers) for (const x of s.services) state.set(s.peerId + '/' + x.service, { ...x });
  out.rows.forEach((r, i) => { state.set(r.peerId + '/' + r.service, { service: r.service, verdict: r.verdict, readAt: 1000 + i }); });
  void stored;
  return state;
}
// the next poll's sellers: what is advertised now, plus every service the store flagged
function nextSellers(state, agents, advertised) {
  return agents.map(([peerId, agentId]) => seller(peerId, agentId, [...new Set([
    ...advertised[peerId] ?? [],
    ...[...state].filter(([k, x]) => k.startsWith(peerId + '/') && x.verdict && x.verdict !== 'NONE').map(([, x]) => x.service)])]
    .map(name => state.get(peerId + '/' + name) ?? { service: name, verdict: null, readAt: null })));
}

test('SAME, DIFF and UNDETERMINED are kept while live; none and expired are not', async () => {
  const chain = { epoch: 36, agents: { 1: [1, 1], 2: [0, 0], 3: [0, 1], 4: [0, 0] }, services: {
    '1/mimo-v2.6-pro': [1, 38], '1/claude-sonnet-5.5': [2, 38], '1/claude-sonnet-5-5': [3, 38],
    '1/gpt-x': [0, 0],
    '3/claude-opus-5.5': [2, 36],            // valid until the current epoch: expired
    '4/inconclusive': [3, 38],               // only this: not counted in agentStatus
  } };
  const out = await v.readVerdicts(fakeRpc(chain), [
    seller('a', 1, ['mimo-v2.6-pro', 'claude-sonnet-5.5', 'claude-sonnet-5-5', 'gpt-x']),
    seller('b', 2, ['mimo-v2.6-pro']),
    seller('c', 3, ['claude-opus-5.5']),
    seller('d', 4, ['inconclusive'])]);
  assert.deepEqual(rowsOf(out), {
    'a/mimo-v2.6-pro': 'SAME', 'a/claude-sonnet-5.5': 'DIFF', 'a/claude-sonnet-5-5': 'UNDETERMINED', 'a/gpt-x': 'NONE',
    'b/mimo-v2.6-pro': 'NONE', 'c/claude-opus-5.5': 'NONE', 'd/inconclusive': 'UNDETERMINED' });
  assert.deepEqual(out.rows.find(r => r.service === 'claude-sonnet-5.5'), { peerId: 'a', service: 'claude-sonnet-5.5',
    verdict: 'DIFF', validUntilEpoch: 38, epoch: 36 });
  assert.deepEqual(out.reads.map(r => r.peerId), ['a', 'b', 'c', 'd']);
});

test('a flagged name is rechecked after the seller drops it, until it is cleared or expires', async () => {
  const chain = { epoch: 36, agents: { 1: [0, 1] }, services: { '1/qwen3_235b_a22b': [2, 38] } };
  const advertised = { s: ['qwen3-235b-a22b', 'qwen3_235b_a22b'] };
  let state = applied([], await v.readVerdicts(fakeRpc(chain), [seller('s', 1, advertised.s)]));
  const first = await v.readVerdicts(fakeRpc(chain), [seller('s', 1, advertised.s)]);
  state = applied([seller('s', 1, advertised.s)], first);
  assert.equal(state.get('s/qwen3_235b_a22b').verdict, 'DIFF');
  // the seller advertises only one name from now on, the chain is unchanged
  advertised.s = ['qwen3-235b-a22b'];
  for (let poll = 0; poll < 3; poll++) {
    const sellers = nextSellers(state, [['s', 1]], advertised);
    assert.deepEqual(sellers[0].services.map(x => x.service).sort(), ['qwen3-235b-a22b', 'qwen3_235b_a22b']);
    state = applied(sellers, await v.readVerdicts(fakeRpc(chain), sellers));
    assert.equal(state.get('s/qwen3_235b_a22b').verdict, 'DIFF');
  }
  // the chain moves past the verdict: cleared on the next poll, and not read again after
  chain.epoch = 38;
  let sellers = nextSellers(state, [['s', 1]], advertised);
  state = applied(sellers, await v.readVerdicts(fakeRpc(chain), sellers));
  assert.equal(state.get('s/qwen3_235b_a22b').verdict, 'NONE');
  assert.deepEqual(nextSellers(state, [['s', 1]], advertised)[0].services.map(x => x.service), ['qwen3-235b-a22b']);
});

test('the counts clear a stored verdict without reading its service', async () => {
  const seen = [];
  const out = await v.readVerdicts(fakeRpc({ epoch: 40, agents: { 1: [0, 0] }, services: {} }, seen),
    [seller('s', 1, [{ service: 'x', verdict: 'DIFF', readAt: 5 }])]);
  assert.equal(rowsOf(out)['s/x'], 'NONE');
});

test('a failed read keeps what is stored: the seller or the service is left out', async () => {
  const chain = { epoch: 36, agents: { 1: [1, 0], 2: [1, 0], 3: [1, 0] }, services: { '1/m': [1, 38], '2/m': [1, 38] },
    broken: new Set(['3']) };
  const rpc = fakeRpc(chain);
  let out = await v.readVerdicts(rpc, [seller('a', 1, ['m']), seller('c', 3, ['m'])]);
  assert.deepEqual(out.reads.map(r => r.peerId), ['a']);
  assert.deepEqual(Object.keys(rowsOf(out)), ['a/m']);
  // one service call that fails leaves only its row out
  const flaky = async (m, p) => {
    const calls = parseAggregate3(p[0].data);
    const raw = await rpc(m, p);
    if (!calls.some(c => hex(c.subarray(0, 4)) === hex(v.SEL.serviceStatus))) return raw;
    const results = v.decodeAggregate3(raw).map(r => [r.ok, r.data]);
    results[2] = [false, Buffer.alloc(0)];        // the second service call, after the epoch
    return encodeResults(results);
  };
  out = await v.readVerdicts(flaky, [seller('a', 1, ['m']), seller('b', 2, ['m'])]);
  assert.deepEqual(Object.keys(rowsOf(out)), ['a/m']);
});

test('an RPC that is down gives nothing, and its URL is not logged', async () => {
  const written = [];
  const orig = process.stderr.write;
  process.stderr.write = s => { written.push(String(s)); return true; };
  try {
    const out = await v.readVerdicts(fakeRpc({ down: true }), [seller('a', 1, ['m'])]);
    assert.deepEqual(out, { reads: [], rows: [], epoch: 0n });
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
  assert.equal(out.reads.length, v.MAX_AGENTS);
  assert.ok(seen.every(n => n <= v.BATCH + 1));
  assert.equal(out.reads.filter(r => Number(r.peerId.slice(1)) < 50).length, 0);
});

test('a seller with more services than a poll may read is covered over successive polls', async () => {
  const names = Array.from({ length: v.MAX_SERVICE_CALLS + 1 }, (_, i) => 's' + String(i).padStart(4, '0'));
  const last = names[names.length - 1];
  const chain = { epoch: 1, agents: { 1: [0, 1] }, services: { ['1/' + last]: [2, 9] } };
  const seen = [];
  let sellers = [seller('big', 1, names)];
  let state = new Map();
  let found = null;
  for (let poll = 0; poll < 3 && !found; poll++) {
    const out = await v.readVerdicts(fakeRpc(chain, seen), sellers);
    assert.ok(out.rows.length <= v.MAX_SERVICE_CALLS);
    state = applied(sellers, out);
    sellers = nextSellers(state, [['big', 1]], { big: names });
    found = state.get('big/' + last)?.verdict === 'DIFF';
  }
  assert.ok(found, 'the DIFF on the last name is found by the second poll');
  assert.ok([...state.values()].every(x => x.verdict));      // and every name has been read
});

test('a flagged verdict is rechecked first, and the epoch observed is the poll\'s result', async () => {
  const names = Array.from({ length: 1500 }, (_, i) => 's' + String(i).padStart(4, '0'));
  const chain = { epoch: 38, agents: { 1: [1, 0], 2: [0, 1] }, services: { '1/s0000': [1, 40], '2/old': [2, 38] } };
  const out = await v.readVerdicts(fakeRpc(chain), [seller('busy', 1, names),
    seller('flag', 2, [{ service: 'old', verdict: 'DIFF', readAt: 5 }])]);
  assert.equal(out.rows.length, v.MAX_SERVICE_CALLS);
  assert.equal(rowsOf(out)['flag/old'], 'NONE');          // DIFF valid until 38 expired at epoch 38
  assert.equal(out.epoch, 38n);
});

test('a poll ends every stored verdict that the epoch it observed has expired, read or not', async () => {
  const queries = [];
  const client = { async query(sql, params) {
    queries.push([sql.trim().split(/\s+/).slice(0, 3).join(' '), params]);
    return { rows: sql.includes('FROM peer_offers') ? Array.from({ length: 1200 }, (_, i) => (
      { peer_id: 'a', agent_id: '1', service: 's' + String(i).padStart(4, '0'), verdict: null, service_read_at: null, read_at: null })) : [] };
  } };
  await v.poll(client, fakeRpc({ epoch: 38, agents: { 1: [1, 0] }, services: {} }), 9000);
  assert.ok(queries.some(([q, p]) => q === 'UPDATE seller_verdicts SET' && p[0] === '38'));
  assert.ok(queries.some(([q, p]) => q === 'INSERT INTO seller_verdict_epoch' && p[0] === '38'));
});

test('capacity is kept for services without live counts, so an inconclusive audit is found', async () => {
  const names = Array.from({ length: 1500 }, (_, i) => 's' + String(i).padStart(4, '0'));
  const chain = { epoch: 1, agents: { 1: [1, 0], 2: [0, 0] }, services: { '2/unsure': [3, 9] } };
  const advertised = { busy: names, quiet: ['unsure'] };
  const agents = [['busy', 1], ['quiet', 2]];
  let state = new Map();
  let found = null;
  for (let poll = 0; poll < 3 && !found; poll++) {
    const sellers = nextSellers(state, agents, advertised);
    const out = await v.readVerdicts(fakeRpc(chain), sellers);
    assert.equal(out.rows.length, v.MAX_SERVICE_CALLS);
    state = applied(sellers, out);
    found = state.get('quiet/unsure')?.verdict;
  }
  assert.equal(found, 'UNDETERMINED');
  assert.equal(v.RESERVED_CALLS > 0, true);
});

test('a new DIFF is found within the call limit while flags and unflagged services use their shares', async () => {
  const flagged = Array.from({ length: 800 }, (_, i) => ({ service: 'f' + String(i).padStart(3, '0'), verdict: 'UNDETERMINED', readAt: 100 + i }));
  const quiet = Array.from({ length: 300 }, (_, i) => 'q' + String(i).padStart(3, '0'));
  const chain = { epoch: 1, agents: { 1: [0, 0], 2: [0, 0], 3: [0, 1] },
    services: { '3/only': [2, 9], ...Object.fromEntries(flagged.map(f => ['1/' + f.service, [3, 9]])) } };
  const agents = [['flags', 1], ['quiet', 2], ['fresh', 3]];
  const advertised = { flags: flagged.map(f => f.service), quiet, fresh: ['only'] };
  let state = new Map();
  for (const f of flagged) state.set('flags/' + f.service, f);
  let found = null;
  for (let poll = 0; poll < 4 && !found; poll++) {
    const sellers = nextSellers(state, agents, advertised);
    const out = await v.readVerdicts(fakeRpc(chain), sellers);
    assert.ok(out.rows.length <= v.MAX_SERVICE_CALLS);
    state = applied(sellers, out);
    found = state.get('fresh/only')?.verdict === 'DIFF';
  }
  assert.ok(found, 'the DIFF of the seller with positive counts is read');
});

test('a SAME that became UNDETERMINED is checked against the service, not cleared by the counts', async () => {
  const chain = { epoch: 36, agents: { 1: [0, 0] }, services: { '1/m': [3, 38] } };
  let sellers = [seller('a', 1, [{ service: 'm', verdict: 'SAME', readAt: 1 }])];
  for (let poll = 0; poll < 2; poll++) {
    const out = await v.readVerdicts(fakeRpc(chain), sellers);
    assert.equal(rowsOf(out)['a/m'], 'UNDETERMINED');
    sellers = nextSellers(applied(sellers, out), [['a', 1]], { a: ['m'] });
  }
});

test('the flagged and live services are read before the others when the budget is short', async () => {
  const names = Array.from({ length: v.MAX_SERVICE_CALLS + 10 }, (_, i) => 's' + String(i).padStart(4, '0'));
  const out = await v.readVerdicts(fakeRpc({ epoch: 1, agents: { 1: [0, 0], 2: [0, 0] }, services: { '2/z': [3, 9] } }),
    [seller('quiet', 1, names), seller('flag', 2, [{ service: 'z', verdict: 'UNDETERMINED', readAt: 9 }])]);
  assert.equal(out.rows.length, v.MAX_SERVICE_CALLS);
  assert.equal(rowsOf(out)['flag/z'], 'UNDETERMINED');
});

test('the sellers to read are grouped from the browsed offers and the stored flags', () => {
  const rows = [{ peer_id: 'a', agent_id: '7', service: 'x', verdict: 'DIFF', service_read_at: '4', read_at: '5' },
    { peer_id: 'a', agent_id: '7', service: 'y', verdict: null, service_read_at: null, read_at: '5' },
    { peer_id: 'b', agent_id: '8', service: 'x', verdict: null, service_read_at: null, read_at: null }];
  assert.deepEqual(v.groupSellers(rows), [
    seller('a', 7, [{ service: 'x', verdict: 'DIFF', readAt: 4 }, 'y'], 5), seller('b', 8, ['x'], null)]);
});

test('a poll writes the rows it read in one transaction, and nothing when the read failed', async () => {
  const queries = [];
  const client = { async query(sql, params) {
    queries.push([sql.trim().split(/\s+/).slice(0, sql.includes('seller_verdict') ? 3 : 1).join(' ').replace(/^(BEGIN|COMMIT|ROLLBACK).*/, '$1'), params]);
    return { rows: sql.includes('FROM peer_offers') ? [
      { peer_id: 'a', agent_id: '1', service: 'm', verdict: null, service_read_at: null, read_at: null }] : [] };
  } };
  const chain = { epoch: 36, agents: { 1: [1, 0] }, services: { '1/m': [1, 38] } };
  assert.equal(await v.poll(client, fakeRpc(chain), 5000), 1);
  assert.deepEqual(queries.slice(1, 7).map(q => q[0]), ['BEGIN', 'INSERT INTO seller_verdict_epoch', 'UPDATE seller_verdicts SET',
    'INSERT INTO seller_verdicts', 'INSERT INTO seller_verdict_reads', 'COMMIT']);
  assert.deepEqual(queries.find(q => q[0] === 'UPDATE seller_verdicts SET')[1], ['36', 5000]);
  assert.deepEqual(queries.find(q => q[0] === 'INSERT INTO seller_verdicts')[1], ['a', 'm', 'SAME', 38, 36, 5000]);

  queries.length = 0;
  const orig = process.stderr.write; process.stderr.write = () => true;
  try { assert.equal(await v.poll(client, fakeRpc({ down: true }), 6000), 0); } finally { process.stderr.write = orig; }
  assert.ok(!queries.some(q => /BEGIN|INSERT/.test(q[0])), JSON.stringify(queries));
});

test('the epoch of a successful call counts when its results do not, and only expired rows change', async () => {
  const queries = [];
  const client = { async query(sql, params) {
    queries.push([sql.trim().split(/\s+/).slice(0, 3).join(' '), params]);
    return { rows: sql.includes('FROM peer_offers') ? [
      { peer_id: 'a', agent_id: '1', service: 'm', verdict: 'DIFF', service_read_at: '10', read_at: '10' }] : [] };
  } };
  // the agent batch is read at epoch 37; the service batch at 38, and its only call fails
  const rpc = fakeRpc({ epoch: 37, agents: { 1: [0, 1] }, services: {} });
  let calls = 0;
  const failing = async (m, p) => {
    calls += 1;
    if (calls === 1) return rpc(m, p);
    const raw = await fakeRpc({ epoch: 38, agents: {}, services: {} })(m, p);
    const results = v.decodeAggregate3(raw).map(r => [r.ok, r.data]);
    results[1] = [false, Buffer.alloc(0)];
    return encodeResults(results);
  };
  await v.poll(client, failing, 9000);
  const update = queries.find(q => q[0] === 'UPDATE seller_verdicts SET');
  assert.deepEqual(update[1], ['38', 9000]);              // only rows valid until 38 or less
  assert.ok(!queries.some(q => q[0] === 'INSERT INTO seller_verdicts'));   // the failed call wrote nothing
  assert.match(require('node:fs').readFileSync(__dirname + '/write-verdicts.js', 'utf8'),
    /WHERE verdict <> 'NONE' AND valid_until_epoch <= \$1/);
});
