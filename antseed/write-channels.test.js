const { test } = require('node:test');
const assert = require('node:assert/strict');
const { channelRows, activeReserves, deadlineMs, safeError, readCursor, writeCursor, MAX_CHAIN_READS } = require('./write-channels.js');

test('one row per channel on the UTC day of its last change, stamped with the write time', () => {
  const updatedAt = Date.parse('2026-12-17T23:59:59.999Z');
  const channel = { sessionId: '0x1', peerId: 'seller', authMax: '24000', settledAmount: null,
    status: 'active', createdAt: 5, updatedAt, requestCount: 2 };
  assert.deepEqual(channelRows([channel,
    { ...channel, sessionId: '0x2', settledAmount: '24000', status: 'settled', updatedAt: updatedAt + 1 }], 7), [
    ['0x1', '2026-12-17', 'seller', '24000', null, 'active', updatedAt, 5, 7, 'antseed', null, null],
    ['0x2', '2026-12-18', 'seller', '24000', '24000', 'settled', updatedAt + 1, 5, 7, 'antseed', null, null],
  ]);
});

test('a row names its buyer proxy, its reserve and its deadline in milliseconds', () => {
  const channel = { sessionId: '0x1', peerId: 'seller', authMax: '0', status: 'active',
    createdAt: 5, updatedAt: 6, deadline: 1800000000 };
  const [row] = channelRows([channel], 7, 'antseed_cheap', new Map([['0x1', '250000']]));
  assert.deepEqual(row.slice(9), ['antseed_cheap', '250000', 1800000000000]);
});

test('a missing or unreadable deadline is stored as unknown', () => {
  assert.equal(deadlineMs(undefined), null);
  assert.equal(deadlineMs('soon'), null);
  assert.equal(deadlineMs(0), null);
  assert.equal(deadlineMs('1800000000'), 1800000000000);
});

test('the chain is read only for active channels without a known reserve, and a failure leaves none', async () => {
  const dump = [{ sessionId: '0xa', status: 'active' }, { sessionId: '0xb', status: 'active' },
    { sessionId: '0xc', status: 'settled' }, { sessionId: '0xd', status: 'active' }];
  const asked = [];
  const reserves = await activeReserves(dump, new Map([['0xa', '1000000']]), async (id) => {
    asked.push(id);
    if (id === 'bad') throw new Error('x');
    if (id === '0xd') throw new Error('rpc down');
    return '100000';
  });
  assert.deepEqual(asked, ['0xb', '0xd']);
  assert.deepEqual([...reserves], [['0xa', '1000000'], ['0xb', '100000']]);
});

test('a buyer without channels writes nothing, a non-list is refused', () => {
  assert.deepEqual(channelRows([]), []);
  assert.throws(() => channelRows({ error: 'locked' }));
});

test('a deposit of zero is not a reserve: the channel is read again at the next poll', async () => {
  const dump = [{ sessionId: '0xa', status: 'active' }];
  let deposit = '0';
  const read = async () => deposit;
  assert.deepEqual([...await activeReserves(dump, new Map(), read)], []);
  // a zero the store holds is not known either
  assert.deepEqual([...await activeReserves(dump, new Map([['0xa', '0']]), read)], []);
  deposit = '1000000';
  assert.deepEqual([...await activeReserves(dump, new Map(), read)], [['0xa', '1000000']]);
});

function captureStderr(fn) {
  const real = process.stderr.write;
  let out = '';
  process.stderr.write = (chunk) => { out += chunk; return true; };
  return fn().then(() => out, (e) => { throw e; }).finally(() => { process.stderr.write = real; });
}

test('errors are logged by code only: no RPC URL or response text reaches stderr', async () => {
  const marker = 'https://rpc.example/v2/KEY-MARKER';
  const dump = [{ sessionId: '0xa', status: 'active' }, { sessionId: '0xb', status: 'active' }];
  const err = Object.assign(new Error(`401 from ${marker}: {"error":"RESPONSE-MARKER"}`), { code: 'SERVER_ERROR' });
  const out = await captureStderr(() => activeReserves(dump, new Map(), async (id) => {
    throw id === '0xa' ? err : new Error(`bad ${marker}`);
  }));
  assert.match(out, /SERVER_ERROR/);
  assert.doesNotMatch(out, /KEY-MARKER|RESPONSE-MARKER|rpc\.example/);
  assert.equal(safeError(new Error(marker)), 'Error');
  assert.equal(safeError({ code: marker }), 'error');
  assert.equal(safeError(undefined), 'error');
});

test('channels past their deadline are not read', async () => {
  const asked = [];
  await activeReserves([{ sessionId: '0xa', status: 'active', deadline: 100 },
    { sessionId: '0xb', status: 'active', deadline: 300 }, { sessionId: '0xc', status: 'active' }],
  new Map(), async (id) => { asked.push(id); return '1'; }, 200_000);
  assert.deepEqual(asked.sort(), ['0xb', '0xc']);
});

test('unresolved channels take turns: a funded one behind 20 zero deposits is read at any poll interval', async () => {
  for (const count of [25, 40, 41, 60]) {
    for (const intervalMs of [60_000, 120_000, 121_000, 7_000]) {
      const dump = Array.from({ length: count }, (_, i) => ({ sessionId: `0x${String(i).padStart(2, '0')}`, status: 'active' }));
      const funded = dump[count - 1].sessionId;
      const asked = new Set();
      let inPoll = 0;
      const read = async (id) => { asked.add(id); inPoll++; return id === funded ? '1000000' : '0'; };
      let cursor = 0, found = false;
      const polls = Math.ceil(count / MAX_CHAIN_READS);
      for (let poll = 0, now = 1_800_000_000_000; poll < polls; poll++, now += intervalMs) {
        inPoll = 0;
        const reserves = await activeReserves(dump, new Map(), read, now, cursor);
        assert.ok(inPoll <= MAX_CHAIN_READS, `${inPoll} reads in one poll`);
        cursor += MAX_CHAIN_READS;                    // once per poll, as main() does
        found = found || reserves.get(funded) === '1000000';
      }
      assert.ok(found, `${count} channels every ${intervalMs} ms`);
      assert.equal(asked.size, count, `every channel is read: ${count} channels every ${intervalMs} ms`);
    }
  }
});

test('the cursor survives between writer runs and a bad file starts over', () => {
  const path = require('node:path').join(require('node:os').tmpdir(), `cursor-${process.pid}`);
  try {
    assert.equal(readCursor(path), 0);
    writeCursor(40, path);
    assert.equal(readCursor(path), 40);
    require('node:fs').writeFileSync(path, 'junk');
    assert.equal(readCursor(path), 0);
  } finally { require('node:fs').rmSync(path, { force: true }); }
});
