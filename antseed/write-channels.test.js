const { test } = require('node:test');
const assert = require('node:assert/strict');
const { channelRows, activeReserves, deadlineMs } = require('./write-channels.js');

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
