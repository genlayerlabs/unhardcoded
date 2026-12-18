const { test } = require('node:test');
const assert = require('node:assert/strict');
const { channelRows } = require('./write-channels.js');

test('one row per channel on the UTC day of its last change, stamped with the write time', () => {
  const updatedAt = Date.parse('2026-12-17T23:59:59.999Z');
  const channel = { sessionId: '0x1', peerId: 'seller', authMax: '24000', settledAmount: null,
    status: 'active', createdAt: 5, updatedAt, requestCount: 2 };
  assert.deepEqual(channelRows([channel,
    { ...channel, sessionId: '0x2', settledAmount: '24000', status: 'settled', updatedAt: updatedAt + 1 }], 7), [
    ['0x1', '2026-12-17', 'seller', '24000', null, 'active', updatedAt, 5, 7],
    ['0x2', '2026-12-18', 'seller', '24000', '24000', 'settled', updatedAt + 1, 5, 7],
  ]);
});

test('a buyer without channels writes nothing, a non-list is refused', () => {
  assert.deepEqual(channelRows([]), []);
  assert.throws(() => channelRows({ error: 'locked' }));
});
