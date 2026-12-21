const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const { createGateway, readSnapshot } = require('./byo-gateway.js');

test('BYO token permits snapshot/inference, never wallet ops or unpinned traffic', async () => {
  const received = [];
  const proxy = http.createServer((req, res) => {
    received.push(req.headers);
    res.setHeader('content-type', 'text/event-stream');
    res.end('data: {"ok":true}\n\n');
  });
  await new Promise(resolve => proxy.listen(0, '127.0.0.1', resolve));
  const token = 't'.repeat(40);
  const gateway = createGateway({token, proxyPort: proxy.address().port,
    snapshot: async () => ({ peer_offers: [], buyer_status: { deposits_available: 3 } })});
  await new Promise(resolve => gateway.listen(0, '127.0.0.1', resolve));
  const base = 'http://127.0.0.1:' + gateway.address().port;
  const headers = { authorization: 'Bearer ' + token };
  try {
    assert.equal((await fetch(base + '/snapshot')).status, 401);
    assert.equal((await (await fetch(base + '/snapshot', {headers})).json()).buyer_status.deposits_available, 3);
    for (const path of ['/deposit','/withdraw','/reclaim','/status','/v1/models']) {
      assert.equal((await fetch(base + path, {method:'POST', headers})).status, 404);
    }
    assert.equal((await fetch(base + '/v1/chat/completions', {method:'POST',headers,body:'{}'})).status, 400);
    const result = await fetch(base + '/v1/chat/completions', {method:'POST',
      headers:{...headers,'x-antseed-pin-peer':'peer-a'},body:'{}'});
    assert.equal(await result.text(), 'data: {"ok":true}\n\n');
    assert.equal(received[0]['x-antseed-pin-peer'], 'peer-a');
    assert.equal(received[0].authorization, undefined);
  } finally {
    await Promise.all([new Promise(resolve => gateway.close(resolve)), new Promise(resolve => proxy.close(resolve))]);
  }
});

test('only a buyer that could not be reached is reported unavailable', async () => {
  const token = 't'.repeat(40);
  const buyer = http.createServer(req => req.socket.destroy());
  await new Promise(resolve => buyer.listen(0, '127.0.0.1', resolve));
  const reached = buyer.address().port;
  const closed = http.createServer();
  await new Promise(resolve => closed.listen(0, '127.0.0.1', resolve));
  const unreached = closed.address().port;
  await new Promise(resolve => closed.close(resolve));
  const errorFrom = async proxyPort => {
    const gateway = createGateway({ token, proxyPort, snapshot: async () => ({}) });
    await new Promise(resolve => gateway.listen(0, '127.0.0.1', resolve));
    try {
      const r = await fetch('http://127.0.0.1:' + gateway.address().port + '/v1/chat/completions',
        { method: 'POST', body: '{}', headers: { authorization: 'Bearer ' + token, 'x-antseed-pin-peer': 'peer-a' } });
      assert.equal(r.status, 502);
      return (await r.json()).error;
    } finally {
      await new Promise(resolve => gateway.close(resolve));
    }
  };
  try {
    assert.equal(await errorFrom(unreached), 'buyer_unavailable');
    assert.equal(await errorFrom(reached), 'buyer_failed');
  } finally {
    await new Promise(resolve => buyer.close(resolve));
  }
});

test('the snapshot carries the live published verdicts with their read times, bounded', async () => {
  const asked = [];
  const pool = { async query(sql, params) {
    asked.push([sql, params]);
    if (sql.includes('FROM seller_verdicts')) return { rows: [{ peer_id: 'p', service: 's', verdict: 'DIFF', valid_until_epoch: '38', read_at: '99' }] };
    if (sql.includes('FROM seller_verdict_epoch')) return { rows: [{ epoch: '36' }] };
    if (sql.includes('FROM seller_verdict_reads')) return { rows: [{ peer_id: 'p', read_at: '99' }] };
    return { rows: [] };
  } };
  const now = 10 * 24 * 3600 * 1000;
  const snapshot = await readSnapshot(pool, 'antseed', now);
  assert.deepEqual(snapshot.seller_verdicts, [{ peer_id: 'p', service: 's', verdict: 'DIFF', valid_until_epoch: 38, read_at: 99 }]);
  assert.deepEqual(snapshot.seller_verdict_reads, { p: 99 });
  assert.equal(snapshot.seller_verdict_epoch, 36);
  const q = asked.find(([sql]) => sql.includes('FROM seller_verdicts'));
  assert.deepEqual(q[1], [now - 24 * 3600 * 1000]);
  assert.match(q[0], /verdict <> 'NONE'/);
  assert.ok(asked.every(([sql]) => /LIMIT|WHERE pid|seller_verdict_epoch/.test(sql)));
});
