// Optional customer-owned BYO gateway. Separate from wallet control: this token
// can spend through inference, but cannot deposit, withdraw or export keys.
// Terminate HTTPS at the customer's reverse proxy; do not expose the raw proxy.
'use strict';
const http = require('http');
const { timingSafeEqual } = require('crypto');

function createGateway({ token, snapshot, proxyPort = 8377 }) {
  if (!token || token.length < 32) throw new Error('ANTSEED_BYO_TOKEN must have at least 32 characters');
  const expected = Buffer.from('Bearer ' + token);
  return http.createServer(async (req, res) => {
    const auth = Buffer.from(req.headers.authorization || '');
    const send = (code, data) => {
      res.writeHead(code, { 'content-type': 'application/json', 'cache-control': 'no-store' });
      res.end(JSON.stringify(data));
    };
    if (auth.length !== expected.length || !timingSafeEqual(auth, expected)) {
      return send(401, { error: 'unauthorized' });
    }
    if (req.method === 'GET' && req.url === '/snapshot') {
      try { return send(200, await snapshot()); }
      catch (_) { return send(503, { error: 'buyer_state_unavailable' }); }
    }
    if (req.method !== 'POST' || req.url !== '/v1/chat/completions') {
      return send(404, { error: 'unsupported_endpoint' });
    }
    // Fixed local upstream, no caller-chosen URL or forwarded credentials.
    const chunks = [];
    let bytes = 0;
    try {
      for await (const chunk of req) {
        bytes += chunk.length;
        if (bytes > 1024 * 1024) return send(413, { error: 'request_too_large' });
        chunks.push(chunk);
      }
    } catch (_) { return res.destroy(); }
    const headers = { 'content-type': 'application/json' };
    const peer = req.headers['x-antseed-pin-peer'];
    if (typeof peer !== 'string' || !peer || peer.length > 256) {
      return send(400, { error: 'peer_pin_required' });
    }
    headers['x-antseed-pin-peer'] = peer;
    const upstream = http.request({ hostname: '127.0.0.1', port: proxyPort,
      path: '/v1/chat/completions', method: 'POST', headers, timeout: 120000 }, response => {
      res.writeHead(response.statusCode, {
        'content-type': response.headers['content-type'] || 'application/json',
        'cache-control': 'no-store',
      });
      response.on('error', () => res.destroy());
      response.pipe(res);
    });
    // The router reads buyer_unavailable as "no seller was reached".
    let connected = false;
    upstream.on('socket', socket => {
      if (socket.connecting) socket.once('connect', () => { connected = true; });
      else connected = true;
    });
    upstream.on('timeout', () => upstream.destroy());
    upstream.on('error', () => {
      if (!res.headersSent) send(502, { error: connected ? 'buyer_failed' : 'buyer_unavailable' });
      else res.destroy();
    });
    res.on('close', () => upstream.destroy());
    upstream.end(Buffer.concat(chunks));
  });
}

// What a buyer's router needs to rank sellers: the offers within the browse window, the
// buyer's status and the published verdicts with the times they were read (the router
// checks their age again), all bounded.
async function readSnapshot(pool, pid, now = Date.now()) {
  const [offers, status, verdicts, reads, epoch] = await Promise.all([
    pool.query(`SELECT peer_id, service, price_in, price_out, price_cached_in,
                       max_concurrency, reputation, last_seen, last_reached_at, observed_at,
                       seller_stake_ants, seller_stake_observed_at
                FROM peer_offers WHERE observed_at >= $1 LIMIT 10000`, [now - 900000]),
    pool.query(`SELECT pinned_peer_id, deposits_available, fetched_at
                FROM buyer_status WHERE pid = $1`, [pid]),
    pool.query(`SELECT peer_id, service, verdict, valid_until_epoch, read_at FROM seller_verdicts
                WHERE verdict <> 'NONE' AND read_at >= $1 LIMIT 5000`, [now - 24 * 3600 * 1000]),
    pool.query('SELECT peer_id, read_at FROM seller_verdict_reads LIMIT 5000'),
    pool.query('SELECT epoch FROM seller_verdict_epoch'),
  ]);
  const num = v => v == null ? null : Number(v);
  return { peer_offers: offers.rows.map(row => ({ ...row, observed_at: Number(row.observed_at),
      last_reached_at: num(row.last_reached_at), seller_stake_observed_at: num(row.seller_stake_observed_at),
      last_seen: num(row.last_seen) })),
    buyer_status: status.rows[0] ? { ...status.rows[0], fetched_at: Number(status.rows[0].fetched_at) } : null,
    seller_verdicts: verdicts.rows.map(r => ({ ...r, valid_until_epoch: num(r.valid_until_epoch), read_at: Number(r.read_at) })),
    seller_verdict_epoch: epoch.rows[0] ? Number(epoch.rows[0].epoch) : null,
    seller_verdict_reads: Object.fromEntries(reads.rows.map(r => [r.peer_id, Number(r.read_at)])) };
}

if (require.main === module && process.env.ANTSEED_BYO_TOKEN) {
  const { Pool } = require('pg');
  const { pgConfig } = require('./db.js');
  const pool = new Pool({ ...pgConfig(process.env.DATABASE_URL), statement_timeout: 5000 });
  const pid = process.env.ANTSEED_BUYER_PID || 'antseed';
  const snapshot = () => readSnapshot(pool, pid);
  createGateway({ token: process.env.ANTSEED_BYO_TOKEN, snapshot,
    proxyPort: Number(process.env.ANTSEED_PROXY_PORT || 8377) })
    .listen(Number(process.env.ANTSEED_BYO_PORT || 8380), '0.0.0.0');
}

module.exports = { createGateway, readSnapshot };
