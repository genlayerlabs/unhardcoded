// Writes the total signed over to each seller. Reads `antseed buyer channels
// --json` from stdin and UPSERTs one row per payment channel and UTC day of its
// last change into seller_channels. These totals cover every signature, also
// those that belong to no single call. See seller_channels in host_store.py.
//
// Validation: a non-dump exits non-zero and writes nothing.
const { pgConfig } = require('./db.js');

// GREATEST: the buyer can briefly save an older total over a newer one.
// polled_at: when this write happened, which the router needs to trust a row.
// buyer_pid: the buyer proxy that owns the channel. reserve_micro_usdc and
// deadline_at keep what an earlier write knew when this one cannot read it.
const UPSERT_SELLER_CHANNEL = `INSERT INTO seller_channels
  (channel_id, utc_day, peer_id, signed_micro_usdc, settled_micro_usdc, status, updated_at, opened_at, polled_at,
   buyer_pid, reserve_micro_usdc, deadline_at)
  VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
  ON CONFLICT (channel_id, utc_day) DO UPDATE SET
    signed_micro_usdc=GREATEST(seller_channels.signed_micro_usdc, EXCLUDED.signed_micro_usdc),
    settled_micro_usdc=EXCLUDED.settled_micro_usdc,
    status=EXCLUDED.status,
    updated_at=EXCLUDED.updated_at,
    polled_at=EXCLUDED.polled_at,
    buyer_pid=EXCLUDED.buyer_pid,
    reserve_micro_usdc=COALESCE(EXCLUDED.reserve_micro_usdc, seller_channels.reserve_micro_usdc),
    deadline_at=COALESCE(EXCLUDED.deadline_at, seller_channels.deadline_at)`;

// The buyer reserves a channel's amount once, when it opens it, and the channel list
// does not carry it: it is only on the chain. Read it once per channel, for the
// channels the store has no reserve for, and at most this many per poll.
const KNOWN_RESERVES = `SELECT DISTINCT ON (channel_id) channel_id, reserve_micro_usdc
  FROM seller_channels WHERE channel_id = ANY($1) AND reserve_micro_usdc > 0`;
const MAX_CHAIN_READS = 20;
const CHAIN_READ_TIMEOUT_MS = 5000;

// The channel list's deadline is in seconds, the store's times in milliseconds.
function deadlineMs(deadline) {
  const ms = Number(deadline) * 1000;
  return Number.isFinite(ms) && ms > 0 ? ms : null;
}

// What may be logged of an error: a short code or its class, never its message. The
// chain client's errors carry the RPC URL, which can hold a provider key, and the
// body the RPC answered with.
function safeError(e) {
  const code = e && (e.code ?? e.name);
  return typeof code === 'string' && /^[A-Za-z0-9_]{1,40}$/.test(code) ? code : 'error';
}

const expired = (c, now) => { const d = deadlineMs(c.deadline); return d !== null && d <= now; };

// reserves: Map of channel id -> reserve in micro-USDC, for those known.
function channelRows(dump, polledAt = Date.now(), buyerPid = 'antseed', reserves = new Map()) {
  if (!Array.isArray(dump)) throw new Error('not a channel list');
  return dump.map(c => [c.sessionId, new Date(c.updatedAt).toISOString().slice(0, 10), c.peerId,
    c.authMax, c.settledAmount ?? null, c.status, c.updatedAt, c.createdAt ?? null, polledAt,
    buyerPid, reserves.get(c.sessionId) ?? null, deadlineMs(c.deadline)]);
}

// Reads the reserve of an active channel from the chain, as reclaim.mjs does.
async function chainReserveReader() {
  const { loadConfig } = await import('@antseed/cli/dist/config/loader.js');
  const { createChannelsClient } = await import('@antseed/cli/dist/cli/payment-utils.js');
  const client = createChannelsClient(await loadConfig(process.env.ANTSEED_CONFIG || '~/.antseed/config.json'));
  return async (id) => {
    let timer;
    const info = await Promise.race([client.getSession(id),
      new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('timeout')), CHAIN_READ_TIMEOUT_MS); })])
      .finally(() => clearTimeout(timer));
    return String(BigInt(info.deposit));
  };
}

// The reserves of the active channels: from the store when it has them, else from
// the chain. A channel whose reserve cannot be read stays without one, and the
// router does not trust it. The buyer saves a channel before it reserves anything, so
// a deposit of zero is not yet confirmed: it is read again at a later poll. At most
// MAX_CHAIN_READS channels are read per poll, those past their deadline not at all,
// and the unresolved ones take turns: each poll reads the next window of them, by
// the cursor, which moves on once per poll whatever the poll interval, in a fixed
// order, so that channels that stay unresolved cannot keep the ones behind them from
// being read.
async function activeReserves(dump, known, readReserve, now = Date.now(), cursor = 0) {
  const reserves = new Map([...known].filter(([, reserve]) => BigInt(reserve) > 0n));
  const open = dump.filter(c => c.status === 'active' && !reserves.has(c.sessionId)
    && !expired(c, now)).map(c => c.sessionId).sort();
  if (!open.length) return reserves;
  const start = cursor % open.length;
  const missing = [...open.slice(start), ...open.slice(0, start)].slice(0, MAX_CHAIN_READS);
  let read;
  try { read = readReserve ?? await chainReserveReader(); }
  catch (e) { process.stderr.write(`write-channels: no chain client: ${safeError(e)}\n`); return reserves; }
  for (const id of missing) {
    try {
      const reserve = await read(id);
      if (BigInt(reserve) > 0n) reserves.set(id, reserve);
    }
    catch (e) { process.stderr.write(`write-channels: reserve of ${id}: ${safeError(e)}\n`); }
  }
  return reserves;
}

// The cursor outlives the writer, which runs once per poll: a file in the sidecar's
// scratch directory. Without it (unreadable, or a new container) the windows start over.
const CURSOR_PATH = () => process.env.ANTSEED_CHANNEL_CURSOR
  || require('node:path').join(process.env.ANTSEED_MARKET_DIR || '/market', '.channels.cursor');

function readCursor(path = CURSOR_PATH()) {
  try {
    const n = Number.parseInt(require('node:fs').readFileSync(path, 'utf8'), 10);
    return Number.isSafeInteger(n) && n >= 0 ? n : 0;
  } catch { return 0; }
}

function writeCursor(cursor, path = CURSOR_PATH()) {
  try { require('node:fs').writeFileSync(path, String(cursor % 1_000_000)); } catch { /* start over next poll */ }
}

async function main() {
  let dump;
  try {
    dump = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    channelRows(dump);
  } catch { process.exit(2); }
  if (!dump.length) return;
  const { Client } = require('pg');
  const client = new Client({ ...pgConfig(process.env.DATABASE_URL),
    connectionTimeoutMillis: 5000, query_timeout: 5000 });
  try {
    await client.connect();
    const ids = dump.filter(c => c.status === 'active').map(c => c.sessionId);
    const known = new Map((await client.query(KNOWN_RESERVES, [ids])).rows
      .map(r => [r.channel_id, String(r.reserve_micro_usdc)]));
    const cursor = readCursor();
    const reserves = await activeReserves(dump, known, undefined, Date.now(), cursor);
    writeCursor(cursor + MAX_CHAIN_READS);
    const rows = channelRows(dump, Date.now(), process.env.ANTSEED_BUYER_PID || 'antseed', reserves);
    for (const row of rows) await client.query(UPSERT_SELLER_CHANNEL, row);
  } catch (e) {
    process.stderr.write(`write-channels: ${safeError(e)}\n`);
    process.exitCode = 4;
  } finally {
    await client.end().catch(() => {});
  }
}

module.exports = { UPSERT_SELLER_CHANNEL, channelRows, activeReserves, deadlineMs, safeError, chainReserveReader, readCursor, writeCursor, MAX_CHAIN_READS };
if (require.main === module) main();
