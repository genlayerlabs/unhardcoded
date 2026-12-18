// Writes the total signed over to each seller. Reads `antseed buyer channels
// --json` from stdin and UPSERTs one row per payment channel and UTC day of its
// last change into seller_channels. These totals cover every signature, also
// those that belong to no single call. See seller_channels in host_store.py.
//
// Validation: a non-dump exits non-zero and writes nothing.
const { pgConfig } = require('./db.js');

// GREATEST: the buyer can briefly save an older total over a newer one.
// polled_at: when this write happened, which the router needs to trust a row.
const UPSERT_SELLER_CHANNEL = `INSERT INTO seller_channels
  (channel_id, utc_day, peer_id, signed_micro_usdc, settled_micro_usdc, status, updated_at, opened_at, polled_at)
  VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
  ON CONFLICT (channel_id, utc_day) DO UPDATE SET
    signed_micro_usdc=GREATEST(seller_channels.signed_micro_usdc, EXCLUDED.signed_micro_usdc),
    settled_micro_usdc=EXCLUDED.settled_micro_usdc,
    status=EXCLUDED.status,
    updated_at=EXCLUDED.updated_at,
    polled_at=EXCLUDED.polled_at`;

function channelRows(dump, polledAt = Date.now()) {
  if (!Array.isArray(dump)) throw new Error('not a channel list');
  return dump.map(c => [c.sessionId, new Date(c.updatedAt).toISOString().slice(0, 10), c.peerId,
    c.authMax, c.settledAmount ?? null, c.status, c.updatedAt, c.createdAt ?? null, polledAt]);
}

async function main() {
  let rows;
  try { rows = channelRows(JSON.parse(require('node:fs').readFileSync(0, 'utf8'))); }
  catch { process.exit(2); }
  if (!rows.length) return;
  const { Client } = require('pg');
  const client = new Client({ ...pgConfig(process.env.DATABASE_URL),
    connectionTimeoutMillis: 5000, query_timeout: 5000 });
  try {
    await client.connect();
    for (const row of rows) await client.query(UPSERT_SELLER_CHANNEL, row);
  } catch (e) {
    process.stderr.write(`write-channels: ${e.message}\n`);
    process.exitCode = 4;
  } finally {
    await client.end().catch(() => {});
  }
}

module.exports = { UPSERT_SELLER_CHANNEL, channelRows };
if (require.main === module) main();
