// Preloaded into `antseed buyer start` (node --import): the CLI offers no way to
// see seller bills. The path must be the copy that the CLI itself loads.
import { createRequire } from 'node:module';
import db from './db.js';
import bills from './bill-recorder.js';

const BUYER_CORE = '/usr/local/lib/node_modules/@antseed/cli/node_modules/@antseed/buyer-core/dist/';
const log = message => process.stderr.write(`[bill-hook] ${message}\n`);

if (!process.env.DATABASE_URL) {
  log('DATABASE_URL unset: seller bills are not recorded');
} else {
  try {
    const { BuyerPaymentManager } = await import(BUYER_CORE + 'buyer-payment-manager.js');
    const { BuyerRequestHandler } = await import(BUYER_CORE + 'buyer-request-handler.js');
    const { Pool } = createRequire(import.meta.url)('pg');
    const pool = new Pool({ ...db.pgConfig(process.env.DATABASE_URL), max: 1,
      connectionTimeoutMillis: 5000, query_timeout: 5000, allowExitOnIdle: true });
    pool.on('error', e => log(`database connection lost: ${e.message}`));
    bills.recordBillsOf({ BuyerRequestHandler, BuyerPaymentManager }, bills.createBillRecorder({
      log, insert: row => pool.query(bills.INSERT_SELLER_BILL, row) }), log);
    log('recording seller bills');
  } catch (e) {
    log(`seller bills are not recorded: ${e.message}`);
  }
}
