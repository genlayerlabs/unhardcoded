// Writes what sellers charged other buyers, relative to their advertised prices,
// into seller_history. The router uses it for sellers that have not billed us yet.
//
// A settlement on the chain holds the amount and tokens per model, but no price, so
// it is compared with the price advertised now. The ratio is the lower of 2 middles:
// - over models: a price change since the settlement distorts single models, while a
//   seller that bills too much does so for all of them
// - over money: the buyer writes the usage, but has to pay to make it count
// A seller with 1 main model can still look too expensive for a day after cutting
// its price by up to 29%.
const { pgConfig } = require('./db.js');

const RPC_URL = process.env.ANTSEED_HISTORY_RPC_URL || 'https://base-rpc.publicnode.com';
const DAY_BLOCKS = 432_000;  // Base makes a block every 0.2 s
const RANGE_BLOCKS = 10_000;
// ChannelSettled of the AntSeed channels contract: channel, buyer and seller are
// indexed, the last field is the buyer's usage metadata.
const CHANNEL_SETTLED = '0x0b287f37d8bd14ef37f2966734ab387c243cc1a1663616a25a4cc259877736b1';
const EVENT_WORDS = 6;
const SERVICE_WORDS = 10;

const MIN_BUYERS = 3;
const MIN_MICRO_USDC = 10_000;  // rounding distorts smaller amounts
// A buyer pays at most 1.4 times the advertised price (COST_TOLERANCE in
// seller_bills.py), so a ratio outside these bounds shows a price change.
const MAX_RATIO = 1.4;
const ROUNDING = 0.005;

const address = topic => topic.slice(-40).toLowerCase();

// Per model: what the buyer paid in this channel so far. Understands version 5,
// which nearly all buyers write. The buyer can write anything here.
function usage(data) {
  const words = data.slice(2).match(/.{64}/g) ?? [];
  const number = i => Number(BigInt('0x' + (words[i] ?? '0')));
  const [settled, version, list] = [number(0), number(EVENT_WORDS), EVENT_WORDS + number(EVENT_WORDS + 8) / 32];
  if (version !== 5 || !Number.isInteger(list)) return [];
  const count = number(list);
  if (words.length !== list + 1 + count * SERVICE_WORDS) return [];
  const services = new Map();
  let total = 0;
  for (let at = list + 1; at < words.length; at += SERVICE_WORDS) {
    const [amount, input, cached, output, , ...otherUnits] =
      Array.from({ length: SERVICE_WORDS - 1 }, (_, i) => number(at + 1 + i));
    services.set('0x' + words[at], { amount, input, cached, output, tokensOnly: !otherUnits.some(Boolean) });
    total += amount;
  }
  return services.size === count && total <= settled ? [...services] : [];
}

function lastSettlements(logs, last = new Map()) {
  const position = log => Number(log.blockNumber) * 1e5 + Number(log.logIndex);
  for (const log of logs) {
    const known = last.get(log.topics[1]);
    if (!known || position(known) < position(log)) last.set(log.topics[1], log);
  }
  return last;
}

function middle(entries) {
  entries.sort((a, b) => a.ratio - b.ratio);
  let rest = entries.reduce((sum, e) => sum + e.amount, 0) / 2;
  return entries.find(e => (rest -= e.amount) <= 0).ratio;
}

// prices: `${seller} ${service id}` -> USD per million tokens. One row per seller
// with enough buyers.
function priceRatios(settlements, prices) {
  const sellers = new Map();
  for (const { topics, data } of settlements) {
    const seller = address(topics[3]);
    for (const [service, { amount, input, cached, output, tokensOnly }] of usage(data)) {
      const price = prices.get(`${seller} ${service}`);
      if (!price || !tokensOnly || amount < MIN_MICRO_USDC) continue;
      const ratio = amount / ((input - cached) * price.input + cached * price.cached + output * price.output);
      if (!(ratio >= 1 - ROUNDING && ratio <= MAX_RATIO + ROUNDING)) continue;
      if (!sellers.has(seller)) sellers.set(seller, { buyers: new Set(), entries: [] });
      sellers.get(seller).buyers.add(address(topics[2]));
      sellers.get(seller).entries.push({ service, ratio, amount });
    }
  }
  return [...sellers].filter(([, { buyers }]) => buyers.size >= MIN_BUYERS).map(([seller, { buyers, entries }]) => {
    const models = Object.values(Object.groupBy(entries, e => e.service));
    const ratio = Math.min(middle(entries), middle(models.map(model => ({ ratio: middle(model), amount: 1 }))));
    return [seller, Math.min(Math.max(Number(ratio.toFixed(4)), 1), MAX_RATIO), buyers.size];
  });
}

async function rpc(method, params) {
  const response = await fetch(RPC_URL, { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }), signal: AbortSignal.timeout(30_000) });
  const { result, error } = await response.json();
  if (error || result === undefined) throw new Error(`${method}: ${error?.message ?? response.status}`);
  return result;
}

async function settlementsOfTheDay(contract) {
  const hex = block => '0x' + block.toString(16);
  const head = Number(await rpc('eth_blockNumber', []));
  const last = new Map();
  for (let to = head; to > head - DAY_BLOCKS; to -= RANGE_BLOCKS) {
    const from = Math.max(to - RANGE_BLOCKS, head - DAY_BLOCKS) + 1;
    lastSettlements(await rpc('eth_getLogs', [{ address: contract, topics: [CHANNEL_SETTLED],
      fromBlock: hex(from), toBlock: hex(to) }]), last);
  }
  return last.values();
}

async function main() {
  const { createRequire } = require('node:module');
  const core = '/usr/local/lib/node_modules/@antseed/cli/node_modules/@antseed/';
  const { id } = createRequire(core + 'protocol/dist/signatures.js')('ethers');
  const { DEPLOYED_CONTRACT_ADDRESSES } =
    await import(core + 'node/dist/payments/generated-contract-addresses.js');
  const { Client } = require('pg');
  const client = new Client({ ...pgConfig(process.env.DATABASE_URL),
    connectionTimeoutMillis: 5000, query_timeout: 5000 });
  try {
    await client.connect();
    const { rows } = await client.query('SELECT peer_id, service, price_in, price_out, price_cached_in FROM peer_offers');
    if (!rows.length) throw new Error('no advertised prices yet');
    const settlements = await settlementsOfTheDay(DEPLOYED_CONTRACT_ADDRESSES['base-mainnet'].channelsContractAddress);
    const ratios = priceRatios(settlements, new Map(rows.map(r => [`${r.peer_id.toLowerCase()} ${id(r.service)}`,
      { input: r.price_in, cached: r.price_cached_in ?? r.price_in, output: r.price_out }])));
    await client.query('BEGIN');
    await client.query('DELETE FROM seller_history');
    for (const row of ratios) await client.query('INSERT INTO seller_history VALUES ($1,$2,$3,$4)', [...row, Date.now()]);
    await client.query('COMMIT');
    process.stderr.write(`write-history: ${ratios.length} sellers\n`);
  } finally {
    await client.end().catch(() => {});
  }
}

module.exports = { lastSettlements, priceRatios };
if (require.main === module) {
  main().catch(e => {
    process.stderr.write(`write-history: ${e.message}\n`);
    process.exitCode = 4;
  });
}
