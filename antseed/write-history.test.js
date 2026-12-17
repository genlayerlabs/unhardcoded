const { test } = require('node:test');
const assert = require('node:assert/strict');
const { lastSettlements, priceRatios } = require('./write-history.js');

const word = value => BigInt(value).toString(16).padStart(64, '0');
const topic = value => '0x' + String(value).padStart(64, '0');
const MODEL = '0x' + word(0xabc);
const SELLER = 'a'.repeat(40);
const MODELS = [MODEL, '0x' + word(0xabd), '0x' + word(0xabe)];
const PRICES = new Map(MODELS.map(model => [`${SELLER} ${model}`, { input: 2, cached: 0.5, output: 10 }]));

// 1,000,000 input tokens, 400,000 of them cached, and 100,000 output tokens:
// 1.2 + 0.2 + 1.0 = 2.4 USD at PRICES.
function settlement({ channel = 1, buyer = 1, block = 1, version = 5, amount = 2_400_000, settled = amount,
  tokens = [1_000_000, 400_000, 100_000], other = 0, model = MODEL, copies = 1, offset = 9 * 32 } = {}) {
  const service = [model, ...[amount, ...tokens, 1, other, 0, 0, 0]].map(word);
  const metadata = [version, 0, 0, 1, 0, 0, 0, 0, offset, copies].map(word)
    .concat(...Array.from({ length: copies }, () => service));
  return { blockNumber: '0x' + block.toString(16), logIndex: '0x0',
    topics: [topic(0), topic(channel), topic(buyer), topic(SELLER)],
    data: '0x' + [settled, settled, settled, 0, 160, metadata.length * 32].map(word).concat(metadata).join('') };
}

const ratios = logs => priceRatios(lastSettlements(logs).values(), PRICES);
const buyers = (...amounts) => amounts.map((amount, i) => settlement({ channel: i, buyer: i, amount }));

test('an honest seller has the ratio 1, with cached tokens at their own price', () => {
  assert.deepEqual(ratios(buyers(2_400_000, 2_400_000, 2_400_000)), [[SELLER, 1, 3]]);
});

test('the ratio is the middle one, weighted by money', () => {
  assert.deepEqual(ratios(buyers(2_640_000, 2_640_000, 2_400_000)), [[SELLER, 1.1, 3]]);
  assert.deepEqual(ratios(buyers(3_360_000, 2_400_000, 2_400_000)), [[SELLER, 1, 3]]);
});

const perModel = (...amounts) => amounts.map((amount, i) =>
  settlement({ channel: i, buyer: i, amount, model: MODELS[i] }));

test('a price change of one model does not make the seller expensive', () => {
  const main = settlement({ channel: 2, buyer: 2, model: MODELS[2], amount: 31_000_000,
    tokens: [10_000_000, 4_000_000, 1_000_000] });
  assert.deepEqual(ratios([...perModel(2_400_000, 2_400_000), main]), [[SELLER, 1, 3]]);
  assert.deepEqual(ratios(perModel(2_640_000, 2_640_000, 2_640_000)), [[SELLER, 1.1, 3]]);
});

test('amounts that no buyer would pay show a price change and do not count', () => {
  assert.deepEqual(ratios([...buyers(2_400_000, 2_400_000, 2_400_000),
    ...[5, 6, 7, 8].map(n => settlement({ channel: n, buyer: n, amount: 240_000_000 }))]), [[SELLER, 1, 3]]);
  assert.deepEqual(ratios(buyers(1_200_000, 1_200_000, 1_200_000)), []);
  assert.deepEqual(ratios(buyers(1, 1, 1)), []);
});

test('rounding does not lead outside 1.0 to 1.4', () => {
  assert.deepEqual(ratios(buyers(3_365_000, 3_365_000, 3_365_000)), [[SELLER, 1.4, 3]]);
  assert.deepEqual(ratios(buyers(2_395_000, 2_395_000, 2_395_000)), [[SELLER, 1, 3]]);
});

test('fewer than 3 buyers prove nothing, however many channels they have', () => {
  assert.deepEqual(ratios([1, 2, 3, 4].map(channel => settlement({ channel, buyer: channel % 2 }))), []);
});

test('totals are cumulative, so only the last settlement of a channel counts', () => {
  const logs = buyers(2_400_000, 2_400_000, 2_640_000);
  assert.deepEqual(ratios([settlement({ channel: 2, buyer: 2, block: 9 }), ...logs]), [[SELLER, 1, 3]]);
});

test('a buyer cannot change the ratio without paying for it', () => {
  const honest = buyers(2_400_000, 2_400_000, 2_400_000);
  const forged = { amount: 33_600, tokens: [10_000, 0, 400] };  // 1.4 times 0.024 USD
  const many = Array.from({ length: 30 }, (_, i) => settlement({ channel: 10 + i, buyer: 10 + i, ...forged }));
  assert.equal(ratios(many)[0][1], 1.4);
  assert.deepEqual(ratios([...honest, ...many]), [[SELLER, 1, 33]]);
  assert.deepEqual(ratios([...honest, ...MODELS.slice(1).map((model, i) =>
    settlement({ channel: 9 + i, buyer: 9, model, ...forged }))]), [[SELLER, 1, 4]], 'cheap models');
  assert.deepEqual(ratios([...honest, settlement({ channel: 9, buyer: 9, amount: 3_360_000_000,
    tokens: [1_000_000_000, 400_000_000, 100_000_000], settled: 10_000 })]), [[SELLER, 1, 3]]);
  assert.deepEqual(ratios([...honest, settlement({ channel: 9, buyer: 9, amount: 3_360_000, copies: 50,
    settled: 1e12 })]), [[SELLER, 1, 3]]);
});

test('settlements that cannot be compared are skipped', () => {
  for (const odd of [{ version: 6 }, { offset: 33 }, { offset: 2n ** 255n }, { other: 1 },
    { model: '0x' + word(1) }, { tokens: [0, 0, 0] }]) {
    assert.deepEqual(ratios([1, 2, 3].map(n => settlement({ channel: n, buyer: n, ...odd }))), []);
  }
  for (const data of ['0x', '0x' + word(1), settlement().data.slice(0, -64)]) {
    assert.deepEqual(ratios([1, 2, 3].map(n => ({ ...settlement({ channel: n, buyer: n }), data }))), []);
  }
});
