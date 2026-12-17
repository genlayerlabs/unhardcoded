const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { createBillRecorder, recordBillsOf } = require('./bill-recorder.js');

const quiet = () => {};

function collecting(options = {}) {
  const rows = [];
  const recorder = createBillRecorder({ insert: async row => { rows.push(row); }, log: quiet, clock: () => 1234, ...options });
  return { rows, recorder };
}

test('the first bill for a call becomes one row', async () => {
  const { rows, recorder } = collecting();
  recorder.sent('seller', 'req-1');
  recorder.billed('seller', 'req-1', '12000');
  recorder.billed('seller', 'req-1', '99999');
  await recorder.idle();
  assert.deepEqual(rows, [['seller', 'req-1', '12000', 1234]]);
});

test('bills for calls never made to that seller are ignored', async () => {
  const { rows, recorder } = collecting();
  recorder.sent('seller', 'req-1');
  recorder.billed('other', 'req-1', '12000');
  recorder.billed('seller', 'made-up', '12000');
  recorder.billed('seller', undefined, '12000');
  await recorder.idle();
  assert.deepEqual(rows, []);
});

test('a malformed amount is ignored and does not use up the call', async () => {
  const { rows, recorder } = collecting();
  recorder.sent('seller', 'req-1');
  for (const bad of ['-1', '1.5', '', '1'.repeat(16)]) recorder.billed('seller', 'req-1', bad);
  recorder.billed('seller', 'req-1', '5');
  await recorder.idle();
  assert.deepEqual(rows.map(row => row[2]), ['5']);
});

test('calls that are never billed do not pile up', async () => {
  const { rows, recorder } = collecting({ maxCalls: 2 });
  for (const id of ['1', '2', '3']) recorder.sent('seller', id);
  for (const id of ['1', '2', '3']) recorder.billed('seller', id, '1');
  await recorder.idle();
  assert.deepEqual(rows.map(row => row[1]), ['2', '3']);
});

test('a failed insert is retried in order and logged once', async () => {
  const seen = [];
  const logged = [];
  let failures = 2;
  const recorder = createBillRecorder({ log: m => logged.push(m), retryMs: 1, insert: async row => {
    seen.push(row[1]);
    if (failures-- > 0) throw new Error('database down');
  } });
  for (const id of ['1', '2']) { recorder.sent('seller', id); recorder.billed('seller', id, '1'); }
  await recorder.idle();
  assert.deepEqual(seen, ['1', '1', '1', '2']);
  assert.deepEqual(logged, ['insert failed, retrying: database down', 'inserts work again']);
});

test('the backlog is bounded while the database is down', async () => {
  let up = false;
  const rows = [];
  const logged = [];
  const recorder = createBillRecorder({ maxPending: 2, retryMs: 1, log: m => logged.push(m),
    insert: async row => { if (!up) throw new Error('database down'); rows.push(row[1]); } });
  for (const id of ['1', '2', '3']) { recorder.sent('seller', id); recorder.billed('seller', id, '1'); }
  up = true;
  await recorder.idle();
  assert.deepEqual(rows, ['1', '2']);
  assert.ok(logged.some(m => /dropped/.test(m)));
});

function buyer() {
  class BuyerRequestHandler { async sendRequest(...args) { return [this, ...args]; } }
  class BuyerPaymentManager { async handleNeedAuth(...args) { return [this, ...args]; } }
  return { BuyerRequestHandler, BuyerPaymentManager };
}

test('the buyer classes are observed and keep working unchanged', async () => {
  const classes = buyer();
  const { rows, recorder } = collecting();
  recordBillsOf(classes, recorder, quiet);
  const handler = new classes.BuyerRequestHandler();
  const payments = new classes.BuyerPaymentManager();
  const peer = { peerId: 'seller' }, request = { requestId: 'req-1' }, callbacks = {}, options = {}, mux = {};
  assert.deepEqual(await handler.sendRequest(peer, request, callbacks, options), [handler, peer, request, callbacks, options]);
  const advance = { requestId: 'req-1' }, bill = { requestId: 'req-1', lastRequestCost: '12000' };
  assert.deepEqual(await payments.handleNeedAuth('seller', advance, mux), [payments, 'seller', advance, mux]);
  assert.deepEqual(await payments.handleNeedAuth('seller', bill, mux), [payments, 'seller', bill, mux]);
  await recorder.idle();
  assert.deepEqual(rows, [['seller', 'req-1', '12000', 1234]]);
});

test('a throwing recorder does not reach the payment path', async () => {
  const classes = buyer();
  const logged = [];
  recordBillsOf(classes, { billed: () => { throw new Error('boom'); } }, m => logged.push(m));
  await new classes.BuyerPaymentManager().handleNeedAuth('seller', { requestId: 'r', lastRequestCost: '1' });
  assert.deepEqual(logged, ['handleNeedAuth not observed: boom']);
});

test('incompatible buyer classes are refused and left untouched', () => {
  const { BuyerRequestHandler } = buyer();
  const { sendRequest } = BuyerRequestHandler.prototype;
  assert.throws(() => recordBillsOf({ BuyerRequestHandler, BuyerPaymentManager: class {} }, {}, quiet), /unsupported/);
  assert.equal(BuyerRequestHandler.prototype.sendRequest, sendRequest);
});

test('entrypoint starts the buyer with the bill hook', () => {
  const src = fs.readFileSync(__dirname + '/entrypoint.sh', 'utf8');
  assert.match(src, /node --import "\$LIB\/bill-hook\.mjs" "\$\(command -v antseed\)" buyer start/);
});
