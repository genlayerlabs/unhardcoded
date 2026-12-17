// Records what each seller billed for each call, so the router can charge a call
// at its real price. The seller sends the bill after its answer, or never.
const INSERT_SELLER_BILL = `INSERT INTO seller_bills
  (peer_id, request_id, amount_micro_usdc, billed_at)
  VALUES ($1,$2,$3,$4) ON CONFLICT DO NOTHING`;

const MICRO_USDC = /^\d{1,15}$/;

// Must not throw into or delay the payment path.
function createBillRecorder({ insert, log, clock = Date.now, retryMs = 1000, maxPending = 1000, maxCalls = 10000 }) {
  const unbilled = new Set();
  const pending = [];
  let draining = null;
  let failing = false;
  const call = (peerId, requestId) => `${peerId} ${requestId}`;

  async function drain() {
    while (pending.length) {
      try {
        await insert(pending[0]);
        pending.shift();
        if (failing) log('inserts work again');
        failing = false;
      } catch (e) {
        if (!failing) log(`insert failed, retrying: ${e.message}`);
        failing = true;
        await new Promise(resolve => setTimeout(resolve, retryMs));
      }
    }
    draining = null;
  }

  return {
    sent(peerId, requestId) {
      unbilled.add(call(peerId, requestId));
      if (unbilled.size > maxCalls) unbilled.delete(unbilled.values().next().value);
    },
    // Both values come from the seller. Only the first bill for a call made to
    // that seller counts. Whether it is fair is for the reader to judge, the
    // buyer may have paid less.
    billed(peerId, requestId, amount) {
      if (!unbilled.has(call(peerId, requestId))) return;
      if (!MICRO_USDC.test(amount)) return log('ignored a malformed seller bill');
      if (pending.length >= maxPending) return log('dropped a seller bill: backlog full');
      unbilled.delete(call(peerId, requestId));
      pending.push([peerId, requestId, amount, clock()]);
      draining ??= drain();
    },
    idle: async () => { await draining; },
  };
}

function before(Class, method, observe, log) {
  const original = Class.prototype[method];
  if (typeof original !== 'function') throw new Error(`unsupported @antseed/buyer-core: no ${method}`);
  return () => {
    Class.prototype[method] = function (...args) {
      try { observe(...args); } catch (e) { log(`${method} not observed: ${e.message}`); }
      return original.apply(this, args);
    };
  };
}

function recordBillsOf({ BuyerRequestHandler, BuyerPaymentManager }, recorder, log) {
  const install = [
    before(BuyerRequestHandler, 'sendRequest', (peer, request) => recorder.sent(peer.peerId, request.requestId), log),
    before(BuyerPaymentManager, 'handleNeedAuth', (peerId, payload) => {
      if (payload.lastRequestCost) recorder.billed(peerId, payload.requestId, payload.lastRequestCost);
    }, log),
  ];
  for (const apply of install) apply();
}

module.exports = { INSERT_SELLER_BILL, createBillRecorder, recordBillsOf };
