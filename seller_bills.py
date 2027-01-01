"""What a call through the operator's antseed buyer really costs.

The buyer pays what the seller bills, up to COST_TOLERANCE times tokens x the
advertised price, and stores the bill in host_store.seller_bills."""
from __future__ import annotations

import asyncio
import json
import logging
from decimal import Decimal, ROUND_CEILING

import host_store
from amounts import USDC_STEP, decimal_amount, usdc

_log = logging.getLogger(__name__)

# DEFAULT_COST_TOLERANCE of @antseed/buyer-core
COST_TOLERANCE = Decimal("1.4")
# Bills usually arrive just after the answer. The caller's deadline keeps running.
_POLL_DELAYS_S = (0.03, 0.07, 0.15, 0.25)
# Input tokens a seller may claim beyond 1 per byte of the request: for the chat
# template, and for each image, which can be just a link.
_EXTRA_INPUT_TOKENS = 10_000


def _tokens(value, limit: int | None) -> int:
    """A token count written by the seller, at most `limit`."""
    if type(value) is not int or value < 0:
        return 0
    return value if limit is None else min(value, limit)


def _max_input_tokens(request: dict) -> int:
    """Input tokens a seller may claim for the request: 1 per byte, and the extra."""
    sent = {key: request.get(key) for key in ("messages", "tools", "decision", "response_format")}
    text = json.dumps(sent, default=str)
    return len(text) + _EXTRA_INPUT_TOKENS * (1 + text.count('"type": "image'))


def most_signed(request: dict) -> Decimal | None:
    """The most the buyer signs for a call to a seller, whatever the seller
    answers: every input token the request can hold and every output token it
    allows, at the advertised price. None when the request sets no output limit
    or the offer has no prices."""
    prices = (request.get("offer") or {}).get("seller_prices") or {}
    price_in, price_out = decimal_amount(prices.get("in")), decimal_amount(prices.get("out"))
    max_out = request.get("max_tokens")
    if (price_in is None or price_out is None or not (request.get("offer") or {}).get("peer_id")
            or type(max_out) is not int or max_out <= 0):
        return None
    return ceiling((_max_input_tokens(request) * price_in + max_out * price_out) / 1_000_000)


def advertised_cost(request: dict, response: dict) -> Decimal | None:
    """Tokens x the seller's price, as the buyer computes it. None when unknown."""
    prices = (request.get("offer") or {}).get("seller_prices") or {}
    price_in, price_out = decimal_amount(prices.get("in")), decimal_amount(prices.get("out"))
    if price_in is None or price_out is None:
        return None
    if not price_in and not price_out:
        return Decimal(0)
    cached_price = decimal_amount(prices.get("cached_in"))
    tokens_in = _tokens(response.get("tokens_in"), _max_input_tokens(request))
    tokens_out = _tokens(response.get("tokens_out"), int(request.get("max_tokens") or 1_000_000))
    if not tokens_in and not tokens_out:
        return None
    cached = _tokens(response.get("tokens_cached"), tokens_in)
    return ((tokens_in - cached) * price_in
            + cached * (price_in if cached_price is None else cached_price)
            + tokens_out * price_out) / 1_000_000


def ceiling(advertised: Decimal) -> Decimal:
    """The most the buyer signs for the call. USDC has 6 decimals."""
    return (advertised * COST_TOLERANCE).quantize(USDC_STEP, rounding=ROUND_CEILING)


def charge(billed_micro_usdc: int, advertised: Decimal) -> Decimal:
    """The bill within what the buyer accepts. A lower bill does not lower the
    charge: the seller could collect the rest without naming the call."""
    return min(max(usdc(billed_micro_usdc), advertised), ceiling(advertised))


async def _wait_for_bill(peer_id: str, request_id: str) -> int | None:
    for delay in _POLL_DELAYS_S:
        await asyncio.sleep(delay)
        billed, worth_waiting = await asyncio.to_thread(host_store.seller_bill, peer_id, request_id)
        if billed is not None or not worth_waiting:
            return billed
    return None


async def settle(request: dict, result: dict, *, wait: bool = True) -> Decimal | None:
    """Set the real cost of a successful call to a seller. Returns what the call
    costs us at most, for the daily limit, or None when that is unknown. Without
    `wait` the cost is an estimate."""
    try:
        return await _settle(request, result, wait)
    except Exception as exc:  # noqa: BLE001 - the answer must not fail over its bill
        _log.warning("Seller cost not settled (%s)", type(exc).__name__)
        return None


async def _settle(request, result, wait):
    response = result.get("response") or {}
    peer_id, request_id = (request.get("offer") or {}).get("peer_id"), response.get("peer_request_id")
    if not result.get("ok") or not peer_id:
        return None
    advertised = advertised_cost(request, response)
    if not advertised:
        return advertised
    # Also the final charge if the bill does not arrive.
    prices = request["offer"]["seller_prices"]
    response.update(cost_reported=float(advertised), cost_estimated=True,
                    estimated_rates={"in": prices["in"], "out": prices["out"]})
    if not request_id:
        return ceiling(advertised)
    host_store.record_seller_call_async(peer_id, request_id, advertised)
    billed = await _wait_for_bill(peer_id, request_id) if wait else None
    if billed is None:
        return ceiling(advertised)
    cost = charge(billed, advertised)
    response.update(cost_reported=float(cost), cost_estimated=False)
    return cost
