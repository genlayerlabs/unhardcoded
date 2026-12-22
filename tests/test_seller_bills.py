import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import httpx
import pytest

import host_store
import seller_bills
from conftest import seed_peer_offers
from provider_adapters.common import mark_peer_response
from provider_adapters.openai_compatible import make_async_call_provider
from shim import _build_x_router, _cost_basis, _executed_cost_usd
from sources.antseed import AntSeedSource
from test_antseed_offers import CATALOG, FAMILY, _peer
from test_saas_managed import compile_intent, managed_host  # noqa: F401

PEER = "peer-one"
PRICES = {"in": 2.0, "out": 10.0, "cached_in": None}
TOKENS = {"tokens_in": 1000, "tokens_out": 100}  # 0.003 USD at PRICES


@pytest.fixture(autouse=True)
def _clean(host_store_clean, monkeypatch):
    monkeypatch.setattr(seller_bills, "_POLL_DELAYS_S", (0, 0.01, 0.02))


def bill(amount, request_id="req-1", peer=PEER):
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO seller_bills VALUES (%s, %s, %s, %s)", (peer, request_id, amount, int(time.time() * 1000)))


def call(prices=PRICES, **response):
    return ({"offer": {"peer_id": PEER, "seller_prices": prices}, "messages": [{"content": "x" * 1000}]},
            {"ok": True, "response": {**TOKENS, "peer_request_id": "req-1", **response}})


def settle(**kwargs):
    request, result = call(**kwargs)
    return asyncio.run(seller_bills.settle(request, result)), result["response"].get("cost_reported")


@pytest.mark.parametrize("billed,cost", [
    (3000, 0.003),
    (3600, 0.0036),   # within what the buyer accepts
    (9000, 0.0042),   # the buyer signs 1.4 x at most
    (0, 0.003),       # the rest can be collected without naming the call
])
def test_the_bill_is_the_cost_within_what_the_buyer_accepts(billed, cost):
    bill(billed)
    assert settle() == (Decimal(str(cost)), cost)


def test_without_a_bill_the_user_pays_an_estimate_and_the_limit_counts_the_maximum():
    request, result = call()
    assert asyncio.run(seller_bills.settle(request, result)) == Decimal("0.0042")
    assert result["response"]["cost_reported"] == 0.003
    assert _cost_basis(result) == "computed" and _executed_cost_usd(result) == Decimal("0.003")


def test_a_bill_of_another_seller_does_not_count():
    bill(3600, peer="other")
    assert settle()[1] == 0.003


def test_a_late_bill_is_waited_for(monkeypatch):
    answers = [(None, True), (3600, True)]
    monkeypatch.setattr(host_store, "seller_bill", lambda *_: answers.pop(0))
    assert settle()[1] == 0.0036


def test_a_seller_that_never_bills_is_not_waited_for(monkeypatch):
    for n in range(5):
        host_store.record_seller_call_async(PEER, f"old-{n}", Decimal("0.01"))
    assert host_store.seller_bill(PEER, "new") == (None, True)  # their bills may still arrive
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE seller_calls SET ts = ts - 11")
    asked = []
    read = host_store.seller_bill
    monkeypatch.setattr(host_store, "seller_bill", lambda *args: asked.append(args) or read(*args))
    assert settle()[1] == 0.003
    assert len(asked) == 1
    bill(5, request_id="old-4")
    settle()
    assert len(asked) == 4


def test_a_database_failure_does_not_fail_the_call(monkeypatch):
    def down(*_):
        raise RuntimeError("down")
    monkeypatch.setattr(host_store, "seller_bill", down)
    assert settle()[1] == 0.003


@pytest.mark.parametrize("cached_in,cost", [(None, 0.002), (0.2, 0.00038)])
def test_cached_input_costs_what_the_seller_advertises(cached_in, cost):
    request, result = call({**PRICES, "cached_in": cached_in}, tokens_cached=900, tokens_out=0)
    assert seller_bills.advertised_cost(request, result["response"]) == Decimal(str(cost))


@pytest.mark.parametrize("kwargs,limit_counts", [
    ({"prices": {}}, None), ({"prices": {"in": 0, "out": 0}}, Decimal(0)),
    ({"tokens_in": None, "tokens_out": None}, None),
    ({"tokens_in": "10", "tokens_out": 10.5}, None), ({"tokens_in": -1, "tokens_out": True}, None),
])
def test_calls_without_a_usable_price_are_not_settled(kwargs, limit_counts):
    assert settle(**kwargs) == (limit_counts, None)


def test_absurd_token_counts_are_bounded_by_the_request():
    request, result = call(tokens_in=10**30, tokens_out=10**30)
    request["max_tokens"] = 100.0
    sent = len(json.dumps({"messages": request["messages"], "tools": None, "decision": None, "response_format": None}))
    assert seller_bills.advertised_cost(request, result["response"]) == (
        (sent + 10_000) * Decimal("2.0") + 100 * Decimal("10.0")) / 1_000_000


def test_each_linked_image_raises_the_input_bound():
    request, result = call(tokens_in=25_000, tokens_out=0)
    image = {"type": "image_url", "image_url": {"url": "https://images.test/1"}}
    request["messages"] = [{"role": "user", "content": [image, image]}]
    assert seller_bills.advertised_cost(request, result["response"]) == Decimal("0.05")


def test_a_routing_decision_does_not_wait_for_its_bill(monkeypatch):
    monkeypatch.setattr(host_store, "seller_bill", lambda *_: pytest.fail("waited"))
    request, result = call()
    asyncio.run(seller_bills.settle(request, result, wait=False))
    assert result["response"]["cost_reported"] == 0.003


def test_an_estimate_is_shown_with_the_rates_it_is_based_on():
    request, result = call()
    asyncio.run(seller_bills.settle(request, result, wait=False))
    result["chosen"] = {"provider_id": "antseed", "price_in": 2.8, "price_out": 14.0}
    shown = _build_x_router(result)
    assert (shown["cost_usd"], shown["input_usd_per_million"], shown["output_usd_per_million"]) == (0.003, 2.0, 10.0)


@pytest.mark.parametrize("count", [1e9, "10", -1, True, 10**30])
def test_impossible_token_counts_are_dropped(count):
    usage = {"prompt_tokens": count, "completion_tokens": 5, "cost": 9, "prompt_tokens_details": {"cached_tokens": count}}
    result = {"ok": True, "response": {"tokens_in": count, "tokens_out": 5, "provider_usage": usage}}
    mark_peer_response(result, {"offer": {"peer_id": PEER}}, {})
    assert result["response"]["tokens_in"] is None and result["response"]["tokens_out"] == 5
    assert result["response"]["provider_usage"] == {"completion_tokens": 5, "prompt_tokens_details": {}}


def ratio_calls(peer, billed, advertised):
    request_id = str(uuid.uuid4())
    bill(billed, request_id, peer)
    host_store.record_seller_call_async(peer, request_id, Decimal(advertised))


def test_sellers_are_compared_by_what_they_really_charge():
    ratio_calls("cheap-liar", 14_000, "0.010")
    ratio_calls("honest", 12_000, "0.012")
    ratio_calls("tiny", 14, "0.00001")
    ratios = host_store.seller_price_ratios(seller_bills.COST_TOLERANCE)
    assert ratios == {"cheap-liar": pytest.approx(1.4), "honest": pytest.approx(1.0)}

    seed_peer_offers([_peer("cheap-liar", 1.0), _peer("honest", 1.2), _peer("tiny", 1.3)])
    offers = AntSeedSource(CATALOG).offers_sync("antseed")
    assert [(o["peer_id"], pytest.approx(o["price_in_usd_per_mtok"])) for o in offers] == [
        ("honest", 1.2), ("tiny", 1.3), ("cheap-liar", 1.4)]
    assert offers[2]["seller_prices"] == {"in": 1.0, "out": 2.0, "cached_in": None}
    assert offers[0]["model_family"] == FAMILY


def test_low_bills_do_not_hide_high_ones():
    ratio_calls("mixed", 14_000, "0.010")
    ratio_calls("mixed", 6_000, "0.010")
    ratio_calls("excessive", 90_000, "0.010")
    assert host_store.seller_price_ratios(seller_bills.COST_TOLERANCE) == {
        "mixed": pytest.approx(1.2), "excessive": pytest.approx(1.4)}


def day(offset):
    return datetime.now(timezone.utc).date() - timedelta(days=offset)


def signed(peer, *totals, channel="0x1", opened_at=None):
    with host_store._get_pool().connection() as conn:
        for age, micro_usdc in totals:
            conn.execute("INSERT INTO seller_channels VALUES (%s, %s, %s, %s, NULL, 'active', 1, %s)",
                         (f"{peer} {channel}", day(age), peer, micro_usdc, opened_at))


def history(peer, ratio, age_days=0):
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO seller_history VALUES (%s, %s, 3, %s)",
                     (peer, ratio, int((time.time() - age_days * 86400) * 1000)))


def ratios():
    return host_store.seller_price_ratios(seller_bills.COST_TOLERANCE)


def test_history_counts_only_until_our_own_bills():
    for peer in ("new", "known"):
        history(peer, 1.1)
    history("outdated", 1.1, age_days=4)
    ratio_calls("known", 12_000, "0.012")
    ratio_calls("new", 14, "0.00001")
    assert ratios() == {"new": pytest.approx(1.1), "known": pytest.approx(1.0)}


def test_money_signed_without_a_bill_raises_the_ratio():
    for peer, total in (("silent", 1_500_000), ("within-the-advance", 1_290_000), ("extreme", 9_000_000)):
        host_store.record_seller_call_async(peer, str(uuid.uuid4()), Decimal("1"))
        signed(peer, (9, 0), (1, total))
    assert ratios() == {"silent": pytest.approx(1.2), "extreme": pytest.approx(1.4)}


def test_low_bills_do_not_hide_what_was_signed():
    ratio_calls("liar", 1_000_000, "1")
    signed("liar", (9, 0), (1, 1_600_000))
    assert ratios() == {"liar": pytest.approx(1.3)}


def test_only_what_was_signed_within_the_window_counts():
    for peer in ("old-money", "first-seen-in-the-window"):
        host_store.record_seller_call_async(peer, str(uuid.uuid4()), Decimal("1"))
    signed("old-money", (20, 5_000_000), (1, 6_000_000))
    signed("first-seen-in-the-window", (2, 5_000_000), (1, 6_000_000))
    assert ratios() == {}


def test_bills_for_failed_calls_explain_what_was_signed():
    host_store.record_seller_call_async("honest", str(uuid.uuid4()), Decimal("1"))
    for _ in range(50):
        bill(10_000, str(uuid.uuid4()), "honest")
    signed("honest", (9, 0), (1, 1_800_000))
    assert ratios() == {}


def test_one_absurd_bill_does_not_explain_everything():
    host_store.record_seller_call_async("liar", str(uuid.uuid4()), Decimal("1"))
    bill(10**14, str(uuid.uuid4()), "liar")
    signed("liar", (9, 0), (1, 9_000_000))
    assert ratios() == {"liar": pytest.approx(1.4)}


def test_a_channel_opened_since_we_count_calls_is_counted_from_zero():
    for peer in ("new-channel", "opened-before-the-first-call"):
        host_store.record_seller_call_async(peer, str(uuid.uuid4()), Decimal("1"))
    now = int(time.time() * 1000)
    signed("new-channel", (0, 1_500_000), opened_at=now + 5000)
    signed("opened-before-the-first-call", (0, 1_500_000), opened_at=now - 60_000)
    assert ratios() == {"new-channel": pytest.approx(1.2)}


def test_the_advance_applies_to_each_channel():
    host_store.record_seller_call_async("two", str(uuid.uuid4()), Decimal("1"))
    for channel in ("0x1", "0x2"):
        signed("two", (9, 0), (1, 800_000), channel=channel)
    assert ratios() == {}


def test_ratios_survive_a_failed_read(monkeypatch):
    source = AntSeedSource(CATALOG)
    source._ratios = {"peer": 1.4}
    monkeypatch.setattr(host_store, "seller_price_ratios", lambda *_: None)
    assert source._price_ratios() == {"peer": 1.4}


@pytest.mark.parametrize("streamed", [False, True])
def test_a_seller_cannot_set_the_cost_in_its_answer(managed_host, streamed):  # noqa: F811
    bill(40, request_id="req-9")
    managed_host.set_discover_hook(lambda pid: {"ok": pid == "antseed", "offers": [{
        "model_family": "shared-model", "wire_model_id": "peer.model", "peer_id": PEER,
        "seller_endpoint": "http://buyer.test/v1", "price_in_usd_per_mtok": 1.2, "price_out_usd_per_mtok": 2.4,
        "seller_prices": {"in": 1, "out": 2, "cached_in": None}}]})
    usage = {"prompt_tokens": 10, "completion_tokens": 10, "cost": 99, "estimated_cost": 99}

    def buyer(request):
        headers = {"x-antseed-request-id": "req-9"}
        if not json.loads(request.content).get("stream"):
            return httpx.Response(200, headers=headers, json={
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": usage})
        chunk = {"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}], "usage": usage}
        return httpx.Response(200, headers=headers, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(buyer)) as http:
            managed_host.set_async_call_hook(make_async_call_provider(client=http))
            child = managed_host.for_tenant(7, {}, ["antseed"])
            return await child.execute_async({
                "policy_ir": compile_intent({"targets": ["antseed|shared-model"]}),
                "messages": [{"role": "user", "content": "hello"}],
                **({"first_token_timeout_ms": 5000} if streamed else {})})

    result = asyncio.run(run())
    assert result["ok"], result
    assert result["response"]["cost_reported"] == 0.00004  # advertised: 0.00003
    assert not {"cost", "estimated_cost"} & set(result["response"].get("provider_usage") or {})
