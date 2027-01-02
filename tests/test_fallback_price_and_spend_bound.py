"""A fallback does not pay many times the usual price of the same model, and a
failed call to a seller books what the seller could collect, not the whole bound."""
import asyncio
from decimal import Decimal
from pathlib import Path

import pytest

import provider_spend
import seller_bills
from llm_router_host import LLMRouterHost
from raw_policy import PolicyError, admit
from route_contract import apply_contract
from saas_routes import compile_intent
from shim import ChatRequest, _openai_error_from_router

ROOT = Path(__file__).resolve().parents[1]
BOTH = ["bedrock|shared-model", "custom_cloud|shared-model"]


def priced_host(monkeypatch, env=None, *, usual=1.0, dearer=10.0):
    """bedrock serves shared-model at `usual`, custom_cloud the same model at `dearer`."""
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "bedrock")
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua",
                         env={"CUSTOM_CLOUD_SECRET": "fixture", **(env or {})})
    host.init()
    host.update_metrics("bedrock", "shared-model", {"price_in": usual, "price_out": usual})
    host.update_metrics("custom_cloud", "shared-model", {"price_in": dearer, "price_out": dearer})
    return host


def run(host, **contract):
    """The first provider fails, so the route falls back to the second."""
    asked = []

    async def call(request):
        asked.append(request["provider_id"])
        if request["provider_id"] == "bedrock":
            return {"ok": False, "error_kind": "server_error"}
        return {"ok": True, "response": {"text": "served"}}

    host.set_async_call_hook(call)
    result = asyncio.run(host.execute_async({
        "policy_ir": compile_intent({"targets": BOTH}),
        "messages": [{"role": "user", "content": "test"}], **contract}))
    return result, asked


def test_without_a_ratio_the_fallback_pays_any_price(monkeypatch):
    result, asked = run(priced_host(monkeypatch))
    assert result["ok"] and asked == ["bedrock", "custom_cloud"]


def test_a_fallback_that_costs_too_much_for_the_same_model_is_skipped(monkeypatch):
    result, asked = run(priced_host(monkeypatch), fallback_max_price_ratio=3)
    assert asked == ["bedrock"]
    assert result["error"] == "exhausted: fallback_price_denied"
    assert _openai_error_from_router(result).status_code == 503
    skipped = [event for event in result["trace"]["decision_path"] if event.get("event") == "skipped"]
    assert [(e["provider_id"], e["reason"]) for e in skipped] == [("custom_cloud", "fallback_price_denied")]


def test_a_fallback_within_the_ratio_is_used(monkeypatch):
    result, asked = run(priced_host(monkeypatch), fallback_max_price_ratio=10)
    assert result["ok"] and asked == ["bedrock", "custom_cloud"]


def test_the_operator_default_applies_and_a_route_overrides_it(monkeypatch):
    host = priced_host(monkeypatch, {"ROUTER_FALLBACK_MAX_PRICE_RATIO": "3"})
    assert run(host)[0]["error"] == "exhausted: fallback_price_denied"
    assert run(host, fallback_max_price_ratio=20)[0]["ok"]


def test_a_free_first_candidate_sets_no_price_to_compare_with(monkeypatch):
    result, asked = run(priced_host(monkeypatch, usual=0), fallback_max_price_ratio=3)
    assert result["ok"] and asked == ["bedrock", "custom_cloud"]


@pytest.mark.parametrize("value", ["0.5", "abc", "nan", "1001", True])
def test_an_invalid_ratio_is_refused(value):
    with pytest.raises(ValueError, match="fallback price ratio"):
        provider_spend.price_ratio(value)


def test_an_invalid_operator_default_stops_the_router_at_startup(monkeypatch):
    with pytest.raises(ValueError, match="fallback price ratio"):
        priced_host(monkeypatch, {"ROUTER_FALLBACK_MAX_PRICE_RATIO": "0"})


def test_a_request_carries_the_ratio_only_within_its_range():
    assert ChatRequest(model="m", fallback_max_price_ratio=2.5).fallback_max_price_ratio == 2.5
    with pytest.raises(ValueError):
        ChatRequest(model="m", fallback_max_price_ratio=0.5)


def test_a_published_route_decides_the_ratio_not_the_caller():
    published = {"policy_ir": ["policy"], "execution": {"timeout_ms": 8000, "fallback_max_price_ratio": 3}}
    payload, _ = apply_contract({"fallback_max_price_ratio": 500}, published)
    assert payload["fallback_max_price_ratio"] == 3
    payload, _ = apply_contract({"fallback_max_price_ratio": 500}, {"policy_ir": ["policy"], "execution": {}})
    assert "fallback_max_price_ratio" not in payload


class _Normalizes:
    def normalize_policy(self, term, admit):
        return {"policy_ir": term}


def _raw(**settings):
    term = ["policy", ["meets_req"], ["zero"], ["ordered"], ["id"], ["always", {"action": "abort"}]]
    return {"kind": "policy_ir", "policy_ir": term, **settings}


def test_a_route_written_as_json_sets_the_ratio():
    assert admit(_Normalizes(), _raw(fallback_max_price_ratio=3))[1]["fallback_max_price_ratio"] == 3
    assert "fallback_max_price_ratio" not in admit(_Normalizes(), _raw())[1]
    with pytest.raises(PolicyError, match="fallback price ratio"):
        admit(_Normalizes(), _raw(fallback_max_price_ratio=0))


SELLER = {"peer_id": "peer-one", "seller_prices": {"in": 2.0, "out": 10.0, "cached_in": None}}


def seller_request(**extra):
    return {"offer": SELLER, "messages": [{"content": "x" * 1000}], "max_tokens": 4000, **extra}


def test_the_most_a_seller_can_collect_is_every_token_the_request_allows():
    request = seller_request()
    tokens_in = seller_bills._max_input_tokens(request)
    assert tokens_in > 10_000  # the text, and what the chat template may add
    expected = (Decimal(tokens_in) * 2 + Decimal(4000) * 10) / 1_000_000 * seller_bills.COST_TOLERANCE
    assert seller_bills.most_signed(request) == seller_bills.ceiling(expected / seller_bills.COST_TOLERANCE)
    assert seller_bills.most_signed(request) < Decimal("0.30")


@pytest.mark.parametrize("request_", [
    seller_request(max_tokens=None),                      # no output limit: nothing bounds the bill
    seller_request(max_tokens=0),
    {**seller_request(), "offer": {"peer_id": "peer-one"}},  # no advertised price
    {**seller_request(), "offer": {"seller_prices": SELLER["seller_prices"]}},  # not a seller
])
def test_without_a_bound_the_whole_reservation_stays(request_):
    assert seller_bills.most_signed(request_) is None


def _seller_host(monkeypatch, bound):
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "antseed")
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)

    def discover(pid):
        return {"ok": pid == "antseed", "offers": [{
            "model_family": "shared-model", "wire_model_id": "peer.model", "peer_id": "peer-one",
            "seller_endpoint": "http://buyer.test/v1", "price_in_usd_per_mtok": 2, "price_out_usd_per_mtok": 10,
            "seller_prices": SELLER["seller_prices"]}] if pid == "antseed" else []}

    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua", discover=discover, env={
        "ROUTER_PROVIDER_DAILY_SPEND": '{"antseed":{"daily_usd":"10","max_attempt_usd":"%s"}}' % bound})
    host.init()
    host.update_metrics("__credits", "antseed", {"free_credits_remaining_usd": 5})
    return host


def _booked(store):
    with store._get_pool().connection() as conn:
        return conn.execute("SELECT committed_usd FROM provider_daily_spend WHERE provider_id = 'antseed'").fetchone()[0]


def _fail(host, **contract):
    seen = {}

    async def timed_out(request):
        seen.update(request)
        return {"ok": False, "error_kind": "timeout"}

    host.set_async_call_hook(timed_out)
    result = asyncio.run(host.for_tenant(7, {}, ["antseed"]).execute_async({
        "policy_ir": compile_intent({"targets": ["antseed|shared-model"]}),
        "messages": [{"role": "user", "content": "hello"}], **contract}))
    assert not result["ok"]
    return seen


def test_a_failed_call_to_a_seller_books_what_the_seller_could_collect(host_store_clean, monkeypatch):
    request = _fail(_seller_host(monkeypatch, "0.30"), max_tokens=4000)
    assert _booked(host_store_clean) == seller_bills.most_signed(request) < Decimal("0.30")


def test_a_failed_call_without_an_output_limit_keeps_the_whole_bound(host_store_clean, monkeypatch):
    _fail(_seller_host(monkeypatch, "0.30"))
    assert _booked(host_store_clean) == Decimal("0.30")


def test_a_bound_below_what_the_seller_could_collect_is_kept(host_store_clean, monkeypatch):
    _fail(_seller_host(monkeypatch, "0.001"), max_tokens=4000)
    assert _booked(host_store_clean) == Decimal("0.001")


def test_the_ingress_reports_what_each_daily_ceiling_holds(host_store_clean, monkeypatch):
    import re

    import auth_proxy
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ROUTER_PROVIDER_DAILY_SPEND", '{"antseed":{"daily_usd":"1","max_attempt_usd":"0.30"}}')

    def gauge(name):
        text = TestClient(auth_proxy.app).get("/metrics").text
        return float(re.search(r'^llm_router_provider_daily_spend_%s\{account="antseed"\} (\S+)$' % name,
                               text, re.M).group(1))

    assert (gauge("committed_usd"), gauge("ceiling_usd"), gauge("admits")) == (0, 1, 1)
    for _ in range(3):
        assert host_store_clean.reserve_provider_spend("antseed", Decimal(1), Decimal("0.30"))
    assert (gauge("committed_usd"), gauge("admits")) == (0.9, 0)
    host_store_clean.provider_spend_state("antseed", Decimal(1), Decimal("0.30"), override=(Decimal(3),))
    assert (gauge("ceiling_usd"), gauge("admits")) == (3, 1)


def test_the_ingress_keeps_its_other_metrics_when_the_ceilings_cannot_be_read(monkeypatch):
    import auth_proxy
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ROUTER_PROVIDER_DAILY_SPEND", "not json")
    response = TestClient(auth_proxy.app).get("/metrics")
    assert response.status_code == 200
    assert "llm_router_capacity_requests " in response.text
    assert "llm_router_provider_daily_spend_" not in response.text


def test_skipped_candidates_do_not_use_up_the_attempts_of_a_request(host_store_clean, monkeypatch):
    """With the daily ceiling of the marketplace full, every seller is skipped.
    More sellers than the engine's attempt limit must not hide the next provider."""
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "antseed")
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)

    def discover(pid):
        return {"ok": pid == "antseed", "offers": [{
            "model_family": "shared-model", "wire_model_id": "peer.model", "peer_id": f"peer-{n}",
            "seller_endpoint": "http://buyer.test/v1", "price_in_usd_per_mtok": 2, "price_out_usd_per_mtok": 10,
            "seller_prices": SELLER["seller_prices"]} for n in range(40)] if pid == "antseed" else []}

    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua", discover=discover, env={
        "ROUTER_PROVIDER_DAILY_SPEND": '{"antseed":{"daily_usd":"0","max_attempt_usd":"0.30"}}'})
    host.init()
    host.update_metrics("__credits", "antseed", {"free_credits_remaining_usd": 5})
    asked = []

    async def call(request):
        asked.append(request["provider_id"])
        return {"ok": True, "response": {"text": "served"}}

    host.set_async_call_hook(call)
    tenant = host.for_tenant(7, {"CUSTOM_CLOUD_SECRET": "fixture"}, ["antseed"])
    result = asyncio.run(tenant.execute_async({
        "policy_ir": compile_intent({"targets": ["antseed|shared-model", "custom_cloud|shared-model"]}),
        "messages": [{"role": "user", "content": "hello"}]}))
    assert result["ok"] and asked == ["custom_cloud"], result.get("error")


def test_the_check_before_each_request_does_not_copy_the_state_of_the_engine(monkeypatch):
    """Providers without a credential are marked before every request. The state
    of the engine has one entry per provider, model and seller: copying it into
    Python and back on each request took longer than ranking the request."""
    import llm_router_host

    host = priced_host(monkeypatch, {"CUSTOM_CLOUD_SECRET": ""})
    for n in range(200):
        host.update_metrics("bedrock", f"model-{n}", {"price_in": 1, "latency_ms": 100})
    converted, restored = [], []
    to_py = llm_router_host._to_py
    monkeypatch.setattr(llm_router_host, "_to_py", lambda value: converted.append(to_py(value)) or converted[-1])
    restore = host.restore_state
    monkeypatch.setattr(host, "restore_state", lambda state: restored.append(set(state)) or restore(state))

    host._sync_provider_auth_state()

    assert restored == [{"disabled_providers"}]
    assert not any(isinstance(value, dict) and "ema_metrics" in value for value in converted)
    state = host.dump_state()
    assert state["disabled_providers"]["custom_cloud"]["kind"] == llm_router_host._AUTH_UNCONFIGURED
    assert len(state["ema_metrics"]) >= 200  # what the engine learned is kept
