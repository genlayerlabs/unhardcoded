"""Optional `limits.shared_allowance` settings: its own hold, allowance expiry,
settlement at the ledger cost, and an output-token cap enforced on every provider call."""
import asyncio
import contextlib
import json
import threading
import time
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

import auth_proxy
import control_plane_client as cpc
import host_store
from conftest import require_host_store
from control_plane_client import MAX_OUTPUT_HEADER
from llm_router_host import LLMRouterHost
from shim import create_app
from tests.test_key_subject_limits import (  # noqa: F401
    _ALLOWANCE_URL, _SHAPES, _allowance_state, _clean, _JsonResp, _post, _put_shared, _request, _resolve_with, _saas,
    _shape_post, _StreamResp, _Upstream, ALLOWANCE, KEY)
from tests.test_nested_budgets import LEVELS, ROUTE, _budget, _everywhere, _live_reservations, _nested, _spent
from tests.test_saas_routes import ROOT

CREDIT = {**ALLOWANCE, "hold_usd": Decimal("0.25"), "require_allowance": True, "settle_ledger_cost": True,
          "max_output_tokens": 1000}
COMPACT = {"messages": [{"role": "user" if i % 2 else "assistant", "content": f"m{i}"} for i in range(12)],
           "keep_recent": 4}
TERM = ["policy", ["family_eq", "primary"], ["zero"], ["ordered"], ["id"], ["always", {"action": "next_candidate"}]]


@pytest.fixture
def client(monkeypatch):
    require_host_store()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "test-secret")
    monkeypatch.setattr(auth_proxy, "CLOUD_BUDGET_RESERVATION_USD", 0.05)
    yield TestClient(auth_proxy.app)
    auth_proxy.drain_settles()


def committed(client):
    return Decimal(_allowance_state(client)["committed_usd"])


def test_settings_are_parsed(monkeypatch):
    sent = {"scope": "team", "hold_usd": "0.25", "require_allowance": True, "settle_ledger_cost": True,
            "max_output_tokens": 1000}
    parsed = _resolve_with(monkeypatch, {"key": KEY, "limits": {"shared_allowance": sent}})["limits"]["shared_allowance"]
    assert parsed == {**sent, "hold_usd": Decimal("0.25"), "guidance": None, "help_url": None}


@pytest.mark.parametrize("bad", [
    {"hold_usd": "0"}, {"hold_usd": "-1"}, {"hold_usd": None}, {"hold_usd": True},
    {"require_allowance": "yes"}, {"require_allowance": None}, {"settle_ledger_cost": 1},
    {"max_output_tokens": 0}, {"max_output_tokens": "1000"}, {"max_output_tokens": True}, {"max_output_tokens": None},
    {"max_output_tokens": 10**19}, {"max_tokens": 1000}])
def test_invalid_settings_make_the_route_unavailable(monkeypatch, bad):
    with pytest.raises(cpc.RouteUnavailable):
        _resolve_with(monkeypatch, {"key": KEY, "limits": {"shared_allowance": {"scope": "team", **bad}}})


@pytest.mark.parametrize("hold", ["8192.000000000001", "9000"])
@pytest.mark.parametrize("level", ["key", "project"])
def test_a_hold_lowered_to_a_limit_fits_it(monkeypatch, client, level, hold):
    exact = Decimal("8192.000000000001")  # str(float(exact)) ends in 2
    _nested(monkeypatch, {"project": exact} if level == "project" else None,
            monthly_budget_usd=exact if level == "key" else None,
            shared_allowance={**CREDIT, "hold_usd": Decimal(hold)})
    _put_shared(client, 0, "10000", int(time.time()) + 60)
    assert _post(client).status_code == 200


@pytest.mark.parametrize("allowance,budget,held", [
    ("1", None, "0.25"), ("0.10", None, "0.10"), ("1", Decimal("0.02"), "0.02")])
def test_the_scope_sets_its_own_hold(monkeypatch, client, allowance, budget, held):
    _saas(monkeypatch, limits={"shared_allowance": CREDIT, "monthly_budget_usd": budget})
    _put_shared(client, 0, allowance, int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert Decimal(_allowance_state(client)["precharged_usd"]) == Decimal(held)


def test_a_call_above_the_hold_settles_at_its_cost(monkeypatch, client):
    _saas(monkeypatch, limits={"shared_allowance": CREDIT}, upstream=_Upstream(lambda: _JsonResp(cost=0.9)))
    _put_shared(client, 0, "0.5", int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert committed(client) == Decimal("0.9")
    assert _post(client).json()["error"]["code"] == "shared_allowance_exhausted"


@pytest.mark.parametrize("required,expires_in,status", [
    (True, -1, 402), (True, 60, 200), (True, None, 200), (False, -1, 200)])
def test_an_expired_allowance_refuses_when_required(monkeypatch, client, required, expires_in, status):
    upstream = _saas(monkeypatch, limits={"shared_allowance": {**CREDIT, "require_allowance": required}})
    _put_shared(client, 0, "1", None if expires_in is None else int(time.time()) + expires_in)
    assert _post(client).status_code == status
    assert len(upstream.dispatched) == (status == 200)
    # A refusal still asks the router to serve the call with own keys only, never managed ones.
    assert all(r["url"].startswith("http") and cpc.OWN_KEYS_ONLY_HEADER in r["headers"]
               for r in upstream.requests if r not in upstream.dispatched)


class _Events(_StreamResp):
    def __init__(self, *events, then=None):
        super().__init__()
        self.events, self.then = events, then

    async def aiter_raw(self):
        for event in self.events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        if self.then:
            raise self.then
        yield b"data: [DONE]\n\n"


def reply(status=200, **metadata):
    response = _JsonResp(status_code=status)
    response._body = json.dumps({"messages": [], "x_router": {"provider": "p", "cost_usd": None, **metadata}}).encode()
    return lambda: response


WINNING = {"cost_basis": "unknown_total", "winning_inference_cost_usd": 0.07, "winning_inference_cost_basis": "reported"}


@pytest.mark.parametrize("make,expected", [
    (reply(502), "0"),
    (reply(502, cost_usd=0.01), "0.01"),
    (reply(), "0"),
    (reply(cost_usd=0.000001, cost_usd_exact="0.000000500001"), "0.000001"),
    (reply(**WINNING), "0.07"),
    (reply(**{**WINNING, "winning_inference_cost_basis": None}), "0"),
    (reply(cost_basis="unknown_total"), "0"),
    (lambda: httpx.ConnectError("down"), "0"),
    (lambda: _Events({"x_router": {"cost_usd": None}}, {"error": {"code": "exhausted"}}), "0"),
    (lambda: _Events({"choices": []}, then=httpx.ReadError("reset")), "0"),
    (lambda: _Events({"usage": {}, "x_router": {"cost_usd": None, **WINNING}}), "0.07")])
def test_a_call_settles_at_its_ledger_cost(monkeypatch, client, make, expected):
    """The control plane debits the exported row, so the two totals must not drift."""
    monkeypatch.setenv("LEDGER_WATERMARK_LAG_S", "0")
    _saas(monkeypatch, limits={"shared_allowance": CREDIT}, upstream=_Upstream(make))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    try:
        _post(client)
    except httpx.ReadError:
        pass  # the broken stream reaches the caller
    assert committed(client) == Decimal(expected)
    (row,) = client.get("/internal/usage/export", headers={"x-internal-secret": "test-secret"},
                        params={"caller": "app-a"}).json()["rows"]
    exported = row["winning_inference_cost_usd"] if row["winning_inference_cost_basis"] else row["cost_usd"]
    assert Decimal(str(exported or 0)) == Decimal(expected)


def test_a_settled_call_is_never_priced_later(monkeypatch, client):
    prices = {("m", "p"): {"input": 1.0, "output": 1.0}}
    metadata = {"model_family": "m"}
    for limits in ({"shared_allowance": CREDIT}, {"shared_allowance": ALLOWANCE}, {}):
        _saas(monkeypatch, limits=limits, upstream=_Upstream(reply(**metadata)))
        revision = _allowance_state(client)["revision"]
        _put_shared(client, revision, "1", int(time.time()) + 60)
        assert _post(client).status_code == 200
    auth_proxy.drain_settles()
    assert host_store.backfill_call_costs(prices) == 2  # not the call settled at its ledger cost


def test_a_failed_compaction_costs_nothing(monkeypatch, client):
    _saas(monkeypatch, limits={"shared_allowance": CREDIT}, upstream=_Upstream(reply(error="exhausted")))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    client.post("/v1/compact", headers={"Authorization": "Bearer tok-a"}, json={"model": "route:production", **COMPACT})
    assert committed(client) == 0


def _disconnect():
    async def call():
        response = await auth_proxy.proxy("v1/chat/completions", _request())
        await response.body_iterator.__anext__()
        await response.body_iterator.aclose()
        await response.background()
        await asyncio.sleep(0.3)
    asyncio.run(call())


@pytest.mark.parametrize("ledger,expected", [(True, "0.05"), (False, "0.25")])
def test_a_disconnect_without_usage_settles_at_the_estimate(monkeypatch, client, ledger, expected):
    monkeypatch.setattr(auth_proxy, "STREAM_DRAIN_TIMEOUT_S", 0.05)
    _saas(monkeypatch, limits={"shared_allowance": {**CREDIT, "settle_ledger_cost": ledger}},
          upstream=_Upstream(lambda: _StreamResp(stall=True)))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    _disconnect()
    assert committed(client) == Decimal(expected)


@pytest.mark.parametrize("limits,expected", [({"shared_allowance": CREDIT}, "1000"), ({}, None)])
def test_only_the_route_sets_the_output_cap(monkeypatch, client, limits, expected):
    upstream = _saas(monkeypatch, limits=limits)
    _put_shared(client, 0, "1", int(time.time()) + 60)
    response = client.post("/v1/chat/completions", headers={"Authorization": "Bearer tok-a", MAX_OUTPUT_HEADER: "999999"},
                           json={"model": "route:production", "messages": []})
    assert response.status_code == 200
    assert upstream.requests[0]["headers"].get(MAX_OUTPUT_HEADER) == expected


def run_engine(monkeypatch, path, body, *, limits, xform=("id",)):
    """Actual ingress, shim and engine; only the control plane and the provider are faked."""
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/saas.lua")
    host.init()
    sent = []
    term = [*TERM[:4], list(xform), TERM[5]]

    async def provider(request):
        sent.append(request.get("max_tokens"))
        return {"ok": True, "latency_ms": 5, "response": {"text": "Hi", "tokens_in": 9, "tokens_out": 2}}
    host.set_async_call_hook(provider)

    def control_plane(request):
        if request.url.path.endswith("/provider-env"):
            data = {"env": {"OPENAI_API_KEY": "sk-tenant"}}
        elif "/routes/" in request.url.path:
            data = {"policy_ir": term, "policy_id": host.normalize_policy(term)["policy_id"], "revision": 3,
                    "execution": {}, "route": "route:production", "key": KEY, "limits": limits}
        else:
            data = {"active": True, "consumer": "app-a", "tenant_id": 5}
        return httpx.Response(200, json=data)
    control = httpx.AsyncClient(transport=httpx.MockTransport(control_plane))
    router = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(host)), base_url="http://router.test")
    monkeypatch.setattr(cpc, "_client", control)
    monkeypatch.setattr(auth_proxy, "_client", router)
    try:
        response = TestClient(auth_proxy.app).post(
            path, headers={"Authorization": "Bearer engine"}, json={"model": "route:production", **body})
        assert response.status_code == 200, response.text
    finally:
        asyncio.run(control.aclose())
        asyncio.run(router.aclose())
    return sent


WIRE = {"scope": "team", "hold_usd": "0.25", "require_allowance": True, "max_output_tokens": 1000}


@pytest.mark.parametrize("path,body,xform,expected", [
    (*_SHAPES["chat"], ("id",), 1000),
    ("/v1/chat/completions", {**_SHAPES["chat"][1], "max_tokens": 50_000}, ("id",), 1000),
    ("/v1/chat/completions", {**_SHAPES["chat"][1], "max_tokens": 1000}, ("id",), 1000),
    ("/v1/chat/completions", {**_SHAPES["chat"][1], "max_tokens": 10}, ("id",), 10),
    ("/v1/chat/completions", {**_SHAPES["chat"][1], "max_tokens": -1}, ("id",), 1000),
    ("/v1/chat/completions", {**_SHAPES["chat"][1], "max_tokens": 10}, ("set_param", "max_tokens", 50_000), 1000),
    (*_SHAPES["chat_stream"], ("id",), 1000),
    ("/v1/responses", {"input": "Hi", "max_output_tokens": 50_000}, ("id",), 1000),
    ("/v1/compact", {**COMPACT, "max_tokens": 50_000}, ("id",), 1000)])
def test_every_provider_call_respects_the_output_cap(monkeypatch, client, path, body, xform, expected):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    assert run_engine(monkeypatch, path, body, limits={"shared_allowance": WIRE}, xform=xform) == [expected]


def test_the_highest_accepted_cap_serves(monkeypatch, client):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    limits = {"shared_allowance": {**WIRE, "max_output_tokens": 10**19 - 1}}
    assert run_engine(monkeypatch, *_SHAPES["chat"], limits=limits) == [4096]  # the default without a cap


def test_without_a_cap_the_callers_value_is_kept(monkeypatch, client):
    body = {**_SHAPES["chat"][1], "max_tokens": 50_000}
    assert run_engine(monkeypatch, "/v1/chat/completions", body, limits={}) == [50_000]


CAPS = dict.fromkeys(LEVELS, "5")
OWN_KEY = {"cost_usd": 0.04, "cost_basis": "reported", "winning_inference_cost_usd": 0.04,
           "winning_inference_cost_basis": "reported", "credential_origin": "tenant"}
OWN_DECISION = {"cost_usd": 0.09, "cost_basis": "reported", "winning_inference_cost_usd": 0.07,
                "winning_inference_cost_usd_exact": "0.070000000001", "winning_inference_cost_basis": "reported",
                "credential_origin": "managed", "decision_credential_origin": "tenant"}


def assert_settled(client, capped, scope):
    assert _spent() == _everywhere(float(capped))
    assert committed(client) == Decimal(scope)
    assert _budget("s:team")["spent_usd"] == pytest.approx(float(scope))
    assert _live_reservations() == 0
    with host_store._get_pool().connection() as conn:
        assert conn.execute("SELECT count(*) FROM subject_budget_reservations").fetchone()[0] == 0


@pytest.mark.parametrize("caps,key_cap", [(CAPS, "5"), (CAPS, None), ({"project": "5"}, None), ({}, None)])
@pytest.mark.parametrize("make,capped,scope", [
    (reply(cost_usd=0.03), "0.03", "0.03"),
    (reply(cost_usd=0.9), "0.9", "0.9"),
    (reply(502), "0", "0"),
    (reply(502, cost_usd=0.01), "0.01", "0.01"),
    (lambda: httpx.ConnectError("down"), "0", "0"),
    (reply(**WINNING), "0.07", "0.07"),
    (reply(cost_basis="unknown_total"), "0.25", "0"),
    (reply(**OWN_KEY), "0.04", "0"),
    (reply(**OWN_DECISION), "0.09", "0.070000000001"),
    (lambda: _StreamResp(cost=0.03), "0.03", "0.03"),
    (lambda: _Events({"usage": {}, "x_router": OWN_KEY}), "0.04", "0"),
    (lambda: _Events({"error": {"type": "router_error", "code": "exhausted"}}), "0", "0"),
    (lambda: _Events({"type": "response.failed", "response": {"error": {"code": "exhausted"}}}), "0", "0"),
    (lambda: _Events({"choices": []}, then=httpx.ReadError("reset")), "0", "0")])
def test_credits_and_monthly_caps_settle_together(monkeypatch, client, caps, key_cap, make, capped, scope):
    _nested(monkeypatch, caps, monthly_budget_usd=key_cap and Decimal(key_cap), shared_allowance=CREDIT,
            upstream=_Upstream(make))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    with contextlib.suppress(httpx.ReadError):
        _post(client)
    assert_settled(client, capped, scope)


@pytest.mark.parametrize("level", [*LEVELS, "key"])
def test_a_refused_cap_takes_nothing_from_the_credits(monkeypatch, client, level):
    caps = {**CAPS, level: "0.40"} if level != "key" else CAPS
    up = _nested(monkeypatch, caps, monthly_budget_usd=Decimal("0.40" if level == "key" else "5"),
                 shared_allowance=CREDIT, upstream=_Upstream(lambda: _JsonResp(cost=0.2)))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert_settled(client, "0.2", "0.2")
    assert _post(client).json()["error"]["code"] == f"{level}_budget_exhausted"
    assert_settled(client, "0.2", "0.2")
    assert len(up.requests) == 1


@pytest.mark.parametrize("allowance,expires_in", [("0", 60), ("1", -1)])
def test_refused_credits_take_nothing_from_the_caps(monkeypatch, client, allowance, expires_in):
    up = _nested(monkeypatch, CAPS, monthly_budget_usd=Decimal("5"), shared_allowance=CREDIT)
    _put_shared(client, 0, allowance, int(time.time()) + expires_in)
    assert _post(client).json()["error"]["code"] == "shared_allowance_exhausted"
    assert_settled(client, "0", "0")
    assert up.dispatched == []
    assert [cpc.OWN_KEYS_ONLY_HEADER in r["headers"] for r in up.requests] == [True]


@pytest.mark.parametrize("refusal,status", [("capacity", 503), ("slots", 429)])
def test_a_refusal_after_admission_releases_every_level(monkeypatch, client, refusal, status):
    if refusal == "capacity":
        async def full(_tenant_id):
            return False
        monkeypatch.setattr(auth_proxy, "_capacity_acquire", full)
    else:
        now = int(time.time())
        monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", True)
        monkeypatch.setitem(ROUTE, "request_allowance", {
            "period_start": now - 1, "period_end": now + 3600, "request_count": 0})
    up = _nested(monkeypatch, CAPS, monthly_budget_usd=Decimal("5"), shared_allowance=CREDIT)
    _put_shared(client, 0, "1", int(time.time()) + 60)
    assert _post(client).status_code == status
    assert auth_proxy._tenant_requests == {}
    assert_settled(client, "0", "0")
    assert up.requests == []


def test_every_level_holds_what_the_credits_have_left(monkeypatch, client):
    held = []
    _nested(monkeypatch, CAPS, shared_allowance=CREDIT,
            upstream=_Upstream(lambda: held.append(_spent()) or _JsonResp(cost=0.2)))
    _put_shared(client, 0, "0.10", int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert held == [{**_everywhere(0.1), "g:7": 0}]
    assert_settled(client, "0.2", "0.2")


@pytest.mark.parametrize("ledger,origin,capped,scope", [
    (True, None, "0.05", "0.05"), (True, "tenant", "0.05", "0"), (False, "tenant", "0.25", "0.25")])
def test_a_disconnected_stream_settles_every_level(monkeypatch, client, ledger, origin, capped, scope):
    monkeypatch.setattr(auth_proxy, "STREAM_DRAIN_TIMEOUT_S", 0.05)
    stream = _StreamResp(stall=True)
    stream.headers = {**stream.headers, **({cpc.CREDENTIAL_ORIGIN_HEADER: origin} if origin else {})}
    _nested(monkeypatch, CAPS, shared_allowance={**CREDIT, "settle_ledger_cost": ledger},
            upstream=_Upstream(lambda: stream))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    _disconnect()
    assert_settled(client, capped, scope)


def test_a_retried_settlement_books_both_costs_once(monkeypatch, client):
    monkeypatch.setattr(auth_proxy, "SETTLE_RETRY_DELAYS_S", (0.0, 0.0))
    real, calls = host_store.settle_subject_budget, []

    def lost_reply(*args, **kwargs):
        calls.append(real(*args, **kwargs))
        return (False, False) if len(calls) == 1 else calls[-1]
    monkeypatch.setattr(host_store, "settle_subject_budget", lost_reply)
    _nested(monkeypatch, CAPS, shared_allowance=CREDIT, upstream=_Upstream(reply(**OWN_KEY)))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert_settled(client, "0.04", "0")
    assert calls == [(True, True), (False, True)]


@pytest.mark.parametrize("shape", ["chat", "chat_stream", "responses", "responses_stream"])
def test_the_engine_reports_own_keys_so_credits_are_untouched(monkeypatch, client, shape):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    run_engine(monkeypatch, *_SHAPES[shape], limits={"shared_allowance": {**WIRE, "settle_ledger_cost": True}})
    assert _budget("g:7")["spent_usd"] == _budget("o:5")["spent_usd"] > 0
    assert committed(client) == 0


def _lose_settlement(monkeypatch, client, *, expired=True, **allowance):
    """Serve a call whose settlement never runs; returns the settlement."""
    lost, submit = [], auth_proxy._submit_settle
    _nested(monkeypatch, CAPS, shared_allowance={**CREDIT, **allowance},
            upstream=_Upstream(lambda: _JsonResp(cost=0.03)))
    monkeypatch.setattr(auth_proxy, "_submit_settle", lambda *args, **kwargs: lost.append((args, kwargs)))
    assert _post(client).status_code == 200
    monkeypatch.setattr(auth_proxy, "_submit_settle", submit)
    if expired:
        _expire_holds()

    def settle():
        ((args, kwargs),) = lost
        submit(*args, **kwargs)
        auth_proxy.drain_settles()
    return settle


def _expire_holds(age=1):
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE subject_budget_reservations SET expires_at=%s", (time.time() - age,))


def assert_spent(client, usd, group=None):
    assert committed(client) == Decimal(usd)
    assert _budget("s:team")["spent_usd"] == pytest.approx(float(usd))
    assert _spent() == {**_everywhere(float(usd)), "g:7": pytest.approx(float(group or usd))}


def test_a_lost_hold_is_given_back_once_and_a_late_settlement_still_books(monkeypatch, client):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    settle = _lose_settlement(monkeypatch, client, expired=False)
    host_store._prune()
    assert_spent(client, "0.25", "0")
    _expire_holds()
    for _ in range(2):
        host_store._prune()
        assert_spent(client, "0")
    for _ in range(2):
        settle()
        assert_settled(client, "0.03", "0.03")
    host_store._prune()
    assert_settled(client, "0.03", "0.03")


def test_a_given_back_hold_is_forgotten_a_day_later(monkeypatch, client):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    _lose_settlement(monkeypatch, client)
    host_store._prune()
    _expire_holds(86401)
    host_store._prune()
    assert_settled(client, "0", "0")


def test_a_hold_lost_more_than_a_day_ago_is_given_back_before_it_is_pruned(monkeypatch, client):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    _lose_settlement(monkeypatch, client)
    _expire_holds(86401)
    host_store._prune()
    assert_settled(client, "0", "0")


def test_a_refused_call_takes_back_the_lost_holds_of_its_scope(monkeypatch, client):
    _put_shared(client, 0, "0.25", int(time.time()) + 60)
    _lose_settlement(monkeypatch, client)
    assert committed(client) == Decimal("0.25")
    assert _post(client).status_code == 200
    assert_spent(client, "0.03")


def test_other_allowances_keep_a_lost_hold(monkeypatch, client):
    _put_shared(client, 0, "0.25", int(time.time()) + 60)
    _lose_settlement(monkeypatch, client, settle_ledger_cost=False)
    host_store._prune()
    assert_spent(client, "0.25", "0")
    assert _post(client).json()["error"]["code"] == "shared_allowance_exhausted"


@pytest.mark.parametrize("settling", [False, True])
def test_concurrent_prunes_give_a_hold_back_once(monkeypatch, client, settling):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    settle = _lose_settlement(monkeypatch, client)
    with host_store._get_pool().connection() as conn:
        host_store._lock_shared_budget(conn, 5, "s:team")
        # Both have read the hold when the lock is released.
        threads = [threading.Thread(target=target)
                   for target in (host_store._prune, host_store._prune, *[settle] * settling)]
        for thread in threads:
            thread.start()
        _wait_for_lock_waiters(len(threads))
    for thread in threads:
        thread.join()
    if settling:
        assert_settled(client, "0.03", "0.03")
    else:
        assert_spent(client, "0")


def _wait_for_lock_waiters(count):
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        with host_store._get_pool().connection() as conn:
            (waiting,) = conn.execute("SELECT count(*) FROM pg_locks WHERE locktype='advisory' AND NOT granted").fetchone()
        if waiting == count:
            return
        time.sleep(0.01)
    raise AssertionError("the settlements did not wait for the scope lock")
