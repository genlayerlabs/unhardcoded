"""POST /v1/compact with a tenant key: the published route selects the summarizer."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import auth_proxy
import control_plane_client as cpc
import host_store
from conftest import require_host_store
from llm_router_host import LLMRouterHost
from shim import create_app
from tests.test_key_subject_limits import (  # noqa: F401
    _budget, _clean, _JsonResp, _live_reservations, _saas, _Upstream)
from tests.test_saas_routes import ROOT

MESSAGES = [{"role": "system", "content": "Rules"},
            *({"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10))]
BODY = {"model": "route:compact", "messages": MESSAGES, "keep_recent": 4}
BUDGET = {"monthly_budget_usd": "1.00"}
TERM = ["policy", ["family_eq", "primary"], ["zero"], ["ordered"], ["id"], ["always", {"action": "next_candidate"}]]


def post(**change):
    return TestClient(auth_proxy.app).post(
        "/v1/compact", headers={"Authorization": "Bearer compact"}, json={**BODY, **change})


def reply(**body):
    response = _JsonResp()
    response._body = json.dumps({"messages": MESSAGES, **body}).encode()
    return _Upstream(lambda: response)


@pytest.fixture(autouse=True)
def calls_log(monkeypatch):
    log, record = [], auth_proxy._record_request
    monkeypatch.setattr(auth_proxy, "_record_request", lambda **call: (log.append(call), record(**call)))
    return log


def test_the_route_replaces_the_callers_policy_and_timeouts(monkeypatch):
    require_host_store()
    upstream = _saas(monkeypatch, limits={}, upstream=reply(compacted=False))
    assert post(policy_ir=["forged"], timeout_ms=999_999).status_code == 200
    sent = json.loads(upstream.requests[0]["body"])
    assert upstream.requests[0]["url"].endswith("/v1/compact")
    assert sent["policy_ir"] == ["policy"] and "timeout_ms" not in sent
    assert sent["messages"] == MESSAGES and sent["keep_recent"] == 4


@pytest.mark.parametrize("change", [{"model": "profile:agent"}, {"model": "policy:auto", "policy_ir": TERM},
                                    {"decision_policy_ir": TERM}])
def test_a_caller_cannot_bypass_the_route(monkeypatch, change):
    require_host_store()
    upstream = _saas(monkeypatch, limits={})
    assert post(**change).status_code == 400
    assert upstream.requests == []


def test_automatic_routes_are_refused(monkeypatch):
    require_host_store()
    upstream = _saas(monkeypatch, limits={})

    async def route(*args, **kwargs):
        return {"route": "route:compact", "revision": 1, "policy_id": "a" * 64, "policy_ir": TERM,
                "execution": {"automatic": {}}}
    monkeypatch.setattr(cpc, "resolve_route", route)
    response = post()
    assert response.status_code == 400 and response.json()["error"]["code"] == "route_not_supported"
    assert upstream.requests == []


def test_a_summary_is_charged_to_the_key(monkeypatch, calls_log):
    require_host_store()
    _saas(monkeypatch, limits=BUDGET, upstream=reply(compacted=True, x_router={"provider": "p", "cost_usd": .02}))
    assert post().status_code == 200
    assert _live_reservations() == 0
    assert float(_budget()["spent_usd"]) == pytest.approx(.02)
    assert calls_log[-1]["cost_usd"] == pytest.approx(.02)


def test_an_unchanged_conversation_is_free(monkeypatch, calls_log):
    require_host_store()
    outcomes = []
    monkeypatch.setattr(host_store, "insert_route_outcome_async", lambda *args: outcomes.append(args))
    _saas(monkeypatch, limits=BUDGET, upstream=reply(compacted=False))
    assert post().json()["compacted"] is False
    assert _live_reservations() == 0 and float(_budget()["spent_usd"]) == 0
    assert calls_log[-1]["cost_usd"] == 0
    assert outcomes == []


def test_a_failed_summary_is_recorded_as_an_error(monkeypatch, calls_log):
    require_host_store()
    outcomes = []
    monkeypatch.setattr(host_store, "insert_route_outcome_async", lambda *args: outcomes.append(args))
    trace = {"decision_path": [{"event": "attempted", "attempt": 1, "error_kind": "server_error"}]}
    _saas(monkeypatch, limits=BUDGET, upstream=reply(
        compacted=False, x_router={"provider": None, "cost_usd": None, "decision_trace": trace,
                                   "error": "exhausted: server_error"}))
    assert post().status_code == 200
    assert _live_reservations() == 0 and float(_budget()["spent_usd"]) == 0
    assert calls_log[-1]["error_code"] == "exhausted: server_error"
    assert [args[4] for args in outcomes] == ["upstream_error"]


def test_an_empty_paid_summary_is_recorded_as_a_failed_seal(monkeypatch, calls_log):
    require_host_store()
    outcomes = []
    monkeypatch.setattr(host_store, "insert_route_outcome_async", lambda *args: outcomes.append(args))
    _saas(monkeypatch, limits=BUDGET, upstream=reply(
        compacted=False, x_router={"provider": "p", "cost_usd": .02,
                                   "error": "empty_summary: finish_reason=length"}))
    assert post().status_code == 200
    call = calls_log[-1]
    assert call["error_type"] == "router_error"
    assert call["error_code"].startswith("empty_summary")
    assert call["cost_usd"] > 0
    assert float(_budget()["spent_usd"]) == pytest.approx(.02)
    assert _live_reservations() == 0
    assert [args[4] for args in outcomes] == ["upstream_error"]


def test_an_empty_summary_of_unknown_cost_keeps_the_reservation(monkeypatch):
    require_host_store()
    _saas(monkeypatch, limits=BUDGET, upstream=reply(
        compacted=False, x_router={"provider": "p", "cost_usd": None}))
    assert post().status_code == 200
    assert float(_budget()["spent_usd"]) > 0


@pytest.mark.parametrize("case", ["sealed", "noop", "failed", "no_candidates"])
def test_ingress_to_engine(monkeypatch, calls_log, case):
    """Actual ingress, shim and engine; only the control plane and the provider are faked."""
    require_host_store()
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/saas.lua")
    host.init()
    calls = []
    term = TERM if case != "no_candidates" else ["policy", ["family_eq", "absent"], *TERM[2:]]

    async def provider(request):
        calls.append((request["provider_id"], request["model_family"], request["timeout_ms"],
                      cpc.env_get("OPENAI_API_KEY")))
        if case == "failed":
            return {"ok": False, "error_kind": "server_error"}
        return {"ok": True, "latency_ms": 5, "response": {"text": "Summary", "tokens_in": 9, "tokens_out": 2}}
    host.set_async_call_hook(provider)

    def control_plane(request):
        if request.url.path.endswith("/provider-env"):
            data = {"env": {"OPENAI_API_KEY": "sk-tenant"}}
        elif "/routes/" in request.url.path:
            data = {"policy_ir": term, "policy_id": host.normalize_policy(term)["policy_id"], "revision": 3,
                    "execution": {"timeout_ms": 22_000, "first_token_timeout_ms": 7_000}, "route": "route:compact"}
        else:
            data = {"active": True, "consumer": "app-a", "tenant_id": 7}
        return httpx.Response(200, json=data)
    control = httpx.AsyncClient(transport=httpx.MockTransport(control_plane))
    router = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(host)), base_url="http://router.test")
    monkeypatch.setattr(cpc, "_client", control)
    monkeypatch.setattr(auth_proxy, "_client", router)
    try:
        response = post(keep_recent=50 if case == "noop" else 4)
        assert response.status_code == 200, response.text
        assert response.json()["compacted"] is (case == "sealed")
        if case == "sealed":
            assert calls == [("openai", "primary", 22_000, "sk-tenant")]
            assert response.json()["messages"][0] == MESSAGES[0]
            assert response.json()["messages"][-4:] == MESSAGES[-4:]
            assert response.json()["x_router"]["decision_trace"]["route"] == "route:compact"
        else:
            assert response.json()["messages"] == MESSAGES
            assert len(calls) == (case == "failed")
        row = calls_log[-1]
        assert row["path"] == "/v1/compact"
        assert row["error_code"] == {"failed": "exhausted: server_error", "no_candidates": "no_candidates"}.get(case)
    finally:
        asyncio.run(control.aclose())
        asyncio.run(router.aclose())


def test_an_unchanged_conversation_uses_no_allowance_slot(monkeypatch):
    require_host_store()
    settled = []
    monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", True)
    monkeypatch.setattr(host_store, "reserve_request_allowance", lambda *args: ("slot", 0))
    monkeypatch.setattr(host_store, "settle_request_allowance_async", lambda *args: settled.append(args))
    _saas(monkeypatch, limits={}, upstream=reply(compacted=False))
    resolve = cpc.resolve_route

    async def route(*args, **kwargs):
        return {**await resolve(*args, **kwargs), "request_allowance": {}}
    monkeypatch.setattr(cpc, "resolve_route", route)
    assert post().status_code == 200
    auth_proxy._client = reply(compacted=True, x_router={"provider": "p", "cost_usd": .02})
    assert post().status_code == 200
    assert settled == [("slot", False), ("slot", True)]
