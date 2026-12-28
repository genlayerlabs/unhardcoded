"""Decision endpoints with a tenant key: the published route selects the decision model."""
import asyncio
import json
import time
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

import auth_proxy
import control_plane_client as cpc
from conftest import require_host_store
from decision_protocol import validate_payload, validate_response
from llm_router_host import LLMRouterHost
from provider_adapters.openai_compatible import make_async_call_provider
from saas_routes import preview
from shim import create_app
from tests.test_credit_allowance import assert_settled, client, committed  # noqa: F401
from tests.test_key_subject_limits import (  # noqa: F401
    KEY, ROUTE, _budget, _clean, _JsonResp, _live_reservations, _put_shared, _saas, _Upstream)
from tests.test_nested_budgets import SCOPE
from tests.test_saas_routes import ROOT
from tests.test_stream_estimates import cloud_debit, exported

PATHS = ["/v1/decisions", "/v1/systemone"]
TERM = ["policy", ["family_eq", "jev-1.14"], ["zero"], ["ordered"], ["id"], ["always", {"action": "next_candidate"}]]
QUESTIONS = {"spam": {"type": "noul", "instructions": "Is this message spam?"}}
BODY = {"model": "route:judge", "state": "Buy now", "questions": QUESTIONS}
ANSWER = {"id": "gen-dec-upstream", "provider": "TypeSafe", "model": "typesafe/jev-1.14",
          "answers": {"spam": {"type": "noul", "noul": 0.9}},
          "usage": {"input_tokens": 100, "output_tokens": 0, "cost": 0.000042}}
CREDIT = {"shared_allowance": {"scope": "team", "hold_usd": "0.25", "settle_ledger_cost": True}}
CONFIG = """return {
 providers = {openrouter = {discovery='static', base_url='https://openrouter.ai/api/v1',
                            api_kind='openai_compatible', auth_env='OPENROUTER_API_KEY', tier='partner'}},
 models = {
  ['jev-1.14'] = {protocol='decisions', served_by={{provider='openrouter', provider_model_id='typesafe/jev-1.14'}},
                  capabilities={context=32000}},
  chat = {served_by={{provider='openrouter'}}, capabilities={context=32000}},
 },
 profiles = {default={scorer={'zero'}}},
 policy_envelope = {'and', {'meets_req'}, {'not', {'is','disabled'}}},
}"""


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "openrouter")
    (tmp_path / "config.lua").write_text(CONFIG)
    host = LLMRouterHost(ROOT / "core/router.lua", tmp_path / "config.lua", env={"OPENROUTER_API_KEY": "operator"})
    host.init()
    host.update_metrics("openrouter", "jev-1.14", {"ok": True, "latency_ms": 5, "price_in": 8, "price_out": 16})
    return host


def serve(monkeypatch, host, *, answer=ANSWER, status=200, path=PATHS[0], execution=None, managed=False,
          limits=None, **change):
    """Actual ingress, shim, engine and adapter; only the control plane and the provider are faked."""
    calls = []

    def provider(request):
        calls.append(request)
        return httpx.Response(status, json=answer)
    host.set_async_call_hook(make_async_call_provider(
        client=httpx.AsyncClient(transport=httpx.MockTransport(provider)), env_get=cpc.env_get))

    def control_plane(request):
        if request.url.path.endswith("/provider-env"):
            data = {**SCOPE, "env": {} if managed else {"OPENROUTER_API_KEY": "sk-tenant"},
                    "managed_providers": ["openrouter"] if managed else []}
        elif "/routes/" in request.url.path:
            data = {**SCOPE, "policy_ir": TERM, "policy_id": host.normalize_policy(TERM)["policy_id"], "revision": 3,
                    "execution": {"protocol": "decisions", "timeout_ms": 22_000, "first_token_timeout_ms": 7_000}
                    if execution is None else execution,
                    "route": "route:judge", "key": KEY, "limits": limits or {}}
        else:
            data = {**SCOPE, "active": True, "consumer": "app-a"}
        return httpx.Response(200, json=data)
    control = httpx.AsyncClient(transport=httpx.MockTransport(control_plane))
    router = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(host)), base_url="http://router.test")
    monkeypatch.setattr(cpc, "_client", control)
    monkeypatch.setattr(auth_proxy, "_client", router)
    body = {key: value for key, value in {**BODY, **change}.items() if value is not None}
    try:
        return TestClient(auth_proxy.app).post(
            path, headers={"Authorization": "Bearer judge", "Content-Type": "application/json"},
            content=json.dumps(body)), calls
    finally:
        asyncio.run(control.aclose())
        asyncio.run(router.aclose())


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("model", ["route:judge", None])
def test_a_published_route_answers_decisions(monkeypatch, client, host, path, model):  # noqa: F811
    response, calls = serve(monkeypatch, host, path=path, model=model, policy_ir=["forged"], timeout_ms=999_999)
    assert response.status_code == 200, response.text
    (call,) = calls
    assert call.headers["authorization"] == "Bearer sk-tenant"
    assert json.loads(call.content) == {"model": "typesafe/jev-1.14", "state": "Buy now", "questions": QUESTIONS}
    data = response.json()
    assert data["answers"] == ANSWER["answers"] and data["model"] == ANSWER["model"]
    assert data["id"].startswith("gen-dec-") and data["provider"] == "openrouter"
    assert data["usage"] == ANSWER["usage"]
    assert data["x_router"]["decision_trace"]["route"] == "route:judge"
    row = exported(client, monkeypatch)
    assert (row["credential_origin"], row["cost_basis"], row["tokens_in"]) == ("tenant", "reported", 100)


def refusal(monkeypatch, path, execution, body):
    upstream = _saas(monkeypatch, limits={"monthly_budget_usd": "1.00"})

    async def route(*args, **kwargs):
        return {**ROUTE, "key": KEY, "limits": {"monthly_budget_usd": Decimal(1)}, "execution": execution}
    monkeypatch.setattr(cpc, "resolve_route", route)
    response = TestClient(auth_proxy.app).post(
        path, headers={"Authorization": "Bearer judge"}, json={"model": "route:production", **body})
    assert upstream.requests == [] and _live_reservations() == 0
    return response


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("execution", [{}, {"automatic": {}}, {"protocol": "chat"}])
def test_a_chat_route_cannot_answer_decisions(monkeypatch, path, execution):
    require_host_store()
    response = refusal(monkeypatch, path, execution, {"state": "x", "questions": QUESTIONS})
    assert response.status_code == 400
    error = response.json()["error"]
    assert (error["code"], error["param"]) == ("route_not_supported", "model")
    assert '"route:production"' in error["message"] and '"protocol": "decisions"' in error["message"]


@pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}),
    ("/v1/responses", {"input": "Hi"}),
    ("/v1/compact", {"messages": [{"role": "user", "content": "Hi"}]})])
def test_a_decision_route_cannot_chat(monkeypatch, path, body):
    require_host_store()
    response = refusal(monkeypatch, path, {"protocol": "decisions"}, body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "route_not_supported"
    assert "/v1/decisions" in response.json()["error"]["message"]


@pytest.mark.parametrize("model", ["family:jev-1.14", "typesafe/jev-1.14", "policy:auto"])
def test_a_caller_cannot_choose_the_model(monkeypatch, client, host, model):  # noqa: F811
    response, calls = serve(monkeypatch, host, model=model)
    assert response.status_code == 400 and response.json()["error"]["code"] == "route_required"
    assert calls == []


@pytest.mark.parametrize("managed", [True, False])
def test_prepaid_credit_pays_only_for_managed_providers(monkeypatch, client, host, managed):  # noqa: F811
    _put_shared(client, 0, "1", int(time.time()) + 60)
    response, _ = serve(monkeypatch, host, managed=managed, limits=CREDIT)
    assert response.status_code == 200, response.text
    assert_settled(client, "0.000042", "0.000042" if managed else "0")
    assert cloud_debit(exported(client, monkeypatch)) == committed(client)


def test_an_answer_without_usage_is_estimated(monkeypatch, client, host):  # noqa: F811
    _put_shared(client, 0, "1", int(time.time()) + 60)
    response, _ = serve(monkeypatch, host, managed=True, limits=CREDIT, state="x" * 4000,
                        answer={**ANSWER, "usage": {}})
    assert response.status_code == 200, response.text
    row = exported(client, monkeypatch)
    assert row["cost_basis"] == "estimated_usage"
    # 1000 input tokens of state at 8 USD per million, the questions and the answer.
    assert Decimal("0.008") < committed(client) < Decimal("0.009")
    assert cloud_debit(row) == committed(client)


@pytest.mark.parametrize("change", [{"answer": {}}, {"status": 503}, {"questions": {}}])
def test_a_failed_decision_is_free(monkeypatch, client, host, change):  # noqa: F811
    _put_shared(client, 0, "1", int(time.time()) + 60)
    response, calls = serve(monkeypatch, host, managed=True, limits=CREDIT, **change)
    assert response.status_code == (400 if "questions" in change else response.status_code) >= 400
    assert len(calls) == ("questions" not in change)
    assert_settled(client, "0", "0")


def test_a_shared_budget_is_refused(monkeypatch):
    require_host_store()
    upstream = _saas(monkeypatch, limits={"shared_budget": {
        "scope": "team", "monthly_budget_usd": Decimal(1), "max_call_cost_usd": Decimal("0.1")}})
    resolve = cpc.resolve_route

    async def route(*args, **kwargs):
        return {**await resolve(*args, **kwargs), "execution": {"protocol": "decisions"}}
    monkeypatch.setattr(cpc, "resolve_route", route)
    response = TestClient(auth_proxy.app).post(PATHS[0], headers={"Authorization": "Bearer judge"}, json=BODY)
    assert response.status_code == 400 and response.json()["error"]["code"] == "shared_cost_unbounded"
    assert upstream.requests == []


# ---- OpenRouter's request and response format --------------------------------

def test_predicate_is_another_name_for_noul(monkeypatch, client, host):  # noqa: F811
    response, (call,) = serve(monkeypatch, host, questions={"spam": {**QUESTIONS["spam"], "type": "predicate"}})
    assert response.json()["answers"] == ANSWER["answers"]
    assert json.loads(call.content)["questions"] == QUESTIONS


def test_a_refused_question_does_not_fail_the_others(monkeypatch, client, host):  # noqa: F811
    answers = {**ANSWER["answers"], "other": {"type": "refusal"}}
    response, calls = serve(monkeypatch, host, questions={**QUESTIONS, "other": {"type": "noul"}},
                            answer={**ANSWER, "answers": answers})
    assert response.status_code == 200, response.text
    assert response.json()["answers"] == answers and len(calls) == 1


def test_a_flow_still_rejects_a_refusal():
    payload = validate_payload({"state": "x", "questions": QUESTIONS})
    with pytest.raises(ValueError):
        validate_response({**ANSWER, "answers": {"spam": {"type": "refusal"}}}, payload)


def test_instructions_and_criteria_can_be_structured_or_absent():
    questions = {"a": {"type": "noul"}, "b": {"type": "noul", "instructions": {"task": "Find spam"}},
                 "c": {"type": "choice", "instructions": ["Pick"], "criteria": {"x": {"means": "X"}, "y": None}},
                 "d": {"type": "noul", "instructions": {"task": "я" * 1900}}}
    assert validate_payload({"state": "x", "questions": questions})["questions"] == questions


@pytest.mark.parametrize("question", [
    {"type": "noul", "instructions": 5}, {"type": "noul", "instructions": ""},
    {"type": "noul", "instructions": {}},
    {"type": "noul", "instructions": ["x" * 2000]}, {"type": "choice", "criteria": {"x": 5}},
    {"type": "score", "criteria": ["low", True]}])
def test_malformed_questions_are_refused(question):
    with pytest.raises(ValueError):
        validate_payload({"state": "x", "questions": {"q": question}})


def test_observability_fields_are_accepted_and_not_forwarded(monkeypatch, client, host):  # noqa: F811
    response, (call,) = serve(monkeypatch, host, user="u-1", trace={"trace_id": "t"}, session_id="chat-1")
    assert response.status_code == 200, response.text
    assert set(json.loads(call.content)) == {"model", "state", "questions"}
    assert response.json()["x_router"]["session_acc"]["calls"] == 1
    with auth_proxy.host_store._get_pool().connection() as conn:
        assert conn.execute("SELECT session_id FROM calls").fetchone() == ("chat-1",)


@pytest.mark.parametrize("field,value", [
    ("assets", {}), ("provider", {"order": ["TypeSafe"]}), ("reference_date", "2026-12-28"), ("stream", True)])
def test_unsupported_fields_are_named(monkeypatch, client, host, field, value):  # noqa: F811
    response, calls = serve(monkeypatch, host, **{field: value})
    assert response.status_code == 400
    assert field in response.json()["error"]["message"]
    assert calls == []


@pytest.mark.parametrize("change", [{"state": None}, {"questions": None}, {"questions": []},
                                    {"questions": {"q": {"type": "box", "instructions": "Find it"}}}])
def test_a_malformed_request_is_a_400(monkeypatch, client, host, change):  # noqa: F811
    response, calls = serve(monkeypatch, host, **change)
    assert response.status_code == 400 and response.json()["error"]["type"] == "invalid_request_error"
    assert calls == []


# ---- preview and test --------------------------------------------------------

def intent(**change):
    return {"kind": "policy_ir", "policy_ir": ["policy", ["meets_req"], *TERM[2:]], "timeout_seconds": 8, **change}


def test_preview_ranks_the_models_of_the_protocol(host):
    chat, decisions = preview(host, intent()), preview(host, intent(protocol="decisions"))
    assert [row["family"] for row in chat["ranked"]] == ["chat"]
    assert [row["family"] for row in decisions["ranked"]] == ["jev-1.14"]
    assert "protocol" not in chat["execution"]
    assert decisions["execution"] == {**chat["execution"], "protocol": "decisions"}
    assert preview(host, intent(protocol="chat")) == chat


@pytest.mark.parametrize("protocol", ["images", None, ["decisions"]])
def test_an_unknown_protocol_is_refused(host, protocol):
    with pytest.raises(ValueError, match="protocol"):
        preview(host, intent(protocol=protocol))


@pytest.mark.parametrize("body,status", [
    ({"decision": {"state": "Buy now", "questions": QUESTIONS}}, 200), ({"prompt": "Buy now"}, 400),
    ({"decision": "Buy now"}, 400), ({"decision": {"state": "Buy now", "questions": {}}}, 400)])
def test_the_route_test_runs_one_decision(monkeypatch, host, body, status):
    calls = []

    async def provider(request):
        calls.append(request)
        return {"ok": True, "latency_ms": 5, "response": {"decision": {
            key: ANSWER[key] for key in ("model", "answers", "usage")}, "cost_reported": 0.000042}}
    host.set_async_call_hook(provider)

    async def tenant_connections(*args, **kwargs):
        return {"OPENROUTER_API_KEY": "sk-tenant"}, {}, (), {}
    monkeypatch.setattr(cpc, "tenant_connections", tenant_connections)
    response = TestClient(create_app(host)).post(
        "/x/saas/test", headers={"x-llm-router-tenant": "7", "x-internal-secret": "s3cret"},
        json={"intent": intent(protocol="decisions"), **body})
    assert response.status_code == status, response.text
    assert len(calls) == (status == 200)
    if status == 200:
        assert response.json()["answers"] == ANSWER["answers"]


@pytest.mark.parametrize("usage,cost", [({"input_tokens": 100}, 0.0008), ({}, None)])
def test_a_computed_cost_is_reported_only_for_known_tokens(monkeypatch, client, host, usage, cost):  # noqa: F811
    response, _ = serve(monkeypatch, host, answer={**ANSWER, "usage": usage})
    assert response.json()["usage"].get("cost") == cost


def test_text_that_is_not_unicode_is_not_a_server_error(monkeypatch, client, host):  # noqa: F811
    response, _ = serve(monkeypatch, host, state="\ud800")
    assert response.status_code == 400, response.text


@pytest.mark.parametrize("change", [
    {"\ud800": 1}, {"session_id": float("nan")}, {"session_id": 5}, {"session": False}, {"session": "\ud800"},
    {"model": 5}, {"trace": "\ud800", "assets": 1}])
def test_a_malformed_field_is_a_400(monkeypatch, client, host, change):  # noqa: F811
    response, calls = serve(monkeypatch, host, **change)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["type"] == "invalid_request_error" and calls == []


@pytest.mark.parametrize("session", ["a\0b", "".join(chr(0x4E00 + i * 7919 % 20000) for i in range(9000))])
@pytest.mark.parametrize("field", ["session", "session_id"])
def test_no_session_loses_the_ledger_row(monkeypatch, client, host, session, field):  # noqa: F811
    response, _ = serve(monkeypatch, host, **{field: session})
    assert response.status_code == 200, response.text
    assert exported(client, monkeypatch)["cost_basis"] == "reported"


@pytest.mark.parametrize("extra", [{"x": float("nan")}, {"x": "\ud800"}])
def test_an_answer_that_cannot_be_returned_is_a_provider_error(extra):
    payload = validate_payload({"state": "x", "questions": QUESTIONS})
    with pytest.raises(ValueError):
        validate_response({**ANSWER, "answers": {"spam": {"type": "refusal", **extra}}}, payload, allow_refusal=True)
