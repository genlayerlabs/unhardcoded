"""Streams that end without a cost under `settle_ledger_cost`: the ledger row
carries an estimate, and the allowance settles at what the control plane debits."""
import asyncio
import contextlib
import time
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

import auth_proxy
import host_store
import control_plane_client as cpc
import shim
from control_plane_client import CREDENTIAL_ORIGIN_HEADER, STREAM_PRICE_HEADER
from llm_router_host import LLMRouterHost
from tests.test_credit_allowance import (  # noqa: F401
    CAPS, CREDIT, KEY, OWN_DECISION, OWN_KEY, TERM, WINNING, _clean, _disconnect, _Events, _put_shared, _SHAPES,
    _StreamResp, _Upstream, assert_settled, client, committed, reply)
from tests.test_nested_budgets import SCOPE, _everywhere, _nested, _post, _spent
from tests.test_saas_routes import ROOT

RATES = {"price_in": 8, "price_out": 16}
WORDS = 400


def cloud_debit(row):
    """Unhardcoded Cloud's `credit_cost` for rows without a `settlement`, with a zero own-key fee."""
    def amount(value):
        return Decimal(str(value or 0))
    if row["credential_origin"] == "tenant":
        return Decimal(0)
    if row["decision_credential_origin"] == "tenant":
        exact = row["winning_inference_cost_usd_exact"]
        return amount(row["winning_inference_cost_usd"] if exact is None else exact)
    if row["cost_basis"] == "unknown_total":
        known = row["winning_inference_cost_basis"] in ("reported", "computed", "subscription")
        return amount(row["winning_inference_cost_usd"] if known else 0)
    return amount(row["cost_usd"])


def exported(client, monkeypatch):
    monkeypatch.setenv("LEDGER_WATERMARK_LAG_S", "0")
    (row,) = client.get("/internal/usage/export", headers={"x-internal-secret": "test-secret"},
                        params={"caller": "app-a"}).json()["rows"]
    return row


def stream(monkeypatch, end, *, shape="chat_stream", origin="managed", priced=True):
    """Real ingress, shim and engine in an environment with own and managed providers."""
    own, managed = (("OPENAI_API_KEY", "anthropic") if origin == "tenant" else ("ANTHROPIC_API_KEY", "openai"))
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "openai,anthropic")
    monkeypatch.setattr(shim, "_EARLY_FAIL_S", 0.01)
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/saas.lua",
                         env={"OPENAI_API_KEY": "operator", "ANTHROPIC_API_KEY": "operator"})
    host.init()
    if priced:
        host.update_metrics("openai", "primary", {"ok": True, "latency_ms": 5, **RATES})

    async def finish():
        if end.startswith("deadline"):
            await asyncio.sleep(60)
        await asyncio.sleep(0.05)
        return {"ok": False, "error_kind": "stream_interrupted", "latency_ms": 5, "error_message": "reset"}

    async def provider(request, emit):
        if end.endswith("after"):
            for _ in range(WORDS):
                await emit("word")
        return await finish()

    async def unary(request):
        return await finish()
    host.set_async_call_hook(unary)

    def control_plane(request):
        if request.url.path.endswith("/provider-env"):
            data = {**SCOPE, "env": {own: "tenant"}, "managed_providers": [managed]}
        elif "/routes/" in request.url.path:
            data = {**SCOPE, "policy_ir": TERM, "policy_id": host.normalize_policy(TERM)["policy_id"], "revision": 3,
                    "execution": {}, "route": "route:production", "key": KEY,
                    "limits": {"shared_allowance": {"scope": "team", "hold_usd": "0.25", "settle_ledger_cost": True}}}
        else:
            data = {**SCOPE, "active": True, "consumer": "app-a"}
        return httpx.Response(200, json=data)
    control = httpx.AsyncClient(transport=httpx.MockTransport(control_plane))
    app = shim.create_app(host, streaming_call=provider, request_deadline_ms=400)
    router = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router.test")
    monkeypatch.setattr(cpc, "_client", control)
    monkeypatch.setattr(auth_proxy, "_client", router)
    path, body = _SHAPES[shape]
    try:
        return TestClient(auth_proxy.app).post(
            path, headers={"Authorization": "Bearer engine"}, json={"model": "route:production", **body})
    finally:
        asyncio.run(control.aclose())
        asyncio.run(router.aclose())


@pytest.mark.parametrize("origin", ["managed", "tenant"])
@pytest.mark.parametrize("end", ["break_after", "deadline_after"])
def test_delivered_output_is_charged_at_the_list_price(monkeypatch, client, end, origin):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    response = stream(monkeypatch, end, origin=origin)
    assert response.text.count('"word"') == WORDS
    assert not {CREDENTIAL_ORIGIN_HEADER, STREAM_PRICE_HEADER} & set(response.headers)
    # Five input tokens for the message and one output token for each 4-byte word.
    cost = "0.00644"
    assert_settled(client, cost, cost if origin == "managed" else "0")
    row = exported(client, monkeypatch)
    assert (row["cost_basis"], row["credential_origin"]) == ("estimated_stream", origin)
    assert cloud_debit(row) == committed(client)


def test_delivered_output_without_a_price_is_charged_the_flat_estimate(monkeypatch, client):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    stream(monkeypatch, "break_after", priced=False)
    assert_settled(client, "0.05", "0.05")
    assert cloud_debit(exported(client, monkeypatch)) == committed(client)


@pytest.mark.parametrize("shape", ["chat_stream", "responses_stream"])
@pytest.mark.parametrize("end", ["break_before", "deadline_before"])
def test_a_failure_before_any_output_is_free(monkeypatch, client, end, shape):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    stream(monkeypatch, end, shape=shape)
    assert_settled(client, "0", "0")
    assert cloud_debit(exported(client, monkeypatch)) == 0


def headed(response, **headers):
    response.headers = {**response.headers, **{key.replace("_", "-"): value for key, value in headers.items()}}
    return response


def chat(text):
    return {"choices": [{"delta": {"content": text}}]}


PRICE = {"x_unhardcoded_stream_price": "8,16"}
FAILED = {"error": {"type": "router_error", "code": "exhausted"}}
OWN_DECISION_ONLY = {"cost_basis": "unknown_total", "cost_usd": None, "decision_credential_origin": "tenant",
                     "decision_cost_usd": 0.001}


@pytest.mark.parametrize("make,capped,scope", [
    (lambda: _Events(chat("x"), then=httpx.ReadError("reset")), "0.05", "0.05"),
    (lambda: headed(_Events(chat("é" * 200), then=httpx.ReadError("reset")), **PRICE), "0.00164", "0.00164"),
    (lambda: headed(_Events(chat("x" * 400), FAILED), **PRICE, x_unhardcoded_credential_origin="tenant"),
     "0.00164", "0"),
    (lambda: _Events({"type": "response.output_text.delta", "delta": "x"}, then=httpx.ReadError("reset")),
     "0.05", "0.05"),
    (lambda: _Events({"type": "response.function_call_arguments.delta", "delta": "{"},
                     {"type": "response.failed", "response": {"error": {"code": "x"}}}), "0.05", "0.05"),
    (lambda: headed(_Events(chat("x" * 400), {**FAILED, "x_router": OWN_DECISION_ONLY}), **PRICE),
     "0.00264", "0.00164"),
    (lambda: headed(_Events(chat("x"), {"usage": {}, "x_router": OWN_KEY}), **PRICE), "0.04", "0"),
    (lambda: headed(_Events(chat("x"), {"usage": {}, "x_router": OWN_DECISION}), **PRICE), "0.09", "0.070000000001"),
    (lambda: headed(_Events(chat("x"), {"usage": {}, "x_router": WINNING}), **PRICE), "0.07", "0.07"),
    (lambda: _Events({"choices": [{"delta": {"role": "assistant"}}]}, FAILED), "0", "0"),
    (lambda: _Events({"choices": []}, then=httpx.ReadError("reset")), "0", "0"),
    (reply(502), "0", "0"), (reply(cost_usd=0.9), "0.9", "0.9"), (reply(**OWN_KEY), "0.04", "0"),
    (reply(**OWN_DECISION), "0.09", "0.070000000001"), (reply(**WINNING), "0.07", "0.07"),
    (reply(**{**OWN_DECISION, "cost_usd": None, "cost_basis": "unknown_total"}), "0.07", "0.070000000001"),
    (reply(cost_basis="unknown_total"), "0.25", "0")])
def test_the_allowance_pays_what_the_control_plane_debits(monkeypatch, client, make, capped, scope):
    _nested(monkeypatch, CAPS, shared_allowance=CREDIT, upstream=_Upstream(make))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    with contextlib.suppress(httpx.ReadError):
        _post(client)
    assert_settled(client, capped, scope)
    assert cloud_debit(exported(client, monkeypatch)) == committed(client)


@pytest.mark.parametrize("origin", ["managed", "tenant"])
def test_a_cut_stream_is_estimated_like_a_broken_one(monkeypatch, client, origin):
    monkeypatch.setattr(auth_proxy, "STREAM_DRAIN_TIMEOUT_S", 0.05)

    class Stalled(_StreamResp):
        async def aiter_raw(self):
            event = b'data: {"choices": [{"delta": {"content": "%s"}}]}\n\n' % (b"x" * 400)
            yield event[:100]
            yield event[100:]
            await asyncio.sleep(3600)
    _nested(monkeypatch, CAPS, shared_allowance=CREDIT, upstream=_Upstream(
        lambda: headed(Stalled(), **PRICE, x_unhardcoded_credential_origin=origin,
                       x_unhardcoded_connection_ref="12")))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    _disconnect()
    assert_settled(client, "0.0016", "0.0016" if origin == "managed" else "0")
    row = exported(client, monkeypatch)
    assert (row["cost_basis"], row["credential_origin"]) == ("estimated_disconnect", origin)
    assert row["connection_ref"] == ("12" if origin == "tenant" else None)
    assert cloud_debit(row) == committed(client)


def test_other_routes_do_not_estimate_a_broken_stream(monkeypatch, client):
    _nested(monkeypatch, CAPS, upstream=_Upstream(
        lambda: headed(_Events(chat("x" * 400), FAILED), **PRICE, x_unhardcoded_credential_origin="managed")))
    assert _post(client).status_code == 200
    assert _spent() == _everywhere(0.05)
    row = exported(client, monkeypatch)
    assert (row["cost_usd"], row["cost_basis"], row["credential_origin"]) == (None, None, None)


BIG = "x" * 4000
MEDIA = "data:image/png;base64," + "A" * 9999


def user(**part):
    return {"messages": [{"role": "user", "content": [part]}]}


@pytest.mark.parametrize("payload", [
    user(type="text", text="data:" + BIG),
    {"messages": [{"role": "user", "content": "data:image/png;base64," + BIG}]},
    {"messages": [{"role": BIG, "content": ""}]},
    {"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "data:" + BIG}}]}]},
    user(type="text", text="", data=BIG),
    user(type="image_url", image_url={"url": MEDIA}, text="data:" + BIG),
    user(type="document", source={"type": "text", "data": BIG}),
    user(type="file", file={"file_data": "data:text/plain;base64," + "A" * 5600}),
    user(type="tool_result", content=[{"type": "text", "text": "data:" + BIG}]),
    {"messages": [], "tools": [{"function": {"name": "f", "description": "data:" + BIG}}]},
    {"messages": [], "tools": [{"function": {"parameters": {"type": "file", "default": {"data": BIG}}}}]},
    {"messages": [], "tools": [{"function": {"parameters": {"properties": {BIG: {}}}}}]},
    {"messages": [], "tools": [{"function": {"parameters": {"enum": [123456789] * 500}}}]},
    {"messages": [], "response_format": {"json_schema": {"schema": {"description": BIG}}}},
    {"messages": [], "tool_choice": {"function": {"name": BIG}}},
    {"instructions": "data:" + BIG, "input": "Hi"},
    {"messages": [], "input": "data:" + BIG},
    {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": MEDIA, "text": BIG}]}]},
    {"input": [{"type": "function_call_output", "call_id": "c", "output": "data:" + BIG}]},
    {"input": [{"type": "function_call", "call_id": "c", "name": "f", "arguments": BIG}]},
    {"messages": [{"role": "user", "content": BIG}], "input": [{"role": "user", "content": [{"text": 5}]}]}])
def test_text_cannot_hide_from_the_input_estimate(payload):
    tokens = auth_proxy._stream_estimate(payload, 0, "1000000,0")
    assert 1000 <= tokens < 1500


@pytest.mark.parametrize("payload", [
    user(type="image_url", image_url={"url": MEDIA}),
    user(type="image_url", image_url={"url": "https://example.test/" + BIG}),
    user(type="input_audio", input_audio={"data": "A" * 9999, "format": "wav"}),
    user(type="file", file={"file_data": "data:application/pdf;base64," + "A" * 9999}),
    user(type="image", source={"type": "base64", "media_type": "image/png", "data": "A" * 9999}),
    user(type="tool_result", content=[{"type": "image_url", "image_url": {"url": MEDIA}}]),
    {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": MEDIA}]}]},
    {"input": [{"type": "reasoning", "encrypted_content": BIG}]},
    {"messages": [], "policy_ir": ["y" * 9999], "metadata": {"note": BIG}}])
def test_media_and_unsent_fields_are_not_estimated_as_text(payload):
    assert auth_proxy._stream_estimate(payload, 0, "1000000,0") < 30


def served(monkeypatch, response, *, path="/v1/chat/completions", prices=RATES, **body):
    """One call through the real ingress, shim and engine, with managed credentials."""
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "openai")
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/saas.lua", env={"OPENAI_API_KEY": "operator"})
    host.init()
    host.update_metrics("openai", "primary", {"ok": True, "latency_ms": 5, **prices})
    result = {"ok": True, "latency_ms": 5, "response": response}

    async def provider(request, emit):
        await emit(response["text"])
        return result

    async def unary(request):
        return result
    host.set_async_call_hook(unary)

    def control_plane(request):
        if request.url.path.endswith("/provider-env"):
            data = {**SCOPE, "env": {}, "managed_providers": ["openai"]}
        elif "/routes/" in request.url.path:
            data = {**SCOPE, "policy_ir": TERM, "policy_id": host.normalize_policy(TERM)["policy_id"], "revision": 3,
                    "execution": {}, "route": "route:production", "key": KEY,
                    "limits": {"shared_allowance": {"scope": "team", "hold_usd": "0.25", "settle_ledger_cost": True}}}
        else:
            data = {**SCOPE, "active": True, "consumer": "app-a"}
        return httpx.Response(200, json=data)
    control = httpx.AsyncClient(transport=httpx.MockTransport(control_plane))
    router = httpx.AsyncClient(transport=httpx.ASGITransport(app=shim.create_app(host, streaming_call=provider)),
                               base_url="http://router.test")
    monkeypatch.setattr(cpc, "_client", control)
    monkeypatch.setattr(auth_proxy, "_client", router)
    try:
        answer = TestClient(auth_proxy.app).post(
            path, headers={"Authorization": "Bearer engine"}, json={"model": "route:production", **body})
        assert answer.status_code == 200, answer.text
        return answer
    finally:
        asyncio.run(control.aclose())
        asyncio.run(router.aclose())


WORD = "word" * 100
CALLS = {"chat": _SHAPES["chat"], "chat_stream": _SHAPES["chat_stream"], "responses": _SHAPES["responses"],
         "responses_stream": _SHAPES["responses_stream"],
         "compact": ("/v1/compact", {"messages": [{"role": "user", "content": "Hi"}] * 4, "keep_recent": 1})}


@pytest.mark.parametrize("shape", CALLS)
def test_an_answer_without_usage_is_estimated(monkeypatch, client, shape):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    path, body = CALLS[shape]
    monkeypatch.setattr(shim, "_openrouter_reference_usd", lambda result: Decimal(1))
    served(monkeypatch, {"text": WORD}, path=path, **body)
    row = exported(client, monkeypatch)
    assert (row["cost_basis"], row["credential_origin"]) == ("estimated_usage", "managed")
    assert row["openrouter_reference_usd_exact"] is None
    # 100 output tokens, the input, and the fixed prefix of a compaction.
    assert Decimal("0.0016") < committed(client) < Decimal("0.0025")
    assert cloud_debit(row) == committed(client)
    assert_settled(client, row["cost_usd"], str(row["cost_usd"]))


def test_a_tool_call_without_usage_is_estimated(monkeypatch, client):
    for shape in ("chat", "chat_stream", "responses"):
        with host_store._get_pool().connection() as conn:
            conn.execute("DELETE FROM shared_budget_accounts")
        _put_shared(client, 0, "1", int(time.time()) + 60)
        path, body = CALLS[shape]
        tool = {"id": "c", "type": "function", "function": {"name": "lookup", "arguments": ""}}
        served(monkeypatch, {"text": "", "tool_calls": [tool]}, path=path, **body)
        assert committed(client) > 0, shape


@pytest.mark.parametrize("shape", CALLS)
@pytest.mark.parametrize("usage,prices", [
    ({"tokens_in": 0, "tokens_out": 0}, RATES), ({"cost_reported": 0}, RATES),
    ({}, {"price_in": 0, "price_out": 0})])
def test_a_reported_zero_and_a_free_model_stay_free(monkeypatch, client, shape, usage, prices):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    path, body = CALLS[shape]
    served(monkeypatch, {"text": WORD, **usage}, path=path, prices=prices, **body)
    assert_settled(client, "0", "0")
    assert exported(client, monkeypatch)["cost_basis"] in ("computed", "reported")


COMPUTED = {"cost_usd": 0.0, "cost_usd_exact": "0.000000000000", "cost_basis": "computed",
            "winning_inference_cost_usd": 0.0, "winning_inference_cost_usd_exact": "0.000000000000",
            "winning_inference_cost_basis": "computed", "input_usd_per_million": 8, "output_usd_per_million": 16}


@pytest.mark.parametrize("extra,capped,scope", [
    ({"credential_origin": "tenant"}, "0.00164", "0"),
    ({"decision_credential_origin": "tenant", "decision_cost_usd": 0.001, "cost_usd": 0.001,
      "cost_usd_exact": "0.001000000000"}, "0.00264", "0.00164")])
def test_an_answer_without_usage_keeps_its_origins(monkeypatch, client, extra, capped, scope):
    _nested(monkeypatch, CAPS, shared_allowance=CREDIT,
            upstream=_Upstream(lambda: _Events(chat("x" * 400), {"x_router": {**COMPUTED, **extra}})))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    _post(client)
    assert_settled(client, capped, scope)
    assert cloud_debit(exported(client, monkeypatch)) == committed(client)


def test_other_routes_keep_a_computed_zero_without_usage(monkeypatch, client):
    _nested(monkeypatch, CAPS, upstream=_Upstream(lambda: _Events(chat("x" * 400), {"x_router": COMPUTED})))
    assert _post(client).status_code == 200
    assert _spent() == _everywhere(0)
    assert exported(client, monkeypatch)["cost_basis"] == "computed"


@pytest.mark.parametrize("plan", [{"action": "next_candidate"}, {"action": "retry_same", "attempts": 1, "backoff_ms": 1}])
@pytest.mark.parametrize("delivered", [False, True])
def test_a_failure_after_output_ends_the_stream(plan, delivered):
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/saas.lua",
                         env={"OPENAI_API_KEY": "operator", "ANTHROPIC_API_KEY": "operator"})
    host.init()
    calls = []

    async def provider(request, emit):
        calls.append(request["provider_id"])
        if len(calls) > 1:
            await emit("second")
            return {"ok": True, "latency_ms": 5, "response": {"text": "second"}}
        if delivered:
            await emit("first")
        return {"ok": False, "error_kind": "stream_interrupted", "latency_ms": 5, "error_message": "reset"}
    response = TestClient(shim.create_app(host, streaming_call=provider)).post("/v1/chat/completions", json={
        "stream": True, "messages": [{"role": "user", "content": "Hi"}],
        "policy_ir": ["policy", ["meets_req"], *TERM[2:5], ["always", plan]]})
    if delivered:
        assert len(calls) == 1
        assert '"first"' in response.text and "second" not in response.text
        assert '"stream_interrupted"' in response.text and response.text.endswith("data: [DONE]\n\n")
        assert '"attempted"' in response.text
        breakers = host.dump_state()["circuit_breakers"]
        assert list(breakers) == calls
    else:
        assert len(calls) == 2
        assert '"second"' in response.text and '"error"' not in response.text
