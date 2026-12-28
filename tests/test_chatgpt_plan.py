import asyncio
import json
from pathlib import Path

import httpx
import pytest

import byo_http
import chatgpt_plan
import connection_check
import control_plane_client as cp
from llm_router_host import LLMRouterHost
from provider_connections import connections
from saas_routes import choices
from tenant_providers import _cache, prepare

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "chatgpt-access-token"
CONFIG = {"chatgpt": {"access_token": TOKEN}}
MODELS = [
    {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2 Sol", "visibility": "list", "context_window": 300000},
    {"slug": "internal", "visibility": "hide"},
    {"slug": "bad|slug", "visibility": "list"},
    "junk",
]


def sse(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


COMPLETED = {"type": "response.completed", "response": {
    "status": "completed", "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}}}
HELLO = sse({"type": "response.output_text.delta", "delta": "Hel"},
            {"type": "response.output_text.delta", "delta": "lo"}, COMPLETED)


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("CHATGPT_SIGN_IN_ENABLED", "1")
    _cache.clear()


@pytest.fixture
def base():
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/openrouter_byo.lua", env={})
    host.init()
    return host


@pytest.fixture
def openai(monkeypatch):
    state = {"calls": [], "models": (200, {"models": MODELS}), "post": (200, HELLO)}

    async def handle(self, request):
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        state["calls"].append((request.method, str(request.url), request))
        if request.method == "GET":
            return httpx.Response(state["models"][0], json=state["models"][1])
        status, body = state["post"]
        return httpx.Response(status, **({"text": body} if isinstance(body, str) else {"json": body}))

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", handle)
    return state


def request(**kw):
    return {"provider_id": "chatgpt", "served_model_id": "gpt-6.2-sol", "auth_env": chatgpt_plan.TOKEN_ENV,
            "messages": [{"role": "user", "content": "Hi"}], **kw}


async def call(**kw):
    deltas = []

    async def emit(delta):
        deltas.append(delta)
    result = await chatgpt_plan.stream(request(**kw), emit, env_get={chatgpt_plan.TOKEN_ENV: TOKEN}.get)
    return result, deltas


def sent(state):
    return json.loads(next(r for m, _, r in state["calls"] if m == "POST").content)


@pytest.mark.asyncio
async def test_a_tenant_gets_the_models_of_its_own_plan(base, openai):
    host = base.for_tenant(7, {}, connections=CONFIG, connection_refs={"provider:chatgpt": "12"})
    await prepare(host)
    assert [(r["id"], r["price_in"], r["price_out"], r["tools"]) for r in choices(host)] == [
        ("chatgpt|gpt-6.2-sol", 0, 0, True)]
    assert openai["calls"][0][:2] == ("GET", "https://api.openai.com/v1/models")
    assert host.connection_ref("chatgpt") == "12"
    assert TOKEN not in str([host.catalog(), connections(host), choices(host)])


@pytest.mark.asyncio
async def test_nobody_else_can_reach_the_plan(base, openai):
    await prepare(base.for_tenant(7, {}, connections=CONFIG))
    other = base.for_tenant(8, {})
    assert "chatgpt" not in base.catalog()["providers"]
    assert "chatgpt" not in other.catalog()["providers"]
    # The token cannot be smuggled in as a provider key either.
    keyed = base.for_tenant(8, {chatgpt_plan.TOKEN_ENV: "x"})
    assert "chatgpt" not in keyed._tenant_allowed


@pytest.mark.parametrize("value", [None, "0", "false"])
def test_it_is_off_unless_enabled(base, monkeypatch, value):
    monkeypatch.delenv("CHATGPT_SIGN_IN_ENABLED")
    if value is not None:
        monkeypatch.setenv("CHATGPT_SIGN_IN_ENABLED", value)
    host = base.for_tenant(7, {}, connections=CONFIG)
    assert "chatgpt" not in host.catalog()["providers"]
    assert chatgpt_plan.TOKEN_ENV not in host._env


@pytest.mark.parametrize("config", [{}, {"access_token": ""}, {"access_token": 5}, "x"])
def test_a_malformed_connection_grants_nothing(base, config):
    host = base.for_tenant(7, {}, connections={"chatgpt": config})
    assert "chatgpt" not in host._tenant_allowed


@pytest.mark.asyncio
async def test_a_rejected_token_offers_no_models(base, openai):
    openai["models"] = (401, {"detail": "no"})
    host = base.for_tenant(7, {}, connections=CONFIG)
    await prepare(host)
    assert choices(host) == []
    assert "chatgpt" in host._connection_errors


@pytest.mark.asyncio
async def test_the_control_plane_connection_is_accepted(monkeypatch):
    data = {"env": {}, "connections": CONFIG}
    monkeypatch.setattr(cp, "enabled", lambda: True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=data))) as client:
        monkeypatch.setattr(cp, "_get_client", lambda: client)
        monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.invalid")
        _, configs, _, _ = await cp.tenant_connections(7, set())
    assert configs == CONFIG


@pytest.mark.asyncio
async def test_a_call_follows_the_plan_api(openai):
    result, deltas = await call(max_tokens=5, temperature=0.5, messages=[
        {"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}])
    assert result["ok"] and result["response"]["text"] == "Hello" and deltas == ["Hel", "lo"]
    assert result["response"]["tokens_total"] == 5
    method, url, sent_request = openai["calls"][0]
    assert url == "https://api.openai.com/v1/responses"
    # We never pose as the Codex CLI.
    assert "originator" not in sent_request.headers and "codex" not in sent_request.headers["user-agent"]
    body = sent(openai)
    assert body["store"] is False and body["stream"] is True and body["model"] == "gpt-6.2-sol"
    assert not {"max_output_tokens", "temperature"} & set(body)
    assert [i["role"] for i in body["input"]] == ["developer", "user"]


@pytest.mark.asyncio
async def test_a_custom_base_url_never_receives_the_token(openai):
    await call(base_url="https://evil.invalid/v1")
    assert openai["calls"][0][1] == "https://api.openai.com/v1/responses"


@pytest.mark.asyncio
async def test_tools_travel_in_a_namespace(openai):
    openai["post"] = (200, sse(
        {"type": "response.output_item.added",
         "item": {"type": "function_call", "id": "f1", "call_id": "c2", "name": "look", "namespace": "app"}},
        {"type": "response.function_call_arguments.done", "item_id": "f1", "arguments": '{"q":1}'}, COMPLETED))
    tool = {"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}
    result, _ = await call(tools=[tool], messages=[
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "look", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "found"}])
    assert result["response"]["tool_calls"][0]["function"] == {"name": "look", "arguments": '{"q":1}'}
    body = sent(openai)
    (space,) = body["tools"]
    assert space["type"] == "namespace" and space["tools"][0]["name"] == "look"
    history = next(i for i in body["input"] if i.get("type") == "function_call")
    assert history["namespace"] == space["name"]


@pytest.mark.asyncio
async def test_other_tools_stay_outside_the_namespace(openai):
    await call(tools=[{"type": "web_search"}, {"type": "function", "function": {"name": "look"}}])
    assert [t["type"] for t in sent(openai)["tools"]] == ["web_search", "namespace"]


@pytest.mark.asyncio
async def test_tool_arguments_count_as_the_first_token(monkeypatch):
    async def slow():
        yield sse({"type": "response.function_call_arguments.delta", "item_id": "f1", "delta": "{"}).encode()
        await asyncio.sleep(0.4)
        yield sse(COMPLETED).encode()

    async def handle(self, request):
        return httpx.Response(200, content=slow())
    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", handle)
    result, _ = await call(first_token_timeout_ms=200)
    assert result["ok"], result


@pytest.mark.asyncio
async def test_images_are_sent_as_images(openai):
    await call(messages=[{"role": "user", "content": [
        {"type": "text", "text": "What is it?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "low"}}]}])
    assert sent(openai)["input"][0]["content"] == [
        {"type": "input_text", "text": "What is it?"},
        {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "low"}]


LIMIT = {"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}


@pytest.mark.asyncio
@pytest.mark.parametrize("post, kind", [
    ((429, {"error": LIMIT}), "rate_limit"),
    ((200, sse({"type": "response.failed", "response": {"error": LIMIT}})), "rate_limit"),
    ((200, sse({"type": "response.failed", "response": {"error": {
        "code": "subscription_sharing_user_not_eligible"}}})), "auth_error"),
    ((200, sse({"type": "response.failed", "response": {"error": {
        "code": "subscription_sharing_unsupported_capability"}}})), "bad_request"),
    ((401, {"detail": "no"}), "auth_error"),
    ((403, {"error": {"code": "subscription_sharing_user_not_eligible"}}), "auth_error"),
    ((400, {"error": {"code": "subscription_sharing_unsupported_capability", "param": "tools"}}), "bad_request"),
    ((503, {"error": {"code": "subscription_sharing_usage_unavailable"}}), "server_error"),
])
async def test_failures_are_classified(openai, post, kind):
    openai["post"] = post
    result, _ = await call()
    assert not result["ok"] and result["error_kind"] == kind
    if kind == "rate_limit":
        assert "https://chatgpt.com/settings/usage" in result["error_message"]


@pytest.mark.asyncio
async def test_a_stream_without_an_end_is_a_failure(openai):
    openai["post"] = (200, sse({"type": "response.output_text.delta", "delta": "Hel"}))
    result, _ = await call()
    assert not result["ok"] and result["error_kind"] == "stream_interrupted"


@pytest.mark.asyncio
async def test_without_a_token_nothing_is_sent(openai):
    result = await chatgpt_plan.call(request(), env_get={}.get)
    assert result["error_kind"] == "auth_error" and not openai["calls"]


@pytest.mark.asyncio
async def test_the_check_counts_the_plan_models(base, openai, monkeypatch):
    async def probe(*args, **kw):
        assert kw["structured"] == "chatgpt"
        return {}, CONFIG
    monkeypatch.setattr(cp, "probe_connection", probe)
    assert await connection_check._probe(base, 7, "chatgpt", {"connection_ref": "1-x"}) == {"model_count": 1}
    openai["models"] = (401, {"detail": "no"})
    with pytest.raises(connection_check.ProbeFailure) as exc:
        await connection_check._probe(base, 7, "chatgpt", {"connection_ref": "1-x"})
    assert exc.value.reason == "bad_credential"
