"""
Unit tests for streaming.py: the stream variants of both backends, the SSE
chunk encoders, and the dispatcher. No network — upstreams are faked.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streaming  # noqa: E402


# ---- fakes ------------------------------------------------------------------

class FakeStreamResponse:
    def __init__(self, status_code, lines=None, body=b"", headers=None):
        self.status_code = status_code
        self._lines = lines or []
        self._body = body
        self.headers = headers or {}

    async def aiter_lines(self):
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            yield line

    async def aread(self):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class SlowFirstLineStreamResponse(FakeStreamResponse):
    def __init__(self, delay, lines):
        super().__init__(200, lines=lines)
        self.delay = delay

    async def aiter_lines(self):
        await asyncio.sleep(self.delay)
        for line in self._lines:
            yield line


class SlowOpenStreamResponse(FakeStreamResponse):
    def __init__(self, delay, lines):
        super().__init__(200, lines=lines)
        self.delay = delay

    async def __aenter__(self):
        await asyncio.sleep(self.delay)
        return self


class FakeStreamClient:
    def __init__(self, response):
        self._response = response
        self.requests = []

    def stream(self, method, url, json=None, headers=None, timeout=None):
        self.requests.append({"method": method, "url": url, "json": json})
        return self._response


def _collect(coro):
    return asyncio.run(coro)


OPENAI_REQ = {
    "provider_id": "openrouter",
    "served_model_id": "openai/gpt-5.5",
    "base_url": "https://openrouter.ai/api/v1",
    "auth": {"kind": "none"},
    "messages": [{"role": "user", "content": "hi"}],
}


def _openai_lines(*texts, finish="stop", usage=True):
    lines = []
    for t in texts:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": t}}]}))
    final = {"choices": [{"delta": {}, "finish_reason": finish}]}
    if usage:
        final["usage"] = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    lines.append("data: " + json.dumps(final))
    lines.append("data: [DONE]")
    return lines


# ---- openai-compatible stream backend ----------------------------------------

def test_stream_openai_compatible_emits_deltas_and_aggregates():
    deltas = []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(FakeStreamResponse(200, lines=_openai_lines("he", "llo")))
    resp = _collect(streaming.stream_openai_compatible(OPENAI_REQ, emit, client=client))
    assert deltas == ["he", "llo"]
    assert resp["ok"] is True
    assert resp["response"]["text"] == "hello"
    assert resp["response"]["finish_reason"] == "stop"
    assert resp["response"]["tokens_total"] == 5
    assert client.requests[0]["json"]["stream"] is True


def test_stream_openai_compatible_pre_delta_error_no_emit():
    deltas = []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(FakeStreamResponse(
        402, body=b'{"error": {"code": "insufficient_deposits"}}'))
    resp = _collect(streaming.stream_openai_compatible(
        OPENAI_REQ, emit, client=client,
        provider_rules={"openrouter": {"error_map": {"insufficient_deposits": "payment_required"}}}))
    assert deltas == []
    assert resp["ok"] is False
    assert resp["error_kind"] == "payment_required"
    assert resp["http_status"] == 402


def test_stream_openai_compatible_mid_stream_failure_after_commit():
    deltas = []

    async def emit(d):
        deltas.append(d)

    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": "par"}}]}),
             RuntimeError("connection reset")]
    client = FakeStreamClient(FakeStreamResponse(200, lines=lines))
    resp = _collect(streaming.stream_openai_compatible(OPENAI_REQ, emit, client=client))
    assert deltas == ["par"]
    assert resp["ok"] is False
    assert resp["error_kind"] == "stream_interrupted"
    assert "par" in resp["error_message"]


def test_stream_openai_compatible_uses_wire_model_id():
    async def emit(d):
        pass

    req = dict(OPENAI_REQ, offer={"wire_model_id": "qwen3-235b-instruct"})
    client = FakeStreamClient(FakeStreamResponse(200, lines=_openai_lines("x")))
    _collect(streaming.stream_openai_compatible(req, emit, client=client))
    assert client.requests[0]["json"]["model"] == "qwen3-235b-instruct"


def test_stream_openai_compatible_first_token_timeout_before_delta():
    deltas = []

    async def emit(d):
        deltas.append(d)

    req = dict(OPENAI_REQ, first_token_timeout_ms=10)
    client = FakeStreamClient(SlowFirstLineStreamResponse(
        0.05, _openai_lines("late")))
    resp = _collect(streaming.stream_openai_compatible(req, emit, client=client))
    assert deltas == []
    assert resp["ok"] is False
    assert resp["error_kind"] == "timeout"
    assert "first token timed out" in resp["error_message"]


def test_stream_openai_compatible_first_token_timeout_opening_stream():
    deltas = []

    async def emit(d):
        deltas.append(d)

    req = dict(OPENAI_REQ, first_token_timeout_ms=10)
    client = FakeStreamClient(SlowOpenStreamResponse(
        0.05, _openai_lines("late")))
    resp = _collect(streaming.stream_openai_compatible(req, emit, client=client))
    assert deltas == []
    assert resp["ok"] is False
    assert resp["error_kind"] == "timeout"
    assert "first token timed out" in resp["error_message"]


# ---- codex stream backend -----------------------------------------------------

CODEX_LINES = [
    "data: " + json.dumps({"type": "response.output_text.delta", "delta": "wor"}),
    "data: " + json.dumps({"type": "response.output_text.delta", "delta": "ld"}),
    "data: " + json.dumps({"type": "response.completed", "response": {
        "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6}}}),
]


class FakeCodexAuth:
    def access_token(self):
        return "tok"

    def account_id(self):
        return "acct"


def test_stream_codex_emits_output_text_deltas():
    deltas, signals = [], []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(FakeStreamResponse(200, lines=CODEX_LINES,
                                                  headers={"x-codex-primary-used-percent": "12"}))
    resp = _collect(streaming.stream_codex(
        {"served_model_id": "gpt-5.5", "messages": [{"role": "user", "content": "hi"}]},
        emit, auth=FakeCodexAuth(), client=client, observe=lambda s: signals.append(s)))
    assert deltas == ["wor", "ld"]
    assert resp["ok"] is True
    assert resp["response"]["text"] == "world"
    assert resp["response"]["tokens_total"] == 6
    assert signals and signals[0]["headers"].get("x-codex-primary-used-percent") == "12"


@pytest.mark.parametrize("status,expected", [(429, "rate_limit"), (402, "payment_required")])
def test_stream_codex_pre_delta_error_no_emit(status, expected):
    deltas = []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(FakeStreamResponse(status))
    resp = _collect(streaming.stream_codex(
        {"served_model_id": "gpt-5.5", "messages": []},
        emit, auth=FakeCodexAuth(), client=client))
    assert deltas == []
    assert resp["error_kind"] == expected


def test_stream_codex_first_token_timeout_opening_stream():
    deltas = []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(SlowOpenStreamResponse(0.05, CODEX_LINES))
    resp = _collect(streaming.stream_codex(
        {"served_model_id": "gpt-5.5", "messages": [],
         "first_token_timeout_ms": 10},
        emit, auth=FakeCodexAuth(), client=client))
    assert deltas == []
    assert resp["ok"] is False
    assert resp["error_kind"] == "timeout"
    assert "first token timed out" in resp["error_message"]


def test_stream_codex_first_token_timeout_before_delta():
    deltas = []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(SlowFirstLineStreamResponse(0.05, CODEX_LINES))
    resp = _collect(streaming.stream_codex(
        {"served_model_id": "gpt-5.5", "messages": [],
         "first_token_timeout_ms": 10},
        emit, auth=FakeCodexAuth(), client=client))
    assert deltas == []
    assert resp["ok"] is False
    assert resp["error_kind"] == "timeout"
    assert "first token timed out" in resp["error_message"]


# ---- SSE chunk encoding -------------------------------------------------------

def test_sse_chunk_encoding():
    role = streaming.encode_role_chunk("id1", "m")
    text = streaming.encode_text_chunk("id1", "m", "hi")
    final = streaming.encode_final_chunk("id1", "m", "stop", None,
                                          {"prompt_tokens": 1}, {"provider": "openai"})
    for ev in (role, text, final):
        assert ev.startswith("data: ") and ev.endswith("\n\n")
        payload = json.loads(ev[len("data: "):])
        assert payload["object"] == "chat.completion.chunk"
        assert payload["id"] == "id1"
    assert json.loads(text[6:])["choices"][0]["delta"]["content"] == "hi"
    fin = json.loads(final[6:])
    assert fin["choices"][0]["finish_reason"] == "stop"
    assert fin["usage"]["prompt_tokens"] == 1
    assert fin["x_router"]["provider"] == "openai"
    assert streaming.DONE_EVENT == "data: [DONE]\n\n"


# ---- dispatcher ----------------------------------------------------------------

def test_streaming_dispatcher_routes_by_api_kind():
    async def default(request, emit):
        return {"ok": True, "via": "default"}

    async def codex(request, emit):
        return {"ok": True, "via": "codex"}

    dispatch = streaming.make_streaming_dispatcher(default, {"openai_codex": codex})

    async def emit(d):
        pass

    assert _collect(dispatch({"api_kind": "openai_codex"}, emit))["via"] == "codex"
    assert _collect(dispatch({"api_kind": "openai_compatible"}, emit))["via"] == "default"


def test_stream_unsupported_api_kind_returns_pre_delta_error():
    deltas = []

    async def emit(d):
        deltas.append(d)

    resp = _collect(streaming.stream_unsupported_api_kind({"api_kind": "anthropic"}, emit))
    assert deltas == []
    assert resp["ok"] is False
    assert resp["error_kind"] == "bad_request"
    assert "anthropic" in resp["error_message"]


# ---- streams that do not finish cleanly ---------------------------------------

def _run_stream(lines):
    deltas = []

    async def emit(d):
        deltas.append(d)

    client = FakeStreamClient(FakeStreamResponse(200, lines=lines))
    return _collect(streaming.stream_openai_compatible(OPENAI_REQ, emit, client=client)), deltas, client


def test_stream_asks_the_provider_for_usage():
    _, _, client = _run_stream(_openai_lines("hi"))
    assert client.requests[0]["json"]["stream_options"] == {"include_usage": True}


def test_stream_closed_without_a_finish_reason_is_interrupted():
    lines = [line for line in _openai_lines("par", "tial", finish=None, usage=False)]
    resp, deltas, _ = _run_stream(lines)
    assert deltas == ["par", "tial"]
    assert (resp["ok"], resp["error_kind"]) == (False, "stream_interrupted")
    assert "finish reason" in resp["error_message"]


def test_stream_that_ends_empty_without_a_finish_reason_falls_through():
    resp, deltas, _ = _run_stream(["data: [DONE]"])
    assert deltas == []
    assert (resp["ok"], resp["error_kind"]) == (False, "bad_response")


def test_error_inside_the_stream_after_output_is_interrupted():
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": "par"}}]}),
             "data: " + json.dumps({"error": {"message": "upstream went away", "code": 502}}),
             "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
             "data: [DONE]"]
    resp, deltas, _ = _run_stream(lines)
    assert deltas == ["par"]
    assert (resp["ok"], resp["error_kind"]) == (False, "stream_interrupted")
    assert "upstream went away" in resp["error_message"]


@pytest.mark.parametrize("error,kind", [
    ({"message": "slow down", "code": 429}, "rate_limit"),
    ({"message": "boom", "code": "502"}, "server_error"),
    ({"message": "boom"}, "server_error"),
])
def test_error_inside_the_stream_before_output_is_classified(error, kind):
    resp, deltas, _ = _run_stream(["data: " + json.dumps({"error": error}), "data: [DONE]"])
    assert deltas == []
    assert (resp["ok"], resp["error_kind"]) == (False, kind)


CHOICE_ERRORS = [
    {"choices": [{"delta": {}, "finish_reason": "error", "error": {"message": "overloaded", "code": 529}}]},
    {"choices": [{"delta": {}, "finish_reason": "error"}]},
    {"choices": [{"delta": {}, "error": {"message": "overloaded"}}]},
]


@pytest.mark.parametrize("final", CHOICE_ERRORS)
def test_error_in_a_choice_after_output_is_interrupted(final):
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": "par"}}]}),
             "data: " + json.dumps(final), "data: [DONE]"]
    resp, deltas, _ = _run_stream(lines)
    assert deltas == ["par"]
    assert (resp["ok"], resp["error_kind"]) == (False, "stream_interrupted")


def test_error_in_a_choice_before_output_is_a_provider_error():
    resp, deltas, _ = _run_stream(["data: " + json.dumps(CHOICE_ERRORS[0]), "data: [DONE]"])
    assert deltas == []
    assert (resp["ok"], resp["error_kind"]) == (False, "server_error")


def test_an_interrupted_stream_counts_against_the_provider():
    from llm_router_host import LLMRouterHost

    config = ROOT / "tests/fixtures/saas.lua"
    outcomes = {}

    async def run(final):
        host = LLMRouterHost(ROOT / "core/router.lua", config, env={"OPENAI_API_KEY": "test"})
        host.init()
        lines = ["data: " + json.dumps({"choices": [{"delta": {"content": "par"}}]})]
        if final:
            lines += ["data: " + json.dumps(final), "data: [DONE]"]
        else:
            lines += ["data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}), "data: [DONE]"]

        async def provider(request, emit):
            client = FakeStreamClient(FakeStreamResponse(200, lines=lines))
            return await streaming.stream_openai_compatible(
                {**request, "auth": {"kind": "none"}}, emit, client=client)

        async def unary(request):
            return await provider(request, _noop)
        host.set_async_call_hook(unary)
        from saas_routes import compile_intent
        result = await host.execute_async({"policy_ir": compile_intent({"targets": ["openai|primary"]}),
                                           "messages": [{"role": "user", "content": "hi"}]})
        state = host.dump_state()
        outcomes[bool(final)] = (result["ok"], state)

    async def _noop(_):
        pass

    asyncio.run(run(None))
    asyncio.run(run(CHOICE_ERRORS[0]))
    breakers = {k: v[1].get("circuit_breakers", {}).get("openai", {}).get("consecutive_failures", 0)
                for k, v in outcomes.items()}
    assert breakers == {False: 0, True: 1}
    assert outcomes[False][0] is True and outcomes[True][0] is False
