"""Image parts through the native Bedrock, Anthropic and Gemini adapters.

An `image_url` part must reach the provider as its native image block, or the
attempt must fail with a classified error (`bad_request`, which falls to the
next candidate) before any provider call. It is never dropped silently.
No network: clients are faked.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from provider_adapters.anthropic import make_anthropic_async_call_provider  # noqa: E402
from provider_adapters.anthropic import stream_anthropic  # noqa: E402
from provider_adapters.bedrock import make_bedrock_async_call_provider  # noqa: E402
from provider_adapters.bedrock import stream_bedrock  # noqa: E402
from provider_adapters.google import make_google_async_call_provider  # noqa: E402
from provider_adapters.google import stream_google  # noqa: E402
from tests.test_native_providers import (  # noqa: E402
    FakeBedrockClient, FakeClient, FakeResponse, FakeStreamClient,
    FakeStreamResponse, _sse,
)

PNG = b"\x89PNG\r\n\x1a\n-fake-png-bytes"
PNG_B64 = base64.b64encode(PNG).decode()
PNG_URL = f"data:image/png;base64,{PNG_B64}"
REMOTE = "https://example.com/cat.png"

ANTHROPIC_OK = {"content": [{"type": "text", "text": "a cat"}],
                "usage": {"input_tokens": 1, "output_tokens": 1}}
GOOGLE_OK = {"candidates": [{"content": {"parts": [{"text": "a cat"}]},
                             "finishReason": "STOP"}]}
BEDROCK_OK = {"output": {"message": {"role": "assistant",
                                     "content": [{"text": "a cat"}]}},
              "stopReason": "end_turn", "usage": {}}


def _msgs(*parts):
    return [{"role": "user", "content": list(parts)}]


def _img(url):
    return {"type": "image_url", "image_url": {"url": url}}


def _text(t):
    return {"type": "text", "text": t}


def _anthropic(client, **kw):
    return make_anthropic_async_call_provider(
        env_get={"ANTHROPIC_API_KEY": "k"}.get, client=client)


def _google(client):
    return make_google_async_call_provider(
        env_get={"GEMINI_API_KEY": "k"}.get, client=client)


def _bedrock(client):
    return make_bedrock_async_call_provider(
        env_get={"AWS_REGION": "us-east-1"}.get, client=client)


def _req(api_kind, messages, **extra):
    return {"provider_id": api_kind, "api_kind": api_kind,
            "served_model_id": "m", "messages": messages, **extra}


def _assert_rejected(result, reason):
    assert result["ok"] is False
    assert result["error_kind"] == "bad_request"
    assert reason in result["error_message"]


# ---- data URL -> native block --------------------------------------------

@pytest.mark.asyncio
async def test_anthropic_data_url_becomes_image_block_in_order():
    client = FakeClient(FakeResponse(200, ANTHROPIC_OK))
    r = await _anthropic(client)(_req("anthropic", _msgs(
        _text("before"), _img(PNG_URL), _text("after"))))
    assert r["ok"] is True
    content = client.requests[0]["json"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "before"}
    assert content[1] == {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": PNG_B64}}
    assert content[2]["type"] == "text" and content[2]["text"] == "after"


@pytest.mark.asyncio
async def test_google_data_url_becomes_inline_data_in_order():
    client = FakeClient(FakeResponse(200, GOOGLE_OK))
    r = await _google(client)(_req("google", _msgs(
        _text("before"), _img(PNG_URL), _text("after"))))
    assert r["ok"] is True
    assert client.requests[0]["json"]["contents"] == [{"role": "user", "parts": [
        {"text": "before"},
        {"inline_data": {"mime_type": "image/png", "data": PNG_B64}},
        {"text": "after"},
    ]}]


@pytest.mark.asyncio
async def test_bedrock_data_url_becomes_image_block_in_order():
    client = FakeBedrockClient(BEDROCK_OK)
    r = await _bedrock(client)(_req("bedrock", _msgs(
        _text("before"), _img(PNG_URL), _text("after"))))
    assert r["ok"] is True
    assert client.requests[0]["messages"] == [{"role": "user", "content": [
        {"text": "before"},
        {"image": {"format": "png", "source": {"bytes": PNG}}},
        {"text": "after"},
    ]}]


@pytest.mark.asyncio
@pytest.mark.parametrize("mime,fmt", [("jpeg", "jpeg"), ("gif", "gif"), ("webp", "webp")])
async def test_bedrock_other_supported_formats(mime, fmt):
    client = FakeBedrockClient(BEDROCK_OK)
    url = f"data:image/{mime};base64,{PNG_B64}"
    r = await _bedrock(client)(_req("bedrock", _msgs(_img(url))))
    assert r["ok"] is True
    assert client.requests[0]["messages"][0]["content"] == [
        {"image": {"format": fmt, "source": {"bytes": PNG}}}]


@pytest.mark.asyncio
async def test_image_url_as_plain_string_is_accepted():
    client = FakeClient(FakeResponse(200, GOOGLE_OK))
    part = {"type": "image_url", "image_url": PNG_URL}
    r = await _google(client)(_req("google", _msgs(part)))
    assert r["ok"] is True
    assert client.requests[0]["json"]["contents"][0]["parts"] == [
        {"inline_data": {"mime_type": "image/png", "data": PNG_B64}}]


# ---- streaming paths take the same translation ---------------------------

@pytest.mark.asyncio
async def test_streaming_paths_send_images_too():
    lines = [_sse({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": "a cat"}})]
    sclient = FakeStreamClient(FakeStreamResponse(200, lines=lines))
    await stream_anthropic(_req("anthropic", _msgs(_img(PNG_URL))),
                           _noop, env_get={"ANTHROPIC_API_KEY": "k"}.get,
                           client=sclient)
    assert sclient.requests[0]["json"]["messages"][0]["content"][0]["type"] == "image"

    gl = [_sse({"candidates": [{"content": {"parts": [{"text": "x"}]}}]})]
    gclient = FakeStreamClient(FakeStreamResponse(200, lines=gl))
    await stream_google(_req("google", _msgs(_img(PNG_URL))), _noop,
                        env_get={"GEMINI_API_KEY": "k"}.get, client=gclient)
    assert "inline_data" in gclient.requests[0]["json"]["contents"][0]["parts"][0]

    bclient = FakeBedrockClient({"stream": [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "x"}}}]})
    await stream_bedrock(_req("bedrock", _msgs(_img(PNG_URL))), _noop,
                         env_get={"AWS_REGION": "us-east-1"}.get, client=bclient)
    assert "image" in bclient.requests[0]["messages"][0]["content"][0]


async def _noop(_delta):
    return None


# ---- remote URLs ---------------------------------------------------------

@pytest.mark.asyncio
async def test_anthropic_remote_url_is_sent_as_url_source():
    client = FakeClient(FakeResponse(200, ANTHROPIC_OK))
    r = await _anthropic(client)(_req("anthropic", _msgs(
        _text("look"), _img(REMOTE))))
    assert r["ok"] is True
    content = client.requests[0]["json"]["messages"][0]["content"]
    assert client.requests[0]["json"]["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        # the rolling cache breakpoint lands on the last block, the image
        {"type": "image", "source": {"type": "url", "url": REMOTE},
         "cache_control": {"type": "ephemeral"}},
    ]}]


@pytest.mark.asyncio
async def test_google_remote_url_fails_without_provider_call():
    client = FakeClient(FakeResponse(200, GOOGLE_OK))
    r = await _google(client)(_req("google", _msgs(_text("look"), _img(REMOTE))))
    _assert_rejected(r, "image_url_not_supported")
    assert client.requests == []


@pytest.mark.asyncio
async def test_bedrock_remote_url_fails_without_provider_call():
    client = FakeBedrockClient(BEDROCK_OK)
    r = await _bedrock(client)(_req("bedrock", _msgs(_text("look"), _img(REMOTE))))
    _assert_rejected(r, "image_url_not_supported")
    assert client.requests == []


@pytest.mark.asyncio
async def test_remote_url_fails_on_streaming_path_too():
    gclient = FakeStreamClient(FakeStreamResponse(200, lines=[]))
    r = await stream_google(_req("google", _msgs(_img(REMOTE))), _noop,
                            env_get={"GEMINI_API_KEY": "k"}.get, client=gclient)
    _assert_rejected(r, "image_url_not_supported")
    assert gclient.requests == []
    bclient = FakeBedrockClient({"stream": []})
    r = await stream_bedrock(_req("bedrock", _msgs(_img(REMOTE))), _noop,
                             env_get={"AWS_REGION": "us-east-1"}.get, client=bclient)
    _assert_rejected(r, "image_url_not_supported")
    assert bclient.requests == []


# ---- unsupported media type / invalid data URL ---------------------------

BAD_URLS = [
    ("data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=", "unsupported_image_media_type"),
    ("data:image/tiff;base64," + PNG_B64, "unsupported_image_media_type"),
    ("data:application/pdf;base64," + PNG_B64, "unsupported_image_media_type"),
    ("data:image/png;base64,@@not-base64@@", "invalid_image_data_url"),
    ("data:image/png;base64,", "invalid_image_data_url"),
    ("data:image/png,rawbytes", "invalid_image_data_url"),
    ("", "invalid_image_data_url"),
    ("file:///etc/passwd", "image_url_not_supported"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("url,reason", BAD_URLS)
@pytest.mark.parametrize("kind", ["anthropic", "google", "bedrock"])
async def test_bad_image_urls_fail_the_attempt(kind, url, reason):
    if kind == "bedrock":
        client = FakeBedrockClient(BEDROCK_OK)
        call = _bedrock(client)
    elif kind == "google":
        client = FakeClient(FakeResponse(200, GOOGLE_OK))
        call = _google(client)
    else:
        client = FakeClient(FakeResponse(200, ANTHROPIC_OK))
        call = _anthropic(client)
    r = await call(_req(kind, _msgs(_text("look"), _img(url))))
    _assert_rejected(r, reason)
    assert client.requests == []


MALFORMED_HEADERS = [
    f"data:image/png;base64;garbage,{PNG_B64}",
    f"data:image/png;base64;base64,{PNG_B64}",
    f"data:image/png;base64;charset=utf-8,{PNG_B64}",
    f"data:image/png;garbage;base64,{PNG_B64}",
    f"data:;base64,{PNG_B64}",
]


def _fresh(kind):
    if kind == "bedrock":
        client = FakeBedrockClient(BEDROCK_OK)
        return client, _bedrock(client)
    if kind == "google":
        client = FakeClient(FakeResponse(200, GOOGLE_OK))
        return client, _google(client)
    client = FakeClient(FakeResponse(200, ANTHROPIC_OK))
    return client, _anthropic(client)


@pytest.mark.asyncio
@pytest.mark.parametrize("url", MALFORMED_HEADERS[:4])
@pytest.mark.parametrize("kind", ["anthropic", "google", "bedrock"])
async def test_malformed_data_url_headers_are_rejected(kind, url):
    client, call = _fresh(kind)
    r = await call(_req(kind, _msgs(_text("look"), _img(url))))
    _assert_rejected(r, "invalid_image_data_url")
    assert client.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["anthropic", "google", "bedrock"])
async def test_data_url_without_media_type_is_rejected(kind):
    client, call = _fresh(kind)
    r = await call(_req(kind, _msgs(_img(MALFORMED_HEADERS[4]))))
    assert r["ok"] is False and r["error_kind"] == "bad_request"
    assert client.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("header", [
    "image/png;=bad;base64", "image/png;bad name=x;base64", "image/png;a=;base64",
    "image/png;a=b c;base64", "image/png;a==b;base64"])
@pytest.mark.parametrize("kind", ["anthropic", "google", "bedrock"])
async def test_malformed_data_url_parameters_are_rejected(kind, header):
    client, call = _fresh(kind)
    r = await call(_req(kind, _msgs(_text("look"), _img(f"data:{header},{PNG_B64}"))))
    _assert_rejected(r, "invalid_image_data_url")
    assert client.requests == []


@pytest.mark.asyncio
async def test_input_text_is_kept_in_order_with_input_image():
    msgs = _msgs({"type": "input_text", "text": "describe this"},
                 {"type": "input_image", "image_url": PNG_URL},
                 {"type": "input_text", "text": "in one word"})
    gc, call = _fresh("google")
    await call(_req("google", msgs))
    assert gc.requests[0]["json"]["contents"] == [{"role": "user", "parts": [
        {"text": "describe this"},
        {"inline_data": {"mime_type": "image/png", "data": PNG_B64}},
        {"text": "in one word"}]}]
    bc, call = _fresh("bedrock")
    await call(_req("bedrock", msgs))
    assert bc.requests[0]["messages"] == [{"role": "user", "content": [
        {"text": "describe this"},
        {"image": {"format": "png", "source": {"bytes": PNG}}},
        {"text": "in one word"}]}]
    ac, call = _fresh("anthropic")
    await call(_req("anthropic", msgs))
    assert ac.requests[0]["json"]["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "describe this"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": PNG_B64}},
        {"type": "text", "text": "in one word",
         "cache_control": {"type": "ephemeral"}}]}]


@pytest.mark.asyncio
async def test_data_url_with_a_parameter_before_base64_is_accepted():
    client, call = _fresh("google")
    url = f"data:image/png;name=a.png;base64,{PNG_B64}"
    r = await call(_req("google", _msgs(_img(url))))
    assert r["ok"] is True


@pytest.mark.asyncio
async def test_input_image_parts_are_translated_like_image_url():
    part = {"type": "input_image", "image_url": PNG_URL}
    msgs = _msgs(_text("before"), part)
    gc, call = _fresh("google")
    await call(_req("google", msgs))
    assert gc.requests[0]["json"]["contents"] == [{"role": "user", "parts": [
        {"text": "before"},
        {"inline_data": {"mime_type": "image/png", "data": PNG_B64}}]}]
    bc, call = _fresh("bedrock")
    await call(_req("bedrock", msgs))
    assert bc.requests[0]["messages"] == [{"role": "user", "content": [
        {"text": "before"},
        {"image": {"format": "png", "source": {"bytes": PNG}}}]}]
    ac, call = _fresh("anthropic")
    await call(_req("anthropic", msgs))
    assert ac.requests[0]["json"]["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "before"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": PNG_B64},
         "cache_control": {"type": "ephemeral"}}]}]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["anthropic", "google", "bedrock"])
async def test_input_image_with_bad_data_fails_as_image_url_does(kind):
    client, call = _fresh(kind)
    bad = {"type": "input_image", "image_url": "data:image/tiff;base64," + PNG_B64}
    r = await call(_req(kind, _msgs(_text("x"), bad)))
    _assert_rejected(r, "unsupported_image_media_type")
    assert client.requests == []


@pytest.mark.asyncio
async def test_image_in_a_non_user_message_is_not_dropped():
    msgs = [{"role": "assistant", "content": [_text("x"), _img(PNG_URL)]},
            {"role": "user", "content": "hi"}]
    client = FakeClient(FakeResponse(200, GOOGLE_OK))
    r = await _google(client)(_req("google", msgs))
    assert r["ok"] is False and r["error_kind"] == "bad_request"
    assert client.requests == []


# ---- regression: text-only bodies are unchanged --------------------------

TEXT_ONLY = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": [_text("hi "), _text("there")]},
    {"role": "assistant", "content": "ok"},
    {"role": "user", "content": "again"},
]


@pytest.mark.asyncio
async def test_text_only_bodies_are_unchanged():
    ac = FakeClient(FakeResponse(200, ANTHROPIC_OK))
    await _anthropic(ac)(_req("anthropic", TEXT_ONLY))
    assert ac.requests[0]["json"] == {
        "model": "m",
        "max_tokens": 4096,
        "system": [{"type": "text", "text": "Be terse.",
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "hi there"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "again",
                                          "cache_control": {"type": "ephemeral"}}]},
        ],
    }

    gc = FakeClient(FakeResponse(200, GOOGLE_OK))
    await _google(gc)(_req("google", TEXT_ONLY))
    assert gc.requests[0]["json"] == {
        "contents": [
            {"role": "user", "parts": [{"text": "hi there"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "again"}]},
        ],
        "systemInstruction": {"parts": [{"text": "Be terse."}]},
    }

    bc = FakeBedrockClient(BEDROCK_OK)
    await _bedrock(bc)(_req("bedrock", TEXT_ONLY))
    assert bc.requests[0] == {
        "modelId": "m",
        "system": [{"text": "Be terse."}],
        "messages": [
            {"role": "user", "content": [{"text": "hi there"}]},
            {"role": "assistant", "content": [{"text": "ok"}]},
            {"role": "user", "content": [{"text": "again"}]},
        ],
    }
