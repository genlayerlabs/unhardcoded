"""A tenant's own ChatGPT plan, through OpenAI's Sign in with ChatGPT.

The control plane signs the user in and sends a short-lived access token; the
provider exists only in that request's catalog. Off by default, as OpenAI's terms
restrict it: https://openai.com/policies/sign-in-with-chatgpt-terms/. The wire
rules: https://developers.openai.com/siwc/token-sharing-open-source.
"""
import json
import os

import httpx

import byo_http
from codex_backend import aggregate_codex_sse, build_codex_body
from provider_adapters.common import (ImageError, content_blocks, drive_http_sse, err, has_image, ignore_delta,
                                      image_error, reject_images)

PROVIDER = "chatgpt"
BASE_URL = "https://api.openai.com/v1"
TOKEN_ENV = "CHATGPT_ACCESS_TOKEN"
USAGE_URL = "https://chatgpt.com/settings/usage"
LIMIT_CODE = "subscription_sharing_usage_limit_exceeded"
# Codes that also arrive inside a stream, where no HTTP status classifies them.
ERROR_KINDS = {
    LIMIT_CODE: "rate_limit",
    "subscription_sharing_user_not_eligible": "auth_error",
    "subscription_sharing_invalid_user": "auth_error",
    "subscription_sharing_unsupported_capability": "bad_request",
}
NAMESPACE = "app"
MAX_LISTING = 4 * 1024 * 1024
DEFAULT_CONTEXT = 128000
TERMINAL = {"response.completed", "response.incomplete", "response.failed", "error"}


def enabled():
    return os.getenv("CHATGPT_SIGN_IN_ENABLED") == "1"


def configure(catalog, env, connections):
    config = connections.get(PROVIDER)
    token = config.get("access_token") if isinstance(config, dict) else None
    if not enabled() or not isinstance(token, str) or not token.strip() or PROVIDER in catalog["providers"]:
        return set()
    env[TOKEN_ENV] = token
    # The engine knows the Responses API as `openai_codex`; `is_plan` tells the two apart.
    catalog["providers"][PROVIDER] = dict(discovery="marketplace", discovery_id=PROVIDER, tier="partner",
                                          api_kind="openai_codex", base_url=BASE_URL, auth_env=TOKEN_ENV,
                                          market_price_cap=dict(input=1000, output=1000))
    return {PROVIDER}


def is_plan(request):
    return request.get("provider_id") == PROVIDER and request.get("auth_env") == TOKEN_ENV


async def discover(env):
    async with byo_http.buyer_client() as client:
        async with client.stream("GET", BASE_URL + "/models",
                                 headers={"Authorization": "Bearer " + env[TOKEN_ENV]}) as response:
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                body.extend(chunk)
                if len(body) > MAX_LISTING:
                    raise ValueError("The model listing is too large")
    rows = json.loads(body)["models"]
    offers = []
    for row in rows:
        slug = row.get("slug") if isinstance(row, dict) and row.get("visibility") == "list" else None
        if not isinstance(slug, str) or not 0 < len(slug) <= 200 or not slug.isprintable() or "|" in slug:
            continue
        context = row.get("context_window")
        offers.append(dict(
            model_family=slug, wire_model_id=slug, protocol="chat", seller_endpoint=BASE_URL,
            capabilities={"context": context if type(context) is int and context > 0 else DEFAULT_CONTEXT,
                          "supports_tools": True},
            price_in_usd_per_mtok=0, price_out_usd_per_mtok=0))
    return offers


async def prepare(host):
    return {PROVIDER: await discover(host._env)}, None


def build_body(request):
    messages = []
    for message in request.get("messages") or []:
        role, content = message.get("role"), message.get("content")
        if role != "user":
            reject_images(content, role)
        messages.append({**message, "role": "developer"} if role == "system" else message)
    body = build_codex_body({**request, "messages": messages})
    # Every user message is exactly 1 input item, in order.
    items = [item for item in body["input"] if item.get("role") == "user"]
    for item, message in zip(items, (m for m in messages if (m.get("role") or "user") == "user"), strict=True):
        if has_image(message.get("content")):
            item["content"] = _parts(message["content"])
    for item in body["input"]:
        if item.get("type") == "function_call":
            item["namespace"] = NAMESPACE
    if body.get("tools"):
        functions = [tool for tool in body["tools"] if tool.get("type") == "function"]
        body["tools"] = [tool for tool in body["tools"] if tool.get("type") != "function"]
        if functions:
            body["tools"].append({"type": "namespace", "name": NAMESPACE,
                                  "description": "Tools of the calling application.", "tools": functions})
    return body


def _parts(content):
    images = iter([p for p in content if isinstance(p, dict) and p.get("type") in ("image_url", "input_image")])
    out = []
    for block in content_blocks(content, allow_remote_url=True):
        if "text" in block:
            out.append({"type": "input_text", "text": block["text"]})
            continue
        source = next(images)
        value = source.get("image_url")
        detail = value.get("detail") if isinstance(value, dict) else source.get("detail")
        url = block.get("url") or f"data:{block['media_type']};base64,{block['data']}"
        out.append({"type": "input_image", "image_url": url, **({"detail": detail} if detail else {})})
    return out


async def stream(request, emit, *, env_get, timeout_s=120.0):
    token = env_get(TOKEN_ENV)
    if not token:
        return err("auth_error", 0, 0, "sign in with ChatGPT again")
    try:
        body = build_body(request)
    except ImageError as exc:
        return image_error(exc)
    lines, ended = [], False

    async def on_event(event, acc):
        nonlocal ended
        lines.append("data: " + json.dumps(event))
        ended = ended or event.get("type") in TERMINAL
        if event.get("type") in ("response.output_text.delta", "response.reasoning_summary_text.delta",
                                 "response.function_call_arguments.delta"):
            acc.saw_output = True
        if event.get("type") == "response.output_text.delta" and event.get("delta"):
            acc.text_parts.append(event["delta"])
            await emit(event["delta"])
            acc.emitted = True

    timeout = (request.get("timeout_ms") or int(timeout_s * 1000)) / 1000.0
    async with byo_http.buyer_client() as client:
        # The token only ever goes to OpenAI: a request's base_url is not trusted here.
        acc, failure = await drive_http_sse(
            client=client, url=BASE_URL + "/responses", body=body, timeout=httpx.Timeout(timeout),
            headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream", "User-Agent": "unhardcoded"},
            request=request, on_event=on_event)
    if failure is None:
        if not ended:
            return err("stream_interrupted", acc.status, acc.latency(), "the response ended early")
        failure = aggregate_codex_sse(lines, acc.latency())
        if failure["ok"]:
            return failure
    for code, kind in ERROR_KINDS.items():
        if code in failure["error_message"]:
            failure = {**failure, "error_kind": kind}
            if code == LIMIT_CODE:
                failure["error_message"] = f"ChatGPT plan limit reached. Manage usage: {USAGE_URL}"
    return failure


async def call(request, *, env_get, timeout_s=120.0):
    return await stream(request, ignore_delta, env_get=env_get, timeout_s=timeout_s)
