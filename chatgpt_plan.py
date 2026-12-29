"""A tenant's own ChatGPT plan, through the connector on the user's own computer.

The connector holds the OpenAI tokens and sends the requests; connector_relay.py
carries them there. The provider exists only in the catalog of a request whose tenant
has a connection. Off without CHATGPT_RELAY_URL, as OpenAI's terms restrict it:
https://openai.com/policies/sign-in-with-chatgpt-terms/. The wire rules:
https://developers.openai.com/siwc/token-sharing-open-source.
"""
import json
import os

import httpx

import control_plane_client as cp
from codex_backend import aggregate_codex_sse, build_codex_body
from provider_adapters.common import (ImageError, content_blocks, drive_http_sse, drop_impossible_usage, err,
                                      has_image, ignore_delta, image_error, reject_images)

PROVIDER = "chatgpt"
CONNECTION_ENV = "CHATGPT_CONNECTION_ID"
USAGE_URL = "https://chatgpt.com/settings/usage"
LIMIT_CODE = "subscription_sharing_usage_limit_exceeded"
# Codes that also arrive inside a stream, where no HTTP status classifies them.
ERROR_KINDS = {
    LIMIT_CODE: "rate_limit",
    "subscription_sharing_user_not_eligible": "auth_error",
    "subscription_sharing_invalid_user": "auth_error",
    "subscription_sharing_unsupported_capability": "bad_request",
    "chatgpt_sign_in_required": "auth_error",
    "connector_busy": "server_error",
}
NAMESPACE = "app"
MAX_LISTING = 4 * 1024 * 1024
MAX_MODELS = 512
DEFAULT_CONTEXT = 128000
TERMINAL = {"response.completed", "response.incomplete", "response.failed", "error"}
_client = None


def relay_url():
    return os.getenv("CHATGPT_RELAY_URL", "").rstrip("/")


def _get_client():
    global _client
    if not cp.trusted_transport_ok(relay_url()):
        raise httpx.UnsupportedProtocol("The ChatGPT relay requires HTTPS")
    if _client is None:
        _client = httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=None))
    return _client


def _headers():
    return {"Authorization": f"Bearer {cp.CONTROL_PLANE_INTERNAL_SECRET}"}


def _url(connection_id, name):
    return f"{relay_url()}/connections/{int(connection_id)}/v1/{name}"


def configure(catalog, env, connections):
    config = connections.get(PROVIDER)
    connection_id = config.get("connection_id") if isinstance(config, dict) else None
    if (not relay_url() or type(connection_id) is not int or connection_id <= 0
            or PROVIDER in catalog["providers"]):
        return set()
    env[CONNECTION_ENV] = str(connection_id)
    # The engine knows the Responses API as `openai_codex`; `is_plan` tells the two apart.
    catalog["providers"][PROVIDER] = dict(discovery="marketplace", discovery_id=PROVIDER, tier="partner",
                                          api_kind="openai_codex", base_url=relay_url(), auth_env=CONNECTION_ENV,
                                          market_price_cap=dict(input=1000, output=1000))
    return {PROVIDER}


def is_plan(request):
    return request.get("provider_id") == PROVIDER and request.get("auth_env") == CONNECTION_ENV


async def discover(env):
    async with _get_client().stream("GET", _url(env[CONNECTION_ENV], "models"), headers=_headers()) as response:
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
            model_family=slug, wire_model_id=slug, protocol="chat", seller_endpoint=relay_url(),
            capabilities={"context": context if type(context) is int and context > 0 else DEFAULT_CONTEXT,
                          "supports_tools": True},
            price_in_usd_per_mtok=0, price_out_usd_per_mtok=0))
        if len(offers) == MAX_MODELS:
            break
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
    connection_id = env_get(CONNECTION_ENV)
    if not connection_id:
        return err("auth_error", 0, 0, "no ChatGPT connector")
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
    try:
        client = _get_client()
    except httpx.UnsupportedProtocol as exc:
        return err("network_error", 0, 0, str(exc))
    # A request's base_url is not trusted here: the bridge secret only goes to the relay.
    acc, failure = await drive_http_sse(
        client=client, url=_url(connection_id, "responses"), body=body, timeout=httpx.Timeout(timeout),
        headers=_headers(), request=request, on_event=on_event)
    if failure is None:
        if not ended:
            return err("stream_interrupted", acc.status, acc.latency(), "the response ended early")
        # The answer comes from a program on the user's computer, so it can be anything.
        try:
            failure = aggregate_codex_sse(lines, acc.latency())
            if failure["ok"]:
                drop_impossible_usage(failure["response"])
                return failure
        except (AttributeError, TypeError, ValueError):
            return err("server_error", acc.status, acc.latency(), "the ChatGPT connector sent an invalid answer")
    for code, kind in ERROR_KINDS.items():
        if code in failure["error_message"]:
            failure = {**failure, "error_kind": kind}
            if code == LIMIT_CODE:
                failure["error_message"] = f"ChatGPT plan limit reached. Manage usage: {USAGE_URL}"
    return failure


async def call(request, *, env_get, timeout_s=120.0):
    return await stream(request, ignore_delta, env_get=env_get, timeout_s=timeout_s)
