"""An antseed attempt that never reached a seller costs nothing and blames no seller."""
from __future__ import annotations

import asyncio
import json
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import provider_spend  # noqa: E402
from provider_adapters import openai_compatible as oc  # noqa: E402

NGINX_502 = "<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>"
BUYER_ENVELOPE = {"error": {"type": "upstream_rate_limited", "code": "upstream_rate_limited",
                            "message": "Oops, pinned peer could not complete the request"}}


def _req(*, peer_id="peer-a", provider_id="antseed", **extra):
    offer = {"peer_id": peer_id, "wire_model_id": "m"} if peer_id else None
    return {"api_kind": "openai_compatible", "base_url": "https://buyer.test/v1",
            "served_model_id": "m", "provider_id": provider_id, "auth": {"kind": "none"},
            "messages": [{"role": "user", "content": "hi"}], "offer": offer,
            "timeout_ms": 5000, **extra}


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _respond(status, body, content_type, **headers):
    def handler(request):
        return httpx.Response(status, content=body.encode(),
                              headers={"content-type": content_type, **headers})
    return handler


def _refuse(request):
    raise httpx.ConnectError("connection refused", request=request)


def _reset(request):
    raise httpx.ReadError("connection reset by peer", request=request)


def _buffered(handler, request):
    async def run():
        async with _client(handler) as client:
            return await oc.make_async_call_provider(client=client)(request)
    return asyncio.run(run())


def _streamed(handler, request, emitted=None):
    async def emit(delta):
        if emitted is not None:
            emitted.append(delta)

    async def run():
        async with _client(handler) as client:
            return await oc.stream_openai_compatible(request, emit, client=client)
    return asyncio.run(run())


UNREACHED = [
    pytest.param(_respond(502, NGINX_502, "text/html"), id="nginx-502"),
    pytest.param(_respond(503, NGINX_502.replace("502 Bad Gateway", "503 Service Unavailable"), "text/html"),
                 id="nginx-503"),
    pytest.param(_respond(502, json.dumps({"error": "buyer_unavailable"}), "application/json"),
                 id="proxy-buyer-unavailable"),
    pytest.param(_refuse, id="connect-refused"),
]

REACHED = [
    pytest.param(_respond(502, json.dumps(BUYER_ENVELOPE), "application/json"), id="buyer-envelope-502"),
    pytest.param(_respond(429, json.dumps(BUYER_ENVELOPE), "application/json"), id="buyer-envelope-429"),
    pytest.param(_respond(500, NGINX_502, "text/html"), id="html-500"),
    pytest.param(_respond(502, '{"error": {"type": "trunc', "application/json"), id="truncated-json"),
    pytest.param(_respond(502, "Pinned peer 0123456789ab... is not reachable right now.", "text/plain"),
                 id="buyer-pinned-peer-text"),
    pytest.param(_respond(504, "", "text/plain"), id="empty-504"),
    pytest.param(_respond(504, NGINX_502.replace("502 Bad Gateway", "504 Gateway Time-out"), "text/html"),
                 id="nginx-504"),
    pytest.param(_respond(502, json.dumps({"error": "buyer_failed"}), "application/json"),
                 id="proxy-buyer-failed"),
    pytest.param(_respond(502, json.dumps({"error": "upstream_overloaded"}), "application/json"),
                 id="string-error-envelope"),
    pytest.param(_respond(502, json.dumps({"error": "buyer_unavailable", "code": "invalid_request"}),
                          "application/json"), id="seller-forged-buyer-unavailable"),
    pytest.param(_respond(502, NGINX_502, "text/html", **{"x-antseed-request-id": "r-1"}),
                 id="html-502-relayed-by-buyer"),
    pytest.param(_respond(502, json.dumps({"error": "buyer_unavailable"}), "application/json",
                          **{"X-AntSeed-Peer": "peer-a"}), id="buyer-unavailable-relayed-by-buyer"),
    pytest.param(_reset, id="reset-after-send"),
]


@pytest.fixture(autouse=True)
def _no_gate_env(monkeypatch):
    monkeypatch.delenv("DISTRIBUTED_PEER_GATES", raising=False)
    monkeypatch.delenv("PEER_GATE_WAIT_S", raising=False)
    oc._PEER_GATES.clear()
    yield
    oc._PEER_GATES.clear()


@pytest.mark.parametrize("handler", UNREACHED)
@pytest.mark.parametrize("call", [_buffered, _streamed], ids=["buffered", "streamed"])
def test_buyer_down_marks_seller_unreached(call, handler):
    result = call(handler, _req())
    assert result["ok"] is False
    assert result.get("seller_unreached") is True


@pytest.mark.parametrize("handler", REACHED)
@pytest.mark.parametrize("call", [_buffered, _streamed], ids=["buffered", "streamed"])
def test_seller_path_failures_stay_unmarked(call, handler):
    result = call(handler, _req())
    assert result["ok"] is False
    assert "seller_unreached" not in result


@pytest.mark.parametrize("handler", UNREACHED)
@pytest.mark.parametrize("call", [_buffered, _streamed], ids=["buffered", "streamed"])
def test_providers_without_sellers_are_never_marked(call, handler):
    result = call(handler, _req(peer_id=None, provider_id="openrouter"))
    assert result["ok"] is False
    assert "seller_unreached" not in result


def test_streamed_buffered_call_marks_buyer_down():
    result = _buffered(_respond(502, NGINX_502, "text/html"), _req(first_token_timeout_ms=5000))
    assert result.get("seller_unreached") is True


def test_failure_after_output_is_never_marked():
    def handler(request):
        async def body():
            yield b'data: {"choices": [{"delta": {"content": "par"}}]}\n\n'
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})

    emitted = []
    result = _streamed(handler, _req(), emitted)
    assert emitted == ["par"]
    assert result["error_kind"] == "stream_interrupted"
    assert "seller_unreached" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_local_capacity_gate_marks_seller_unreached(monkeypatch, streamed):
    monkeypatch.setenv("PEER_GATE_WAIT_S", "0.01")
    request = _req(timeout_ms=5000)
    request["offer"]["max_concurrency"] = 1
    gate = await oc._peer_gate("peer-a", 1)
    await gate.acquire()

    async def emit(_delta):
        pass

    async with _client(_respond(200, "{}", "application/json")) as client:
        if streamed:
            result = await oc.stream_openai_compatible(request, emit, client=client)
        else:
            result = await oc.make_async_call_provider(client=client)(request)
    assert result["error_kind"] == "rate_limit"
    assert result.get("seller_unreached") is True


@pytest.mark.parametrize(("handler", "marked"), [
    *[pytest.param(p.values[0], True, id=p.id) for p in UNREACHED],
    *[pytest.param(p.values[0], False, id=p.id) for p in REACHED],
])
def test_sync_call_marks_only_buyer_down(monkeypatch, handler, marked):
    def post(url, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr(httpx, "post", post)
    result = oc.make_http_call_provider()(_req())
    assert result["ok"] is False
    assert result.get("seller_unreached", False) is marked
    assert "seller_unreached" not in oc.make_http_call_provider()(_req(peer_id=None))


def test_unreached_attempt_costs_nothing():
    assert provider_spend.actual_cost({"ok": False, "seller_unreached": True}) == Decimal(0)
    assert provider_spend.actual_cost({"ok": False, "error_kind": "server_error"}) is None


@pytest.fixture
def antseed_spend_host(monkeypatch):
    from llm_router_host import LLMRouterHost

    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "bedrock")
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua", env={
        "CUSTOM_CLOUD_SECRET": "fixture",
        "ROUTER_PROVIDER_DAILY_SPEND": (
            '{"bedrock":{"daily_usd":"0.30","max_attempt_usd":"0.10",'
            '"provider_ids":["bedrock"]}}'),
    })
    host.init()
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)
    return host


@pytest.mark.asyncio
@pytest.mark.parametrize(("marked", "committed"), [(True, "0"), (False, "0.30")])
async def test_daily_spend_returns_unreached_reservations(
        host_store_clean, antseed_spend_host, marked, committed):
    from saas_routes import compile_intent

    async def call(_request):
        return {"ok": False, "error_kind": "server_error", "http_status": 502,
                **({"seller_unreached": True} if marked else {})}

    contract = {"policy_ir": compile_intent({"targets": ["bedrock|shared-model"]}),
                "messages": [{"role": "user", "content": "hi"}]}
    for _ in range(3):
        await antseed_spend_host.execute_async(contract, call_override=call)
    state = host_store_clean.provider_spend_state(
        "bedrock", *antseed_spend_host.provider_spend_limit("bedrock"))
    assert Decimal(state["committed_usd"]) == Decimal(committed)


@pytest.mark.asyncio
async def test_output_sent_overrides_the_marker(host_store_clean, antseed_spend_host):
    from saas_routes import compile_intent

    async def call(_request):
        return {"ok": False, "error_kind": "stream_interrupted",
                "seller_unreached": True, "output_sent": True}

    contract = {"policy_ir": compile_intent({"targets": ["bedrock|shared-model"]}),
                "messages": [{"role": "user", "content": "hi"}]}
    await antseed_spend_host.execute_async(contract, call_override=call)
    state = host_store_clean.provider_spend_state(
        "bedrock", *antseed_spend_host.provider_spend_limit("bedrock"))
    assert Decimal(state["committed_usd"]) == Decimal("0.10")


@pytest.mark.asyncio
@pytest.mark.parametrize(("handler", "charge"), [
    (_respond(502, NGINX_502, "text/html"), "0"),
    (_refuse, "0"),
    (_respond(502, json.dumps(BUYER_ENVELOPE), "application/json"), ".03"),
    (_respond(502, json.dumps({"error": "buyer_unavailable", "code": "x"}), "application/json"), ".03"),
    (_respond(502, NGINX_502, "text/html", **{"x-antseed-request-id": "r-1"}), ".03"),
])
async def test_shared_cost_allowance_returns_unreached_bound(handler, charge):
    import shared_cost

    base = "https://buyer.test/v1"
    attempt = {"api_kind": "openai_compatible", "provider_id": "antseed", "base_url": base,
               "served_model_id": "m", "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 5, "offer": {"peer_id": "peer-a", "wire_model_id": "m",
                                          "seller_endpoint": base}}
    limits = {("chat", "antseed", base, "m", "peer-a"): shared_cost.AttemptLimit(256, 5, Decimal(".03"))}
    allowance = shared_cost.Allowance(Decimal(".05"), limits, 5)
    prepared = allowance.prepare(attempt)
    async with _client(handler) as client:
        result = await oc.call_with_cost_allowance(attempt, allowance, client, lambda _: None, prepared)
    assert not result["ok"]
    assert allowance.charge == Decimal(charge)


@pytest.mark.parametrize(("result", "observed"), [
    ({"ok": False, "error_kind": "server_error", "http_status": 502, "seller_unreached": True},
     [("antseed", "antseed")]),
    ({"ok": False, "error_kind": "server_error", "http_status": 502}, [("antseed", "peer-a")]),
    # Our own in-flight cap held it back: no evidence about anyone.
    ({"ok": False, "error_kind": "rate_limit", "seller_unreached": True}, []),
    ({"ok": True, "latency_ms": 5}, [("antseed", "peer-a")]),
])
def test_unreached_attempts_are_observed_against_the_provider(monkeypatch, result, observed):
    import host_store
    import llm_router_host

    rows = []
    monkeypatch.setattr(host_store, "observe_route_call_async", rows.append)
    llm_router_host._fold_route_outcome({**_req(), "model_family": "fam"}, result)
    assert [(row["provider_id"], row["served_by"]) for row in rows] == observed


def test_unreached_failures_leave_seller_health_alone(host_store_clean):
    import llm_router_host

    request = {**_req(), "model_family": "fam"}
    llm_router_host._fold_route_outcome(request, {"ok": True, "latency_ms": 5})
    for error_kind in ("server_error", "network_error", "rate_limit"):
        llm_router_host._fold_route_outcome(request, {"ok": False, "error_kind": error_kind,
                                                      "seller_unreached": True})
    health = host_store_clean.marketplace_route_health("antseed")
    assert set(health["peers"]) == {"peer-a"}
    assert (health["peers"]["peer-a"]["successes"], health["peers"]["peer-a"]["failures"]) == (1, 0)
    assert health["routes"]["antseed|fam|antseed"]["failures"] == 2


def test_tenant_hosts_inherit_seller_breakers_of_managed_providers(antseed_spend_host):
    seller = {"open": True, "opened_at_ms": 0, "open_until_ms": 10**13, "consecutive_failures": 1}
    antseed_spend_host.restore_state({"circuit_breakers": {
        "bedrock@s1": {**seller, "provider_id": "bedrock", "peer_id": "s1"},
        "custom_cloud@s2": {**seller, "provider_id": "custom_cloud", "peer_id": "s2"},
    }})
    tenant = antseed_spend_host.for_tenant(1, {"CUSTOM_CLOUD_SECRET": "fixture"}, ["bedrock"])
    assert set(tenant.dump_state()["circuit_breakers"]) == {"bedrock@s1"}
