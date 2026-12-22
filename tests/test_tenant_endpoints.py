import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

import byo_http
import connection_check
import control_plane_client as cp
from llm_router_host import LLMRouterHost
from provider_adapters.openai_compatible import make_async_call_provider, stream_openai_compatible
from provider_connections import connections
from saas_routes import choices, compile_intent
import tenant_endpoints as endpoints
from tenant_providers import prepare

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"base_url": "https://gateway.invalid/v1", "token": "test-secret"}
PID = endpoints.provider_id(7, "A B")
MODEL = {"id": "vendor/Model_V1", "type": "chat", "context_length": 8192,
         "pricing": {"input": 1, "output": 4}}


@pytest.fixture
def base():
    endpoints._cache.clear()
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/openrouter_byo.lua", env={})
    host.init()
    return host


@pytest.fixture
def service(monkeypatch):
    state = {"calls": [], "rows": [MODEL], "get": 200, "post": 200}

    async def guarded(self, request):
        body = json.loads(request.content) if request.method == "POST" else {}
        state["calls"].append((str(request.url), request.headers["authorization"], body))
        if request.method == "GET":
            return httpx.Response(state["get"], json=state["rows"])
        if body.get("stream"):
            return httpx.Response(state["post"], text='data: {"choices":[{"delta":{"content":"yes"}}]}\n\n'
                                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(state["post"], json={"choices": [{"message": {"content": "yes"}}],
                                                  "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.00001}})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    return state


def child(base, tenant=7, **overrides):
    return base.for_tenant(tenant, {}, connections={endpoints.GROUP: {"A B": {**CONFIG, **overrides}}})


@pytest.mark.asyncio
async def test_named_endpoints_scope_and_refs(base, service, monkeypatch):
    other = endpoints.provider_id(7, "A-B")
    data = {"env": {}, "connections": {endpoints.GROUP: {"A B": CONFIG, "A-B": {
        "base_url": "https://second.invalid/api", "token": "second-secret"}}, "unknown": {}},
        "connection_refs": {"provider:" + PID: "first", "provider:" + other: "second"}}
    monkeypatch.setattr(cp, "enabled", lambda: True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=data))) as client:
        monkeypatch.setattr(cp, "_get_client", lambda: client)
        monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.invalid")
        env, configs, managed, refs = await cp.tenant_connections(7, set())
    assert set(configs) == {endpoints.GROUP}
    host = base.for_tenant(7, env, managed, configs, connection_refs=refs)
    await prepare(host)
    assert {r["id"] for r in choices(host)} == {f"{pid}|model-v1" for pid in (PID, other)}
    assert host.connection_ref(PID) == "first" and host.connection_ref(other) == "second"
    assert "secret" not in str([host.catalog(), connections(host), choices(host), endpoints._cache])
    assert PID not in base.catalog()["providers"]
    assert sorted(service["calls"]) == [
        ("https://gateway.invalid/v1/models", "Bearer test-secret", {}),
        ("https://second.invalid/api/models", "Bearer second-secret", {})]
    await asyncio.gather(prepare(child(base)), prepare(child(base, tenant=8)))
    assert len(service["calls"]) == 3 and endpoints.provider_id(8, "A B") != PID


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 404])
async def test_inference_denial_until_rotation(base, service, status):
    host = child(base)
    await prepare(host)
    service["post"] = status
    host.set_async_call_hook(make_async_call_provider(env_get=host._env.get))
    term = compile_intent({"targets": [PID + "|model-v1"]})
    result = await host.execute_async({"policy_ir": term, "messages": [{"role": "user", "content": "Hi"}]})
    assert not result["ok"]
    assert service["calls"][-1][2]["model"] == MODEL["id"]
    for tenant, token, visible in [(7, "test-secret", False), (8, "test-secret", True), (7, "rotated", True)]:
        current = child(base, tenant, token=token)
        await prepare(current)
        assert bool(choices(current)) == visible


@pytest.mark.asyncio
async def test_guarded_probe_and_stream_pin_destination(base, service, monkeypatch):
    monkeypatch.setattr(cp, "probe_connection", AsyncMock(return_value=({}, {endpoints.GROUP: {"A B": CONFIG}})))
    assert await connection_check._probe(base, 7, PID, {"connection_ref": "x"}) == {"model_count": 1}
    assert service["calls"][-1][2]["max_tokens"] == 1
    host = child(base)
    await prepare(host)
    req = host._pin_route({"provider_id": PID, "served_model_id": MODEL["id"],
                           "offer": {"seller_endpoint": "https://wrong.invalid"}})
    emit = AsyncMock()
    assert (await stream_openai_compatible(req, emit, env_get=host._env.get))["ok"]
    emit.assert_awaited_once_with("yes")
    assert service["calls"][-1][2]["stream_options"] == {"include_usage": True}
    assert all(url.startswith(CONFIG["base_url"] + "/") and auth == "Bearer test-secret"
               for url, auth, _ in service["calls"])


@pytest.mark.asyncio
async def test_exact_family_prices_and_last_good(base, service, monkeypatch):
    service["rows"] = {"data": [MODEL, {"id": "vendor/model-v1-plus"}, {"id": "vendor/model-v1-turbo",
        "pricing": {"input": 2, "output": 3}}, {"id": "bad", "pricing": {"input": -1, "output": 4}}]}
    monkeypatch.setattr(endpoints, "reference_prices", AsyncMock(return_value={"model-v1": ("model-v1", 2, 6)}))
    host = child(base, pricing="openrouter", multiplier=1.5)
    await prepare(host)
    rows = {r["family"]: (r["price_in"], r["price_out"]) for r in choices(host)}
    assert rows == {"model-v1": (3, 9)}
    from saas_routes import preview
    ranked = preview(host, {"targets": [PID + "|model-v1", PID + "|model-v1-turbo"]})["ranked"]
    assert [r["family"] for r in ranked] == ["model-v1"]
    host._endpoint_snapshots[PID].refresh = 0
    service["get"] = 503
    await prepare(host)
    assert choices(host)[0]["price_in"] == 3
    assert len(service["calls"]) == 2

    service["get"] = 200
    scrape = child(base, pricing="together")
    await prepare(scrape)
    assert {r["family"]: (r["price_in"], r["price_out"]) for r in choices(scrape)} == {
        "model-v1": (1, 4), "model-v1-turbo": (2, 3)}


@pytest.mark.asyncio
async def test_reference_outage_never_uses_endpoint_rates(base, service, monkeypatch):
    reference = AsyncMock(return_value={"model-v1": ("model-v1", 2, 6)})
    monkeypatch.setattr(endpoints, "reference_prices", reference)
    host = child(base, pricing="openrouter", multiplier=1.5)
    await prepare(host)
    reference.side_effect = httpx.HTTPStatusError(
        "unavailable", request=httpx.Request("GET", "https://reference.invalid"), response=httpx.Response(403))
    host._endpoint_snapshots[PID].refresh = 0
    await prepare(host)
    row, = choices(host)
    assert (row["price_in"], row["price_out"]) == (3, 9)
    cold = child(base, pricing="openrouter", multiplier=2)
    await prepare(cold)
    assert not choices(cold)
    config = {**CONFIG, "pricing": "openrouter"}
    monkeypatch.setattr(cp, "probe_connection", AsyncMock(return_value=({}, {endpoints.GROUP: {"A B": config}})))
    result = await connection_check._probe(base, 7, PID, {"connection_ref": "x"})
    assert result["model_count"] == 0
    assert "OpenRouter" in result["message"]
    assert all(not body for _, _, body in service["calls"])


@pytest.mark.asyncio
async def test_cold_reference_failure_retries_after_30_seconds(base, service, monkeypatch):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=100)
    monkeypatch.setattr(endpoints, "time", SimpleNamespace(monotonic=lambda: clock.now))
    reference = AsyncMock(side_effect=[RuntimeError(), {"model-v1": ("model-v1", 2, 6)}])
    monkeypatch.setattr(endpoints, "reference_prices", reference)
    for elapsed in (0, 29):
        clock.now = 100 + elapsed
        host = child(base, pricing="openrouter", multiplier=1.5)
        await prepare(host)
        assert not choices(host)
        assert "OpenRouter" in host._connection_errors[PID]
        assert reference.await_count == 1

    clock.now = 130
    await prepare(host)
    row, = choices(host)
    assert (row["price_in"], row["price_out"]) == (3, 9)
    assert PID not in host._connection_errors
    assert reference.await_count == 2


RATE = {"model_family": "model-v1", "price_in_usd_per_mtok": 2, "price_out_usd_per_mtok": 6}


@pytest.mark.asyncio
@pytest.mark.parametrize("refs", [
    [RATE, dict(RATE, price_in_usd_per_mtok=3)],
    [RATE, dict(RATE, model_family="Model_V1")],
    [dict(RATE, price_out_usd_per_mtok=-1)],
    [{"model_family": "model-v1"}],
    [],
])
async def test_successful_refresh_drops_ineligible_reference_rates(base, service, monkeypatch, refs):
    import tenant_providers

    public = AsyncMock(return_value=({}, [RATE, RATE]))
    monkeypatch.setattr(tenant_providers, "_openrouter_catalog", public)
    host = child(base, pricing="openrouter")
    await prepare(host)
    assert choices(host)[0]["price_in"] == 2
    public.return_value = ({}, refs)
    host._endpoint_snapshots[PID].refresh = 0
    await prepare(host)
    assert not choices(host)


@pytest.mark.asyncio
async def test_public_reference_catalog_and_pricing_rotation(base, service, monkeypatch):
    import tenant_providers

    public = AsyncMock(return_value=({"openrouter_market": [
        {"model_family": "Model-v1", "price_in_usd_per_mtok": 3, "price_out_usd_per_mtok": 8}]}, []))
    monkeypatch.setattr(tenant_providers, "_openrouter_catalog", public)
    for multiplier in [1, 2]:
        host = child(base, pricing="openrouter", multiplier=multiplier)
        await prepare(host)
        row, = choices(host)
        assert row["family"] == "Model-v1"
        assert (row["price_in"], row["price_out"]) == (3 * multiplier, 8 * multiplier)
    assert public.await_count == 2
    public.side_effect = RuntimeError()
    host._endpoint_snapshots[PID].refresh = 0
    await prepare(host)
    assert choices(host)[0]["price_in"] == 6


@pytest.mark.asyncio
async def test_single_refresh_and_fail_closed_on_revocation(base, service):
    hosts = [child(base) for _ in range(3)]
    await asyncio.gather(*(prepare(h) for h in hosts))
    assert len(service["calls"]) == 1
    assert all(choices(h) for h in hosts)
    hosts[0]._endpoint_snapshots[PID].refresh = 0
    service["get"] = 401
    await prepare(hosts[0])
    assert not choices(hosts[0])


@pytest.mark.asyncio
async def test_endpoint_private_origin_is_never_contacted(base):
    host = child(base, base_url="https://127.0.0.1/v1")
    await prepare(host)
    assert not choices(host)
    assert PID in host._connection_errors
    assert not child(base, base_url="http://gateway.invalid")._tenant_allowed
    assert not child(base, base_url="https://gateway.invalid/?key=unsafe")._tenant_allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("label, shown", [("Team GPU", "Team GPU"), ("", "A B"), (7, "A B"), ("x" * 101, "A B")])
async def test_label_names_the_endpoint_without_changing_its_identity(base, service, label, shown):
    host = child(base, label=label)
    await prepare(host)
    assert PID in host._tenant_allowed
    assert [c["label"] for c in choices(host)] == [f"model-v1 · {shown}"]
    assert [g["label"] for g in connections(host) if PID in g["providers"]] == [shown]


@pytest.mark.asyncio
async def test_real_ranked_rates_and_reported_cost(base, service):
    from saas_routes import ScopedHost, preview
    from shim import _build_x_router

    host = child(base)
    host._tenant_connection_refs = {"provider:" + PID: "first"}
    host.set_async_call_hook(make_async_call_provider(env_get=host._env.get))
    await prepare(host)
    route = preview(host, {"targets": [PID + "|model-v1"]})
    assert route["ranked"][0]["label"] == "model-v1 · A B"
    result = await ScopedHost(host).execute_async({
        "policy_ir": route["policy_ir"], "messages": [{"role": "user", "content": "Hi"}]})
    assert result["ok"]
    meta = _build_x_router(result)
    assert meta["connection_ref"] == "first"
    assert meta["cost_usd"] == 0.00001
    assert meta["admission_cost_usd"] == 0.000018
    assert meta["cost_difference_usd"] == -0.000008


@pytest.mark.asyncio
async def test_denial_applies_to_one_wire_model_across_refresh(base, service, monkeypatch):
    service["rows"] = [MODEL, {**MODEL, "id": "other", "pricing": {"input": 3, "output": 5}}]
    service["post"] = 404
    monkeypatch.setattr(cp, "probe_connection", AsyncMock(return_value=({}, {endpoints.GROUP: {"A B": CONFIG}})))
    with pytest.raises(connection_check.ProbeFailure):
        await connection_check._probe(base, 7, PID, {"connection_ref": "x"})
    assert service["calls"][-1][2]["model"] == MODEL["id"]
    for _ in range(2):
        host = child(base)
        await prepare(host)
        assert [r["family"] for r in choices(host)] == ["other"]
        host._endpoint_snapshots[PID].refresh = 0


def test_discovery_lru_is_bounded():
    endpoints._cache.clear()
    env = {"SAAS_TENANT_SCOPE": "7"}
    first = endpoints.snapshot(env, PID, CONFIG)
    for i in range(128):
        endpoints.snapshot(env, PID, {**CONFIG, "token": str(i)})
    assert len(endpoints._cache) == 128
    assert endpoints.snapshot(env, PID, CONFIG) is not first


@pytest.mark.asyncio
async def test_invalid_scope_and_endpoint_limit_fail_closed(base, service):
    invalid = child(base, tenant="invalid")
    await prepare(invalid)
    assert "tenant ID" in invalid._connection_errors[endpoints.GROUP]
    configs = {str(i): CONFIG for i in range(endpoints.MAX_ENDPOINTS + 1)}
    over = base.for_tenant(7, {}, connections={endpoints.GROUP: configs})
    await prepare(over)
    assert "at most 8" in over._connection_errors[endpoints.GROUP]
    assert not invalid._tenant_allowed and not over._tenant_allowed
    assert service["calls"] == []
    configs.pop("0")
    assert len(base.for_tenant(7, {}, connections={endpoints.GROUP: configs})._tenant_allowed) == 8


@pytest.mark.asyncio
async def test_oversized_listing_reports_limit_through_retry_window(base, service):
    service["rows"] = [MODEL] * (endpoints.MAX_MODELS + 1)
    for _ in range(2):
        host = child(base)
        await prepare(host)
        assert not choices(host)
        assert "512-row limit" in host._connection_errors[PID]
    assert len(service["calls"]) == 1
    service["rows"] = [MODEL]
    host._endpoint_snapshots[PID].refresh = 0
    await prepare(host)
    assert choices(host) and not host._connection_errors


@pytest.mark.asyncio
@pytest.mark.parametrize("pricing,count,model", [("openrouter", 1, MODEL["id"]), ("together", 2, "other")])
async def test_probe_uses_eligible_models_and_scaled_reference_rates(base, service, monkeypatch, pricing, count, model):
    config = {**CONFIG, "pricing": pricing, "multiplier": 3}
    monkeypatch.setattr(cp, "probe_connection", AsyncMock(return_value=({}, {endpoints.GROUP: {"A B": config}})))
    monkeypatch.setattr(endpoints, "reference_prices", AsyncMock(return_value={"model-v1": ("model-v1", 1, 1)}))
    service["rows"] = [{"id": "unpriced"}, MODEL, {"id": "other", "pricing": {"input": 2, "output": 1}}]
    result = await connection_check._probe(base, 7, PID, {"connection_ref": "x"})
    assert result == {"model_count": count}
    assert service["calls"][-1][2]["model"] == model
    service["rows"] = [{"id": "unpriced"}]
    result = await connection_check._probe(base, 7, PID, {"connection_ref": "x"})
    assert result["model_count"] == 0 and result["reason"] == "unknown"
    assert len(service["calls"]) == 3  # No second chat request.


DEEPINFRA = json.loads((ROOT / "tests/fixtures/deepinfra_models.json").read_text())


@pytest.mark.asyncio
async def test_deepinfra_listing_prices_chat_models_net_of_discount(base, service):
    service["rows"] = DEEPINFRA
    host = child(base, base_url="https://api.deepinfra.invalid/v1/openai", pricing="deepinfra")
    await prepare(host)
    rows = {r["family"]: (r["price_in"], r["price_out"]) for r in choices(host)}
    assert rows == {"inkling-2-mini": (0.075, 0.3), "llama-3.3-70b-instruct-turbo": (0.1, 0.32),
                    "deepseek-v4.1-flash": pytest.approx((0.14, 0.42))}
    contexts = {o["wire_model_id"]: o["capabilities"]["context"] for o in host._tenant_offers[PID]}
    assert contexts["meta-llama/Llama-3.3-70B-Instruct-Turbo"] == 131072


@pytest.mark.parametrize("metadata,pair", [
    ({"tags": ["chat"], "pricing": {"input_tokens": 1, "output_tokens": 4}, "discount": 0.25}, (0.75, 3)),
    ({"tags": ["chat"], "pricing": {"input_tokens": 1, "output_tokens": 4}, "discount": 0}, (1, 4)),
    ({"tags": ["chat"], "pricing": {"input_tokens": 1, "output_tokens": 0}}, (1, 0)),
    *[({"tags": ["chat"], "pricing": {"input_tokens": 1, "output_tokens": 4}, "discount": d}, (1, 4))
      for d in (1, 1.5, -0.1, "0.3", True, float("nan"))],
    ({"tags": ["embed"], "pricing": {"input_tokens": 1, "output_tokens": 4}}, None),
    ({"pricing": {"input_tokens": 1, "output_tokens": 4}}, None),
    ({"tags": ["chat"], "pricing": {"input_tokens": 1}}, None),
    ({"tags": ["chat"], "pricing": {"input_tokens": -1, "output_tokens": 4}}, None),
    ({"tags": ["chat"], "pricing": None}, None),
    (None, None),
])
def test_deepinfra_price_reader(metadata, pair):
    assert endpoints.deepinfra({"id": "m", "metadata": metadata}) == pair


@pytest.mark.asyncio
@pytest.mark.parametrize("usage,cost", [
    ({"estimated_cost": 0.000012}, 0.000012),
    ({"estimated_cost": 0.000012, "cost": 0.00001}, 0.00001),
    ({"estimated_cost": 0.000012, "cost": None}, 0.000012),
])
async def test_estimated_cost_is_reported_cost(base, service, monkeypatch, usage, cost):
    from saas_routes import ScopedHost, preview
    from shim import _build_x_router

    usage = {"prompt_tokens": 10, "completion_tokens": 2, **usage}

    async def guarded(self, request):
        body = json.loads(request.content) if request.method == "POST" else {}
        if request.method == "GET":
            return httpx.Response(200, json=[MODEL])
        if body.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"yes"}}]}\n\n'
                                  'data: ' + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                                                         "usage": usage}) + '\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "yes"}}], "usage": usage})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base)
    host.set_async_call_hook(make_async_call_provider(env_get=host._env.get))
    await prepare(host)
    route = preview(host, {"targets": [PID + "|model-v1"]})
    result = await ScopedHost(host).execute_async({
        "policy_ir": route["policy_ir"], "messages": [{"role": "user", "content": "Hi"}]})
    meta = _build_x_router(result)
    assert meta["cost_usd"] == cost
    assert meta["admission_cost_usd"] == 0.000018
    assert meta["cost_difference_usd"] == pytest.approx(cost - 0.000018)
    req = host._pin_route({"provider_id": PID, "served_model_id": MODEL["id"]})
    streamed = await stream_openai_compatible(req, AsyncMock(), env_get=host._env.get)
    assert streamed["response"]["cost_reported"] == cost


def info(name, i=2.5e-06, o=1e-05, **extra):
    return {"model_name": name, "litellm_params": {"model": "x"},
            "model_info": {"mode": "chat", "input_cost_per_token": i, "output_cost_per_token": o, **extra}}


@pytest.mark.asyncio
async def test_litellm_prices_come_from_model_info(base, monkeypatch):
    paths = []
    listing = [{"id": n, "object": "model"} for n in ("gpt-4o", "no-price", "split", "vec", "free", "alias")]
    infos = [info("gpt-4o", max_input_tokens=128000), info("no-price", None, None), info("no-price-extra", 1, 1),
             info("split"), info("split", 1e-06, 1e-05), info("vec", mode="embedding"),
             info("free", 0, 0), info("alias", 1e-06, 2e-06), info("alias", 1e-06, 2e-06)]

    async def guarded(self, request):
        paths.append(request.url.path)
        return httpx.Response(200, json={"data": listing if request.url.path.endswith("/models") else infos})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base, base_url="https://proxy.invalid/v1", pricing="litellm")
    await prepare(host)
    assert sorted(paths) == ["/v1/model/info", "/v1/models"]
    rows = {r["family"]: (r["price_in"], r["price_out"]) for r in choices(host)}
    assert rows == {"gpt-4o": (2.5, 10), "free": (0, 0), "alias": (1, 2)}
    contexts = {o["wire_model_id"]: o["capabilities"]["context"] for o in host._tenant_offers[PID]}
    assert contexts["gpt-4o"] == 128000


@pytest.mark.asyncio
async def test_litellm_model_info_failure_keeps_last_good_prices(base, service, monkeypatch):
    state = {"info": 200}

    async def guarded(self, request):
        if request.url.path.endswith("/model/info"):
            return httpx.Response(state["info"], json={"data": [info("vendor/Model_V1")]})
        return httpx.Response(200, json={"data": [{"id": "vendor/Model_V1"}]})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base, pricing="litellm")
    await prepare(host)
    assert [r["price_in"] for r in choices(host)] == [2.5]
    state["info"] = 500
    endpoints._cache[next(iter(endpoints._cache))].refresh = 0
    await prepare(host)
    assert [r["price_in"] for r in choices(host)] == [2.5]


@pytest.mark.parametrize("headers,cost", [
    ({"x-litellm-response-cost": "0.00031"}, 0.00031),
    ({"x-litellm-response-cost": "0"}, 0),
    ({"x-litellm-response-cost": "0.0003", "x-litellm-response-cost-input": "1"}, 0.0003),
    ({"x-litellm-response-cost-input": "0.0001", "x-litellm-response-cost-output": "0.0002",
      "x-litellm-response-cost-cache-read": "0.00005"}, pytest.approx(0.00035)),
    ({"x-litellm-response-cost-input": "0.0001", "x-litellm-response-cost-output": "0.0002"}, pytest.approx(0.0003)),
    ({"x-litellm-response-cost-input": "0.0001"}, None),
    *[({"x-litellm-response-cost": v}, None) for v in ("nan", "inf", "-1", "abc", "")],
    ({}, None),
])
def test_litellm_cost_header(headers, cost):
    from provider_adapters.openai_compatible import _reported_cost
    assert _reported_cost({}, httpx.Headers(headers)) == cost


def test_usage_cost_takes_precedence_over_the_header():
    from provider_adapters.openai_compatible import _reported_cost
    headers = httpx.Headers({"x-litellm-response-cost": "5"})
    assert _reported_cost({"cost": 0.1}, headers) == 0.1
    assert _reported_cost({"cost": 0}, headers) == 0
    assert _reported_cost({"estimated_cost": 0.2}, httpx.Headers()) == 0.2
    assert _reported_cost({"estimated_cost": 0.2}) == 0.2


def test_the_proxy_total_outranks_an_estimate():
    from provider_adapters.openai_compatible import _reported_cost
    headers = httpx.Headers({"x-litellm-response-cost": "0.5"})
    assert _reported_cost({"estimated_cost": 0.2}, headers) == 0.5
    assert _reported_cost({"estimated_cost": 0.2, "cost": None}, headers) == 0.5


@pytest.mark.asyncio
async def test_litellm_cost_header_and_streaming_request_header(base, monkeypatch):
    from saas_routes import ScopedHost, preview
    from shim import _build_x_router

    seen = []

    async def guarded(self, request):
        if request.method == "GET":
            return httpx.Response(200, json=[MODEL])
        body = json.loads(request.content)
        seen.append(request.headers.get("x-litellm-include-cost-in-streaming-usage"))
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        if body.get("stream"):
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"yes"}}]}\n\n'
                                  'data: ' + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                                                         "usage": {**usage, "cost": 0.00002}}) + '\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "yes"}}], "usage": usage},
                              headers={"x-litellm-response-cost": "0.000013"})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base)
    host.set_async_call_hook(make_async_call_provider(env_get=host._env.get))
    await prepare(host)
    route = preview(host, {"targets": [PID + "|model-v1"]})
    result = await ScopedHost(host).execute_async({
        "policy_ir": route["policy_ir"], "messages": [{"role": "user", "content": "Hi"}]})
    meta = _build_x_router(result)
    assert meta["cost_usd"] == 0.000013
    assert meta["cost_difference_usd"] == pytest.approx(0.000013 - 0.000018)
    assert seen == [None]
    req = host._pin_route({"provider_id": PID, "served_model_id": MODEL["id"]})
    streamed = await stream_openai_compatible(req, AsyncMock(), env_get=host._env.get)
    assert streamed["response"]["cost_reported"] == 0.00002
    assert seen == [None, "true"]


@pytest.mark.asyncio
@pytest.mark.parametrize("usage,cost", [({}, None), ({"cost": 0}, 0), ({"cost": 0.00002}, 0.00002)])
async def test_stream_cost_comes_from_final_usage_only(base, monkeypatch, usage, cost):
    zeros = {"x-litellm-response-cost": "0", "x-litellm-response-cost-input": "0",
             "x-litellm-response-cost-output": "0"}

    async def guarded(self, request):
        if request.method == "GET":
            return httpx.Response(200, json=[MODEL])
        final = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 2, **usage}}
        return httpx.Response(200, headers=zeros, text='data: {"choices":[{"delta":{"content":"yes"}}]}\n\n'
                              'data: ' + json.dumps(final) + '\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base)
    await prepare(host)
    req = host._pin_route({"provider_id": PID, "served_model_id": MODEL["id"]})
    streamed = await stream_openai_compatible(req, AsyncMock(), env_get=host._env.get)
    assert streamed["response"]["cost_reported"] == cost


@pytest.mark.asyncio
async def test_litellm_refresh_drops_aliases_that_lose_their_price(base, monkeypatch):
    state = {"infos": [info("vendor/Model_V1")], "status": 200}

    async def guarded(self, request):
        if request.url.path.endswith("/model/info"):
            return httpx.Response(state["status"], json={"data": state["infos"]})
        return httpx.Response(200, json={"data": [{"id": "vendor/Model_V1"}]})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base, pricing="litellm")

    async def refresh():
        for snap in endpoints._cache.values():
            snap.refresh = 0
        await prepare(host)

    await prepare(host)
    assert [r["price_in"] for r in choices(host)] == [2.5]
    state["status"] = 500  # transient failure keeps the last good rates
    await refresh()
    assert [r["price_in"] for r in choices(host)] == [2.5]
    state["status"] = 200
    for infos in ([info("vendor/Model_V1", None, 1e-05)],
                  [info("vendor/Model_V1"), info("vendor/Model_V1", 1e-06, 1e-05)]):
        state["infos"] = [info("vendor/Model_V1")]
        await refresh()
        assert [r["price_in"] for r in choices(host)] == [2.5]
        state["infos"] = infos
        await refresh()
        await refresh()
        assert choices(host) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("fast", ["info", "models"])
async def test_litellm_revocation_is_not_hidden_by_a_fast_failure(base, monkeypatch, fast):
    state = {"revoked": False}

    async def guarded(self, request):
        is_info = request.url.path.endswith("/model/info")
        if state["revoked"]:
            if is_info == (fast == "info"):
                return httpx.Response(500, json={})
            await asyncio.sleep(0.2)
            return httpx.Response(403, json={})
        if is_info:
            return httpx.Response(200, json={"data": [info("vendor/Model_V1")]})
        return httpx.Response(200, json={"data": [{"id": "vendor/Model_V1"}]})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    host = child(base, pricing="litellm")
    await prepare(host)
    assert len(choices(host)) == 1
    state["revoked"] = True
    for snap in endpoints._cache.values():
        snap.refresh = 0
    await prepare(host)
    assert choices(host) == []


@pytest.mark.asyncio
async def test_litellm_timeout_cancels_the_unfinished_request(base, monkeypatch):
    cancelled = []

    async def guarded(self, request):
        if request.url.path.endswith("/model/info"):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    real = asyncio.wait_for
    monkeypatch.setattr(endpoints.asyncio, "wait_for", lambda coro, timeout: real(coro, 0.3))
    host = child(base, pricing="litellm")
    await prepare(host)
    assert cancelled == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", ["info", "models"])
@pytest.mark.parametrize("delay", [0, 0.1])
async def test_litellm_revocation_beats_a_stalled_listing_and_the_deadline(base, monkeypatch, revoked, delay):
    state = {"stall": False}
    cancelled = []

    async def guarded(self, request):
        is_info = request.url.path.endswith("/model/info")
        if state["stall"]:
            if is_info == (revoked == "info"):
                await asyncio.sleep(delay)
                return httpx.Response(403, json={})
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
        if is_info:
            return httpx.Response(200, json={"data": [info("vendor/Model_V1")]})
        return httpx.Response(200, json={"data": [{"id": "vendor/Model_V1"}]})

    monkeypatch.setattr(byo_http.PublicHTTPS, "handle_async_request", guarded)
    real = asyncio.wait_for
    monkeypatch.setattr(endpoints.asyncio, "wait_for", lambda coro, timeout: real(coro, 1))
    host = child(base, pricing="litellm")
    await prepare(host)
    assert len(choices(host)) == 1
    state["stall"] = True
    for snap in endpoints._cache.values():
        snap.refresh = 0
    await prepare(host)
    assert choices(host) == []
    assert cancelled == [True]
