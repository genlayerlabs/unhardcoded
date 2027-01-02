"""Ingress <-> external control plane integration (auth fallback + /internal/*).

The control plane's HTTP side is a fake client on control_plane_client._client;
the upstream router is a fake on auth_proxy._client. Store-backed tests use the
shared Postgres fixture (host_store_clean).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# auth_proxy reads the caller-key env at import; this module can be the first
# in the session to import it, so mirror the suite-wide fixture env here or the
# later-collected dashboard tests would see an empty CALLER_KEYS map.
os.environ.setdefault("CALLER_KEYS_JSON", '{"internal":"default"}')
os.environ.setdefault("CALLER_KEYS_SHA256_JSON", "{}")

import auth_proxy  # noqa: E402
import control_plane_client as cpc  # noqa: E402
import host_store  # noqa: E402

from conftest import require_host_store  # noqa: E402


class _FakeCPResp:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeCPClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = 0

    async def get(self, url, params=None, headers=None):
        if '/routes/' in url:
            return httpx.Response(200, request=httpx.Request('GET', url), json={
                'route':'route:production', 'revision':2, 'policy_id':'a'*64,
                'policy_ir':['policy', ['top'], ['zero'], ['ordered'], ['id'], ['always', {'action':'abort'}]],
                'execution':{'timeout_ms':8000, 'first_token_timeout_ms':8000}})
        self.calls += 1
        item = self.payloads.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeCPResp(200, item)


class _FakeUpstreamResp:
    status_code = 200
    headers = {"content-type": "application/json"}

    async def aread(self):
        return b'{"ok": true}'

    async def aclose(self):
        pass


class _FakeUpstream:
    """Captures the headers the proxy forwards to the router."""

    def __init__(self):
        self.requests: list[dict] = []

    def build_request(self, method, url, content=None, headers=None):
        self.requests.append({"method": method, "url": url, "headers": headers or {}, "body": content})
        return object()

    async def send(self, req, stream=True):
        return _FakeUpstreamResp()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    cpc.reset_for_tests()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "http://cp.test")
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "s3cret")
    yield
    cpc.reset_for_tests()


def _cp(monkeypatch, payloads) -> _FakeCPClient:
    fake = _FakeCPClient(payloads)
    monkeypatch.setattr(cpc, "_client", fake)
    return fake


def _upstream(monkeypatch) -> _FakeUpstream:
    fake = _FakeUpstream()
    monkeypatch.setattr(auth_proxy, "_client", fake)
    return fake


def _post_chat(client, token: str, extra_headers: dict | None = None):
    headers = {"Authorization": f"Bearer {token}"}
    headers.update(extra_headers or {})
    return client.post("/v1/chat/completions", headers=headers,
                       json={"model": "route:production", "messages": []})


# ---- scoped model discovery --------------------------------------------------

_MODEL_SCOPE = {"scope_version": 2, "tenant_id": 7, "project_id": 8, "environment_id": 9}


@pytest.fixture
def model_list(host_store_clean, monkeypatch):
    monkeypatch.setattr(auth_proxy, "CONTROL_PLANE_CALLER_PREFIX", "local-")
    cp = _cp(monkeypatch, [{**_MODEL_SCOPE, "active": True, "consumer": "acme"}])
    upstream = _upstream(monkeypatch)
    resolve = cp.get
    page = {**_MODEL_SCOPE, "routes": ["assistant", "support"], "default_route": None, "next_after": None}
    calls = []

    async def get(url, params, headers):
        if url.endswith("/keys/resolve"):
            return await resolve(url, params, headers)
        assert url == "http://cp.test/internal/tenants/7/projects/8/environments/9/routes"
        assert headers["x-internal-secret"] == cpc.CONTROL_PLANE_INTERNAL_SECRET
        assert params["key_sha256"] == hashlib.sha256(b"example").hexdigest()
        calls.append(params.get("after"))
        return httpx.Response(200, request=httpx.Request("GET", url), json=page)

    monkeypatch.setattr(cp, "get", get)
    client = TestClient(auth_proxy.app, headers={"Authorization": "Bearer example"})
    yield client, page, calls
    assert not upstream.requests


def test_model_list_only_scoped_routes(model_list):
    client, _, calls = model_list
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": [
        {"id": "route:assistant", "object": "model", "owned_by": "acme", "input_modalities": ["text"]},
        {"id": "route:support", "object": "model", "owned_by": "acme", "input_modalities": ["text"]},
    ]}
    assert calls == [None]


def test_model_list_route_modalities_are_the_bridges_union(model_list):
    client, page, _ = model_list
    # The bridge sends the union over each route's currently ranked candidates.
    page.update(input_modalities={"assistant": ["text", "image"], "support": ["text"]})
    data = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
    assert data["route:assistant"]["input_modalities"] == ["text", "image"]
    assert data["route:support"]["input_modalities"] == ["text"]
    assert data["route:assistant"]["owned_by"] == "acme"


@pytest.mark.parametrize("bad", [
    {"assistant": "image"}, {"assistant": ["image"]}, {"assistant": ["text", "smell"]},
    {"assistant": ["text", "text"]},
    {"assistant": ["text", []]}, {"assistant": ["text", {}]}, {"assistant": [[], "text"]},
    {"assistant": ["text", "image", "text", "image"]}, {"other": ["text"]}, ["text"]])
def test_model_list_rejects_invalid_modalities(model_list, bad):
    client, page, _ = model_list
    page.update(input_modalities=bad)
    assert client.get("/v1/models").status_code == 503


def test_model_list_bound_default(model_list):
    client, page, _ = model_list
    page.update(routes=["support"], default_route="support")
    assert client.get("/v1/models").json() == {"object": "list", "data": [
        {"id": "route:support", "object": "model", "owned_by": "acme", "default": True,
         "input_modalities": ["text"]}]}


def test_model_list_drops_paused_and_unpublished_routes(model_list):
    client, page, calls = model_list
    assert len(client.get("/v1/models").json()["data"]) == 2
    # The bridge removes paused and unpublished routes, even while auth is cached.
    page.update(routes=[])
    assert client.get("/v1/models").json() == {"object": "list", "data": []}
    assert calls == [None, None]


@pytest.mark.parametrize("change", [{"environment_id": 10}, {"routes": ["provider/model"]}])
def test_model_list_rejects_invalid_page(model_list, change):
    client, page, _ = model_list
    page.update(change)
    assert client.get("/v1/models").status_code == 503


def test_model_list_respects_local_route_restrictions(model_list, monkeypatch):
    client, _, _ = model_list
    monkeypatch.setattr(auth_proxy, "_consumer_meta", lambda caller: {
        "status": "active", "allowed_routes": ["route:support"]})
    assert client.get("/v1/models").json()["data"] == [
        {"id": "route:support", "object": "model", "owned_by": "acme", "input_modalities": ["text"]}]


def test_model_list_invalid_cursor_skips_discovery(model_list):
    client, _, calls = model_list
    assert client.get("/v1/models?after=provider/model").status_code == 400
    assert calls == []


def test_model_list_one_page_per_request(model_list):
    client, page, calls = model_list
    page.update(routes=["assistant"], next_after="assistant")
    assert client.get("/v1/models").json()["next_after"] == "assistant"
    page.update(routes=["support"], next_after=None)
    assert client.get("/v1/models?after=assistant").json()["data"][0]["id"] == "route:support"
    assert calls == [None, "assistant"]


def test_model_list_legacy_snapshot(host_store_clean, monkeypatch):
    monkeypatch.setattr(auth_proxy, "CALLER_KEYS", {"legacy": "local"})
    upstream = _upstream(monkeypatch)
    snapshot = {"object": "list", "data": [{"id": "provider/model", "object": "model", "owned_by": "provider"}]}

    async def read(_self):
        return json.dumps(snapshot).encode()

    monkeypatch.setattr(_FakeUpstreamResp, "aread", read)
    response = TestClient(auth_proxy.app).get("/v1/models", headers={"Authorization": "Bearer legacy"})
    assert response.status_code == 200
    assert response.json() == snapshot
    assert upstream.requests[0]["method"] == "GET"



# ---- key resolution ----------------------------------------------------------

def test_feature_off_unknown_key_401_without_cp_call(monkeypatch):
    require_host_store()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "")
    fake_cp = _cp(monkeypatch, [])
    _upstream(monkeypatch)
    r = _post_chat(TestClient(auth_proxy.app), "tok-unknown")
    assert r.status_code == 401
    assert fake_cp.calls == 0


def test_cp_resolved_key_proxies_with_caller_and_tenant_headers(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{"active": True, "consumer": "acme", "tenant_id": 7,
                       "rate_per_min": 600, "burst": 200}])
    upstream = _upstream(monkeypatch)
    r = _post_chat(TestClient(auth_proxy.app), "tok-tenant",
                   extra_headers={"x-llm-router-tenant": "999",   # smuggle attempt
                                  "x-internal-secret": "leak"})
    assert r.status_code == 200
    fwd = upstream.requests[0]["headers"]
    assert fwd["x-llm-router-caller"] == "acme"
    assert fwd["x-llm-router-tenant"] == "7"          # authed value, not the smuggled 999
    assert fwd["x-internal-secret"] == "s3cret"
    assert fwd["x-unhardcoded-revision"] == "2"
    assert fwd["x-unhardcoded-policy-id"] == 'a'*64
    assert json.loads(upstream.requests[0]['body'])['policy_ir'][0] == 'policy'


def test_second_request_served_from_resolve_cache(monkeypatch):
    require_host_store()
    fake_cp = _cp(monkeypatch, [{"active": True, "consumer": "acme", "tenant_id": 7}])
    _upstream(monkeypatch)
    client = TestClient(auth_proxy.app)
    assert _post_chat(client, "tok-cache").status_code == 200
    assert _post_chat(client, "tok-cache").status_code == 200
    assert fake_cp.calls == 1


def test_cp_plan_rate_limits_enforced(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{"active": True, "consumer": "tiny-plan", "tenant_id": 3,
                       "rate_per_min": 1, "burst": 1}])
    _upstream(monkeypatch)
    client = TestClient(auth_proxy.app)
    assert _post_chat(client, "tok-limited").status_code == 200
    r = _post_chat(client, "tok-limited")
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "caller_rate_limit"


def test_inactive_resolve_is_401(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{"active": False}])
    _upstream(monkeypatch)
    assert _post_chat(TestClient(auth_proxy.app), "tok-revoked").status_code == 401


def test_local_plaintext_key_never_consults_cp(monkeypatch):
    require_host_store()
    fake_cp = _cp(monkeypatch, [])
    _upstream(monkeypatch)
    monkeypatch.setattr(auth_proxy, "CALLER_KEYS", {"tok-local": "operator-app"})
    r = _post_chat(TestClient(auth_proxy.app), "tok-local")
    assert r.status_code == 200
    assert fake_cp.calls == 0


def test_locally_revoked_hash_key_never_falls_through_to_cp(monkeypatch):
    require_host_store()
    fake_cp = _cp(monkeypatch, [])
    _upstream(monkeypatch)
    digest = hashlib.sha256(b"tok-revoked-local").hexdigest()
    monkeypatch.setattr(auth_proxy, "CALLER_KEY_HASHES", {digest: "operator-app"})
    host_store.set_consumer_keys({"operator-app": {
        "status": "active", "keys": [{"sha256_prefix": digest[:12], "status": "revoked"}]}})
    r = _post_chat(TestClient(auth_proxy.app), "tok-revoked-local")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "caller_key_revoked"
    assert fake_cp.calls == 0


def test_operator_kill_switch_blocks_cp_slug(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{"active": True, "consumer": "banned-tenant", "tenant_id": 4}])
    _upstream(monkeypatch)
    host_store.set_consumer_keys({"banned-tenant": {"status": "inactive"}})
    r = _post_chat(TestClient(auth_proxy.app), "tok-banned")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "caller_inactive"


def test_cp_caller_lands_in_the_ledger_under_the_tenant_slug(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{"active": True, "consumer": "acme", "tenant_id": 7}])
    _upstream(monkeypatch)
    assert _post_chat(TestClient(auth_proxy.app), "tok-ledger").status_code == 200
    host_store._write_q.join()
    rows = host_store.recent_calls(caller="acme")
    assert len(rows) == 1
    assert rows[0]["caller"] == "acme"


def test_saas_policy_override_and_endpoint_escape_are_blocked(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{'active':True, 'consumer':'acme', 'tenant_id':7}])
    upstream = _upstream(monkeypatch)
    client = TestClient(auth_proxy.app)
    headers = {'Authorization':'Bearer tok-route', 'x-unhardcoded-policy-id':'forged'}
    for model in ('pin:platform/forbidden', 'profile:default'):
        assert client.post('/v1/chat/completions', headers=headers, json={'model':model}).status_code == 400
    assert client.get('/v1/models', headers=headers).status_code == 400
    r = client.post('/v1/chat/completions', headers=headers, json={
        'model':'route:production', 'messages':[], 'policy_ir':['forged'],
        'flow_ir':['forged'], 'timeout_ms':999999, 'first_token_timeout_ms':999999})
    assert r.status_code == 200
    body = json.loads(upstream.requests[0]['body'])
    assert body['policy_ir'][0] == 'policy' and 'flow_ir' not in body
    assert body['timeout_ms'] == body['first_token_timeout_ms'] == 8000
    assert upstream.requests[0]['headers']['x-unhardcoded-policy-id'] == 'a'*64


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses'])
def test_only_published_preferences_reach_upstream(monkeypatch, path):
    require_host_store()
    _cp(monkeypatch, [{'active':True, 'consumer':'acme', 'tenant_id':7}])
    upstream = _upstream(monkeypatch)
    default = ['policy', ['top'], ['zero'], ['ordered'], ['id'], ['always', {'action':'abort'}]]
    variant = ['policy', ['bottom'], ['zero'], ['ordered'], ['id'], ['always', {'action':'abort'}]]
    async def resolve(*args):
        return {'revision': 1, 'policy_ir': default, 'policy_id': 'a'*64,
                'execution': {'timeout_ms': 8000, 'first_token_timeout_ms': 8000},
                'preferences': {'cost': {'policy_ir': variant, 'policy_id': 'b'*64}}}
    monkeypatch.setattr(cpc, 'resolve_route', resolve)
    client = TestClient(auth_proxy.app)
    headers = {'Authorization':'Bearer preferences', 'x-unhardcoded-preference':'forged'}
    body = {'model':'route:production', 'messages':[], 'routing_preference':'speed'}
    response = client.post(path, headers=headers, json=body)
    assert response.status_code == 400 and response.json()['error']['code'] == 'preference_not_allowed'
    assert upstream.requests == []
    response = client.post(path, headers=headers, json={**body, 'routing_preference':'cost',
        'policy_ir':['forged'], 'timeout_ms': 999999, 'flow_ir':['forged']})
    assert response.status_code == 200
    routed = json.loads(upstream.requests[0]['body'])
    assert routed['policy_ir'] == variant
    assert routed['timeout_ms'] == 8000 and 'flow_ir' not in routed and 'routing_preference' not in routed
    assert upstream.requests[0]['headers']['x-unhardcoded-policy-id'] == 'b'*64
    assert upstream.requests[0]['headers']['x-unhardcoded-preference'] == 'cost'


def test_route_resolution_failure_does_not_call_router(monkeypatch):
    require_host_store()
    _cp(monkeypatch, [{'active':True, 'consumer':'acme', 'tenant_id':7}])
    upstream = _upstream(monkeypatch)
    async def unavailable(*args):
        raise cpc.RouteUnavailable('Route unavailable')
    monkeypatch.setattr(cpc, 'resolve_route', unavailable)
    assert _post_chat(TestClient(auth_proxy.app), 'tok-route').status_code == 503
    assert upstream.requests == []


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses'])
@pytest.mark.parametrize('scoped', [False, True])
def test_full_ingress_to_engine_alias_and_failover(monkeypatch, path, scoped):
    """Actual ingress + shim + Lua, with only CP HTTP and providers faked."""
    require_host_store()
    import asyncio
    from llm_router_host import LLMRouterHost
    from saas_routes import compile_intent
    from shim import create_app
    term = compile_intent({'targets':['openai|primary', 'anthropic|backup']})
    host = LLMRouterHost(ROOT/'core/router.lua', ROOT/'tests/fixtures/saas.lua')
    host.init()
    seen = []
    async def call(request):
        seen.append((request['provider_id'], cpc.env_get('OPENAI_API_KEY')))
        if request['provider_id'] == 'openai':
            return {'ok':False, 'error_kind':'server_error'}
        return {'ok':True, 'latency_ms':10, 'response':{'text':'Fallback works', 'tokens_in':2, 'tokens_out':3}}
    host.set_async_call_hook(call)
    scope = {'scope_version': 2, 'tenant_id': 7, 'project_id': 8, 'environment_id': 9} if scoped else {}
    def cp_http(request):
        if scoped and ('/provider-env' in request.url.path or '/routes/' in request.url.path):
            assert '/projects/8/environments/9/' in request.url.path
        if scoped and '/routes/' in request.url.path:
            assert request.url.params['key_sha256'] == hashlib.sha256(b'full-chain').hexdigest()
        if request.url.path.endswith('/provider-env'):
            data = {'env':{'OPENAI_API_KEY':'sk-tenant', 'ANTHROPIC_API_KEY':'sk-backup'}}
        elif '/routes/' in request.url.path:
            data = {'policy_ir':term, 'policy_id':host.normalize_policy(term)['policy_id'],
                    'revision':3, 'execution':{'timeout_ms':8000}, 'route':'route:production'}
        else:
            data = {'active':True, 'consumer':'acme', 'tenant_id':7}
        return httpx.Response(200, json={**data, **scope})
    cp_client = httpx.AsyncClient(transport=httpx.MockTransport(cp_http))
    shim_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(host)), base_url='http://router.test')
    monkeypatch.setattr(cpc, '_client', cp_client)
    monkeypatch.setattr(auth_proxy, '_client', shim_client)
    body = {'model':'route:production', 'messages':[{'role':'user','content':'hi'}]} if 'chat' in path else {'model':'route:production','input':'hi'}
    try:
        r = TestClient(auth_proxy.app).post(path, headers={'Authorization':'Bearer full-chain',
            'x-unhardcoded-scope-version': '2', 'x-unhardcoded-project': '999',
            'x-unhardcoded-environment': '999'}, json=body)
        assert r.status_code == 200, r.text
        trace = r.json()['x_router']['decision_trace']
        assert trace['route_revision'] == '3'
        assert trace['route'] == 'route:production'
        if scoped:
            assert trace['project_id'] == 8 and trace['environment_id'] == 9
        else:
            assert 'project_id' not in trace and 'environment_id' not in trace
        assert [s['provider_id'] for s in trace['decision_path'] if s['event'] == 'attempted'] == ['openai', 'anthropic']
        assert seen == [('openai','sk-tenant'), ('anthropic','sk-tenant')]
        host_store._write_q.join()
        row = host_store.recent_calls(caller='acme')[0]
        assert row['routing_summary']['route_revision'] == '3'
        assert row['routing_summary']['attempts'][0]['error_kind'] == 'server_error'
    finally:
        asyncio.run(cp_client.aclose())
        asyncio.run(shim_client.aclose())


# ---- /internal/usage surface ---------------------------------------------------

def _seed_calls():
    now = int(time.time())
    base = {"session": "s", "key_sha256": "c" * 64, "provider": "openrouter",
            "model_family": "fam", "served_model_id": "m", "requested_model": "profile:default",
            "latency_ms": 100.0}
    host_store.insert_call({**base, "ts": now - 10, "caller": "acme", "status": 200,
                            "tokens_in": 70, "tokens_out": 30, "tokens_total": 100,
                            "tokens_cached": 25, "cost_usd": 0.01})
    host_store.insert_call({**base, "ts": now - 5, "caller": "acme", "status": 500,
                            "tokens_in": 10, "tokens_out": 0, "tokens_total": 10,
                            "cost_usd": 0.0})
    host_store.insert_call({**base, "ts": now - 5, "caller": "other", "status": 200,
                            "tokens_in": 1000, "tokens_out": 1000, "tokens_total": 2000,
                            "cost_usd": 9.99})
    return now


def test_internal_usage_hidden_without_secret(monkeypatch):
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "")
    r = TestClient(auth_proxy.app).get("/internal/usage", params={"caller": "acme"})
    assert r.status_code == 404


def test_internal_usage_wrong_secret_403():
    r = TestClient(auth_proxy.app).get("/internal/usage", params={"caller": "acme"},
                                       headers={"x-internal-secret": "wrong"})
    assert r.status_code == 403


def test_internal_usage_totals_and_daily_buckets():
    require_host_store()
    now = _seed_calls()
    client = TestClient(auth_proxy.app)
    r = client.get("/internal/usage",
                   params={"caller": "acme", "since_ts": now - 3600, "bucket": "day"},
                   headers={"x-internal-secret": "s3cret"})
    assert r.status_code == 200
    data = r.json()
    assert data["caller"] == "acme"
    assert data["runs"] == 2 and data["errors"] == 1
    assert data["tokens_in"] == 80 and data["tokens_out"] == 30
    assert data["tokens_cached"] == 25 and data["tokens_total"] == 110
    assert data["cost_usd"] == pytest.approx(0.01)
    assert data["window"]["since_ts"] == now - 3600
    assert sum(b["runs"] for b in data["buckets"]) == 2

    # missing caller -> 400, and no cross-tenant bleed
    assert client.get("/internal/usage",
                      headers={"x-internal-secret": "s3cret"}).status_code == 400


def test_internal_usage_recent_scopes_to_caller():
    require_host_store()
    _seed_calls()
    r = TestClient(auth_proxy.app).get("/internal/usage/recent",
                                       params={"caller": "acme", "limit": 10},
                                       headers={"x-internal-secret": "s3cret"})
    assert r.status_code == 200
    calls = r.json()["calls"]
    assert len(calls) == 2
    assert {c["status"] for c in calls} == {200, 500}
    assert all(c["key_sha256_prefix"] == "c" * 12 for c in calls)
    assert all("consumer_sha" not in c for c in calls)   # only the prefix leaves
    assert calls[0]["latency_ms"] == 100.0


@pytest.mark.parametrize("streaming", [False, True])
def test_scoped_recent_usage_exposes_applied_token_rates(monkeypatch, host_store_clean, streaming):
    scope = {"project_id": 1, "environment_id": 2}
    rates = {"input_usd_per_million": 0.0, "output_usd_per_million": 2.5}
    payload = {"x_router": {"provider": "p", "cost_basis": "computed", "cost_usd": 0.01,
                            **rates}}
    body = json.dumps(payload).encode()

    class Response(_FakeUpstreamResp):
        headers = {"content-type": "text/event-stream" if streaming else "application/json"}

        async def aread(self):
            return body

        async def aiter_raw(self):
            yield b"data: " + body + b"\n\ndata: [DONE]\n\n"

    async def send(*args, **kwargs):
        return Response()

    async def route(*args, **kwargs):
        return {"revision": 2, "policy_id": "a" * 64, "policy_ir": ["policy"]}

    _cp(monkeypatch, [{"active": True, "consumer": "acme", "tenant_id": 7,
                       "scope_version": 2, **scope}])
    monkeypatch.setattr(cpc, "resolve_route", route)
    monkeypatch.setattr(_upstream(monkeypatch), "send", send)
    client = TestClient(auth_proxy.app)
    host_store_clean.insert_call({"caller": "acme", "decision_trace": scope})
    assert _post_chat(client, "tok-scoped").status_code == 200

    response = client.get("/internal/usage/recent", params={"caller": "acme", **scope},
                          headers={"x-internal-secret": "s3cret"})
    assert response.status_code == 200
    priced, unknown = response.json()["calls"]
    assert {field: priced[field] for field in rates} == rates
    assert all(unknown[field] is None for field in rates)


def test_internal_usage_is_not_proxied_upstream(monkeypatch):
    """Regression: the /internal router must match BEFORE the catch-all proxy."""
    upstream = _upstream(monkeypatch)
    r = TestClient(auth_proxy.app).get("/internal/usage",
                                       headers={"x-internal-secret": "s3cret"})
    assert r.status_code == 400          # caller_required, answered locally
    assert upstream.requests == []


def test_scoped_usage_filters_before_aggregate_and_recent_limit():
    require_host_store()
    now = int(time.time())
    for caller, project, env, tokens in [('acme', 1, 10, 7), ('acme', 1, 11, 90),
                                        ('acme', 2, 10, 800), ('other', 1, 10, 900),
                                        ('acme', None, None, 1000)]:
        trace = {'project_id': project, 'environment_id': env} if project else None
        host_store.insert_call({'ts': now, 'caller': caller, 'status': 200, 'tokens_in': tokens,
                                'decision_trace': trace, 'cost_usd': tokens / 1000})
    client = TestClient(auth_proxy.app)
    headers = {'x-internal-secret': 's3cret'}
    scope = {'caller': 'acme', 'project_id': 1, 'environment_id': 10}
    response = client.get('/internal/usage', params={**scope, 'bucket': 'day'}, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data['runs'] == 1 and data['tokens_in'] == 7
    assert data['cost_usd'] == pytest.approx(.007)
    assert sum(b['runs'] for b in data['buckets']) == 1
    assert {k: data[k] for k in scope} == scope
    assert data['scope_version'] == 2
    response = client.get('/internal/usage/recent', params={**scope, 'limit': 1}, headers=headers)
    assert response.status_code == 200
    assert response.json()['calls'][0]['tokens_in'] == 7
    for path in ('/internal/usage', '/internal/usage/recent'):
        for invalid in ({'project_id': 1}, {'environment_id': 10}, {'project_id': 0, 'environment_id': 10}):
            assert client.get(path, params={'caller': 'acme', **invalid}, headers=headers).status_code == 400


def test_scoped_metering_outage_is_unavailable_not_successful_zero(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError('database unavailable')
    monkeypatch.setattr(host_store, '_get_pool', unavailable)
    client = TestClient(auth_proxy.app)
    for path in ('/internal/usage', '/internal/usage/recent'):
        result = client.get(path, params={'caller': 'acme', 'project_id': 1, 'environment_id': 2},
                            headers={'x-internal-secret': 's3cret'})
        assert result.status_code == 503
        assert result.json() == {'error': 'ledger_unavailable'}


def test_plaintext_upstream_never_receives_trusted_scope_secret(monkeypatch):
    _upstream(monkeypatch)
    monkeypatch.setattr(cpc, 'ALLOW_INSECURE_HTTP', False)
    monkeypatch.setattr(auth_proxy, 'UPSTREAM', 'http://router.test')
    async def auth(token):
        return {'ok': True, 'caller': 'transport-fixture', 'tenant_id': 1, 'digest': 'a' * 64, 'meta': {}}
    async def route(*args, **kwargs):
        return {'route': 'route:production', 'revision': 1, 'policy_id': 'a' * 64,
                'policy_ir': ['policy'], 'execution': {}}
    monkeypatch.setattr(auth_proxy, '_caller_auth_async', auth)
    monkeypatch.setattr(cpc, 'resolve_route', route)
    monkeypatch.setattr(auth_proxy, '_rate_ok', lambda *args: True)
    result = _post_chat(TestClient(auth_proxy.app), 'fixture')
    assert result.status_code == 503
    assert result.json()['error']['code'] == 'bridge_transport_unavailable'
    assert auth_proxy._client.requests == []


@pytest.mark.parametrize('model', [None, '', 'auto'])
@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses'])
def test_automatic_key_resolves_default_route_without_caller_policy(monkeypatch, model, path):
    require_host_store()
    _cp(monkeypatch, [{'active': True, 'consumer': 'auto-app', 'tenant_id': 7,
        'scope_version': 2, 'project_id': 8, 'environment_id': 9}])
    upstream = _upstream(monkeypatch)
    async def resolve(tenant_id, name, **scope):
        assert name == '__key_default__' and scope['environment_id'] == 9
        return {'route': 'route:bound', 'revision': 1, 'policy_id': 'a' * 64,
            'policy_ir': ['policy'], 'execution': {'automatic': {'trusted': True}, 'automatic_mode': 'shadow'}}
    monkeypatch.setattr(cpc, 'resolve_route', resolve)
    body = {'messages': [], '_auto_contract': {'forged': True}, 'flow_ir': ['forged']}
    if model is not None:
        body['model'] = model
    result = TestClient(auth_proxy.app).post(path, headers={'Authorization': 'Bearer automatic-key'}, json=body)
    assert result.status_code == 200, result.text
    sent = json.loads(upstream.requests[0]['body'])
    assert sent['model'] == 'route:bound' and 'flow_ir' not in sent
    assert sent['_auto_contract'] == {'automatic': {'trusted': True}, 'automatic_mode': 'shadow'}


def test_scoped_usage_report_records_published_no_candidates(monkeypatch, host_store_clean):
    caller = {"active": True, "consumer": "acme", "tenant_id": 7,
              "scope_version": 2, "project_id": 8, "environment_id": 9}
    _cp(monkeypatch, [caller, {**caller, "env": {}}])
    async def resolve(*args, **kwargs):
        return {"route": "route:production", "revision": 1, "policy_id": "a" * 64,
                "policy_ir": ["policy"], "execution": {}}

    monkeypatch.setattr(cpc, "resolve_route", resolve)
    upstream = _upstream(monkeypatch)

    class NoCandidates(_FakeUpstreamResp):
        status_code = 503

        async def aread(self):
            return b'{"error":{"type":"upstream_error","code":"exhausted: no_candidates"}}'

    async def send(req, stream=True):
        return NoCandidates()

    monkeypatch.setattr(upstream, "send", send)
    client = TestClient(auth_proxy.app)
    result = _post_chat(client, "report-test-key")
    assert result.status_code == 503, result.text
    assert result.json()["error"]["code"] == "exhausted: no_candidates", result.text
    host_store_clean._write_q.join()
    start = int(time.time()) // 3600 * 3600 - 3600
    with host_store_clean._get_pool().connection() as conn:
        conn.execute("UPDATE calls SET ts = %s WHERE caller = 'acme'", [start])
    host_store_clean.rollup_analytics(start, start + 3600)

    headers = {"x-internal-secret": "s3cret"}
    params = {"caller": "acme", "project_id": 8, "environment_id": 9,
              "since_ts": start, "until_ts": start + 3600}
    path = "/internal/usage/report"
    response = client.get(path, params=params, headers=headers)
    assert response.status_code == 200, response.text
    report = response.json()
    assert (report["requests"], report["errors"], report["cost_usd"], report["covered_hours"]) == (1, 1, 0, 1)
    assert report["no_candidates_by_route"] == [{"route": "route:production", "no_candidates": 1}]
    assert client.get(path, params=params).status_code == 403
    assert client.get(path, params={**params, "project_id": 0}, headers=headers).status_code == 400
    assert client.get(path, params={**params, "since_ts": start + 1}, headers=headers).status_code == 400


# ---- a key bound to one route (UNH-163) ---------------------------------------

_BOUND_SCOPE = {'scope_version': 2, 'tenant_id': 7, 'project_id': 8, 'environment_id': 9}


class _BoundKeyCP:
    """Control plane for a key bound to route `compact`, as the real one answers.

    `compact` and `gv-copy` are live; `paused` and anything else is a 404. A
    live route other than the bound one is refused with 403 and a reason."""

    def __init__(self):
        self.asked = []

    async def get(self, url, params=None, headers=None):
        if '/routes/' not in url:
            return _FakeCPResp(200, {'active': True, 'consumer': 'bound-app', 'tenant_id': 7,
                                     'project_id': 8, 'environment_id': 9, 'scope_version': 2})
        slug = url.rsplit('/', 1)[1]
        self.asked.append(slug)
        request = httpx.Request('GET', url)
        if slug == 'gv-copy':
            return httpx.Response(403, request=request, json={
                'error': 'This key is bound to another route',
                'reason': 'route_not_allowed', 'allowed_route': 'compact'})
        if slug not in {'compact', '__key_default__'}:
            return httpx.Response(404, request=request, json={'error': 'not found'})
        return httpx.Response(200, request=request, json={
            **_BOUND_SCOPE, 'route': 'route:compact', 'revision': 2, 'policy_id': 'a' * 64,
            'policy_ir': ['policy', ['top'], ['zero'], ['ordered'], ['id'], ['always', {'action': 'abort'}]],
            'execution': {'timeout_ms': 8000, 'first_token_timeout_ms': 8000}})


def _bound_key_post(monkeypatch, model):
    require_host_store()
    cp = _BoundKeyCP()
    monkeypatch.setattr(cpc, '_client', cp)
    upstream = _upstream(monkeypatch)
    body = {'messages': []} if model is None else {'model': model, 'messages': []}
    response = TestClient(auth_proxy.app).post(
        '/v1/chat/completions', headers={'Authorization': 'Bearer bound-key'}, json=body)
    return response, upstream, cp


def test_bound_key_calling_another_live_route_is_403_naming_its_route(monkeypatch):
    response, upstream, cp = _bound_key_post(monkeypatch, 'route:gv-copy')
    assert cp.asked == ['gv-copy']
    assert response.status_code == 403, response.text
    error = response.json()['error']
    assert error['code'] == 'caller_route_not_allowed' and error['type'] == 'auth_error'
    assert 'route:compact' in error['message']
    assert upstream.requests == []


@pytest.mark.parametrize('model', ['route:compact', None, '', 'auto'])
def test_bound_key_calling_its_own_route_or_no_model_is_served(monkeypatch, model):
    response, upstream, _ = _bound_key_post(monkeypatch, model)
    assert response.status_code == 200, response.text
    assert json.loads(upstream.requests[0]['body'])['model'] == 'route:compact'


@pytest.mark.parametrize('model', ['route:ghost', 'route:paused'])
def test_a_404_without_a_reason_is_still_503(monkeypatch, model):
    response, upstream, _ = _bound_key_post(monkeypatch, model)
    assert response.status_code == 503, response.text
    assert response.json()['error']['code'] == 'route_unavailable'
    assert upstream.requests == []


# ---- a refused route says how to fix the request -------------------------------

class _ReasonCP(_BoundKeyCP):
    def __init__(self, status, payload):
        super().__init__()
        self.answer = status, payload

    async def get(self, url, params=None, headers=None):
        if '/routes/' not in url:
            return await super().get(url, params=params, headers=headers)
        status, payload = self.answer
        return httpx.Response(status, request=httpx.Request('GET', url), json=payload)


def _refused(monkeypatch, body, answer=(500, {}), path='/v1/chat/completions'):
    require_host_store()
    monkeypatch.setattr(cpc, '_client', _ReasonCP(*answer))
    upstream = _upstream(monkeypatch)
    response = TestClient(auth_proxy.app).post(path, headers={'Authorization': 'Bearer bound-key'}, json=body)
    assert upstream.requests == []
    return response.status_code, response.json()['error']


@pytest.mark.parametrize('path', ['/v1/chat/completions', '/v1/responses', '/v1/compact'])
@pytest.mark.parametrize('body', [{}, {'model': None}, {'model': ''}, {'model': 'auto'}])
def test_missing_model_without_a_default_route_asks_for_model(monkeypatch, path, body):
    status, error = _refused(monkeypatch, {'messages': [], **body},
                             (404, {'error': 'x', 'reason': 'no_default_route'}), path)
    assert status == 400
    assert (error['code'], error['type'], error['param']) == ('model_required', 'invalid_request_error', 'model')
    assert '"model": "route:' in error['message'] and 'GET /v1/models' in error['message']


def test_unknown_route_is_404_naming_it(monkeypatch):
    status, error = _refused(monkeypatch, {'model': 'route:ghost'},
                             (404, {'error': 'x', 'reason': 'route_not_found', 'route': 'ghost'}))
    assert status == 404
    assert (error['code'], error['type'], error['param']) == ('route_not_found', 'invalid_request_error', 'model')
    assert 'route:ghost' in error['message'] and 'GET /v1/models' in error['message']


@pytest.mark.parametrize('body', [{}, {'model': 'route:compact'}])
def test_a_bound_key_whose_route_is_unpublished_is_not_sent_to_other_routes(monkeypatch, body):
    status, error = _refused(monkeypatch, body, (404, {
        'error': 'x', 'reason': 'route_not_found', 'route': 'compact', 'bound': True}))
    assert status == 404 and error['code'] == 'route_not_found'
    assert 'only route' in error['message'] and 'route:compact' in error['message']
    assert '__key_default__' not in error['message'] and '/v1/models' not in error['message']


def test_a_stale_group_alias_points_to_the_key_group(monkeypatch):
    status, error = _refused(monkeypatch, {'model': 'route:support'},
                             (404, {'error': 'x', 'reason': 'route_alias_unavailable'}))
    assert status == 404 and error['code'] == 'route_not_found'
    assert 'route:support' in error['message'] and 'aliases' in error['message']


@pytest.mark.parametrize('body', [
    {'model': 'policy:auto', 'policy_ir': ['policy']}, {'model': 'family:jev-1.14'}, {'model': 'gpt-6.2-sol'}])
def test_model_that_is_not_a_route_is_echoed_with_the_fix(monkeypatch, body):
    status, error = _refused(monkeypatch, body)
    assert status == 400 and error['code'] == 'route_required' and error['param'] == 'model'
    assert body['model'] in error['message'] and '"model": "route:' in error['message']
    assert ('policy_ir' in error['message']) == (body['model'] != 'gpt-6.2-sol')


def test_a_long_model_is_not_echoed_whole(monkeypatch):
    _, error = _refused(monkeypatch, {'model': 'x' * 5000})
    assert len(error['message']) < 600


def test_get_on_an_unsupported_endpoint_does_not_ask_for_a_body(monkeypatch):
    monkeypatch.setattr(cpc, '_client', _BoundKeyCP())
    require_host_store()
    response = TestClient(auth_proxy.app).get('/v1/embeddings', headers={'Authorization': 'Bearer bound-key'})
    assert response.status_code == 400 and response.json()['error']['code'] == 'endpoint_not_supported'


def test_unsupported_endpoint_is_not_reported_as_a_missing_route(monkeypatch):
    status, error = _refused(monkeypatch, {'model': 'route:compact'}, path='/v1/embeddings')
    assert status == 400 and error['code'] == 'endpoint_not_supported'
    assert '/v1/embeddings' in error['message'] and '/v1/chat/completions' in error['message']


def test_a_model_with_broken_unicode_is_still_answered(monkeypatch):
    monkeypatch.setattr(cpc, '_client', _BoundKeyCP())
    require_host_store()
    response = TestClient(auth_proxy.app).post('/v1/chat/completions', content=b'{"model": "\\ud800"}',
                                               headers={'Authorization': 'Bearer bound-key'})
    assert response.status_code == 400 and response.json()['error']['code'] == 'route_required'


def test_an_unpublished_default_route_does_not_claim_to_be_the_only_one(monkeypatch):
    _, error = _refused(monkeypatch, {}, (404, {'reason': 'route_not_found', 'route': 'compact'}))
    assert "default route, route:compact," in error['message'] and 'only route' not in error['message']
