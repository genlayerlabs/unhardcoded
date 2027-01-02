"""Unit tests for control_plane_client (no Postgres, no network).

The HTTP boundary is a fake async client monkeypatched onto the module-level
`_client` (suite convention — no respx). Feature flags are monkeypatched module
attributes; every test starts from reset_for_tests().
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import control_plane_client as cpc  # noqa: E402


class _FakeResp:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=None, response=None)


class _FakeClient:
    """Scripted responses per URL prefix; records every call."""

    def __init__(self, responses):
        # responses: list of _FakeResp | Exception, consumed in order
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def post(self, url, json, headers=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        return self.responses.pop(0)

    async def get(self, url, params=None, headers=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    cpc.reset_for_tests()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "http://cp.test")
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "s3cret")
    yield
    cpc.reset_for_tests()


def _install(monkeypatch, responses) -> _FakeClient:
    fake = _FakeClient(responses)
    monkeypatch.setattr(cpc, "_client", fake)
    return fake


def _active(consumer="acme", tenant_id=7, rate=None, burst=None):
    return {"active": True, "consumer": consumer, "tenant_id": tenant_id,
            "rate_per_min": rate, "burst": burst}


DIGEST = "ab" * 32


# ---- resolve_key -------------------------------------------------------------

def test_feature_off_returns_none_without_http(monkeypatch):
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "")
    fake = _install(monkeypatch, [])
    out = asyncio.run(cpc.resolve_key(DIGEST))
    assert out is None
    assert fake.calls == []


@pytest.mark.parametrize("guidance,url,expected", [
    ("  Reduce request frequency.  ", None, ("Reduce request frequency.", None)),
    (None, " https://example.com/limits ", (None, "https://example.com/limits")),
    ("", "javascript:alert(1)", (None, None)),
    ("a" * 513, "https://example.com/" + "a" * 2048, (None, None)),
    ("bad\ud800", "https://user:pass@example.com/limits", (None, None)),
    ({"text": "unexpected"}, "https://[invalid", (None, None)),
])
def test_resolve_validates_optional_rate_limit_guidance(guidance, url, expected):
    entry = cpc._parse_resolved({**_active(), "rate_limit_guidance": guidance,
                                 "rate_limit_help_url": url})
    assert entry.active
    assert (entry.rate_limit_guidance, entry.rate_limit_help_url) == expected


def test_resolve_fetches_then_serves_from_cache(monkeypatch):
    fake = _install(monkeypatch, [_FakeResp(200, _active(rate=60, burst=20))])
    first = asyncio.run(cpc.resolve_key(DIGEST))
    assert first.active and first.consumer == "acme" and first.tenant_id == 7
    assert first.rate_per_min == 60 and first.burst == 20
    second = asyncio.run(cpc.resolve_key(DIGEST))
    assert second is first
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"].endswith("/internal/keys/resolve")
    assert call["params"] == {"sha256": DIGEST, "scope_version": "2", "automatic_version": "1",
                              "allowed_ips_version": "1"}
    assert call["headers"] == {"x-internal-secret": "s3cret"}


@pytest.mark.parametrize('extra', [
    {'scope_version': 2, 'project_id': 4},
    {'scope_version': 2, 'project_id': 4, 'environment_id': 0},
    {'scope_version': 2, 'project_id': True, 'environment_id': 9},
    {'scope_version': 2, 'project_id': '4', 'environment_id': 9},
    {'scope_version': 3, 'project_id': 4, 'environment_id': 9},
    {'project_id': 4, 'environment_id': 9},
])
def test_partial_unknown_or_malformed_scopes_never_downgrade(extra):
    assert not cpc._parse_resolved({**_active(), **extra}).active


def test_scoped_identity_survives_cache(monkeypatch):
    _install(monkeypatch, [_FakeResp(200, {**_active(), 'scope_version': 2, 'project_id': 4, 'environment_id': 9})])
    first = asyncio.run(cpc.resolve_key(DIGEST))
    assert first.active and first.scope_version == 2
    assert first.project_id == 4 and first.environment_id == 9
    assert asyncio.run(cpc.resolve_key(DIGEST)) is first


def test_scoped_credentials_require_echoed_matching_scope(monkeypatch):
    identity = {'scope_version': 2, 'tenant_id': 7, 'project_id': 4, 'environment_id': 9}
    fake = _install(monkeypatch, [_FakeResp(200, {**identity, 'env': {'OPENAI_API_KEY': 'private'}, 'connections': {}})])
    assert asyncio.run(cpc.tenant_connections(7, {'OPENAI_API_KEY'}, project_id=4, environment_id=9))[0] == {'OPENAI_API_KEY': 'private'}
    assert '/projects/4/environments/9/provider-env' in fake.calls[0]['url']
    for extra in ({'environment_id': 10}, {'scope_version': 1}, {'project_id': '4'}):
        _install(monkeypatch, [_FakeResp(200, {**identity, **extra, 'env': {}, 'connections': {}})])
        with pytest.raises(cpc.RouteUnavailable):
            asyncio.run(cpc.tenant_connections(7, set(), project_id=4, environment_id=9))


def test_scoped_route_rechecks_key_on_every_request(monkeypatch):
    identity = {'scope_version': 2, 'tenant_id': 7, 'project_id': 4, 'environment_id': 9}
    contract = {**identity, 'policy_ir': ['policy'], 'policy_id': 'a'*64, 'revision': 1, 'execution': {}}
    fake = _install(monkeypatch, [_FakeResp(200, contract), _FakeResp(403, {})])
    assert asyncio.run(cpc.resolve_route(7, 'assistant', project_id=4, environment_id=9, key_digest=DIGEST))['revision'] == 1
    with pytest.raises(cpc.RouteUnavailable):
        asyncio.run(cpc.resolve_route(7, 'assistant', project_id=4, environment_id=9, key_digest=DIGEST))
    assert len(fake.calls) == 2
    assert all(call['params'] == {'key_sha256': DIGEST, 'automatic_version': '1', 'scope_budgets': '1',
                                  'shared_allowance_settings': '1'} for call in fake.calls)


def test_negative_answer_is_cached(monkeypatch):
    fake = _install(monkeypatch, [_FakeResp(200, {"active": False})])
    first = asyncio.run(cpc.resolve_key(DIGEST))
    assert first is not None and first.active is False
    second = asyncio.run(cpc.resolve_key(DIGEST))
    assert second.active is False
    assert len(fake.calls) == 1


def test_ttl_expiry_revalidates_and_definitive_no_replaces_positive(monkeypatch):
    fake = _install(monkeypatch, [_FakeResp(200, _active()),
                                  _FakeResp(200, {"active": False})])
    assert asyncio.run(cpc.resolve_key(DIGEST)).active is True
    monkeypatch.setattr(cpc, "RESOLVE_TTL_S", 0.0)   # everything positive expired
    out = asyncio.run(cpc.resolve_key(DIGEST))
    assert out.active is False                        # revoked upstream wins
    assert len(fake.calls) == 2


def test_stale_grace_serves_positive_on_transport_error_only(monkeypatch):
    fake = _install(monkeypatch, [_FakeResp(200, _active()),
                                  httpx.ConnectError("down"),
                                  httpx.ConnectError("down")])
    assert asyncio.run(cpc.resolve_key(DIGEST)).active is True
    monkeypatch.setattr(cpc, "RESOLVE_TTL_S", 0.0)
    # CP unreachable inside the grace window -> stale positive keeps working
    assert asyncio.run(cpc.resolve_key(DIGEST)).consumer == "acme"
    # grace exhausted -> None (caller 401s)
    monkeypatch.setattr(cpc, "RESOLVE_STALE_GRACE_S", 0.0)
    assert asyncio.run(cpc.resolve_key(DIGEST)) is None
    assert len(fake.calls) == 3


def test_negative_entries_get_no_grace(monkeypatch):
    _install(monkeypatch, [_FakeResp(200, {"active": False}),
                           httpx.ConnectError("down")])
    assert asyncio.run(cpc.resolve_key(DIGEST)).active is False
    monkeypatch.setattr(cpc, "NEGATIVE_TTL_S", 0.0)
    assert asyncio.run(cpc.resolve_key(DIGEST)) is None


def test_5xx_counts_as_unreachable(monkeypatch):
    _install(monkeypatch, [_FakeResp(200, _active()), _FakeResp(500, {})])
    assert asyncio.run(cpc.resolve_key(DIGEST)).active is True
    monkeypatch.setattr(cpc, "RESOLVE_TTL_S", 0.0)
    assert asyncio.run(cpc.resolve_key(DIGEST)).consumer == "acme"   # stale grace


def test_single_flight_coalesces_concurrent_resolves(monkeypatch):
    fake = _FakeClient([])
    started = asyncio.Event()

    async def slow_get(url, params=None, headers=None):
        fake.calls.append({"url": url})
        started.set()
        await asyncio.sleep(0.02)
        return _FakeResp(200, _active())

    fake.get = slow_get
    monkeypatch.setattr(cpc, "_client", fake)

    async def run():
        return await asyncio.gather(cpc.resolve_key(DIGEST), cpc.resolve_key(DIGEST))

    a, b = asyncio.run(run())
    assert a.consumer == b.consumer == "acme"
    assert len(fake.calls) == 1


def test_malformed_body_is_a_definitive_negative(monkeypatch):
    _install(monkeypatch, [_FakeResp(200, ValueError("not json"))])
    out = asyncio.run(cpc.resolve_key(DIGEST))
    assert out is not None and out.active is False


# ---- tenant_env --------------------------------------------------------------

def test_tenant_env_filters_through_allowlist_and_caches(monkeypatch):
    fake = _install(monkeypatch, [_FakeResp(200, {"env": {
        "OPENAI_API_KEY": "sk-tenant", "EVIL_PATH_OVERRIDE": "x",
        "ANTHROPIC_API_KEY": ""}})])
    env = asyncio.run(cpc.tenant_env(7))
    assert env == {"OPENAI_API_KEY": "sk-tenant"}   # allowlist + empty dropped
    assert asyncio.run(cpc.tenant_env(7)) == env
    assert len(fake.calls) == 1
    assert fake.calls[0]["url"].endswith("/internal/tenants/7/provider-env")


def test_tenant_env_outage_returns_empty_scope(monkeypatch):
    _install(monkeypatch, [httpx.ConnectError("down")])
    assert asyncio.run(cpc.tenant_env(9)) == {}


def test_tenant_env_stale_grace_then_empty(monkeypatch):
    _install(monkeypatch, [_FakeResp(200, {"env": {"OPENAI_API_KEY": "sk-t"}}),
                           httpx.ConnectError("down"),
                           httpx.ConnectError("down")])
    assert asyncio.run(cpc.tenant_env(7)) == {"OPENAI_API_KEY": "sk-t"}
    monkeypatch.setattr(cpc, "TENANT_ENV_TTL_S", 0.0)
    assert asyncio.run(cpc.tenant_env(7)) == {"OPENAI_API_KEY": "sk-t"}   # grace
    monkeypatch.setattr(cpc, "TENANT_ENV_STALE_GRACE_S", 0.0)
    assert asyncio.run(cpc.tenant_env(7)) == {}


# ---- env_get / context isolation ---------------------------------------------

def test_env_get_never_falls_back_to_platform_in_tenant_scope(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-platform")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-platform-router")
    assert cpc.env_get("OPENAI_API_KEY") == "sk-platform"
    token = cpc.activate_tenant_env({"OPENAI_API_KEY": "sk-tenant"})
    try:
        assert cpc.env_get("OPENAI_API_KEY") == "sk-tenant"
        assert cpc.env_get("OPENROUTER_API_KEY") is None
    finally:
        cpc.reset_tenant_env(token)
    assert cpc.env_get("OPENAI_API_KEY") == "sk-platform"


def test_env_get_isolation_across_tasks(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-platform")
    seen: dict[str, str | None] = {}

    async def tenant_task(name: str, key: str | None):
        if key is not None:
            cpc.activate_tenant_env({"OPENAI_API_KEY": key})
        await asyncio.sleep(0.01)

        async def child():
            seen[name] = cpc.env_get("OPENAI_API_KEY")

        # tasks created AFTER activation copy the context (streaming/flow nodes)
        await asyncio.create_task(child())

    async def run():
        await asyncio.gather(tenant_task("a", "sk-a"), tenant_task("b", "sk-b"),
                             tenant_task("none", None))

    asyncio.run(run())
    assert seen == {"a": "sk-a", "b": "sk-b", "none": "sk-platform"}


# ---- internal_secret_ok --------------------------------------------------------

def test_internal_secret_ok(monkeypatch):
    assert cpc.internal_secret_ok({"x-internal-secret": "s3cret"}) is True
    assert cpc.internal_secret_ok({"x-internal-secret": "wrong"}) is False
    assert cpc.internal_secret_ok({}) is False
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "")
    assert cpc.internal_secret_ok({"x-internal-secret": ""}) is False


def test_trusted_transport_requires_tls_without_explicit_local_opt_in(monkeypatch):
    monkeypatch.setattr(cpc, 'ALLOW_INSECURE_HTTP', False)
    assert cpc.trusted_transport_ok('https://router.internal:18080')
    for url in ('http://router:18080', 'ftp://router', 'https://user:secret@router', 'https:///path', 'https://router?secret=x'):
        assert not cpc.trusted_transport_ok(url)
    monkeypatch.setattr(cpc, 'ALLOW_INSECURE_HTTP', True)
    assert cpc.trusted_transport_ok('http://router:18080')
    assert not cpc.trusted_transport_ok('ftp://router')


def test_plaintext_control_plane_sends_no_secret(monkeypatch):
    monkeypatch.setattr(cpc, 'CONTROL_PLANE_URL', 'http://cp.test')
    monkeypatch.setattr(cpc, 'ALLOW_INSECURE_HTTP', False)
    class NoNetwork:
        async def get(self, *args, **kwargs):
            pytest.fail('plaintext bridge must fail before sending headers')
    monkeypatch.setattr(cpc, '_client', NoNetwork())
    assert asyncio.run(cpc._fetch_resolve('a' * 64)) is None
    with pytest.raises(cpc.RouteUnavailable):
        asyncio.run(cpc.tenant_connections(1, set(), project_id=2, environment_id=3))
    with pytest.raises(cpc.RouteUnavailable):
        asyncio.run(cpc.resolve_route(1, 'assistant', project_id=2, environment_id=3, key_digest='a' * 64))


def test_saved_structured_probe_uses_only_selected_connection(monkeypatch):
    bedrock = {"access_key_id": "sample", "secret_access_key": "sample", "region": "eu-west-1"}
    _install(monkeypatch, [_FakeResp(200, {
        "tenant_id": 7, "provider_id": "bedrock_market", "connection_ref": "saved",
        "env": {"OPENAI_API_KEY": "unrelated"},
        "connections": {"bedrock": bedrock, "antseed": {"token": "unrelated"}},
    })])
    result = asyncio.run(cpc.probe_connection(
        7, "bedrock_market", "saved", auth_env=None, structured="bedrock",
    ))
    assert result == ({}, {"bedrock": bedrock})


# ---- a key bound to another route (UNH-163) ------------------------------------

class _StatusResp(_FakeResp):
    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("boom", request=httpx.Request("GET", "http://cp.test"),
                                        response=httpx.Response(self.status_code))


def _resolve_scoped(monkeypatch, status, payload):
    _install(monkeypatch, [_StatusResp(status, payload)])
    return asyncio.run(cpc.resolve_route(7, "gv-copy", project_id=4, environment_id=9, key_digest=DIGEST))


def test_resolve_route_403_with_reason_names_the_allowed_route(monkeypatch):
    with pytest.raises(cpc.RouteNotAllowed) as caught:
        _resolve_scoped(monkeypatch, 403, {"reason": "route_not_allowed", "allowed_route": "compact"})
    assert caught.value.allowed_route == "compact"
    assert "route:compact" in str(caught.value)


@pytest.mark.parametrize("status,payload", [
    (403, {"error": "Application key is not authorized in this environment"}),
    (403, {"reason": "something_else", "allowed_route": "compact"}),
    (403, ValueError("not json")),
    (404, {"reason": "route_not_allowed", "allowed_route": "compact"}),
    (503, {"error": "Invalid published contract"}),
])
def test_resolve_route_other_refusals_stay_unavailable(monkeypatch, status, payload):
    with pytest.raises(cpc.RouteUnavailable) as caught:
        _resolve_scoped(monkeypatch, status, payload)
    assert not isinstance(caught.value, cpc.RouteNotAllowed)


def test_resolve_route_403_with_a_malformed_allowed_route_names_nothing(monkeypatch):
    with pytest.raises(cpc.RouteNotAllowed) as caught:
        _resolve_scoped(monkeypatch, 403, {"reason": "route_not_allowed", "allowed_route": "Not A Slug!"})
    assert caught.value.allowed_route is None
    assert "Slug" not in str(caught.value)


@pytest.mark.parametrize("status,payload", [
    (404, {"error": "not found"}),
    (404, {"reason": "something_else"}),
    (404, {"reason": ["route_not_found"]}),
    (404, ["route_not_found"]),
    (404, ValueError("not json")),
    (500, {"reason": "no_default_route"}),
])
def test_resolve_route_unexplained_failures_do_not_blame_the_request(monkeypatch, status, payload):
    with pytest.raises(cpc.RouteUnavailable) as caught:
        _resolve_scoped(monkeypatch, status, payload)
    assert not isinstance(caught.value, cpc.RouteRequestInvalid)


def test_route_not_found_with_a_malformed_route_names_nothing(monkeypatch):
    _install(monkeypatch, [_StatusResp(404, {"reason": "route_not_found", "route": "Not A Slug!"})])
    with pytest.raises(cpc.RouteRequestInvalid) as caught:
        asyncio.run(cpc.resolve_route(7, "__key_default__", project_id=4, environment_id=9, key_digest=DIGEST))
    assert "Slug" not in str(caught.value) and "__key_default__" not in str(caught.value)


def test_credentials_are_read_again_when_the_pod_that_answered_is_going_away(monkeypatch):
    """A stopping control-plane pod answers 502 on a connection the router
    holds, or the connection fails. One more try reaches a pod that serves."""
    identity = {'scope_version': 2, 'tenant_id': 7, 'project_id': 4, 'environment_id': 9}
    good = _FakeResp(200, {**identity, 'env': {'OPENAI_API_KEY': 'private'}, 'connections': {}})

    fake = _install(monkeypatch, [_FakeResp(502, {}), good])
    assert asyncio.run(cpc.tenant_connections(7, {'OPENAI_API_KEY'}, project_id=4, environment_id=9))[0] == {'OPENAI_API_KEY': 'private'}
    assert len(fake.calls) == 2

    fake = _install(monkeypatch, [_FakeResp(502, {}), _FakeResp(502, {})])
    with pytest.raises(cpc.RouteUnavailable):
        asyncio.run(cpc.tenant_connections(7, set(), project_id=4, environment_id=9))
    assert len(fake.calls) == 2  # once more, not a loop

    fake = _install(monkeypatch, [_FakeResp(403, {})])
    with pytest.raises(cpc.CredentialsWithheld):
        asyncio.run(cpc.tenant_connections(7, set(), project_id=4, environment_id=9))
    assert len(fake.calls) == 1  # a refusal is an answer

