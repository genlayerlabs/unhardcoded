"""Cross-replica admission and per-pod overload behavior."""
from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("CALLER_KEYS_JSON", "{}")
os.environ.setdefault("CALLER_KEYS_SHA256_JSON", "{}")
os.environ.setdefault("CALLER_KEYS_BOOTSTRAP_JSON", "{}")

import auth_proxy  # noqa: E402
import host_store  # noqa: E402


def test_background_ledger_preserves_cost_provenance(host_store_clean, monkeypatch):
    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    rows = [
        (0.0, "reported", "openrouter", "reported"),
        (0.01, "computed", "openai", "estimated"),
        (0.0, "subscription", "codex", "estimated"),
        (0.02, None, "openai", "estimated"),
        (0.03, "reported", "flow", "estimated"),
        (None, None, "openai", "none"),
    ]
    now = int(time.time())
    for offset, (cost, basis, provider, _) in enumerate(rows):
        store.insert_call_async({"caller": "cost-test", "ts": now + offset,
                                 "cost_usd": cost, "cost_basis": basis, "provider": provider})
    store.insert_call_async({"caller": "cost-test", "ts": now + len(rows),
                             "cost_basis": "unknown_total", "provider": "codex",
                             "winning_inference_cost_usd": 0.0,
                             "winning_inference_cost_basis": "subscription",
                             "usage_cost_details": {"credential_origin": "managed",
                                                    "decision_provider": "openrouter",
                                                    "decision_cost_usd": 0.0,
                                                    "decision_cost_basis": "reported",
                                                    "decision_credential_origin": "tenant"}})
    store._write_q.join()
    usage = store.usage_rows(caller="cost-test")
    assert [(row["cost_usd"], row["cost_source"]) for row in usage] == [
        (cost, source) for cost, _, _, source in rows] + [(None, "none")]
    exported = store.usage_export("cost-test", now=now + 3600)["rows"]
    assert [(row["cost_usd"], row["cost_basis"], row["cost_source"]) for row in exported] == [
        (cost, basis, source) for cost, basis, _, source in rows] + [(None, "unknown_total", "none")]
    assert exported[-1]["winning_inference_cost_usd"] == 0.0
    assert exported[-1]["winning_inference_cost_basis"] == "subscription"
    assert exported[-1]["credential_origin"] == "managed"
    assert exported[-1]["decision_provider"] == "openrouter"
    assert exported[-1]["decision_cost_usd"] == 0.0
    assert exported[-1]["decision_cost_basis"] == "reported"
    assert exported[-1]["decision_credential_origin"] == "tenant"


def test_background_ledger_exports_served_model_and_latency(host_store_clean, monkeypatch):
    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    store.insert_call_async({"caller": "metadata-test", "requested_model": "route:default",
                             "served_model_id": "provider/model-v2", "latency_ms": 0.0})
    store.insert_call_async({"caller": "metadata-test", "requested_model": "route:default",
                             "status": 500})
    store._write_q.join()

    rows = store.usage_export("metadata-test", now=time.time() + 3600)["rows"]
    assert [(row["served_model_id"], row["latency_ms"]) for row in rows] == [
        ("provider/model-v2", 0.0), (None, None)]


def test_background_ledger_preserves_applied_rates(host_store_clean, monkeypatch):
    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    scope = {"project_id": 1, "environment_id": 2}
    rates = {"input_usd_per_million": 0.0, "output_usd_per_million": 2.5}
    row = {"caller": "rate-test", "decision_trace": scope}
    store.insert_call_async(row)
    store.insert_call_async({**row, **rates})
    store._write_q.join()

    priced, unknown = store.recent_calls(caller="rate-test", **scope, strict=True)
    assert {field: priced[field] for field in rates} == rates
    assert all(unknown[field] is None for field in rates)


def test_usage_key_groups_respect_retention_before_pruning(host_store_clean, monkeypatch):
    store = host_store_clean
    now = int(time.time())
    expired_key = "a" * 64
    retained_key = "b" * 64
    store.insert_call({"caller": "retention", "ts": now - 86460, "key_sha256": expired_key})
    store.insert_call({"caller": "retention", "ts": now - 60, "key_sha256": retained_key})

    monkeypatch.setattr(store, "_RETENTION_DAYS", 1)
    groups = store.usage_groups("key", caller="retention")
    assert [(group["key"], group["last_call_ts"]) for group in groups] == [
        (retained_key, now - 60)]


def test_dashboard_issued_digest_resolves_without_local_key(host_store_clean):
    token = "only-known-by-the-shared-store"
    digest = hashlib.sha256(token.encode()).hexdigest()
    old_plaintext = dict(auth_proxy.CALLER_KEYS)
    old_hashes = dict(auth_proxy.CALLER_KEY_HASHES)
    try:
        auth_proxy.CALLER_KEYS.clear()
        auth_proxy.CALLER_KEY_HASHES.clear()
        assert host_store.set_consumer_keys(
            {"shared": {"status": "active", "keys": [{
                "sha256_prefix": digest[:12], "status": "active"}]}},
            key_digests={digest: "shared"})

        decision = auth_proxy._caller_auth(token)
        assert decision["ok"] is True
        assert decision["caller"] == "shared"
        assert decision["storage"] == "host_store"
    finally:
        auth_proxy.CALLER_KEYS.clear()
        auth_proxy.CALLER_KEYS.update(old_plaintext)
        auth_proxy.CALLER_KEY_HASHES.clear()
        auth_proxy.CALLER_KEY_HASHES.update(old_hashes)


def test_provider_relay_updates_are_per_provider_and_reads_follow_catalog(host_store_clean):
    store = host_store_clean
    store.set_provider_relay("first", "http://relay.internal/v1")
    store.set_provider_relay("second", "https://relay.example/v1")
    store.set_provider_relay("first", "https://new-relay.example/v1")
    assert store.get_provider_relays(["first"]) == {"first": "https://new-relay.example/v1"}
    store.set_provider_relay("first", None)
    store.set_provider_relay("first", None)
    assert store.get_provider_relays(["first", "second"]) == {"second": "https://relay.example/v1"}


@pytest.mark.asyncio
async def test_capacity_queue_is_bounded_and_releases(monkeypatch):
    monkeypatch.setattr(auth_proxy, "MAX_PENDING_REQUESTS", 1)
    monkeypatch.setattr(auth_proxy, "CAPACITY_QUEUE_TIMEOUT_S", 1.0)
    monkeypatch.setattr(auth_proxy, "_capacity", asyncio.Semaphore(1))
    monkeypatch.setattr(auth_proxy, "_active_requests", 0)
    monkeypatch.setattr(auth_proxy, "_pending_requests", 0)

    assert await auth_proxy._capacity_acquire() is True
    waiter = asyncio.create_task(auth_proxy._capacity_acquire())
    for _ in range(100):
        if auth_proxy._pending_requests == 1:
            break
        await asyncio.sleep(0)
    assert auth_proxy._pending_requests == 1
    assert await auth_proxy._capacity_acquire() is False

    auth_proxy._capacity_release()
    assert await waiter is True
    auth_proxy._capacity_release()
    assert auth_proxy._active_requests == 0
    assert auth_proxy._pending_requests == 0


@pytest.mark.parametrize("method,path", [
    ("GET", "/v1/usage"),
    ("GET", "/v1/models"),
    ("GET", "/v1/session/example"),
    ("POST", "/v1/chat/completions"),
])
@pytest.mark.parametrize("with_guidance", [False, True])
def test_caller_rate_limit_reuses_resolved_metadata(monkeypatch, method, path, with_guidance):
    resolver = auth_proxy.control_plane_client
    monkeypatch.setattr(resolver, "enabled", lambda: True)
    monkeypatch.setattr(auth_proxy, "_caller_auth", lambda token: {"ok": False})
    monkeypatch.setattr(auth_proxy, "_consumer_meta", lambda caller: {"status": "active"})
    monkeypatch.setattr(auth_proxy, "CALLER_KEYS", {})
    monkeypatch.setattr(auth_proxy, "CALLER_KEY_HASHES", {})
    monkeypatch.setattr(auth_proxy, "_client", object())
    monkeypatch.setattr(auth_proxy, "_record_reject", lambda **kwargs: None)
    payload = {"active": True, "consumer": "limited", "tenant_id": 7,
               "rate_per_min": 60, "burst": 10}
    if path == "/v1/models":
        payload.update(scope_version=2, project_id=8, environment_id=9)
    expected = {"message": "caller rate limit exceeded", "type": "rate_limit_error",
                "code": "caller_rate_limit"}
    if with_guidance:
        payload.update(rate_limit_guidance="Reduce request frequency.",
                       rate_limit_help_url="https://example.com/limits")
        expected.update(guidance="Reduce request frequency.", help_url="https://example.com/limits")

    lookups = []

    async def resolve(digest):
        lookups.append(digest)
        return resolver._parse_resolved(payload)

    async def resolve_route(tenant_id, slug):
        return {"policy_ir": []}

    def consume(caller, rate, burst):
        assert (caller, rate, burst) == (f"{auth_proxy.CONTROL_PLANE_CALLER_PREFIX}limited", 60, 10)
        return False, True, 1.25

    monkeypatch.setattr(resolver, "resolve_key", resolve)
    monkeypatch.setattr(resolver, "resolve_route", resolve_route)
    monkeypatch.setattr(host_store, "consume_rate_token", consume)
    body = {"json": {"model": "route:production"}} if method == "POST" else {}
    response = TestClient(auth_proxy.app).request(
        method, path, headers={"Authorization": "Bearer limited"}, **body)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.json() == {"error": expected}
    assert lookups == [hashlib.sha256(b"limited").hexdigest()]


def test_proxy_sheds_excess_load_with_retry_after(monkeypatch):
    monkeypatch.setattr(auth_proxy, "_caller_auth", lambda _token: {
        "ok": True, "caller": "load", "digest": "a" * 64,
        "meta": {"status": "active"}})
    monkeypatch.setattr(
        auth_proxy, "_route_allowed", lambda _caller, _route, _meta=None: True)
    monkeypatch.setattr(
        auth_proxy, "_rate_ok", lambda _caller, _meta=None: (True, True, 0.0))
    monkeypatch.setattr(auth_proxy, "_client", object())
    monkeypatch.setattr(auth_proxy, "MAX_PENDING_REQUESTS", 0)
    monkeypatch.setattr(auth_proxy, "CAPACITY_QUEUE_TIMEOUT_S", 2.0)
    monkeypatch.setattr(auth_proxy, "_capacity", asyncio.Semaphore(0))
    monkeypatch.setattr(auth_proxy, "_active_requests", 1)
    monkeypatch.setattr(auth_proxy, "_pending_requests", 0)

    response = TestClient(auth_proxy.app).post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer load"},
        json={"model": "profile:default", "messages": []})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "2"
    assert response.json()["error"]["code"] == "router_overloaded"
    assert auth_proxy._active_requests == 1


@pytest.mark.asyncio
async def test_tenant_concurrency_is_bounded_per_tenant(monkeypatch):
    monkeypatch.setattr(auth_proxy, "MAX_INFLIGHT_REQUESTS_PER_TENANT", 1)
    monkeypatch.setattr(auth_proxy, "MAX_INFLIGHT_REQUESTS_BY_TENANT", {7: 2, 8: 0})
    monkeypatch.setattr(auth_proxy, "MAX_PENDING_REQUESTS", 1)
    monkeypatch.setattr(auth_proxy, "CAPACITY_QUEUE_TIMEOUT_S", 0.01)
    monkeypatch.setattr(auth_proxy, "_capacity", asyncio.Semaphore(3))
    monkeypatch.setattr(auth_proxy, "_active_requests", 0)
    monkeypatch.setattr(auth_proxy, "_pending_requests", 0)
    monkeypatch.setattr(auth_proxy, "_tenant_requests", {})

    assert auth_proxy._tenant_at_capacity(8)
    assert not auth_proxy._tenant_at_capacity(None)
    for tenant in (6, 7, 7):
        assert not auth_proxy._tenant_at_capacity(tenant)
        assert await auth_proxy._capacity_acquire(tenant)
    assert auth_proxy._tenant_at_capacity(6)
    assert auth_proxy._tenant_at_capacity(7)

    # A queued request counts against its tenant, and a timed out one stops counting.
    waiter = asyncio.create_task(auth_proxy._capacity_acquire(5))
    await asyncio.sleep(0)
    assert auth_proxy._tenant_at_capacity(5)
    assert await waiter is False
    assert not auth_proxy._tenant_at_capacity(5)
    cancelled = asyncio.create_task(auth_proxy._capacity_acquire(5))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    for tenant in (6, 7, 7):
        auth_proxy._capacity_release(tenant)
    assert auth_proxy._tenant_requests == {}
    assert auth_proxy._active_requests == 0


@pytest.mark.parametrize("raw", ["[]", '{"org": 1}', '{"1": -1}', '{"1": true}', '{"1": "2"}', '{"01": 1}', "{"])
def test_tenant_concurrency_overrides_reject_bad_configuration(raw):
    with pytest.raises(ValueError, match="MAX_INFLIGHT_REQUESTS_BY_TENANT"):
        auth_proxy._load_tenant_inflight(raw)


def test_prometheus_surface_has_autoscaling_and_availability_metrics(monkeypatch):
    monkeypatch.setattr(auth_proxy, "_active_requests", 7)
    monkeypatch.setattr(auth_proxy, "_pending_requests", 3)
    monkeypatch.setattr(auth_proxy, "MAX_INFLIGHT_REQUESTS", 30)
    auth_proxy._metric_request(200, 250.0)
    auth_proxy._metric_reject("router_overloaded")
    auth_proxy._metric_store_error("rate_limit")

    response = TestClient(auth_proxy.app).get("/metrics")
    assert response.status_code == 200
    assert "llm_router_inflight_requests 7" in response.text
    assert "llm_router_pending_requests 3" in response.text
    assert "llm_router_capacity_requests 30" in response.text
    assert 'llm_router_requests_total{status="200"}' in response.text
    assert 'llm_router_rejections_total{reason="router_overloaded"}' in response.text
    assert 'llm_router_store_errors_total{kind="rate_limit"}' in response.text



def test_fact_policy_adds_no_database_queries(host_store_clean, monkeypatch):
    from test_provider_facts import NOW, chat, make_router_client

    client, attempts, _ = make_router_client()
    host_store_clean.upsert_provider_fact("comput3", "eu_hosted", True, NOW)
    client.app.state.provider_facts.refresh()

    checkouts = []

    def unavailable():
        checkouts.append(1)
        raise RuntimeError("database offline")

    monkeypatch.setattr(host_store, "_get_pool", unavailable)
    assert chat(client).status_code == 200
    baseline = len(checkouts)
    checkouts.clear()
    attempts.clear()
    assert chat(client, "fact:eu_hosted").status_code == 200
    assert len(checkouts) == baseline
    assert attempts == ["comput3"]


def test_discovery_adds_no_synchronous_verdict_queries(host_store_clean, monkeypatch):
    """Ranking reads the verdicts that the source keeps in memory. Only the refresh,
    which is not on the request path, reads the store, and it is bounded."""
    from conftest import seed_peer_offers, seed_verdicts
    from sources.antseed import AntSeedSource

    family = "qwen3-235b-a22b"
    catalog = {"providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed",
                                         "base_url": "http://antseed:8378/v1",
                                         "market_price_cap": {"input": 1000, "output": 1000}}},
               "models": {family: {"capabilities": {"context": 32000}, "static_quality_hint": 0.9}}}
    seed_peer_offers([{"peerId": p, "providerPricing": {"x": {"services": {
        family: {"inputUsdPerMillion": 1, "outputUsdPerMillion": 2}}}}} for p in ("a", "b", "c")])
    seed_verdicts([("a", family, "DIFF", 38), ("b", family, "SAME", 38), ("c", family, "UNDETERMINED", 38)])
    source = AntSeedSource(catalog)

    asked = []
    for name in ("seller_verdicts", "seller_verdict_reads"):
        real = getattr(host_store, name)
        monkeypatch.setattr(host_store, name, lambda *a, _real=real, _name=name, **k: asked.append(_name) or _real(*a, **k))
    for _ in range(3):
        offers = source.offers_sync("antseed")
    assert [o["peer_id"] for o in offers][0] == "b" and "a" not in {o["peer_id"] for o in offers}
    assert asked == []
    source.refresh_verdicts()
    assert asked == ["seller_verdicts"]                     # the refresh reads once, without the display table


def _allowance(start, end, count):
    return {"period_start": start, "period_end": end, "request_count": count}


def test_shared_request_allowance_admits_only_available_slots(host_store_clean):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    store = host_store_clean
    now = int(time.time())
    allowance = _allowance(now - 1, now + 3600, 3)
    ready = Barrier(8)

    def reserve():
        ready.wait(timeout=5)
        return store.reserve_request_allowance(10, allowance)

    # Independent concurrent transactions contend on the shared tenant row.
    with ThreadPoolExecutor(8) as replicas:
        results = list(replicas.map(lambda _: reserve(), range(8)))
    reservations = {reservation for reservation, _ in results if reservation}
    assert len(reservations) == 3
    assert sum(reservation is not None for reservation, _ in results) == 3
    assert {end for _, end in results} == {now + 3600}
    assert store.reserve_request_allowance(11, allowance)[0] is not None


def test_request_allowance_expiry_and_rollover(host_store_clean, monkeypatch):
    from types import SimpleNamespace

    store = host_store_clean
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(store, "time", clock)
    now = 100
    allowance = _allowance(100, 8000, 1)
    abandoned, _ = store.reserve_request_allowance(10, allowance)
    assert abandoned
    now = 3699
    assert store.reserve_request_allowance(10, allowance) == (None, 8000)
    now = 3700
    replacement, _ = store.reserve_request_allowance(10, allowance)
    assert replacement and replacement != abandoned

    # A late release cannot return the replacement's slot.
    store.settle_request_allowance_async(abandoned, False)
    store.settle_request_allowance_async(replacement, True)
    assert store.reserve_request_allowance(10, allowance) == (None, 8000)

    now = 8000
    with pytest.raises(store.InvalidRequestAllowance):
        store.reserve_request_allowance(10, allowance)
    assert store.reserve_request_allowance(10, _allowance(8000, 9000, 1))[0]


@pytest.fixture
def tenant_allowance_route(host_store_clean, monkeypatch):
    import time

    import control_plane_client as cpc
    from test_auth_proxy_control_plane import _cp

    cpc.reset_for_tests()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "http://cp.test")
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "local-test")
    monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", True)
    cp = _cp(monkeypatch, [{"active": True, "consumer": "allowance-test", "tenant_id": 7}])
    now = int(time.time())
    metadata = {"request_allowance": _allowance(now - 1, now + 3600, 1)}
    get = cp.get

    async def get_with_allowance(url, **kwargs):
        response = await get(url, **kwargs)
        if "/routes/" in url:
            import httpx

            return httpx.Response(200, request=response.request, json={**response.json(), **metadata})
        return response

    monkeypatch.setattr(cp, "get", get_with_allowance)
    yield metadata
    cpc.reset_for_tests()


@pytest.mark.parametrize("failure", ["http", "chat_stream", "responses_stream"])
def test_failed_upstream_releases_tenant_slot(tenant_allowance_route, failure, monkeypatch):
    from test_auth_proxy_control_plane import _FakeUpstreamResp, _post_chat, _upstream

    upstream = _upstream(monkeypatch)
    client = TestClient(auth_proxy.app)
    if failure == "http":
        monkeypatch.setattr(_FakeUpstreamResp, "status_code", 502)
    else:
        async def stream(_self):
            if failure == "chat_stream":
                yield b'data: {"error":{"message":"failed"}}\n\n'
            else:
                yield b'data: {"type":"response.failed","response":{"status":"failed"}}\n\n'

        monkeypatch.setattr(_FakeUpstreamResp, "headers", {"content-type": "text/event-stream"})
        monkeypatch.setattr(_FakeUpstreamResp, "aiter_raw", stream, raising=False)

    assert _post_chat(client, "allowance-token").status_code == (502 if failure == "http" else 200)
    monkeypatch.setattr(_FakeUpstreamResp, "status_code", 200)
    monkeypatch.setattr(_FakeUpstreamResp, "headers", {"content-type": "application/json"})
    assert _post_chat(client, "allowance-token").status_code == 200
    refused = _post_chat(client, "allowance-token")
    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "request_allowance_exhausted"
    assert 3590 <= int(refused.headers["Retry-After"]) <= 3600
    assert len(upstream.requests) == 2


@pytest.mark.parametrize("subject", [None, "k:42"])
def test_exhausted_tenant_allowance_is_reported_in_refusal_feed(
        tenant_allowance_route, subject, monkeypatch):
    from test_auth_proxy_control_plane import _post_chat, _upstream

    if subject is not None:
        tenant_allowance_route["key"] = {"id": 42, "subject": subject}
    _upstream(monkeypatch)
    client = TestClient(auth_proxy.app)
    assert _post_chat(client, "allowance-token").status_code == 200

    monkeypatch.setattr(host_store, "_SYNC_WRITES", False)
    hour = int(time.time()) // 3600 * 3600
    assert _post_chat(client, "allowance-token").status_code == 429
    host_store._refusal_q.join()

    # Read through a separate client using the shared store.
    reader = TestClient(auth_proxy.app)
    params = {"tenant_id": 7, "since_ts": hour, "until_ts": hour + 7200}
    headers = {"x-internal-secret": "local-test"}
    response = reader.get("/internal/usage/refusals", params=params, headers=headers)
    assert response.status_code == 200
    assert [(group["subject"], group["reason"], group["count"])
            for group in response.json()["groups"]] == [(subject, "request_allowance_exhausted", 1)]
    other_tenant = reader.get("/internal/usage/refusals", params={**params, "tenant_id": 8},
                              headers=headers)
    assert other_tenant.status_code == 200
    assert other_tenant.json()["groups"] == []


@pytest.mark.parametrize("enabled,include_allowance", [(False, True), (True, False), (True, True)])
def test_tenant_allowance_only_checks_store_when_configured(
        tenant_allowance_route, enabled, include_allowance, monkeypatch):
    from test_auth_proxy_control_plane import _post_chat, _upstream

    upstream = _upstream(monkeypatch)
    monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", enabled)
    checks = []

    def store_unavailable(*args):
        checks.append(args)
        raise RuntimeError("database unavailable")

    if not include_allowance:
        tenant_allowance_route.clear()
    monkeypatch.setattr(host_store, "reserve_request_allowance", store_unavailable)
    response = _post_chat(TestClient(auth_proxy.app), "allowance-token")
    assert len(checks) == int(enabled and include_allowance)
    if enabled and include_allowance:
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "request_allowance_unavailable"
        assert not upstream.requests
    else:
        assert response.status_code == 200
        assert len(upstream.requests) == 1


@pytest.mark.asyncio
async def test_connection_check_limit_is_atomic_across_database_sessions(host_store_clean):
    reserve = host_store_clean.reserve_connection_check
    results = await asyncio.gather(*(asyncio.to_thread(reserve, 91, 12) for _ in range(4)))
    assert results.count(True) == 1
    assert await asyncio.to_thread(reserve, 92, 12)
    with host_store_clean._get_pool().connection() as conn:
        conn.execute("UPDATE connection_check_limits SET next_check = now() - interval '2 hours'")
    assert await asyncio.to_thread(reserve, 91, 12)
    with host_store_clean._get_pool().connection() as conn:
        assert conn.execute("SELECT tenant_id FROM connection_check_limits").fetchall() == [(91,)]


def test_scoped_usage_report_against_one_million_calls(host_store_clean):
    store = host_store_clean
    start = int(time.time()) // 3600 * 3600 - 7200
    end = start + 3600
    with store._get_pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO calls(ts, caller, provider_id, status, cost_usd, routing_summary)
            SELECT %s + i %% 3600,
                   CASE WHEN i <= 800000 THEN 'report' ELSE 'other-' || (i %% 1000) END,
                   CASE WHEN i %% 10 <> 0 THEN 'provider-a' END,
                   CASE WHEN i %% 10 = 0 THEN 503 ELSE 200 END,
                   CASE WHEN i %% 10 <> 0 THEN 0.000125 END,
                   CASE WHEN i %% 10 = 0
                        THEN '{"project_id":"1","environment_id":"2","route":"route:default","no_candidates":true}'::jsonb
                        ELSE '{"project_id":"1","environment_id":"2"}'::jsonb END
            FROM generate_series(1, 1000000) AS rows(i)
            """, [start])
    store.insert_call({"ts": start, "caller": "report", "cost_usd": 12,
                       "decision_trace": {"project_id": 9, "environment_id": 2}})
    store.insert_call({"ts": start, "caller": "report", "cost_usd": 12,
                       "decision_trace": {"project_id": 1, "environment_id": 9}})
    store.insert_call({"ts": end, "caller": "report", "cost_usd": 12,
                       "decision_trace": {"project_id": 1, "environment_id": 2}})
    store.rollup_analytics(start, end)

    with store._get_pool().connection() as conn:
        conn.execute("ANALYZE scoped_usage_hours")
        plan = conn.execute(
            "EXPLAIN (ANALYZE, FORMAT JSON) SELECT * FROM scoped_usage_hours"
            " WHERE caller = %s AND project_id = %s AND environment_id = %s"
            " AND bucket_start >= %s AND bucket_start < %s",
            ["report", "1", "2", start, end]).fetchone()[0][0]["Plan"]
    assert "scoped_usage_hours_pkey" in str(plan)
    assert plan["Actual Rows"] == 3

    report = store.scoped_usage_report("report", 1, 2, start, end)
    assert (report["requests"], report["errors"], report["cost_usd"]) == (800000, 80000, 90.0)
    assert report["by_provider"] == [
        {"provider_id": "provider-a", "requests": 720000, "errors": 0, "cost_usd": 90.0},
        {"provider_id": "unknown", "requests": 80000, "errors": 80000, "cost_usd": 0.0},
    ]
    assert report["no_candidates_by_route"] == [{"route": "route:default", "no_candidates": 80000}]
    assert report["covered_hours"] == 1
    assert store.scoped_usage_report("report", 1, 2, start, end + 3600)["covered_hours"] == 1

    store.rollup_analytics(start, end)
    rerun = store.scoped_usage_report("report", 1, 2, start, end)
    assert {**rerun, "oldest_refresh_ts": report["oldest_refresh_ts"]} == report


def test_provider_daily_spend_serializes_and_rolls_over(host_store_clean, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from threading import Barrier

    store = host_store_clean
    cap, amount = Decimal("0.30"), Decimal("0.10")
    monkeypatch.setattr(store, "_PROVIDER_SPEND_DAY", "DATE '2026-01-01'")
    ready = Barrier(8)

    def reserve():
        ready.wait(timeout=5)
        return store.reserve_provider_spend("shared", cap, amount)

    with ThreadPoolExecutor(8) as replicas:
        admitted = [day for day in replicas.map(lambda _: reserve(), range(8)) if day]
    assert len(admitted) == 3
    assert not store.provider_spend_state("shared", cap, amount)["can_admit"]
    assert store.reserve_provider_spend("other", cap, amount)
    store.settle_provider_spend_async("shared", admitted[0], -amount)
    assert store.reserve_provider_spend("shared", cap, amount)

    state = store.provider_spend_state("shared", cap, amount, override=(Decimal("0.40"),))
    assert state["can_admit"]
    assert state["resets_at"] == "2026-01-02T00:00:00Z"
    assert store.reserve_provider_spend("shared", cap, amount)
    assert not store.provider_spend_state("shared", cap, amount, override=(None,))["can_admit"]

    store.provider_spend_state("shared", cap, amount, override=(Decimal("0"),))
    monkeypatch.setattr(store, "_PROVIDER_SPEND_DAY", "DATE '2026-01-02'")
    assert store.reserve_provider_spend("shared", cap, amount)
    store.settle_provider_spend_async("shared", admitted[0], -amount)
    state = store.provider_spend_state("shared", cap, amount)
    assert state["override_usd"] is None
    assert Decimal(state["committed_usd"]) == amount


@pytest.fixture
def spend_host(monkeypatch):
    from llm_router_host import LLMRouterHost

    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "bedrock")
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua", env={
        "CUSTOM_CLOUD_SECRET": "fixture",
        "ROUTER_PROVIDER_DAILY_SPEND": (
            '{"bedrock":{"daily_usd":"0.10","max_attempt_usd":"0.10",'
            '"provider_ids":["bedrock","custom_cloud"]}}'),
    })
    host.init()
    return host


@pytest.mark.asyncio
async def test_provider_daily_spend_covers_concurrent_streams_and_tenant_calls(
        host_store_clean, spend_host, monkeypatch):
    from decimal import Decimal
    from saas_routes import compile_intent

    dispatches = []
    started, finish = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)

    async def stream(request):
        dispatches.append(request["provider_id"])
        assert request["provider_id"] == "bedrock"
        started.set()
        await finish.wait()
        return {"ok": True, "response": {"text": "streamed", "cost_reported": 0.025}}

    async def buffered(request):
        dispatches.append(request["provider_id"])
        return {"ok": True, "response": {"text": "fallback"}}

    spend_host.set_async_call_hook(buffered)
    tenants = [spend_host.for_tenant(tenant_id, {"CUSTOM_CLOUD_SECRET": "fixture"}, ["bedrock"])
               for tenant_id in (1, 2)]
    contract = {"policy_ir": compile_intent({
        "targets": ["bedrock|shared-model", "custom_cloud|shared-model"]}),
        "messages": [{"role": "user", "content": "test"}]}
    first = asyncio.create_task(tenants[0].execute_async(contract, call_override=stream))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        # Both aliases on the operator account share the open stream's charge.
        operator = await spend_host.execute_async(contract)
        assert operator["error"] == "exhausted: provider_spend_denied"
        assert dispatches == ["bedrock"]
        # The second tenant's own credential can still serve the fallback.
        second = await tenants[1].execute_async(contract)
        assert second["chosen"]["provider_id"] == "custom_cloud"
        assert any(event.get("reason") == "provider_spend_denied"
                   for event in second["trace"]["decision_path"])
        assert dispatches == ["bedrock", "custom_cloud"]
    finally:
        finish.set()
        result = await first
    assert result["ok"]
    state = host_store_clean.provider_spend_state("bedrock", *spend_host.provider_spend_limit("bedrock"))
    assert Decimal(state["committed_usd"]) == Decimal("0.025")


def test_tenant_provider_spend_is_separate_and_atomic(host_store_clean, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal

    store = host_store_clean
    cap, amount, tenant_cap = Decimal("0.50"), Decimal("0.10"), Decimal("0.30")
    monkeypatch.setattr(store, "_PROVIDER_SPEND_DAY", "DATE '2026-01-01'")

    def reserve(tenant):
        try:
            return store.reserve_provider_spend("shared", cap, amount, tenant, tenant_cap)
        except store.TenantSpendDenied:
            return "tenant"

    def committed():
        return Decimal(store.provider_spend_state("shared", cap, amount)["committed_usd"])

    with ThreadPoolExecutor(8) as replicas:
        results = list(replicas.map(reserve, [1] * 8))
    assert results.count("tenant") == 5
    # A tenant refusal does not touch the ceiling of the account.
    assert committed() == Decimal("0.30")
    day = next(result for result in results if result != "tenant")
    assert [reserve(2), reserve(2)] == [day, day]
    # The account is exhausted: the refused attempt must not be charged to the tenant.
    assert reserve(2) is None
    store.settle_provider_spend_async("shared", day, -amount, 1)
    assert reserve(2) == day
    assert reserve(2) == "tenant"
    store.settle_provider_spend_async("shared", day, -amount, 2)
    assert reserve(1) == day
    assert reserve(1) == "tenant"

    monkeypatch.setattr(store, "_PROVIDER_SPEND_DAY", "DATE '2026-01-02'")
    assert reserve(1)
    # A late settlement of the previous day leaves today alone.
    store.settle_provider_spend_async("shared", day, -amount, 1)
    assert committed() == amount
    assert [reserve(1), reserve(1), reserve(1)][-1] == "tenant"


@pytest.mark.parametrize("extra", [
    '"tenant_daily_usd":"-1"', '"tenant_daily_usd":null', '"tenants":[]', '"tenants":{"org":"1"}',
    '"tenants":{"01":"1"}', '"tenants":{"1":null}'])
def test_tenant_provider_spend_rejects_bad_configuration(extra):
    import provider_spend

    with pytest.raises(ValueError, match="ROUTER_PROVIDER_DAILY_SPEND"):
        provider_spend.load('{"bedrock":{"daily_usd":"1","max_attempt_usd":"0.1",%s}}' % extra)


@pytest.mark.asyncio
async def test_tenant_provider_spend_leaves_other_tenants_served(host_store_clean, monkeypatch):
    from llm_router_host import LLMRouterHost
    from saas_routes import compile_intent
    from shim import _openai_error_from_router

    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "bedrock")
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua", env={
        "CUSTOM_CLOUD_SECRET": "fixture",
        "ROUTER_PROVIDER_DAILY_SPEND": (
            '{"bedrock":{"daily_usd":"1","max_attempt_usd":"0.10",'
            '"tenant_daily_usd":"0.10","tenants":{"3":"0.20"}}}'),
    })
    host.init()

    async def unmetered(request):
        return {"ok": True, "response": {"text": "served"}}

    host.set_async_call_hook(unmetered)
    contract = {"policy_ir": compile_intent({"targets": ["bedrock|shared-model"]}),
                "messages": [{"role": "user", "content": "test"}]}

    async def call(tenant_id):
        return await host.for_tenant(tenant_id, {}, ["bedrock"]).execute_async(contract)

    assert (await call(1))["ok"]
    denied = await call(1)
    assert denied["error"] == "exhausted: tenant_spend_denied"
    assert _openai_error_from_router(denied).status_code == 429
    assert (await call(2))["ok"]
    assert [(await call(3))["ok"] for _ in range(3)] == [True, True, False]
    # The operator's own calls have no tenant limit.
    assert [(await host.execute_async(contract))["ok"] for _ in range(2)] == [True, True]

    async def metered(request):
        return {"ok": True, "response": {"text": "served", "cost_reported": 0.01}}

    # The reported cost replaces the bound on the tenant's limit too.
    host.set_async_call_hook(metered)
    assert [(await call(4))["ok"] for _ in range(2)] == [True, False]
    with host_store_clean._get_pool().connection() as conn:
        assert float(conn.execute("SELECT committed_usd FROM provider_tenant_daily_spend"
                                  " WHERE tenant_id = 4").fetchone()[0]) == 0.01
    # A tenant's own credentials are not limited.
    own = {**contract, "policy_ir": compile_intent({
        "targets": ["bedrock|shared-model", "custom_cloud|shared-model"]})}
    result = await host.for_tenant(4, {"CUSTOM_CLOUD_SECRET": "fixture"}, ["bedrock"]).execute_async(own)
    assert result["chosen"]["provider_id"] == "custom_cloud"


@pytest.mark.asyncio
async def test_provider_daily_spend_keeps_charge_on_cancel(host_store_clean, spend_host):
    from saas_routes import compile_intent

    started = asyncio.Event()

    async def stream(_request):
        started.set()
        await asyncio.Future()

    contract = {"policy_ir": compile_intent({"targets": ["bedrock|shared-model"]})}
    task = asyncio.create_task(spend_host.execute_async(contract, call_override=stream))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    denied = await spend_host.execute_async(contract, call_override=stream)
    assert denied["error"] == "exhausted: provider_spend_denied"


@pytest.mark.asyncio
async def test_provider_daily_spend_falls_back_when_store_is_unavailable(spend_host, monkeypatch):
    from saas_routes import compile_intent

    def unavailable(*args):
        raise RuntimeError("store offline")

    async def buffered(request):
        assert request["provider_id"] == "custom_cloud"
        return {"ok": True, "response": {"text": "fallback"}}

    monkeypatch.setattr(host_store, "reserve_provider_spend", unavailable)
    spend_host.set_async_call_hook(buffered)
    tenant = spend_host.for_tenant(1, {"CUSTOM_CLOUD_SECRET": "fixture"}, ["bedrock"])
    result = await tenant.execute_async({"policy_ir": compile_intent({
        "targets": ["bedrock|shared-model", "custom_cloud|shared-model"]})})
    assert result["chosen"]["provider_id"] == "custom_cloud"


def test_provider_daily_spend_operator_api(host_store_clean, spend_host, monkeypatch):
    import control_plane_client
    from shim import create_app

    monkeypatch.setattr(control_plane_client, "CONTROL_PLANE_INTERNAL_SECRET", "fixture")
    client = TestClient(create_app(spend_host))
    url = "/x/providers/bedrock/daily-spend"
    headers = {"x-internal-secret": "fixture"}
    assert client.get(url).status_code == 403
    assert client.put(url, json={"override_usd": 3}).status_code == 403
    assert client.get(url, headers=headers).json()["can_admit"]
    assert client.put(url, headers=headers, json={"override_usd": True}).status_code == 400
    paused = client.put(url, headers=headers, json={"override_usd": "0"})
    assert paused.status_code == 200
    assert not paused.json()["can_admit"]
    assert client.put(url, headers=headers, json={"override_usd": None}).json()["can_admit"]


def _run_budget_replica(tenant, replica, barrier, results):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal

    def call(index):
        reservation = f"{replica}-{index}"
        rejected, ok, _, _ = host_store.reserve_scoped_budget(
            tenant, f"k:{replica + 1}", "2030-01", Decimal("20"),
            "common", Decimal("1.00"), Decimal("0.05"), reservation, 900)
        if not ok or rejected:
            return ok, rejected, False
        return ok, rejected, host_store.settle_subject_budget(reservation, 0.04) == (True, True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        barrier.wait(timeout=20)
        outcomes = list(pool.map(call, range(40)))
    host_store._get_pool().close()
    results.put(outcomes)


def test_shared_budget_actual_spend_under_parallel_replicas(host_store_clean):
    from multiprocessing import get_context

    ctx = get_context("spawn")
    results = ctx.Queue()
    barrier = ctx.Barrier(2)
    replicas = [ctx.Process(target=_run_budget_replica, args=(81, replica, barrier, results))
                for replica in range(2)]
    for replica in replicas:
        replica.start()
    try:
        outcomes = results.get(timeout=30) + results.get(timeout=30)
    finally:
        for replica in replicas:
            replica.join(timeout=5)
            if replica.is_alive():
                replica.terminate()
                replica.join()
    assert [replica.exitcode for replica in replicas] == [0, 0]
    assert all(ok and (settled or rejected == "s:common") for ok, rejected, settled in outcomes)
    count = sum(settled for _, _, settled in outcomes)
    keys = ["k:1", "k:2", "s:common"]
    by_replica = host_store_clean.subject_budgets(81, "2030-01", keys)
    assert 20 <= count <= 24
    assert by_replica[2]["spent_usd"] == pytest.approx(count * 0.04)
    assert by_replica[2]["spent_usd"] == pytest.approx(sum(row["spent_usd"] for row in by_replica[:2]))
    assert all(row["reserved_usd"] == 0 for row in by_replica)


def test_shared_budget_retains_ceiling_without_settlement(host_store_clean, monkeypatch):
    from decimal import Decimal

    store = host_store_clean
    now = time.time()
    monkeypatch.setattr(store.time, "time", lambda: now)
    args = (81, "g:1", "2030-01", Decimal("0.10"), "common", Decimal("0.05"), Decimal("0.05"))
    assert store.reserve_scoped_budget(*args, "lost", 1)[:2] == (None, True)
    now += 2
    assert store.reserve_scoped_budget(*args, "expired", 1)[:2] == ("s:common", True)
    now += 86400
    store._prune()
    assert store.settle_subject_budget("lost", 0) == (False, True)
    assert store.reserve_scoped_budget(*args, "pruned", 1)[:2] == ("s:common", True)
    budgets = store.subject_budgets(81, "2030-01", ["g:1", "s:common"])
    assert [row["spent_usd"] for row in budgets] == [0.05, 0.05]


def test_shared_allowance_reconciles_across_months(host_store_clean, monkeypatch):
    from decimal import Decimal

    store = host_store_clean
    ceiling = Decimal("0.040000000001")
    change = (0, ceiling * 3, Decimal("0"), None)
    store.shared_budget_account(81, "common", change=change)

    def reserve(period, reservation):
        return store.reserve_scoped_budget(
            81, "k:1", period, ceiling * 2, "common", Decimal("1"),
            ceiling, reservation, 900)[:2]

    assert reserve("2030-12", "known") == (None, True)
    assert reserve("2030-12", "unknown") == (None, True)
    assert reserve("2030-12", "key-full") == ("k:1", True)
    assert reserve("2031-01", "lost") == (None, True)
    assert store.settle_subject_budget("unknown", None) == (True, True)
    assert reserve("2031-01", "scope-full") == (store.SHARED_ALLOWANCE_EXHAUSTED, True)
    assert store.settle_subject_budget("known", Decimal("0.000000000001")) == (True, True)
    assert store.settle_subject_budget("known", Decimal("0")) == (False, True)

    after_grace = time.time() + 900 + 86401
    monkeypatch.setattr(store.time, "time", lambda: after_grace)
    store._prune()
    assert store.settle_subject_budget("lost", Decimal("0")) == (False, True)
    state = store.shared_budget_account(81, "common")
    assert Decimal(state["precharged_usd"]) == ceiling * 3
    assert Decimal(state["replaced_usd"]) == ceiling
    assert Decimal(state["settled_usd"]) == Decimal("0.000000000001")
    assert Decimal(state["committed_usd"]) == Decimal("0.080000000003")
    change = (state["revision"], ceiling * 3, Decimal("-0.000000000001"), None)
    assert Decimal(store.shared_budget_account(81, "common", change=change)["committed_usd"]) == ceiling * 2
    assert store.shared_budget_account(81, "common", change=change) is None
    assert reserve("2031-01", "after-correction") == (None, True)
    assert Decimal(store.shared_budget_account(82, "common")["committed_usd"]) == 0


def test_shared_allowance_changes_and_admission_serialize(host_store_clean):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from threading import Barrier

    store = host_store_clean
    store.shared_budget_account(81, "common", change=(0, Decimal("1"), Decimal("0"), None))
    ready = Barrier(3)

    def pause(correction):
        ready.wait(timeout=5)
        return store.shared_budget_account(81, "common",
                                           change=(1, Decimal("0"), correction, None))

    def reserve():
        ready.wait(timeout=5)
        return store.reserve_scoped_budget(
            81, "k:1", "2031-01", None, "common", Decimal("1"),
            Decimal("0.10"), "racing", 900)

    with ThreadPoolExecutor(3) as replicas:
        first = replicas.submit(pause, Decimal("0.01"))
        second = replicas.submit(pause, Decimal("0.02"))
        admission = replicas.submit(reserve)
        updates = [result for result in (first.result(), second.result()) if result]
        rejected, ok, _, _ = admission.result()
    assert len(updates) == 1
    assert ok and rejected in (None, store.SHARED_ALLOWANCE_EXHAUSTED)
    admitted = Decimal("0.10") if rejected is None else Decimal("0")
    state = store.shared_budget_account(81, "common")
    assert state["revision"] == 2
    assert Decimal(updates[0]["precharged_usd"]) == Decimal(state["precharged_usd"]) == admitted
    assert Decimal(state["committed_usd"]) == admitted + Decimal(state["correction_usd"])


def test_shared_budget_records_full_cost_if_published_ceiling_is_low(host_store_clean):
    from decimal import Decimal

    store = host_store_clean
    period = "2030-01"
    assert store.reserve_scoped_budget(
        81, "k:1", period, Decimal("1"), "common", Decimal("0.10"),
        Decimal("0.05"), "cost-overrun", 900)[:2] == (None, True)
    assert store.settle_subject_budget("cost-overrun", 0.07) == (True, True)
    assert store.settle_subject_budget("cost-overrun", 0.07) == (False, True)
    assert store.reserve_scoped_budget(
        81, "k:2", period, Decimal("1"), "common", Decimal("0.10"),
        Decimal("0.05"), "after-overrun", 900)[:2] == ("s:common", True)
    budgets = store.subject_budgets(81, period, ["k:1", "k:2", "s:common"])
    assert [row["spent_usd"] for row in budgets] == [0.07, 0.0, 0.07]


@pytest.mark.parametrize("settled", [True, False])
def test_shared_budget_handoff_blocks_until_previous_commitment_is_retired(
        host_store_clean, monkeypatch, settled):
    from decimal import Decimal

    store = host_store_clean

    def reserve(period, reservation):
        return store.reserve_scoped_budget(
            86, "k:1", period, None, "common", Decimal("0.10"),
            Decimal("0.05"), reservation, 900)[:2]

    assert reserve("2030-12", "old") == (None, True)
    assert reserve("2031-01", "new") == ("s:common", True)
    if settled:
        assert store.settle_subject_budget("old", Decimal("0.03")) == (True, True)
    else:
        expired = time.time() + 901
        monkeypatch.setattr(store.time, "time", lambda: expired)
    assert reserve("2031-01", "new") == (None, True)
    previous = store.subject_budgets(86, "2030-12", ["s:common"])[0]
    assert previous["spent_usd"] == (0.03 if settled else 0.05)


def test_flat_allowance_reservation_never_passes_the_allowance(host_store_clean):
    from decimal import Decimal

    store = host_store_clean
    flat = Decimal("0.05")
    args = (81, "k:1", "2030-01", None, "common", None, flat)
    # Unset or zero allowance refuses every call.
    assert store.reserve_scoped_budget(*args, "unset", 900, flat=True)[:2] == (
        store.SHARED_ALLOWANCE_EXHAUSTED, True)
    store.shared_budget_account(81, "common", change=(0, Decimal("0"), Decimal("0"), None))
    assert store.reserve_scoped_budget(*args, "zero", 900, flat=True)[:2] == (
        store.SHARED_ALLOWANCE_EXHAUSTED, True)
    # A negative correction cannot make a zero allowance admit.
    store.shared_budget_account(81, "common", change=(1, Decimal("0"), Decimal("-1"), None))
    assert store.reserve_scoped_budget(*args, "negative", 900, flat=True)[:2] == (
        store.SHARED_ALLOWANCE_EXHAUSTED, True)
    store.shared_budget_account(81, "common", change=(2, Decimal("0.12"), Decimal("0"), None))
    outcomes = [store.reserve_scoped_budget(*args, f"r{i}", 900, flat=True)[0] for i in range(4)]
    assert outcomes == [None, None, None, store.SHARED_ALLOWANCE_EXHAUSTED]
    state = store.shared_budget_account(81, "common")
    assert Decimal(state["committed_usd"]) == Decimal("0.12")  # 0.05 + 0.05 + the remaining 0.02
    # Settling below a reservation frees room; a lowered allowance stays exact.
    assert store.settle_subject_budget("r2", Decimal("0")) == (True, True)
    assert Decimal(store.shared_budget_account(81, "common")["committed_usd"]) == Decimal("0.10")
    store.shared_budget_account(81, "common", change=(3, Decimal("0.10"), Decimal("0"), None))
    assert store.reserve_scoped_budget(*args, "full", 900, flat=True)[0] == store.SHARED_ALLOWANCE_EXHAUSTED
    store.shared_budget_account(81, "common", change=(4, Decimal("0.13"), Decimal("0"), None))
    assert store.reserve_scoped_budget(*args, "last", 900, flat=True)[0] is None
    assert Decimal(store.shared_budget_account(81, "common")["committed_usd"]) == Decimal("0.13")


def test_flat_allowance_admission_is_atomic_across_replicas(host_store_clean):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from threading import Barrier

    store = host_store_clean
    store.shared_budget_account(81, "common", change=(0, Decimal("0.52"), Decimal("0"), None))
    ready = Barrier(12)

    def reserve(i):
        ready.wait(timeout=5)
        return store.reserve_scoped_budget(
            81, f"k:{i}", None, Decimal("1"), "common", None, Decimal("0.05"), f"c{i}", 900, flat=True)[0]

    with ThreadPoolExecutor(12) as replicas:
        outcomes = list(replicas.map(reserve, range(12)))
    # Ten flat reservations and one clamped to the remaining 0.02 fit; the twelfth does not.
    assert outcomes.count(None) == 11
    assert outcomes.count(store.SHARED_ALLOWANCE_EXHAUSTED) == 1
    assert Decimal(store.shared_budget_account(81, "common")["committed_usd"]) == Decimal("0.52")


def test_strict_shared_scope_refuses_missing_null_and_expired_allowance(host_store_clean, monkeypatch):
    from decimal import Decimal

    store = host_store_clean
    ceiling = Decimal("0.05")

    def reserve(name, strict=True):
        return store.reserve_scoped_budget(
            82, "k:1", None, None, "common", Decimal("10"), ceiling, name, 900, strict=strict)

    # No account row: strict refuses, the default keeps admitting (unchanged).
    assert reserve("missing")[:2] == (store.SHARED_ALLOWANCE_EXHAUSTED, True)
    assert reserve("legacy", strict=False)[0] is None
    assert store.settle_subject_budget("legacy", Decimal("0")) == (True, True)
    # A NULL allowance, with or without an expiry.
    store.shared_budget_account(82, "common", change=(0, None, Decimal("0"), None))
    assert reserve("null")[:2] == (store.SHARED_ALLOWANCE_EXHAUSTED, True)
    assert reserve("null-legacy", strict=False)[0] is None
    assert store.settle_subject_budget("null-legacy", Decimal("0")) == (True, True)
    # A live allowance admits and reports the hold.
    soon = int(time.time()) + 3600
    store.shared_budget_account(82, "common", change=(1, Decimal("1"), Decimal("0"), soon))
    rejected, ok, _, held = reserve("live")
    assert (rejected, ok, held) == (None, True, ceiling)
    # The deadline is read from PostgreSQL: a replica whose clock is far in the
    # past still refuses once the allowance has expired.
    store.shared_budget_account(82, "common", change=(2, Decimal("1"), Decimal("0"), int(time.time()) - 1))
    monkeypatch.setattr(store.time, "time", lambda: 0.0)
    assert reserve("expired")[:2] == (store.SHARED_ALLOWANCE_EXHAUSTED, True)
    monkeypatch.undo()
    # An expiry does not apply without strict mode, and renewal admits again.
    assert reserve("ignored", strict=False)[0] is None
    store.shared_budget_account(82, "common", change=(3, Decimal("1"), Decimal("0"), soon))
    assert reserve("renewed")[0] is None
    # A stale revision changes neither the allowance nor the expiry.
    assert store.shared_budget_account(82, "common", change=(2, Decimal("5"), Decimal("0"), None)) is None
    state = store.shared_budget_account(82, "common")
    assert (state["allowance_usd"], state["expires_at"]) == ("1.000000000000", soon)
    # Clearing the expiry is atomic with the allowance.
    store.shared_budget_account(82, "common", change=(4, Decimal("2"), Decimal("0"), None))
    assert store.shared_budget_account(82, "common")["expires_at"] is None
    assert reserve("cleared")[0] is None


def test_strict_shared_scope_admission_is_atomic_across_replicas_and_expiry(host_store_clean):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from threading import Barrier

    store = host_store_clean
    store.shared_budget_account(
        83, "common", change=(0, Decimal("0.52"), Decimal("0"), int(time.time()) + 3600))
    ready = Barrier(12)

    def reserve(i):
        ready.wait(timeout=5)
        return store.reserve_scoped_budget(
            83, f"k:{i}", None, None, "common", Decimal("10"), Decimal("0.05"), f"s{i}", 900,
            strict=True)[0]

    with ThreadPoolExecutor(12) as replicas:
        outcomes = list(replicas.map(reserve, range(12)))
    # Ten fit under 0.52 (0.50) and the rest are refused; no replica oversells.
    assert outcomes.count(None) == 10
    assert outcomes.count(store.SHARED_ALLOWANCE_EXHAUSTED) == 2
    assert Decimal(store.shared_budget_account(83, "common")["committed_usd"]) == Decimal("0.50")
    # Once the allowance expires every replica refuses at the same instant.
    store.shared_budget_account(83, "common", change=(1, Decimal("5"), Decimal("0"), int(time.time()) - 1))
    ready = Barrier(8)
    with ThreadPoolExecutor(8) as replicas:
        later = list(replicas.map(reserve, range(20, 28)))
    assert later == [store.SHARED_ALLOWANCE_EXHAUSTED] * 8


def test_admission_provenance_is_bounded_and_migrates_to_null(host_store_clean):
    from decimal import Decimal

    store = host_store_clean
    with store._get_pool().connection() as conn:
        columns = dict(conn.execute(
            "SELECT column_name, character_maximum_length FROM information_schema.columns"
            " WHERE table_name='calls' AND column_name IN ('admission_scope','admission_hold_usd')"
        ).fetchall())
        assert columns["admission_scope"] == 128 and "admission_hold_usd" in columns
        conn.execute("INSERT INTO calls (ts, caller) VALUES (1, 'legacy')")
        assert conn.execute("SELECT admission_scope, admission_hold_usd FROM calls"
                            " WHERE caller='legacy'").fetchone() == (None, None)
    now = int(time.time())
    store.insert_call({"caller": "p", "ts": now, "admission_scope": "team",
                       "admission_hold_usd": Decimal("0.05"),
                       "admission_charge_usd": "0.050000000001"})
    # An oversize scope or an invalid hold is dropped, never written half-way.
    store.insert_call({"caller": "p", "ts": now, "admission_scope": "x" * 129,
                       "admission_hold_usd": "0.05"})
    store.insert_call({"caller": "p", "ts": now, "admission_scope": "team",
                       "admission_hold_usd": "-1"})
    with store._get_pool().connection() as conn:
        rows = conn.execute("SELECT admission_scope, admission_hold_usd::text FROM calls"
                            " WHERE caller='p' ORDER BY id").fetchall()
    assert rows == [("team", "0.050000000000"), (None, None), (None, None)]
    with store._get_pool().connection() as conn:
        assert conn.execute("SELECT admission_charge_usd::text FROM calls WHERE caller='p'"
                            " ORDER BY id").fetchall() == [("0.050000000001",), (None,), (None,)]


def test_ledger_row_survives_unusable_charge_metadata_and_keeps_wide_values(host_store_clean):
    from decimal import Decimal

    store = host_store_clean
    now = int(time.time())
    base = {"ts": now, "admission_scope": "team", "admission_hold_usd": "0.05"}
    wide = "10000000000000000.000000000001"
    for name, charge in [("wide", wide), ("junk", "not-a-number"), ("nan", "NaN"),
                         ("negative", "-1"), ("huge", "1" + "0" * 40), ("column", "1" + "0" * 18),
                         ("max", "999999999999999999.999999999999")]:
        store.insert_call({**base, "caller": name, "admission_charge_usd": charge})
    with store._get_pool().connection() as conn:
        rows = dict(conn.execute(
            "SELECT caller, admission_charge_usd::text FROM calls ORDER BY id").fetchall())
    # No row is dropped; only a charge the column cannot hold is left out.
    assert set(rows) == {"wide", "junk", "nan", "negative", "huge", "column", "max"}
    assert rows["wide"] == wide + "" and rows["max"] == "999999999999999999.999999999999"
    assert [rows[k] for k in ("junk", "nan", "negative", "huge", "column")] == [None] * 5
    # An unusable hold drops the provenance but keeps the row.
    store.insert_call({"caller": "badhold", "ts": now, "admission_scope": "team",
                       "admission_hold_usd": "1" + "0" * 40, "admission_charge_usd": "1"})
    with store._get_pool().connection() as conn:
        assert conn.execute("SELECT admission_scope, admission_hold_usd, admission_charge_usd"
                            " FROM calls WHERE caller='badhold'").fetchone() == (None, None, None)


def test_settlement_arithmetic_covers_the_full_column_range(host_store_clean):
    from decimal import Decimal

    store = host_store_clean
    wide = Decimal("10000000000000000.000000000001")
    store.shared_budget_account(84, "common", change=(0, Decimal("99999999999999999.999999999999"),
                                                      Decimal("0"), None))
    assert store.reserve_scoped_budget(
        84, "k:1", None, None, "common", Decimal("10"), Decimal("0.05"), "wide", 900,
        strict=True)[0] is None
    assert store.settle_subject_budget("wide", wide) == (True, True)
    state = store.shared_budget_account(84, "common")
    assert Decimal(state["settled_usd"]) == Decimal(state["committed_usd"]) == wide


def test_exact_costs_survive_background_export_in_any_order(host_store_clean, monkeypatch):
    from decimal import Decimal
    from shim import _build_x_router

    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    for tokens in (1, 2, 1_000_000_000_000_000_000):
        meta = _build_x_router({"chosen": {"price_in": 0.1}, "response": {"tokens_in": tokens}})
        store.insert_call_async({"caller": "exact", **meta})
    store.insert_call_async({"caller": "exact", "cost_usd": 1.0})
    store._write_q.join()
    rows = store.usage_export("exact", now=time.time() + 3600)["rows"]
    assert rows[-1]["cost_usd_exact"] is None
    costs = [Decimal(r["cost_usd_exact"]) for r in rows[:-1]]
    assert costs[0] == (Decimal("0.1") / 1_000_000).quantize(Decimal("1e-12"))
    assert sum(costs) == sum(reversed(costs)) == Decimal("100000000000.000000300000")


@pytest.mark.asyncio
async def test_provider_funding_is_shared_and_origin_scoped(host_store_clean, spend_host, monkeypatch):
    from shim import create_app

    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    monkeypatch.setattr("llm_router_host._fold_route_outcome", lambda *args, **kwargs: None)
    tenant = spend_host.for_tenant(1, {"CUSTOM_CLOUD_SECRET": "test"}, ["bedrock"])

    async def outcome(pid, kind=None):
        async def call(request):
            return {"ok": not kind, "error_kind": kind}
        await tenant._resolve_call_async({"provider_id": pid}, call)

    await outcome("bedrock", "payment_required")
    await outcome("bedrock", "rate_limit")
    await outcome("custom_cloud", "payment_required")
    store._provider_outcome_q.join()
    runtime = TestClient(create_app(spend_host))
    signals = runtime.get("/x/runtime").json()["payment_required_at"]
    assert signals["bedrock"]["managed"] > 0
    assert signals["custom_cloud"]["tenant"] > 0
    metrics = TestClient(auth_proxy.app)
    text = metrics.get("/metrics").text
    gauge = 'llm_router_provider_payment_required_timestamp_seconds{provider="bedrock"}'
    assert f'{gauge} {signals["bedrock"]["managed"]}' in text
    assert "custom_cloud" not in text

    await outcome("bedrock")
    store._provider_outcome_q.join()
    assert f"{gauge} 0" in metrics.get("/metrics").text
    assert runtime.get("/x/runtime").json()["payment_required_at"] == {
        "custom_cloud": signals["custom_cloud"]}


@pytest.mark.asyncio
async def test_balance_metrics_reject_stale_replica_and_synthetic_readings(host_store_clean, monkeypatch):
    from decimal import Decimal
    import sources
    from sources.codex import CodexSource
    from test_sources import FakeHost, FakeSource, CATALOG

    monkeypatch.setattr(sources, "SOURCE_STATE", {})
    for value, stamp, detail in [(Decimal("2.5000000000000001"), 200, {}),
                                 (Decimal(5), 100, {}), (Decimal(0), 300, {"unproven": True})]:
        source = FakeSource(balances={"openrouter": {
            "kind": "credits_usd", "value": value, "fetched_at": stamp, "detail": detail}})
        await sources.refresh_once(FakeHost(), CATALOG, source)
    codex = CodexSource("openai_codex")
    codex.ingest("openai_codex", {"ts": 123, "headers": {"used-percent": "50"}})
    codex.ingest("openai_codex", {"ts": 456, "headers": {}})
    await sources.refresh_once(FakeHost(), CATALOG, codex)
    sources.SOURCE_STATE.clear()
    text = TestClient(auth_proxy.app).get("/metrics").text
    labels = '{provider="openrouter",kind="credits_usd"}'
    assert f"llm_router_provider_balance{labels} 2.5000000000000001" in text
    assert f"llm_router_provider_balance_fetched_timestamp_seconds{labels} 200" in text
    assert 'balance_fetched_timestamp_seconds{provider="openai_codex",kind="quota_window"} 123' in text


def test_delayed_outcome_cannot_restore_exhaustion(host_store_clean, monkeypatch):
    batches = []
    write = host_store_clean._write_provider_outcomes
    monkeypatch.setattr(host_store_clean, "_write_provider_outcomes", batches.append)
    host_store_clean.observe_provider_outcome_async("openai", "managed", True)
    host_store_clean.observe_provider_outcome_async("openai", "managed", False)
    host_store_clean.observe_provider_outcome_async("openai", "tenant", True)
    assert len(batches) == 3
    for batch in reversed(batches):
        write(batch)
    managed, tenant = host_store_clean.provider_funding()
    assert managed["exhausted_at"] == 0 < tenant["exhausted_at"]


def test_metrics_keep_capacity_on_provider_store_failure(monkeypatch):
    def offline(**kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(host_store, "provider_funding", offline)
    response = TestClient(auth_proxy.app).get("/metrics")
    assert response.status_code == 200
    assert "llm_router_capacity_requests " in response.text
    assert "llm_router_provider_balance{" not in response.text


def test_provider_success_burst_queues_one_isolated_flush(host_store_clean, monkeypatch):
    store = host_store_clean
    queued = []
    monkeypatch.setattr(store, "_enqueue", lambda job, *, jobs: queued.append((job, jobs)))
    monkeypatch.setattr(store, "_provider_outcomes", {})
    for _ in range(10_000):
        store.observe_provider_outcome_async("openai", "managed", False)
    assert queued == [(store._flush_provider_outcomes, store._provider_outcome_q)]
    assert store._provider_outcome_q is not store._write_q
    store.observe_provider_outcome_async("openai", "managed", True)
    store.observe_provider_outcome_async("openai", "tenant", True)
    store.observe_provider_outcome_async("openai", "managed", False)
    assert len(queued) == 1
    queued[0][0]()
    managed, tenant = store.provider_funding()
    assert managed["exhausted_at"] == 0 < tenant["exhausted_at"]


def test_provider_batch_cap_preserves_updates_to_existing_keys(monkeypatch):
    monkeypatch.setattr(host_store, "_provider_outcomes", {})
    monkeypatch.setattr(host_store, "_PROVIDER_OUTCOME_LIMIT", 1)
    monkeypatch.setattr(host_store, "_enqueue", lambda *args, **kwargs: None)
    host_store.observe_provider_outcome_async("openai", "managed", True)
    host_store.observe_provider_outcome_async("other", "managed", True)
    host_store.observe_provider_outcome_async("openai", "managed", False)
    assert list(host_store._provider_outcomes) == [("openai", "managed")]
    assert not host_store._provider_outcomes["openai", "managed"][1]


def test_funding_runtime_groups_exact_managed_legs(host_store_clean, spend_host):
    from shim import create_app

    store = host_store_clean
    now = int(time.time())
    managed = {"credential_origin": "managed"}
    for pid, origin, offset in [("bedrock", "managed", 0), ("custom_cloud", "managed", 0),
                                ("bedrock", "tenant", 0), ("bedrock", "managed", -86400)]:
        store.insert_call({"ts": now + offset, "provider": pid, "cost_usd_exact": "0.000000000001",
                           "usage_cost_details": {"credential_origin": origin}})
    store.insert_call({"ts": now, "provider": "bedrock", "cost_usd_exact": "10",
                       "winning_inference_cost_usd_exact": "9", "decision_cost_usd_exact": "1",
                       "usage_cost_details": {**managed, "decision_provider": "custom_cloud",
                                              "decision_credential_origin": "tenant"}})
    store.insert_call({"ts": now, "provider": "bedrock", "cost_usd_exact": "10",
                       "winning_inference_cost_usd_exact": "9", "decision_cost_usd_exact": "1",
                       "usage_cost_details": {"credential_origin": "tenant", "decision_provider": "bedrock",
                                              "decision_credential_origin": "managed"}})
    store.observe_provider_outcome_async("custom_cloud", "tenant", True)
    client = TestClient(create_app(spend_host))
    rows = client.get("/x/runtime").json()["funding_accounts"]
    assert [r["account"] for r in rows] == ["antseed", "bedrock"]
    assert rows[0]["alert_state"] == "stale"
    assert rows[1] == {
        "account": "bedrock", "providers": ["bedrock", "bedrock_market", "custom_cloud"],
        "unit": "usd", "remaining": None, "spent_today_usd": "10.000000000002",
        "exhausted_since": None, "basis": "ledger", "fetched_at": None,
        "burn_per_day": None, "days_left": None, "alert_state": "ok"}
    store.observe_provider_outcome_async("custom_cloud", "managed", True)
    row = client.get("/x/runtime").json()["funding_accounts"][0]
    assert row["account"] == "bedrock" and row["alert_state"] == "exhausted"
    assert row["exhausted_since"] > 0


def test_funding_config_and_metrics_share_exact_thresholds(host_store_clean, monkeypatch):
    import settings

    store = host_store_clean
    monkeypatch.setattr(settings, "_overrides", {})
    monkeypatch.setattr(auth_proxy, "_require_admin_dashboard_caller", lambda request: ("admin", None))
    monkeypatch.setattr(auth_proxy, "_client", None)
    monkeypatch.setenv("ROUTER_PROVIDER_DAILY_SPEND",
                       '{"gateway":{"daily_usd":"1","max_attempt_usd":"1",'
                       '"provider_ids":["openrouter","openrouter_market"]}}')
    store.observe_balance_async("openrouter", {"kind": "credits_usd", "value": "2.0000000000000001",
                                               "fetched_at": int(time.time())})
    store.set_overrides({"openrouter.runway_credits_low_usd": 2.0})
    client = TestClient(auth_proxy.app)
    url = "/dashboard/api/config"
    knobs = {k["key"]: k for k in client.get(url).json()["knobs"]}
    low = "funding.gateway.low_amount"
    level = "funding.gateway.level"
    assert knobs[low]["value"] == "2.0" and knobs[level]["value"] == "low"
    assert knobs["funding.openai.level"]["value"] == "exhausted"
    assert not any(".runway_" in key for key in knobs)

    def verify(state):
        text = client.get("/metrics").text
        gauge = 'llm_router_funding_alert_state{account="gateway",'
        assert text.count(gauge) == 1
        assert gauge + f'state="{state}"}} 1' in text
        assert 'account="openrouter_market"' not in text

    def update(key, value):
        return client.post(url, json={"updates": {key: value}})

    verify("ok")
    for key, bad in [(level, "invalid"), (low, "NaN"), (low, "-1"), (low, "1e-13"), (low, 0.1)]:
        assert update(key, bad).status_code == 400
    assert update(low, "2.000000000001").status_code == 200
    assert store.get_overrides()[low] == "2.000000000001"
    verify("low")
    assert update(level, "exhausted").is_success
    verify("ok")
    store.observe_provider_outcome_async("openrouter_market", "managed", True)
    verify("exhausted")
    assert update(level, "off").is_success
    verify("muted")
    assert update(low, None).is_success
    assert low not in store.get_overrides()


def test_fixed_fallback_holds_serialize_across_replicas(host_store_clean):
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from threading import Barrier

    store = host_store_clean
    fixed = Decimal("0.02")
    store.shared_budget_account(7, "team", change=(0, Decimal("0.07"), Decimal(0), None))
    ready = Barrier(8)

    def reserve(i):
        ready.wait(timeout=5)
        return store.reserve_scoped_budget(
            7, f"k:{i+1}", None, None, "team", Decimal("1"), Decimal("0.05"),
            f"call-{i}", 900, strict=True, fallback=fixed)

    with ThreadPoolExecutor(8) as replicas:
        results = list(replicas.map(reserve, range(8)))
    assert all(ok for _, ok, _, _ in results)
    assert sorted(held for rejected, _, _, held in results if not rejected) == [fixed, Decimal("0.05")]
    assert Decimal(store.shared_budget_account(7, "team")["committed_usd"]) == Decimal("0.07")


def test_concurrent_settlements_against_one_shared_hold(host_store_clean):
    """Calls served by managed providers and by own keys settle against one allowance at once:
    only the managed ones are charged to it, every hold is returned, a repeated settlement books nothing."""
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal

    store = host_store_clean
    store.shared_budget_account(81, "common", change=(0, Decimal("1"), Decimal(0), None))
    held = Decimal("0.05")
    period = time.strftime("%Y-%m", time.gmtime())

    def call(i):
        reservation = f"call-{i}"
        rejected, ok, *_ = store.reserve_scoped_budget(
            81, "k:1", None, None, "common", None, held, reservation, 900, flat=True, strict=True, refundable=True)
        assert (rejected, ok) == (None, True)
        managed = i % 2 == 0
        cost = Decimal("0.03")
        first = store.settle_subject_budget(reservation, cost, (81, period, ["k:1"]),
                                            scope_cost_usd=cost if managed else Decimal(0))
        again = store.settle_subject_budget(reservation, cost, (81, period, ["k:1"]),
                                            scope_cost_usd=cost if managed else Decimal(0))
        return first, again

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(call, range(40)))
    assert all(first == (True, True) and again == (False, True) for first, again in outcomes)
    account = store.shared_budget_account(81, "common")
    assert Decimal(account["committed_usd"]) == Decimal("0.03") * 20
    with store._get_pool().connection() as conn:
        assert conn.execute("SELECT count(*) FROM subject_budget_reservations WHERE NOT released").fetchone()[0] == 0
    assert store.subject_budgets(81, period, ["k:1"])[0]["spent_usd"] == pytest.approx(0.03 * 40)


@pytest.mark.parametrize("reported", [None, 0, 0.00001])
def test_endpoint_cost_provenance_survives_queue(host_store_clean, monkeypatch, reported):
    from shim import _build_x_router

    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    result = {"chosen": {"provider_id": "byo_" + "a" * 32, "price_in": 1, "price_out": 4},
              "credential_origin": "tenant", "connection_ref": "primary",
              "response": {"tokens_in": 10, "tokens_out": 2, "cost_reported": reported}}
    meta = _build_x_router(result)
    store.insert_call_async({"caller": "endpoint", **meta, "usage_cost_details": auth_proxy._usage_cost_details(meta)})
    store._write_q.join()
    row, = store.usage_export(caller="endpoint", now=time.time() + 3600)["rows"]
    assert row["connection_ref"] == "primary"
    assert row["admission_cost_usd"] == pytest.approx(0.000018)
    if reported is None:
        assert row["cost_basis"] == "computed" and row["cost_usd"] == pytest.approx(0.000018)
        assert "cost_difference_usd" not in row
    else:
        assert row["cost_basis"] == "reported" and row["cost_usd"] == reported
        assert row["cost_difference_usd"] == pytest.approx(reported - 0.000018)


def test_endpoint_counter_cardinality_is_bounded(monkeypatch):
    stats = auth_proxy._new_stats()
    monkeypatch.setattr(auth_proxy, "_stats", stats)
    monkeypatch.setattr(auth_proxy, "_ENDPOINT_STATS_LIMIT", 2)
    for i in [1, 2, 3, 1]:
        auth_proxy._record_request(caller="test", provider=f"byo_{i}", model_family=f"model-{i}")
    assert set(stats["by_provider"]) == {"byo_1", "byo_2"}
    assert stats["by_provider"]["byo_1"]["requests"] == 2
    assert len(stats["by_caller_model_family"]["test"]) == 2
    assert stats["total_requests"] == 4


def test_an_empty_scope_admits_an_own_key_call_in_one_transaction(host_store_clean, monkeypatch):
    """The key, group and monthly limits are held by the same admission that found the scope empty."""
    import time as _time
    from decimal import Decimal
    from fastapi.testclient import TestClient

    from tests.test_credit_allowance import CREDIT, CAPS, OWN_KEY, _nested, _post, _put_shared, _Upstream, reply
    import auth_proxy

    up = _nested(monkeypatch, CAPS, monthly_budget_usd=Decimal("5"), shared_allowance=CREDIT,
                 upstream=_Upstream(reply(**OWN_KEY), own_keys=True))
    _put_shared(TestClient(auth_proxy.app), 0, "0", int(_time.time()) + 60)
    calls = []
    real_reserve = host_store_clean._reserve_budgets
    monkeypatch.setattr(host_store_clean, "_reserve_budgets",
                        lambda *a, **k: calls.append(k.get("precharge")) or real_reserve(*a, **k))
    monkeypatch.setattr(host_store_clean, "reserve_subject_budget",
                        lambda *a, **k: calls.append("second") or pytest.fail("a second admission"))
    assert _post(TestClient(auth_proxy.app)).status_code == 200
    assert calls == [True]
    assert len(up.dispatched) == 1
    auth_proxy.drain_settles()
    held = host_store_clean.subject_budgets(5, _time.strftime("%Y-%m", _time.gmtime()), ["g:7", "o:5", "p:4", "e:9"])
    assert [Decimal(str(row["reserved_usd"])) for row in held] == [Decimal(0)] * 4   # all settled


def test_the_scopes_monthly_limit_alone_does_not_hide_the_other_limits(host_store_clean):
    from decimal import Decimal

    store = host_store_clean
    store.shared_budget_account(81, "common", change=(0, Decimal("1"), Decimal(0), None))
    args = (81, "g:1", None, Decimal("0"), "common", Decimal("0.01"), Decimal("0.05"))
    assert store.reserve_scoped_budget(*args, "refused", 900, own_keys=True)[:2] == ("g:1", True)
    ok = (81, "g:1", None, Decimal("1"), "common", Decimal("0.01"), Decimal("0.05"))
    assert store.reserve_scoped_budget(*ok, "held", 900, own_keys=True)[:2] == ("s:common", True)
    with store._get_pool().connection() as conn:
        assert conn.execute("SELECT count(*) FROM subject_budget_reservations WHERE id='held'").fetchone()[0] == 1
    assert Decimal(store.shared_budget_account(81, "common")["committed_usd"]) == 0


def test_funded_channels_of_every_buyer_cost_one_query_per_cache_window(host_store_clean):
    from test_sources import ANTSEED_CATALOG, _antseed_source, _channel, _OPEN_PEER

    s = _antseed_source(None, pins={"antseed_cheap": None, "antseed_free": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000, pid="antseed_cheap")
    _channel(_OPEN_PEER, 100_000, pid="antseed_free", channel="0x2")
    queries = []
    real = host_store._get_pool

    class Counting:
        def connection(self, *a, **k):
            queries.append(1)
            return real().connection(*a, **k)
    host_store._get_pool = lambda: Counting()
    try:
        assert s._funded_channel_peers("antseed_cheap") and s._funded_channel_peers("antseed_free")
        assert len(queries) == 1
    finally:
        host_store._get_pool = real


def test_model_verification_runs_on_route_writer(host_store_clean, monkeypatch):
    import threading
    import seller_verification
    from llm_router_host import _fold_route_outcome

    store = host_store_clean
    monkeypatch.setattr(store, "_SYNC_WRITES", False)
    workers = []

    class Encoder:
        def encode_ordinary(self, text):
            workers.append(threading.get_ident())
            return range(100)

    monkeypatch.setattr(seller_verification, "_encoding", lambda: Encoder())
    req = {"provider_id": "antseed", "offer": {
        "peer_id": "peer", "model_family": "gpt-5.5", "wire_model_id": "gpt-5.5",
        "seller_prices": {"in": 1}}}
    for count in (100, 170):
        _fold_route_outcome(req, {"ok": True, "response": {
            "raw_model": "gpt-5.5", "text": "visible " * 100, "tokens_out": count}})
    store._write_q.join()
    assert len(workers) == 2 and threading.get_ident() not in workers
    health = store.marketplace_route_health("antseed")
    route = health["routes"]["antseed|gpt-5.5|peer"]
    assert route["model_matches"] == route["model_mismatches"] == 1
    assert "model_mismatches" not in health["peers"]["peer"]


def test_input_estimate_survives_an_untranslatable_responses_image(monkeypatch):
    """The ingress estimates a payload by also translating its Responses `input`. An
    image with only a file id cannot be translated; the shim refuses it, and the
    ingress must neither fail nor touch the database to size the request."""
    checkouts = []

    def unavailable():
        checkouts.append(1)
        raise RuntimeError("database offline")

    monkeypatch.setattr(host_store, "_get_pool", unavailable)
    chat = {"messages": [{"role": "user", "content": "hello there"}]}
    file_only = [{"role": "user", "content": [{"type": "input_image", "file_id": "file-1"}]}]
    plain = auth_proxy._input_bytes(chat)
    assert plain > 0
    assert auth_proxy._input_bytes({**chat, "input": file_only}) == plain
    assert checkouts == []


def test_repeated_route_denials_add_no_store_access_log_write_or_unbounded_history(monkeypatch):
    """A bound key refused for another route costs one route lookup and in-memory
    accounting: no store call, no synchronous log write, bounded rejection history."""
    resolver = auth_proxy.control_plane_client
    monkeypatch.setattr(resolver, "enabled", lambda: True)
    monkeypatch.setattr(auth_proxy, "_client", object())
    digest = hashlib.sha256(b"bound").hexdigest()
    lookups, logs, store_calls = [], [], []

    async def auth(token):
        return {"ok": True, "caller": "bound-app", "tenant_id": 7, "digest": digest, "meta": {}}

    async def resolve_route(tenant_id, name, **scope):
        lookups.append(name)
        raise resolver.RouteNotAllowed("compact")

    def store_spy(name):
        def spy(*args, **kwargs):
            store_calls.append(name)
            return None
        return spy

    monkeypatch.setattr(auth_proxy, "_caller_auth_async", auth)
    monkeypatch.setattr(resolver, "resolve_route", resolve_route)
    monkeypatch.setattr(auth_proxy, "_log", lambda event: logs.append(event))
    for name in ("insert_ingress_refusal_async", "consume_rate_token", "insert_call_async"):
        monkeypatch.setattr(host_store, name, store_spy(name))
    monkeypatch.setattr(auth_proxy, "_rate_ok", lambda *a: store_calls.append("rate") or True)
    before = auth_proxy._stats["total_rejects"]
    rows = auth_proxy.RECENT_LIMIT + 25
    client = TestClient(auth_proxy.app)
    for _ in range(rows):
        response = client.post("/v1/chat/completions", headers={"Authorization": "Bearer bound"},
                               json={"model": "route:other", "messages": []})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "caller_route_not_allowed"

    assert lookups == ["other"] * rows
    assert store_calls == []
    assert logs == []
    assert auth_proxy._stats["total_rejects"] == before + rows
    assert len(auth_proxy._stats["recent"]) <= auth_proxy.RECENT_LIMIT
    assert auth_proxy._stats["recent"].maxlen == auth_proxy.RECENT_LIMIT


def test_address_refusals_add_no_per_address_state(host_store_clean, monkeypatch):
    """Refusing a key limited to addresses keeps one cached entry however many callers come."""
    import control_plane_client as cpc
    from test_auth_proxy_control_plane import _FakeCPClient, _FakeUpstream

    cpc.reset_for_tests()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "http://cp.test")
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "s3cret")
    monkeypatch.setattr(cpc, "TRUSTED_PROXY_COUNT", 1)
    cp = _FakeCPClient([{"active": True, "consumer": "acme", "tenant_id": 7,
                         "allowed_ips": ["203.0.113.5"]}])
    monkeypatch.setattr(cpc, "_client", cp)
    monkeypatch.setattr(auth_proxy, "_client", _FakeUpstream())
    client = TestClient(auth_proxy.app)
    for n in range(200):
        r = client.get("/v1/models", headers={"Authorization": "Bearer tok-scale",
                                              "X-Forwarded-For": f"198.51.{n // 250}.{n % 250 + 1}"})
        assert r.status_code == 403
    assert cp.calls == 1 and len(cpc._resolve_cache) == 1
    cpc.reset_for_tests()
