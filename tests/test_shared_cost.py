import json
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

import control_plane_client as cp
import shared_cost
from llm_router_host import LLMRouterHost
from provider_adapters.openai_compatible import call_with_cost_allowance
from shim import create_app

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://provider.test"
MESSAGES = [{"role": "user", "content": "Hi"}]
ATTEMPT = {"api_kind": "openai_compatible", "provider_id": "openai",
           "base_url": BASE, "served_model_id": "primary",
           "messages": MESSAGES, "max_tokens": 5}


@pytest.mark.asyncio
async def test_allowance_charges_unknown_failed_attempt_and_bounds_fallback():
    posted = []

    async def upstream(request):
        posted.append(json.loads(request.content))
        return httpx.Response(503)

    limits = {("chat", "openai", BASE, model, None): shared_cost.AttemptLimit(256, 5, Decimal(cost))
              for model, cost in (("primary", ".03"), ("backup", ".04"))}
    allowance = shared_cost.Allowance(Decimal(".05"), limits, 5)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        for overrides, expected in [
            ({"messages": [{"role": "user", "content": "x" * 256}]}, "shared_cost_unbounded"),
            ({"max_tokens": 6}, "shared_cost_unbounded"),
            ({}, None),
            ({"served_model_id": "backup"}, "shared_cost_ceiling_exceeded"),
            ({}, "shared_cost_ceiling_exceeded"),
        ]:
            attempt = {**ATTEMPT, **overrides}
            prepared = allowance.prepare(attempt)
            if expected is not None:
                assert prepared is None and allowance.denial == expected
            else:
                result = await call_with_cost_allowance(attempt, allowance, client, lambda _: None, prepared)
                assert not result["ok"]

    assert allowance.charge == Decimal(".03")
    assert posted == [{"model": "primary", "messages": MESSAGES, "max_tokens": 5}]


def test_trusted_shared_chat_bounds_real_engine_dispatch(monkeypatch, tmp_path):
    config = tmp_path / "router.lua"
    config.write_text((ROOT / "tests/fixtures/saas.lua").read_text()
                      .replace("http://provider.test", BASE))
    host = LLMRouterHost(ROOT / "core/router.lua", config, env={"OPENAI_API_KEY": "test"})
    host.init()
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.test")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", "test-secret")
    monkeypatch.setattr(cp, "tenant_connections", AsyncMock(return_value=({}, {}, ("openai",), {})))
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "openai")
    monkeypatch.setenv("SHARED_COST_ATTEMPT_LIMITS", json.dumps([{
        "provider": "openai", "base_url": BASE, "model": "primary",
        "max_input_bytes": 256, "max_output_tokens": 5, "max_cost_usd": ".04",
    }]))
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
            "usage": {"cost": .025},
        })

    http = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    client = TestClient(create_app(host, shared_cost_http=http))
    headers = {"x-llm-router-tenant": "42", "x-internal-secret": "test-secret",
               shared_cost.LIMIT_HEADER: ".03", shared_cost.EXPIRY_HEADER: str(time.time() + 60)}
    payload = {"model": "family:primary", "messages": MESSAGES, "max_tokens": 5}

    rejected = client.post(shared_cost.PATH, headers=headers, json=payload)
    assert rejected.json()["error"]["code"] == "shared_cost_ceiling_exceeded"
    assert rejected.headers[shared_cost.CHARGE_HEADER] == "0"
    assert calls == []

    headers[shared_cost.LIMIT_HEADER] = ".05"
    rejected = client.post(shared_cost.PATH, headers=headers, json={**payload, "_auto_contract": {}})
    assert rejected.status_code == 400
    assert calls == []

    response = client.post(shared_cost.PATH, headers=headers, json=payload)
    assert response.status_code == 200, response.text
    assert Decimal(response.headers[shared_cost.CHARGE_HEADER]) == Decimal(".025")
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("decision_bound,peer,ceiling,expected_calls,expected_status,expected_charge", [
    (".01", "peer-one", ".06", ["decision", "market", "fallback"], 200, ".04"),
    (".01", "peer-one", ".05", ["decision", "market"], 402, "0"),
    (".01", "other-peer", ".06", ["decision", "fallback"], 200, ".02"),
    (None, "peer-one", ".05", ["market", "fallback"], 200, ".04"),
    (None, "other-peer", ".05", ["fallback"], 200, ".02"),
])
async def test_parallel_guarded_automatic_marketplace_admission(
        host_store_clean, monkeypatch, tmp_path, decision_bound, peer, ceiling, expected_calls,
        expected_status, expected_charge):
    import asyncio
    from collections import defaultdict
    from datetime import datetime, timezone
    from functools import partial

    import auth_proxy
    import policy_selection
    from decision_providers.jev import ENDPOINTS, MODELS

    monkeypatch.setenv("AUTOMATIC_ROUTING_ENABLED", "1")
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "antseed,custom_cloud")
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.test")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", "test-secret")
    credentials = {"OPENROUTER_API_KEY": "tenant-decision"}
    managed = ["antseed", "custom_cloud"]
    monkeypatch.setattr(cp, "tenant_connections", AsyncMock(return_value=(credentials, {}, managed, {})))
    monkeypatch.setattr(auth_proxy, "UPSTREAM", "https://router.test")
    config = tmp_path / "router.lua"
    config.write_text((ROOT / "tests/fixtures/managed.lua").read_text()
                      .replace("http://", "https://")
                      .replace("profiles=", "fields={bench_intelligence={sort='Num',default=0}}, profiles="))

    def discover(provider):
        return {"ok": True, "offers": [{
            "model_family": "shared-model", "wire_model_id": "peer.model",
            "peer_id": "peer-one", "seller_endpoint": "https://buyer.test/v1",
            "price_in_usd_per_mtok": 1, "price_out_usd_per_mtok": 2,
        }] if provider == "antseed" else []}

    host = LLMRouterHost(ROOT / "core/router.lua", config, discover=discover,
                         env={"CUSTOM_CLOUD_SECRET": "managed-inference"})
    host.init()
    host.update_metrics("__credits", "antseed", {"free_credits_remaining_usd": 5})
    host.update_metrics("custom_cloud", "shared-model", {"price_in": 1, "price_out": 2})
    child = host.for_tenant(42, credentials, managed)
    published = policy_selection.compile_automatic(child, {
        "kind": "automatic", "use_case": "Text assistant", "allow_decision_content": True,
        "policy_ids": ["general", "coding"],
        "constraints": {"provider_order": managed, "reliability_floor": 0},
    })
    cap = Decimal(ceiling)
    published.update(route="route:assistant", revision=1, key={"id": 1, "subject": "k:1"},
                     limits={"shared_budget": {"scope": "team", "monthly_budget_usd": cap * 2,
                                               "max_call_cost_usd": cap}})
    published["execution"]["automatic_mode"] = "active"
    monkeypatch.setattr(cp, "resolve_route", AsyncMock(return_value=published))
    monkeypatch.setattr(auth_proxy, "_caller_auth_async", AsyncMock(return_value={
        "ok": True, "tenant_id": 42, "caller": "team", "digest": "a" * 64, "meta": {},
    }))

    limits = [
        {"provider": "antseed", "base_url": "https://buyer.test/v1", "model": "peer.model",
         "peer_id": peer, "max_input_bytes": 256, "max_output_tokens": 5, "max_cost_usd": ".02"},
        {"provider": "custom_cloud", "base_url": "https://custom.test/v1", "model": "shared-model",
         "max_input_bytes": 256, "max_output_tokens": 5, "max_cost_usd": ".03"},
    ]
    if decision_bound is not None:
        limits.append({"provider": "openrouter", "protocol": "decisions",
                       "base_url": ENDPOINTS["openrouter"], "model": MODELS["openrouter"],
                       "max_input_bytes": 4096, "max_cost_usd": decision_bound})
    monkeypatch.setenv("SHARED_COST_ATTEMPT_LIMITS", json.dumps(limits))
    calls = defaultdict(list)
    initial_calls = 0
    admitted = asyncio.Event()
    release = asyncio.Event()

    async def upstream(request):
        nonlocal initial_calls
        body = json.loads(request.content)
        if request.url.path.endswith("/decisions"):
            task, leg = body["state"]["task"], "decision"
            assert request.headers["authorization"] == "Bearer tenant-decision"
        else:
            task = body["messages"][0]["content"]
            leg = "market" if request.url.host == "buyer.test" else "fallback"
            assert body["max_tokens"] == 5
        calls[task].append(leg)
        if len(calls[task]) == 1:
            initial_calls += 1
            if initial_calls == 2:
                admitted.set()
            await asyncio.wait_for(release.wait(), timeout=10)
        if leg == "decision":
            return httpx.Response(200, json={"model": MODELS["openrouter"], "usage": {"cost": .01},
                "answers": {"selection": {"type": "choice", "choice": "coding",
                    "probabilities": {"general": 0, "coding": 1}, "confidence": 1}}})
        if leg == "market":
            assert request.headers["x-antseed-pin-peer"] == "peer-one"
            assert body["model"] == "peer.model"
            return httpx.Response(503)
        assert body["model"] == "shared-model"
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}],
                                         "usage": {"cost": .02}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as provider_http:
        monkeypatch.setattr(policy_selection, "JevDecisionProvider",
                            partial(policy_selection.JevDecisionProvider, client=provider_http))
        router_app = create_app(host, shared_cost_http=provider_http)
        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=router_app)) as router_http,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=auth_proxy.app),
                              base_url="http://ingress.test") as ingress,
        ):
            monkeypatch.setattr(auth_proxy, "_client", router_http)

            async def post(index):
                return await ingress.post("/v1/chat/completions", headers={"Authorization": "Bearer test"},
                    json={"model": "route:assistant", "max_tokens": 5,
                          "messages": [{"role": "user", "content": f"task {index}"}]})

            attempts = [asyncio.create_task(post(i)) for i in range(2)]
            try:
                await asyncio.wait_for(admitted.wait(), timeout=10)
                refused = await post(2)
                assert refused.status_code == 402, refused.text
                assert refused.json()["error"]["code"] == "shared_budget_exhausted"
            finally:
                release.set()
                results = await asyncio.gather(*attempts)
                await asyncio.to_thread(auth_proxy.drain_settles)

    assert [r.status_code for r in results] == [expected_status] * 2, [r.text for r in results]
    assert calls == {"task 0": expected_calls, "task 1": expected_calls}
    for response in results:
        selection = response.json()["x_router"]["decision_trace"]["automatic"]
        assert selection["selected_id"] == ("general" if decision_bound is None else "coding")
    month = datetime.now(timezone.utc).strftime("%Y-%m")
    scope = host_store_clean.subject_budgets(42, month, ["s:team"])[0]
    assert scope["spent_usd"] == pytest.approx(float(Decimal(expected_charge) * 2))
    assert scope["reserved_usd"] == 0
    # Whatever the outcome, the export debits what the scope was charged: a request that no provider
    # served owes nothing, so it releases the scope (its attempts still count against the monthly limits).
    monkeypatch.setenv("LEDGER_WATERMARK_LAG_S", "0")
    admitted = [row for row in host_store_clean.usage_export("team", now=time.time() + 3600)["rows"]
                if "admission_charge_usd" in row]
    assert len(admitted) == 2
    owed = sum(min(Decimal(row["admission_charge_usd"]), Decimal(row["admission_hold_usd"]))
               if row.get("settlement") == "managed" else Decimal(0) for row in admitted)
    assert all(row.get("settlement") in ("managed", "none") for row in admitted)
    assert owed == Decimal(str(scope["spent_usd"]))
    if expected_status != 200:
        assert [row["settlement"] for row in admitted] == ["none"] * 2
        key = host_store_clean.subject_budgets(42, month, ["k:1"])[0]
        assert key["spent_usd"] == pytest.approx(0.06)   # each: its failed managed attempt and its decision
    if "decision" in expected_calls and expected_status == 200:
        # The decision was paid with the tenant's own key: the scope never pays it, and each leg is
        # counted once in the key's monthly spend.
        key = host_store_clean.subject_budgets(42, month, ["k:1"])[0]
        assert key["spent_usd"] == pytest.approx(float(Decimal(expected_charge) * 2 + Decimal(".01") * 2))
        # What the downstream debit takes is what the scope was charged, with or without a failed
        # managed attempt: a managed outcome is debited its whole charge, never above its hold.
        monkeypatch.setenv("LEDGER_WATERMARK_LAG_S", "0")
        rows = [row for row in host_store_clean.usage_export("team", now=time.time() + 3600)["rows"]
                if row["status"] == 200]
        assert [row["decision_credential_origin"] for row in rows] == ["tenant"] * 2
        assert [row["settlement"] for row in rows] == ["managed"] * 2
        debit = sum(min(Decimal(row["admission_charge_usd"]), Decimal(row["admission_hold_usd"])) for row in rows)
        assert debit == Decimal(expected_charge) * 2 == Decimal(str(scope["spent_usd"]))


@pytest.mark.asyncio
async def test_origin_settlement_across_ingress_and_router(host_store_clean, monkeypatch, tmp_path):
    import asyncio
    import auth_proxy
    from saas_routes import compile_intent

    store = host_store_clean
    config = tmp_path / "router.lua"
    config.write_text((ROOT / "tests/fixtures/saas.lua").read_text().replace("http://provider.test", BASE))
    host = LLMRouterHost(ROOT / "core/router.lua", config, env={"OPENAI_API_KEY": "test"})
    host.init()
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "openai")
    monkeypatch.setenv("SHARED_COST_ATTEMPT_LIMITS", json.dumps([{
        "provider": "openai", "base_url": BASE, "model": "primary",
        "max_input_bytes": 256, "max_output_tokens": 5, "max_cost_usd": ".04",
    }]))
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.test")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", "test-secret")
    monkeypatch.setattr(auth_proxy, "UPSTREAM", "https://router.test")
    monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", True)
    monkeypatch.setattr(auth_proxy, "_caller_auth_async", AsyncMock(return_value={
        "ok": True, "tenant_id": 42, "caller": "team", "digest": "a" * 64, "meta": {}}))
    now = int(time.time())
    route = {"route": "route:assistant", "revision": 1, "policy_id": "a" * 64,
             "policy_ir": compile_intent({"targets": ["openai|primary"]}),
             "request_allowance": {"period_start": now - 1, "period_end": now + 3600, "request_count": 1},
             "key": {"id": 1, "subject": "k:1"},
             "limits": {"shared_budget": cp._parse_shared_budget({
                 "scope": "team", "monthly_budget_usd": "1", "require_allowance": True,
                 "max_call_cost_usd": "0.05", "tenant_fallback_usd": "0.02"})}}
    monkeypatch.setattr(cp, "resolve_route", AsyncMock(return_value=route))
    calls = []

    async def tenant(request):
        calls.append("tenant")
        return {"ok": True, "response": {"text": "done", "cost_reported": 99}}

    host.set_async_call_hook(tenant)
    fail = True

    def managed(request):
        calls.append("managed")
        if fail:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}],
                                         "usage": {"cost": .025}})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(managed)) as provider_http,
        httpx.AsyncClient(transport=httpx.ASGITransport(
            app=create_app(host, shared_cost_http=provider_http))) as router_http,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=auth_proxy.app),
                          base_url="http://ingress.test") as ingress,
    ):
        monkeypatch.setattr(auth_proxy, "_client", router_http)

        async def post(own=False):
            env = {"ANTHROPIC_API_KEY": "own"} if own else {}
            monkeypatch.setattr(cp, "tenant_connections", AsyncMock(return_value=(env, {}, ["openai"], {})))
            response = await ingress.post("/v1/chat/completions",
                headers={"Authorization": "Bearer test", shared_cost.LIMIT_HEADER: "1"},
                json={"model": "route:assistant", "max_tokens": 5, "messages": MESSAGES})
            await asyncio.to_thread(auth_proxy.drain_settles)
            return response.status_code

        assert await post() == 402
        assert calls == []
        store.shared_budget_account(42, "team", change=(0, Decimal("0.05"), Decimal(0), None))
        assert await post() >= 400
        assert Decimal(store.shared_budget_account(42, "team")["committed_usd"]) == 0
        fail = False
        assert await post() == 200
        assert Decimal(store.shared_budget_account(42, "team")["committed_usd"]) == Decimal(".025")
        # A denied managed primary must not prevent a tenant fallback.
        route["policy_ir"] = compile_intent({"targets": ["openai|primary", "anthropic|backup"]})
        store.shared_budget_account(42, "team", change=(1, Decimal("0"), Decimal(0), None))
        assert await post(own=True) == 200
        assert await post(own=True) == 429
        store.shared_budget_account(42, "team", change=(2, Decimal(".045"), Decimal(0), None))
        assert await post(own=True) == 200
        assert await post(own=True) == 429
        assert Decimal(store.shared_budget_account(42, "team")["committed_usd"]) == Decimal(".045")
        assert calls == ["managed", "managed", "tenant", "tenant"]

    rows = store.usage_export("team", now=now + 3600)["rows"]
    assert [(row["settlement"], Decimal(row["admission_charge_usd"])) for row in rows] == [
        ("none", 0), ("none", 0), ("managed", Decimal(".025")),
        ("request_allowance", 0), ("tenant_fallback", Decimal(".02"))]
    assert store.usage_export("team", after_id=rows[-2]["id"], now=now + 3600)["rows"] == rows[-1:]


def test_a_leg_paid_with_the_tenants_key_uses_the_bound_but_is_not_charged():
    allowance = shared_cost.Allowance(Decimal(".05"), {}, 5)
    allowance.dispatch(Decimal(".02"), charged=False)
    allowance.reconcile(".01", Decimal(".02"), charged=False)
    allowance.dispatch(Decimal(".02"))
    allowance.reconcile(".02", Decimal(".02"))
    assert allowance.charge == Decimal(".02")      # what the router's own providers charged
    assert allowance.remaining == Decimal(".01")   # both legs still count against the bound
