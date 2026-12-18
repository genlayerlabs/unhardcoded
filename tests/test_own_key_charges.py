"""A managed attempt that fails at a cost is still charged when an own key serves the call."""
import asyncio
import json
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

import control_plane_client as cp
import shared_cost
from llm_router_host import LLMRouterHost
from saas_routes import compile_intent
from shim import create_app

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://provider.test"
MESSAGES = [{"role": "user", "content": "Hi"}]


async def _serve(store, monkeypatch, tmp_path, *, slots, text="Hi"):
    """One call through ingress and router: `openai` is managed and fails with a 503, which costs its
    ceiling (unless `text` is too long for it to be sent), then the tenant's own `anthropic` key serves.
    With no request `slots` left the own key costs the fallback fee."""
    import auth_proxy

    config = tmp_path / "router.lua"
    config.write_text((ROOT / "tests/fixtures/saas.lua").read_text().replace("http://provider.test", BASE))
    host = LLMRouterHost(ROOT / "core/router.lua", config, env={"OPENAI_API_KEY": "test"})
    host.init()
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "openai")
    monkeypatch.setenv("SHARED_COST_ATTEMPT_LIMITS", json.dumps([{
        "provider": "openai", "base_url": BASE, "model": "primary",
        "max_input_bytes": 256, "max_output_tokens": 5, "max_cost_usd": ".04"}]))
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.test")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", "test-secret")
    monkeypatch.setattr(auth_proxy, "UPSTREAM", "https://router.test")
    monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", True)
    monkeypatch.setattr(auth_proxy, "_caller_auth_async", AsyncMock(return_value={
        "ok": True, "tenant_id": 42, "caller": "team", "digest": "a" * 64, "meta": {}}))
    now = int(time.time())
    route = {"route": "route:assistant", "revision": 1, "policy_id": "a" * 64,
             "policy_ir": compile_intent({"targets": ["openai|primary", "anthropic|backup"]}),
             "key": {"id": 1, "subject": "k:1"},
             "limits": {"shared_budget": cp._parse_shared_budget({
                 "scope": "team", "monthly_budget_usd": "1", "require_allowance": True,
                 "max_call_cost_usd": "0.05", "tenant_fallback_usd": "0.02"})}}
    route["request_allowance"] = {"period_start": now - 1, "period_end": now + 3600, "request_count": slots}
    monkeypatch.setattr(cp, "resolve_route", AsyncMock(return_value=route))
    monkeypatch.setattr(cp, "tenant_connections", AsyncMock(
        return_value=({"ANTHROPIC_API_KEY": "own"}, {}, ["openai"], {})))

    async def tenant(request):
        return {"ok": True, "response": {"text": "done", "cost_reported": 99}}

    host.set_async_call_hook(tenant)
    store.shared_budget_account(42, "team", change=(0, Decimal("1"), Decimal(0), None))
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503))) as provider,
        httpx.AsyncClient(transport=httpx.ASGITransport(
            app=create_app(host, shared_cost_http=provider))) as router,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=auth_proxy.app),
                          base_url="http://ingress.test") as ingress,
    ):
        monkeypatch.setattr(auth_proxy, "_client", router)
        response = await ingress.post("/v1/chat/completions",
            headers={"Authorization": "Bearer test", shared_cost.LIMIT_HEADER: "1"},
            json={"model": "route:assistant", "max_tokens": 5,
                  "messages": [{"role": "user", "content": text}]})
        await asyncio.to_thread(auth_proxy.drain_settles)
    assert response.status_code == 200, response.text
    (row,) = store.usage_export("team", now=now + 3600)["rows"]
    return row, Decimal(store.shared_budget_account(42, "team")["committed_usd"])


@pytest.mark.asyncio
@pytest.mark.parametrize("slots,settlement,fee", [
    (0, "tenant_fallback", Decimal(".02")),
    (1, "request_allowance", Decimal(0))])
async def test_a_failed_managed_attempt_is_charged_when_an_own_key_serves(
        host_store_clean, monkeypatch, tmp_path, slots, settlement, fee):
    row, committed = await _serve(host_store_clean, monkeypatch, tmp_path, slots=slots)
    assert row["settlement"] == settlement
    # The failed attempt cost its ceiling; the own key's fee comes on top.
    assert Decimal(row["admission_charge_usd"]) == Decimal(".04") + fee
    assert committed == Decimal(".04") + fee


@pytest.mark.asyncio
@pytest.mark.parametrize("slots,fee", [(0, Decimal(".02")), (1, Decimal(0))])
async def test_a_managed_attempt_that_was_never_sent_adds_nothing(
        host_store_clean, monkeypatch, tmp_path, slots, fee):
    row, committed = await _serve(host_store_clean, monkeypatch, tmp_path, slots=slots, text="x" * 300)
    assert Decimal(row["admission_charge_usd"]) == fee == committed
