"""Own keys next to managed providers: what the shared scope is charged, and what is served."""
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
BOTH = ["openai|primary", "anthropic|backup"]   # managed first, then the tenant's own key
OWN = ["anthropic|backup"]
MANAGED = ["openai|primary"]


def downstream_debit(row):
    """What a consumer of the export debits for a row, by the rules of its settlement outcomes."""
    hold, charge = Decimal(row["admission_hold_usd"]), Decimal(row["admission_charge_usd"])
    outcome = row.get("settlement")
    if outcome in ("request_allowance", "none", "unmeasured"):
        return Decimal(0)
    assert outcome in ("tenant_fallback", "managed"), row
    assert row["credential_origin"] == {"tenant_fallback": "tenant", "managed": "managed"}[outcome]
    return min(charge, hold)   # a call is never debited above its hold


def _without_own_keys_routes(app):
    """A router from before own-keys-only routes: its middleware refuses such a path."""
    async def old(scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith(cp.OWN_KEYS_PREFIX):
            body = b'{"error":{"message":"Unsupported tenant endpoint"}}'   # what its tenant middleware answers
            await send({"type": "http.response.start", "status": 404,
                        "headers": [(b"content-type", b"application/json")]})
            return await send({"type": "http.response.body", "body": body})
        return await app(scope, receive, send)
    return old


async def _serve(store, monkeypatch, tmp_path, *, targets=BOTH, slots=0, text="Hi", fallback="0.02",
                 allowance="1", own=True, caps=None, managed_status=503,
                 key_cap=None, subject="k:1", own_cost="0.04", old_router=False):
    """One call through ingress and router. `openai` is managed and answers `managed_status`
    (a 503 costs its ceiling, an input too long to send costs nothing); `anthropic` is the tenant's own."""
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
    shared = {"scope": "prepaid", "monthly_budget_usd": "1", "require_allowance": True, "max_call_cost_usd": "0.05"}
    if fallback:
        shared["tenant_fallback_usd"] = fallback
    route = {"route": "route:assistant", "revision": 1, "policy_id": "a" * 64,
             "policy_ir": compile_intent({"targets": targets}),
             "key": {"id": 1, "subject": subject},
             "request_allowance": {"period_start": now - 1, "period_end": now + 3600, "request_count": slots},
             "limits": {"shared_budget": cp._parse_shared_budget(shared), **({"scope_budgets": {k: Decimal(v) for k, v in caps.items()}} if caps else {}),
                        **({"monthly_budget_usd": Decimal(key_cap)} if key_cap is not None else {})}}
    monkeypatch.setattr(cp, "resolve_route", AsyncMock(return_value=route))
    monkeypatch.setattr(cp, "tenant_connections", AsyncMock(return_value=(
        {"ANTHROPIC_API_KEY": "own"} if own else {}, {}, ["openai"], {})))
    own_calls = []

    async def tenant(request):
        own_calls.append(request["provider_id"])
        return {"ok": True, "response": {"text": "done", "cost_reported": float(own_cost)}}

    managed_calls = []

    def managed(request):
        managed_calls.append(request)
        return httpx.Response(managed_status)

    host.set_async_call_hook(tenant)
    store.shared_budget_account(42, "prepaid", change=(0, Decimal(allowance), Decimal(0), None))
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(managed)) as provider,
        httpx.AsyncClient(transport=httpx.ASGITransport(
            app=_without_own_keys_routes(create_app(host, shared_cost_http=provider)) if old_router
            else create_app(host, shared_cost_http=provider))) as router,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=auth_proxy.app),
                          base_url="http://ingress.test") as ingress,
    ):
        monkeypatch.setattr(auth_proxy, "_client", router)
        response = await ingress.post("/v1/chat/completions",
            headers={"Authorization": "Bearer test", shared_cost.LIMIT_HEADER: "1"},
            json={"model": "route:assistant", "max_tokens": 5,
                  "messages": [{"role": "user", "content": text}]})
        await asyncio.to_thread(auth_proxy.drain_settles)
    rows = store.usage_export("team", now=now + 3600)["rows"]
    committed = Decimal(store.shared_budget_account(42, "prepaid")["committed_usd"])
    return response, rows, committed, own_calls, len(managed_calls)


def _month_spent(store, *subjects):
    period = time.strftime("%Y-%m", time.gmtime())
    rows = store.subject_budgets(42, period, list(subjects))
    return {subject: Decimal(str(row["spent_usd"])) for subject, row in zip(subjects, rows)}


@pytest.mark.asyncio
@pytest.mark.parametrize("slots,text,charge", [
    (0, "Hi", ".05"),          # fallback .02 + failed .04, within the .05 hold
    (1, "Hi", ".04"),          # the slot is kept; the failed attempt is a fallback settlement
    (0, "x" * 300, ".02"),     # never sent: only the fallback
    (1, "x" * 300, "0")])      # never sent: the slot serves it
async def test_what_is_settled_is_what_is_debited(host_store_clean, monkeypatch, tmp_path, slots, text, charge):
    response, (row,), committed, own_calls, _ = await _serve(
        host_store_clean, monkeypatch, tmp_path, slots=slots, text=text)
    assert response.status_code == 200, response.text
    assert own_calls == ["anthropic"]
    assert Decimal(row["admission_charge_usd"]) <= Decimal(row["admission_hold_usd"])
    assert Decimal(row["admission_charge_usd"]) == Decimal(charge) == committed
    assert downstream_debit(row) == committed


@pytest.mark.asyncio
async def test_a_failed_managed_attempt_keeps_the_request_slot(host_store_clean, monkeypatch, tmp_path):
    await _serve(host_store_clean, monkeypatch, tmp_path, slots=1)
    with host_store_clean._get_pool().connection() as conn:
        assert conn.execute("SELECT coalesce(sum(used), 0) FROM request_allowance_periods").fetchone()[0] == 0
    await _serve(host_store_clean, monkeypatch, tmp_path, slots=1, text="x" * 300)
    with host_store_clean._get_pool().connection() as conn:
        assert conn.execute("SELECT sum(used) FROM request_allowance_periods").fetchone()[0] == 1


@pytest.mark.asyncio
async def test_without_a_fallback_amount_a_failed_attempt_is_still_debited(host_store_clean, monkeypatch, tmp_path):
    response, (row,), committed, own_calls, _ = await _serve(
        host_store_clean, monkeypatch, tmp_path, fallback=None, slots=1)
    assert response.status_code == 200 and own_calls == ["anthropic"]
    assert row["settlement"] == "tenant_fallback"
    assert committed == Decimal(row["admission_charge_usd"]) == Decimal(".04") == downstream_debit(row)


@pytest.mark.asyncio
async def test_an_own_key_is_served_without_a_fallback_amount(host_store_clean, monkeypatch, tmp_path):
    response, (row,), committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, targets=OWN, fallback=None, slots=1)
    assert (response.status_code, own_calls, managed_calls) == (200, ["anthropic"], 0)
    assert committed == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback,slots", [(None, 1), ("0.02", 1)])
async def test_an_exhausted_scope_serves_own_keys_and_never_a_managed_provider(
        host_store_clean, monkeypatch, tmp_path, fallback, slots):
    response, rows, committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, fallback=fallback, slots=slots, allowance="0")
    assert response.status_code == 200, response.text
    assert (own_calls, managed_calls) == (["anthropic"], 0)
    assert committed <= Decimal(fallback or 0)


@pytest.mark.asyncio
async def test_an_exhausted_scope_still_refuses_a_call_only_a_managed_provider_could_serve(
        host_store_clean, monkeypatch, tmp_path):
    response, rows, committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, targets=MANAGED, fallback=None, slots=1, allowance="0")
    assert response.status_code == 402
    assert (own_calls, managed_calls, committed) == ([], 0, 0)


@pytest.mark.asyncio
async def test_an_exhausted_scope_without_own_keys_gives_the_usual_refusal(host_store_clean, monkeypatch, tmp_path):
    response, _, committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, fallback=None, slots=1, allowance="0", own=False)
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "shared_allowance_exhausted"
    assert (own_calls, managed_calls, committed) == ([], 0, 0)


@pytest.mark.asyncio
async def test_own_keys_do_not_bypass_an_exhausted_monthly_limit(host_store_clean, monkeypatch, tmp_path):
    response, _, _, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, fallback=None, slots=1, allowance="0", caps={"organization": "0"})
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "organization_budget_exhausted"
    assert (own_calls, managed_calls) == ([], 0)


# ---- the key's and the group's monthly limits, and the monthly totals -------------

@pytest.mark.asyncio
@pytest.mark.parametrize("subject", ["k:1", "g:7"])
async def test_a_zero_key_or_group_limit_refuses_own_keys_when_the_scope_is_empty(
        host_store_clean, monkeypatch, tmp_path, subject):
    response, _, committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, fallback=None, slots=1, allowance="0",
        key_cap="0", subject=subject)
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "key_budget_exhausted"
    assert (own_calls, managed_calls, committed) == ([], 0, 0)
    assert _month_spent(host_store_clean, subject) == {subject: 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("allowance", ["0", "1"])
async def test_own_key_spend_counts_against_monthly_limits_not_the_shared_scope(
        host_store_clean, monkeypatch, tmp_path, allowance):
    kwargs = dict(targets=OWN, fallback=None, slots=1, allowance=allowance, caps={"organization": "0.05"})
    first, _, committed, own_calls, managed_calls = await _serve(host_store_clean, monkeypatch, tmp_path, **kwargs)
    assert (first.status_code, own_calls, managed_calls) == (200, ["anthropic"], 0)
    assert _month_spent(host_store_clean, "o:42") == {"o:42": Decimal("0.04")}
    second, _, committed, own_calls, managed_calls = await _serve(host_store_clean, monkeypatch, tmp_path, **kwargs)
    assert second.status_code == 402
    assert second.json()["error"]["code"] == "organization_budget_exhausted"
    assert (own_calls, managed_calls, committed) == ([], 0, 0)
    assert _month_spent(host_store_clean, "o:42") == {"o:42": Decimal("0.04")}


def test_the_last_monthly_capacity_goes_to_one_of_two_concurrent_own_key_calls(host_store_clean):
    from concurrent.futures import ThreadPoolExecutor

    store = host_store_clean
    caps = [("o:42", Decimal("0.05"))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda i: store.reserve_subject_budget(
            42, "k:1", "2030-01", None, Decimal("0.05"), f"call-{i}", 900, scope_caps=caps)[:2], range(2)))
    assert sorted(outcome[0] or "" for outcome in outcomes) == ["", "o:42"]
    assert all(ok for _, ok in outcomes)


@pytest.mark.asyncio
@pytest.mark.parametrize("targets", [MANAGED, BOTH])
async def test_an_older_router_never_dispatches_a_managed_call_for_an_empty_scope(
        host_store_clean, monkeypatch, tmp_path, targets):
    response, _, committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, targets=targets, fallback=None,
        slots=1, allowance="0", old_router=True)
    assert response.status_code == 402
    assert response.json()["error"]["code"] == "shared_allowance_exhausted"
    assert (own_calls, managed_calls, committed) == ([], 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("managed_status", [503, 429])
async def test_a_request_no_provider_served_releases_the_scope_but_keeps_the_monthly_cost(
        host_store_clean, monkeypatch, tmp_path, managed_status):
    response, rows, committed, own_calls, managed_calls = await _serve(
        host_store_clean, monkeypatch, tmp_path, targets=MANAGED, fallback=None, slots=1,
        caps={"organization": "1"}, managed_status=managed_status)
    assert response.status_code >= 400 and managed_calls == 1 and own_calls == []
    (row,) = rows
    assert (row["settlement"], Decimal(row["admission_charge_usd"])) == ("none", 0)
    assert downstream_debit(row) == committed == 0
    assert _month_spent(host_store_clean, "o:42")["o:42"] == Decimal("0.04")   # the attempt's ceiling
