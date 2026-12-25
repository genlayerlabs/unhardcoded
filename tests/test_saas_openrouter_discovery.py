"""BYO OpenRouter: the whole live catalog, discovered on demand without operator refreshers."""
import asyncio
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from llm_router_host import LLMRouterHost
from saas_routes import choices
import tenant_providers as tp

ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    {"id": "vendor/curated-model", "pricing": {"prompt": "0.000002", "completion": "0.000008"},
     "context_length": 200000, "supported_parameters": ["tools"],
     "links": {"details": "/api/v1/models/vendor/curated-model/endpoints"}},
    {"id": "newlab/brand-new-model", "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
     "context_length": 131072, "supported_parameters": ["tools", "response_format"],
     "architecture": {"input_modalities": ["text", "image"]},
     "links": {"details": "/api/v1/models/newlab/brand-new-model/endpoints"}},
    {"id": "other/variable-price", "pricing": {"prompt": "-1", "completion": "-1"}, "context_length": 8192},
]


_warm_openrouter_reference = tp._warm_openrouter_reference


@pytest.fixture
def base(host_store_clean, monkeypatch):
    monkeypatch.setattr(tp, "_warm_openrouter_reference", _warm_openrouter_reference)
    tp._cache.clear()
    tp._openrouter_public.update(at=0.0, value=None, failed_at=None)
    host = LLMRouterHost(ROOT/'core/router.lua', ROOT/'tests/fixtures/openrouter_byo.lua',
        discover=lambda _: {'ok': True, 'offers': [{'model_family': 'OPERATOR-ONLY'}]})
    host.init()
    return host


@pytest.fixture
def openrouter(monkeypatch):
    """Mock OpenRouter's public API; records every request path."""
    state = {"paths": [], "fail": False, "models": MODELS}
    real = httpx.AsyncClient

    def network(request):
        state["paths"].append(request.url.path + ("?" + request.url.query.decode() if request.url.query else ""))
        assert request.url.host == "openrouter.ai"
        assert "authorization" not in request.headers  # the listing needs no tenant credential
        if state["fail"]:
            return httpx.Response(503)
        if request.url.query:
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={"data": state["models"]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(network)))
    return state


def tenant(base, tenant_id, key="sk-or-tenant"):
    return base.for_tenant(tenant_id, {"OPENROUTER_API_KEY": key} if key else {})


def test_byo_openrouter_lists_live_catalog_once_with_curated_prices(base, openrouter):
    child = tenant(base, 1)
    asyncio.run(tp.prepare(child))
    rows = {row["id"]: row for row in choices(child)}
    assert set(rows) == {"openrouter|curated-model", "openrouter_market|brand-new-model"}
    assert {row["label"].split(" · ")[1] for row in rows.values()} == {"OpenRouter"}
    assert (rows["openrouter|curated-model"]["price_in"], rows["openrouter|curated-model"]["price_out"]) == pytest.approx((2.0, 8.0))
    new = rows["openrouter_market|brand-new-model"]
    assert (new["price_in"], new["price_out"]) == pytest.approx((0.1, 0.4))
    assert new["tools"] is True
    assert child._connection_errors == {}
    # Only the listing (+ decision listing): no per-model endpoint detail requests.
    assert not any("/endpoints" in path for path in openrouter["paths"])


def test_new_models_appear_after_the_cache_expires(base, openrouter, monkeypatch):
    asyncio.run(tp.prepare(tenant(base, 1)))
    openrouter["models"] = MODELS + [{"id": "lab/released-today", "context_length": 32768,
                                      "pricing": {"prompt": "0.0000003", "completion": "0.0000009"}}]
    child = tenant(base, 2)
    asyncio.run(tp.prepare(child))
    assert "openrouter_market|released-today" not in {r["id"] for r in choices(child)}  # within TTL: shared snapshot
    monkeypatch.setattr(tp, "OPENROUTER_CATALOG_TTL_S", 0)
    child = tenant(base, 2)
    asyncio.run(tp.prepare(child))
    assert "openrouter_market|released-today" in {r["id"] for r in choices(child)}


def test_listing_is_shared_across_tenants_and_fetched_once_per_ttl(base, openrouter):
    async def run():
        await asyncio.gather(*(tp.prepare(tenant(base, tid)) for tid in (1, 2, 3)))
    asyncio.run(run())
    assert [p for p in openrouter["paths"] if p.endswith("/models")] == ["/api/v1/models"]


def test_without_openrouter_key_only_reference_prices_are_fetched(base, openrouter):
    import sources.openrouter as sor
    child = tenant(base, 1, key=None)

    async def run():
        await tp.prepare(child)
        await tp._openrouter_warm
    asyncio.run(run())
    assert [p for p in openrouter["paths"] if p.endswith("/models")] == ["/api/v1/models"]
    assert choices(child) == []
    assert sor.reference_origin() == "public"
    assert sor.reference_rates("brand-new-model") == (Decimal("0.1"), Decimal("0.4"))


def test_a_recent_failure_starts_no_reference_refresh(base, openrouter, monkeypatch):
    import time
    monkeypatch.setitem(tp._openrouter_public, "failed_at", time.monotonic())
    asyncio.run(tp.prepare(tenant(base, 1, key=None)))
    assert openrouter["paths"] == []
    assert tp._openrouter_warm is None


def test_operator_reference_prices_skip_the_public_fetch(base, openrouter, monkeypatch):
    import sources.openrouter as sor
    monkeypatch.setattr(sor, "_reference_rates", {"operator": {}})
    asyncio.run(tp.prepare(tenant(base, 1, key=None)))
    assert openrouter["paths"] == []
    assert tp._openrouter_warm is None


def test_failure_reports_error_and_never_falls_back_to_operator(base, openrouter):
    openrouter["fail"] = True
    child = tenant(base, 1)
    asyncio.run(tp.prepare(child))
    ids = {r["id"] for r in choices(child)}
    assert not any("OPERATOR-ONLY" in i for i in ids)
    assert not any(i.startswith("openrouter_market|") for i in ids)
    assert "sk-or" not in str(child._connection_errors)
    assert child._connection_errors["openrouter"]


def test_short_outage_serves_the_last_public_listing(base, openrouter, monkeypatch):
    asyncio.run(tp.prepare(tenant(base, 1)))
    monkeypatch.setattr(tp, "OPENROUTER_CATALOG_TTL_S", 0)
    openrouter["fail"] = True
    child = tenant(base, 2)
    asyncio.run(tp.prepare(child))
    assert "openrouter_market|brand-new-model" in {r["id"] for r in choices(child)}
    assert child._connection_errors == {}



def test_preview_ranks_long_tail_models_and_names_exclusions_by_public_provider(base, openrouter):
    from saas_routes import preview
    child = tenant(base, 1)
    asyncio.run(tp.prepare(child))
    result = preview(child, {"goal": "cost", "workload": "agent", "timeout_seconds": 8,
                             "targets": ["openrouter|curated-model", "openrouter_market|brand-new-model",
                                         "openrouter_market|retired-model"]})
    assert [row["id"] for row in result["ranked"]] == ["openrouter_market|brand-new-model", "openrouter|curated-model"]
    assert [row["label"] for row in result["excluded"]] == ["retired-model · OpenRouter"]


def test_failed_refresh_is_not_retried_by_every_caller(base, openrouter, monkeypatch):
    asyncio.run(tp.prepare(tenant(base, 1)))
    monkeypatch.setattr(tp, "OPENROUTER_CATALOG_TTL_S", 0)
    openrouter["fail"] = True
    for tid in (2, 3, 4):
        child = tenant(base, tid)
        asyncio.run(tp.prepare(child))
        assert "openrouter_market|brand-new-model" in {r["id"] for r in choices(child)}
    # One listing, one failed refresh; later callers are served the last list without upstream calls.
    assert [p for p in openrouter["paths"] if p.endswith("/models")] == ["/api/v1/models", "/api/v1/models"]
    monkeypatch.setattr(tp, "OPENROUTER_CATALOG_RETRY_S", 0)
    openrouter["fail"] = False
    asyncio.run(tp.prepare(tenant(base, 5)))
    assert tp._openrouter_public["failed_at"] is None


def test_first_failure_without_a_listing_fails_fast_for_the_next_caller(base, openrouter):
    openrouter["fail"] = True
    asyncio.run(tp.prepare(tenant(base, 1)))
    child = tenant(base, 2)
    asyncio.run(tp.prepare(child))
    assert child._connection_errors["openrouter"]
    assert len([p for p in openrouter["paths"] if p.endswith("/models")]) == 1


def test_batch_endpoints_are_not_offered_and_prices_are_rounded(base, openrouter):
    openrouter["models"] = MODELS + [
        {"id": "anthropic/claude-opus-5.5", "context_length": 200000, "supported_parameters": ["tools"],
         "pricing": {"prompt": "0.0000002", "completion": "0.0000012"}},
        {"id": "anthropic/claude-opus-5.5:batch", "context_length": 200000, "supported_parameters": ["tools"],
         "pricing": {"prompt": "0.0000001", "completion": "0.0000006"}}]
    child = tenant(base, 1)
    asyncio.run(tp.prepare(child))
    rows = {row["id"]: row for row in choices(child)}
    assert "openrouter_market|claude-opus-5.5" in rows
    assert not any(i.endswith(":batch") for i in rows)
    opus = rows["openrouter_market|claude-opus-5.5"]
    assert (opus["price_in"], opus["price_out"]) == (0.2, 1.2)


def test_managed_openrouter_uses_operator_discovery(base, openrouter, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'openrouter_market')
    base.set_env('OPENROUTER_API_KEY', 'sk-or-operator')
    import sources.openrouter as sor
    monkeypatch.setattr(sor, "_reference_rates", {"operator": {}})  # the operator source's refresh
    child = base.for_tenant(7, {}, ['openrouter_market'], project_id=4, environment_id=9)

    asyncio.run(tp.prepare(child))

    assert not openrouter['paths']
    assert child._tenant_offers == {}


def test_managed_openrouter_loads_the_listing_without_operator_refreshers(base, openrouter, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'openrouter,openrouter_market')
    base.set_env('OPENROUTER_API_KEY', 'sk-or-operator')
    child = base.for_tenant(7, {}, ['openrouter', 'openrouter_market'], project_id=4, environment_id=9)

    asyncio.run(tp.prepare(child))

    rows = {row['id']: row for row in choices(child)}
    assert set(rows) == {'openrouter|curated-model', 'openrouter_market|brand-new-model'}
    assert (rows['openrouter|curated-model']['price_in'], rows['openrouter|curated-model']['price_out']) == pytest.approx((2.0, 8.0))
    assert child._tenant_managed == {'openrouter', 'openrouter_market'}


def test_managed_openrouter_reports_an_unavailable_listing(base, openrouter, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'openrouter_market')
    base.set_env('OPENROUTER_API_KEY', 'sk-or-operator')
    openrouter['fail'] = True
    child = base.for_tenant(7, {}, ['openrouter_market'], project_id=4, environment_id=9)

    asyncio.run(tp.prepare(child))

    assert child._tenant_offers == {'openrouter_market': []}
    assert 'openrouter' in child._connection_errors
