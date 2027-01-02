"""
Unit tests for the provider-sources seam: the push_prices bridge into
host.update_metrics, and the refresh scheduler's failure isolation.
No network: sources are faked.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import providers  # noqa: E402
import settings  # noqa: E402
import sources as src  # noqa: E402


CATALOG = {
    "providers": {"openrouter": {"auth_env": "OPENROUTER_API_KEY"}},
    "models": {
        "gpt-5.5": {"served_by": [
            {"provider": "antseed_edge", "provider_model_id": "gpt-5.5"},
            {"provider": "openrouter", "provider_model_id": "openai/gpt-5.5"},
        ]},
    },
}

class FakeHost:
    def __init__(self):
        self.pushed = []
        self.invalidated = []

    def invalidate_discovery(self, discovery_id):
        self.invalidated.append(discovery_id)

    def update_metrics(self, provider, family, delta):
        self.pushed.append((provider, family, delta))


def test_push_prices_only_pushes_cataloged_pairs():
    host = FakeHost()
    prices = [
        {"provider_id": "openrouter", "served_model_id": "openai/gpt-5.5",
         "model_family": "gpt-5.5",
         "price_in_usd_per_mtok": 5.0, "price_out_usd_per_mtok": 30.0},
        # unmapped: family None — must be skipped
        {"provider_id": "openrouter", "served_model_id": "nex-agi/nex-n2-pro:free",
         "model_family": None,
         "price_in_usd_per_mtok": 0.0, "price_out_usd_per_mtok": 0.0},
        # family not served by this provider in the catalog — skipped
        {"provider_id": "openrouter", "served_model_id": "x/y",
         "model_family": "no-such-family",
         "price_in_usd_per_mtok": 1.0, "price_out_usd_per_mtok": 1.0},
    ]
    pushed = src.push_prices(host, CATALOG, prices)
    assert pushed == 1
    (provider, family, delta), = host.pushed
    assert (provider, family) == ("openrouter", "gpt-5.5")
    # default multiplier is 1.0 → the ranking price equals the raw list price
    assert delta["price_in"] == 5.0 and delta["price_out"] == 30.0
    assert isinstance(delta["price_refreshed_at"], int)


def test_push_prices_keeps_raw_prices_when_multiplier_is_configured(monkeypatch):
    monkeypatch.setitem(settings._overrides, "openrouter.price_multiplier", 0.5)
    host = FakeHost()
    src.push_prices(host, CATALOG, [
        {"provider_id": "openrouter", "served_model_id": "openai/gpt-5.5",
         "model_family": "gpt-5.5",
         "price_in_usd_per_mtok": 5.0, "price_out_usd_per_mtok": 30.0}])
    (_, _, delta), = host.pushed
    assert (delta["price_in"], delta["price_out"]) == (5.0, 30.0)


class FakeSource:
    name = "fake"
    provider_ids = ["openrouter"]
    poll_interval_s = 3600

    def __init__(self, prices=None, balances=None, boom=False):
        self._prices, self._balances, self._boom = prices or [], balances or {}, boom

    async def pricing(self):
        if self._boom:
            raise RuntimeError("upstream down")
        return self._prices

    async def balances(self):
        return self._balances


def test_refresh_once_updates_state():
    src.SOURCE_STATE.clear()
    host = FakeHost()
    s = FakeSource(
        prices=[{"provider_id": "openrouter", "served_model_id": "openai/gpt-5.5",
                 "model_family": "gpt-5.5",
                 "price_in_usd_per_mtok": 5.0, "price_out_usd_per_mtok": 30.0}],
        balances={"openrouter": {"kind": "credits_usd", "value": 276.6,
                                  "detail": {}, "fetched_at": 1}},
    )
    asyncio.run(src.refresh_once(host, CATALOG, s))
    state = src.SOURCE_STATE["fake"]
    assert state["error"] is None
    assert state["prices_pushed"] == 1
    assert state["balances"]["openrouter"]["value"] == 276.6
    assert isinstance(state["last_ok"], int)


def test_refresh_once_isolates_failures():
    src.SOURCE_STATE.clear()
    host = FakeHost()
    asyncio.run(src.refresh_once(host, CATALOG, FakeSource(boom=True)))  # must not raise
    state = src.SOURCE_STATE["fake"]
    assert "upstream down" in state["error"]
    assert host.pushed == []


def test_build_source_registry_includes_openrouter_only_when_configured():
    reg = providers.build_source_registry(CATALOG)
    assert [s.name for s in reg] == ["openrouter"]
    assert providers.build_source_registry({"providers": {"antseed": {}}}) == []


def test_build_source_registry_adds_bedrock_source():
    cat = {"providers": {"bedrock": {
        "source": "bedrock", "api_kind": "bedrock",
    }}, "models": {}}
    reg = providers.build_source_registry(cat)
    assert [s.name for s in reg] == ["bedrock"]


def test_build_source_registry_hands_antseed_the_openrouter_trait_oracle():
    # AntSeed rows carry no model metadata, so an uncurated peer service would have
    # no context and the core would reject it for any min_context request. The
    # composition root is where the two sources meet — `sources/*` never import
    # one another.
    cat = {"providers": {
        "openrouter": {},
        "antseed": {"discovery": "marketplace", "discovery_id": "antseed"},
    }, "models": {}}
    by_name = {s.name: s for s in providers.build_source_registry(cat)}
    assert by_name["antseed"]._trait_source is by_name["openrouter"]
    # ...and AntSeed alone stays wired to nothing rather than half-wired
    antseed_only = providers.build_source_registry({"providers": {
        "antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
        "models": {}})
    assert antseed_only[0]._trait_source is None


# ---- openrouter source ----------------------------------------------------

OR_MODELS_BODY = {
    "data": [
        # pricing strings are USD PER TOKEN (OpenRouter convention)
        {"id": "openai/gpt-5.5", "context_length": 400000,
         "pricing": {"prompt": "0.000005", "completion": "0.00003"}},
        {"id": "nex-agi/nex-n2-pro:free",
         "pricing": {"prompt": "0", "completion": "0"}},
    ],
}
OR_CREDITS_BODY = {"data": {"total_credits": 26660, "total_usage": 26383.4}}


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code, self._body = status_code, body

    def json(self, **kwargs):
        return self._body


class FakeClient:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    async def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        for suffix, resp in self.routes.items():
            if url.endswith(suffix):
                return resp
        return FakeResponse(404, {})


def _or_source(routes, env=None):
    from sources.openrouter import OpenRouterSource
    env = env if env is not None else {"OPENROUTER_API_KEY": "sk-test"}
    return OpenRouterSource(
        CATALOG,
        env_get=env.get,
        client=FakeClient(routes),
        route_stats=lambda: {},
    )


def test_openrouter_pricing_maps_and_converts():
    s = _or_source({"/models": FakeResponse(200, OR_MODELS_BODY)})
    prices = asyncio.run(s.pricing())
    by_id = {p["served_model_id"]: p for p in prices}
    gpt = by_id["openai/gpt-5.5"]
    assert gpt["model_family"] == "gpt-5.5"            # via catalog served_by
    assert gpt["price_in_usd_per_mtok"] == 5.0          # 0.000005 * 1e6
    assert gpt["price_out_usd_per_mtok"] == 30.0
    assert by_id["nex-agi/nex-n2-pro:free"]["model_family"] is None  # unmapped


def test_openrouter_balances_from_credits():
    s = _or_source({"/credits": FakeResponse(200, OR_CREDITS_BODY)})
    balances = asyncio.run(s.balances())
    b = balances["openrouter"]
    assert b["kind"] == "credits_usd"
    from decimal import Decimal
    assert b["value"] == Decimal("276.6")
    assert isinstance(b["fetched_at"], int)


def test_openrouter_balances_without_key_is_empty():
    s = _or_source({"/credits": FakeResponse(200, OR_CREDITS_BODY)}, env={})
    assert asyncio.run(s.balances()) == {}


def test_openrouter_pricing_http_error_raises():
    s = _or_source({"/models": FakeResponse(500, {})})
    with pytest.raises(RuntimeError):
        asyncio.run(s.pricing())


# ---- openrouter live discovery (whole catalog as marketplace offers) -------

OR_DISCOVERY_BODY = {
    "data": [
        # curated (mapped to family gpt-5.5 in CATALOG) -> served by the static
        # provider, so discovery SKIPS it (no duplicate candidate)
        {"id": "openai/gpt-5.5", "context_length": 400000,
         "pricing": {"prompt": "0.000005", "completion": "0.00003"}},
        # uncurated, full data -> a first-class discovered family with benchmarks
        {"id": "z-ai/glm-5.2", "context_length": 200000,
         "pricing": {"prompt": "0.0000004", "completion": "0.0000016"},
         "benchmarks": {"artificial_analysis": {"intelligence_index": 60,
                                                "coding_index": 50, "agentic_index": 55},
                        "design_arena": [{"win_rate": 70}]},
         "architecture": {"input_modalities": ["text", "image"],
                          "output_modalities": ["text"]},
         "supported_parameters": ["tools", "tool_choice", "structured_outputs", "reasoning"]},
        # uncurated, cheaper, weaker bench -> ranks below glm-5.2
        {"id": "acme/cheap-7b", "context_length": 32000,
         "pricing": {"prompt": "0.0000001", "completion": "0.0000002"},
         "benchmarks": {"artificial_analysis": {"intelligence_index": 30}}},
        # non-numeric pricing -> not routable, skipped
        {"id": "img/diffusion", "pricing": {"prompt": "0.01", "completion": "n/a"}},
    ],
}


def test_openrouter_provider_ids_wire_market_discovery():
    # the discover hook (serve.make_discover_hook) wires offers_sync by provider_id
    from sources.openrouter import OpenRouterSource
    assert "openrouter_market" in OpenRouterSource.provider_ids


def test_openrouter_offers_empty_before_first_refresh():
    s = _or_source({"/models": FakeResponse(200, OR_DISCOVERY_BODY)})
    assert s.offers_sync("openrouter_market") == []  # cold cache: no blocking fetch


def test_openrouter_discovery_offers_carry_full_live_traits():
    s = _or_source({"/models": FakeResponse(200, OR_DISCOVERY_BODY)})
    asyncio.run(s.pricing())  # populates the snapshot + live traits
    offers = {o["model_family"]: o for o in s.offers_sync("openrouter_market")}
    # curated family skipped (no dup); non-numeric pricing skipped
    assert set(offers) == {"glm-5.2", "cheap-7b"}
    glm = offers["glm-5.2"]
    assert glm["wire_model_id"] == "z-ai/glm-5.2"
    assert glm["seller_endpoint"].endswith("openrouter.ai/api/v1")
    assert round(glm["price_in_usd_per_mtok"], 4) == 0.4
    assert round(glm["price_out_usd_per_mtok"], 4) == 1.6
    assert glm["capabilities"]["context"] == 200000
    t = glm["traits"]
    assert t["bench_intelligence"] == 0.6 and t["bench_coding"] == 0.5
    assert t["bench_arena"] == 0.7 and t["in_image"] is True
    assert t["cap_tools"] is True and t["cap_reasoning"] is True
    # ranks are dynamic, across the live catalog (glm beats the weaker cheap-7b)
    assert t["bench_intelligence_rank"] == 1
    assert offers["cheap-7b"]["traits"]["bench_intelligence_rank"] == 2


def test_openrouter_discovery_derives_policy_families_from_raw_model_ids():
    from sources.openrouter import OpenRouterSource

    catalog = {
        "providers": {
            "openrouter": {"auth_env": "OPENROUTER_API_KEY"},
            "openrouter_market": {
                "discovery": "marketplace",
                "discovery_id": "openrouter_market",
                "service_aliases": {
                    "qwen/qwen3-235b-a22b-2507": "qwen3-235b-a22b",
                },
            },
        },
        "models": {
            "gpt-5.5": {"served_by": [
                {"provider": "openrouter", "provider_model_id": "openai/gpt-5.5"},
            ]},
        },
    }
    body = {"data": [
        {"id": "openai/gpt-5.5", "pricing": {
            "prompt": "0.000005", "completion": "0.00003"}},
        {"id": "openai/gpt-5-mini", "pricing": {
            "prompt": "0.00000025", "completion": "0.000002"}},
        {"id": "meta-llama/llama-4-maverick", "pricing": {
            "prompt": "0.0000002", "completion": "0.0000006"}},
        {"id": "unknown/raw-family", "pricing": {
            "prompt": "0.0000001", "completion": "0.0000001"}},
        {"id": "qwen/qwen3-235b-a22b-2507", "pricing": {
            "prompt": "0.0000005", "completion": "0.000001"}},
    ]}
    s = OpenRouterSource(catalog, env_get={"OPENROUTER_API_KEY": "sk-test"}.get,
                         client=FakeClient({"/models": FakeResponse(200, body)}),
                         route_stats=lambda: {})

    asyncio.run(s.pricing())

    offers = {o["model_family"]: o for o in s.offers_sync("openrouter_market")}
    assert set(offers) == {
        "gpt-5-mini", "llama-4-maverick", "raw-family", "qwen3-235b-a22b"}
    assert offers["gpt-5-mini"]["wire_model_id"] == "openai/gpt-5-mini"
    assert offers["llama-4-maverick"]["wire_model_id"] == "meta-llama/llama-4-maverick"
    assert offers["raw-family"]["wire_model_id"] == "unknown/raw-family"
    assert offers["qwen3-235b-a22b"]["wire_model_id"] == "qwen/qwen3-235b-a22b-2507"
    assert "openai/gpt-5-mini" not in offers
    assert "gpt-5.5" not in offers  # curated static OpenRouter route stays deduped


def test_openrouter_market_book_exposes_meta_for_dashboard():
    s = _or_source({"/models": FakeResponse(200, OR_DISCOVERY_BODY)})
    asyncio.run(s.pricing())
    book = s.market_book()
    fams = {r["model_family"]: r for r in book["rows"]}
    assert set(fams) == {"glm-5.2", "cheap-7b"}
    assert fams["glm-5.2"]["source"] == "openrouter"
    assert book["families"]["glm-5.2"]["meta"]["bench_intelligence"] == 0.6


def test_openrouter_model_meta_still_keyed_by_curated_family():
    s = _or_source({"/models": FakeResponse(200, OR_DISCOVERY_BODY)})
    meta = asyncio.run(s.model_meta())
    # only curated families land in the registered (static) meta
    assert set(meta) == {"gpt-5.5"}


def test_openrouter_reference_rates_follow_the_latest_refresh(monkeypatch):
    import sources.openrouter as openrouter
    from decimal import Decimal
    monkeypatch.setattr(openrouter, "_reference_rates", {})
    body = {"data": [
        {"id": "openai/gpt-5.5", "pricing": {"prompt": "0.000005", "completion": "0.00003"}},
        # a market twin of the curated family: the curated price wins
        {"id": "other/gpt-5.5", "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
        {"id": "deepseek/deepseek-v4.1-flash",
         "pricing": {"prompt": "0.0000001", "completion": "0.0000004"}},
        # one family, two prices: which one OpenRouter would serve is unknown
        {"id": "a/twin", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {"id": "b/twin", "pricing": {"prompt": "0.000003", "completion": "0.000004"}},
        {"id": "c/same", "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
        {"id": "d/same", "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
        {"id": "junk/sentinel", "pricing": {"prompt": "-1", "completion": "-1"}},
        {"id": "junk/", "pricing": {"prompt": "0.000001", "completion": "0.000001"}},
    ]}
    assert openrouter.reference_rates("gpt-5.5") is None
    s = _or_source({"/models": FakeResponse(200, body)})
    asyncio.run(s.pricing())
    assert openrouter.reference_rates("gpt-5.5") == (Decimal(5), Decimal(30))
    flash = (Decimal("0.1"), Decimal("0.4"))
    # AntSeed's spelling joins through the same canonical name as its trait join
    assert openrouter.reference_rates("deepseek-v4-1-flash") == flash
    assert openrouter.reference_rates("deepseek-v4.1-flash") == flash
    assert openrouter.reference_rates("deepseek/deepseek-v4.1-flash") == flash
    assert openrouter.reference_rates("same") == (Decimal(1), Decimal(1))
    for family in ("twin", "sentinel", "v4.1-flash", "deepseek-v4", "--", "", None):
        assert openrouter.reference_rates(family) is None, family
    # a failed refresh keeps the prices the router already holds
    s._client = FakeClient({"/models": FakeResponse(500, {})})
    with pytest.raises(RuntimeError):
        asyncio.run(s.pricing())
    assert openrouter.reference_rates("gpt-5.5") == (Decimal(5), Decimal(30))
    # the public keyless listing, which skips endpoint availability, never overrides it
    public = openrouter.OpenRouterSource(CATALOG, env_get=lambda _key: None, route_stats=lambda: {},
                                         client=FakeClient({"/models": FakeResponse(200, {"data": []})}),
                                         endpoint_details=False, reference_origin="public")
    asyncio.run(public.pricing())
    assert openrouter.reference_rates("gpt-5.5") == (Decimal(5), Decimal(30))
    assert openrouter.reference_origin() == "operator"


def test_openrouter_public_listing_publishes_reference_rates_without_an_operator(monkeypatch):
    import sources.openrouter as openrouter
    from decimal import Decimal
    monkeypatch.setattr(openrouter, "_reference_rates", {})
    listing = {"data": [{"id": "openai/gpt-5.5", "pricing": {"prompt": "0.000005", "completion": "0.00003"}}]}
    public = openrouter.OpenRouterSource(CATALOG, env_get=lambda _key: None, route_stats=lambda: {},
                                         client=FakeClient({"/models": FakeResponse(200, listing)}),
                                         endpoint_details=False, reference_origin="public")
    # a source without an origin publishes nothing
    silent = openrouter.OpenRouterSource(CATALOG, env_get=lambda _key: None, route_stats=lambda: {},
                                         client=FakeClient({"/models": FakeResponse(200, listing)}),
                                         endpoint_details=False, reference_origin=None)
    asyncio.run(silent.pricing())
    assert openrouter.reference_origin() is None
    assert openrouter.reference_rates("gpt-5.5") is None
    asyncio.run(public.pricing())
    assert openrouter.reference_origin() == "public"
    assert openrouter.reference_rates("gpt-5.5") == (Decimal(5), Decimal(30))
    # the operator source, once it refreshes, takes over from the public listing
    operator_listing = {"data": [
        {"id": "openai/gpt-5.5", "pricing": {"prompt": "0.000004", "completion": "0.00002"},
         "links": {"details": "/models/openai/gpt-5.5/endpoints"}},
        {"id": "lab/retired", "pricing": {"prompt": "0.000001", "completion": "0.000001"},
         "links": {"details": "/models/lab/retired/endpoints"}},
    ]}
    s = _or_source({
        "/models/openai/gpt-5.5/endpoints": FakeResponse(200, {"data": {"endpoints": [{"status": 0}]}}),
        "/models/lab/retired/endpoints": FakeResponse(200, {"data": {"endpoints": [{"status": 1}]}}),
        "/models": FakeResponse(200, operator_listing),
    })
    asyncio.run(s.pricing())
    assert openrouter.reference_origin() == "operator"
    assert openrouter.reference_rates("gpt-5.5") == (Decimal(4), Decimal(20))
    assert openrouter.reference_rates("retired") is None
    asyncio.run(public.pricing())
    assert openrouter.reference_rates("gpt-5.5") == (Decimal(4), Decimal(20))


def test_openrouter_discovery_rejects_negative_priced_models():
    # OpenRouter's "-1" = unpriced/variable sentinel parses to a negative price.
    # Admitting it would make the candidate win every cost-led policy (most
    # negative = "cheapest") and bill a NEGATIVE cost. Free ($0) models stay.
    body = {"data": [
        {"id": "z-ai/glm-5.2", "pricing": {"prompt": "0.0000004", "completion": "0.0000016"}},
        {"id": "free/free-model", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "junk/sentinel", "pricing": {"prompt": "-1", "completion": "-1"}},
        {"id": "junk/neg-out", "pricing": {"prompt": "0.000001", "completion": "-0.5"}},
    ]}
    s = _or_source({"/models": FakeResponse(200, body)})
    prices = asyncio.run(s.pricing())  # populates the snapshot + offers cache
    # discovery offers: negatives gone, the $0 free model kept
    assert {o["model_family"] for o in s.offers_sync("openrouter_market")} == \
        {"glm-5.2", "free-model"}
    # the curated price-enrichment list (pricing()) also drops negatives
    served = {p["served_model_id"] for p in prices}
    assert "junk/sentinel" not in served and "junk/neg-out" not in served
    assert {"z-ai/glm-5.2", "free/free-model"} <= served


def test_openrouter_discovery_drops_models_with_no_usable_endpoints():
    body = {"data": [
        {"id": "~anthropic/claude-fable-latest",
         "pricing": {"prompt": "0.00001", "completion": "0.00005"},
         "links": {"details": "/api/v1/models/~anthropic/claude-fable-latest/endpoints"}},
        {"id": "z-ai/glm-5.2",
         "pricing": {"prompt": "0.0000004", "completion": "0.0000016"},
         "links": {"details": "/api/v1/models/z-ai/glm-5.2/endpoints"}},
    ]}
    s = _or_source({
        "/models": FakeResponse(200, body),
        "/models/~anthropic/claude-fable-latest/endpoints": FakeResponse(200, {
            "data": {"endpoints": []},
        }),
        "/models/z-ai/glm-5.2/endpoints": FakeResponse(200, {
            "data": {"endpoints": [{"tag": "openrouter", "status": 0}]},
        }),
    })

    prices = asyncio.run(s.pricing())

    assert {o["wire_model_id"] for o in s.offers_sync("openrouter_market")} == {
        "z-ai/glm-5.2",
    }
    assert {p["served_model_id"] for p in prices} == {"z-ai/glm-5.2"}


def test_openrouter_endpoint_details_do_not_follow_foreign_origins():
    body = {"data": [{
        "id": "z-ai/glm-5.2",
        "pricing": {"prompt": "0.0000004", "completion": "0.0000016"},
        "links": {"details": "https://not-openrouter.example/models/z-ai/glm-5.2/endpoints"},
    }]}
    s = _or_source({"/models": FakeResponse(200, body)})

    prices = asyncio.run(s.pricing())

    assert [url for url, _headers in s._client.calls] == [
        "https://openrouter.ai/api/v1/models",
        "https://openrouter.ai/api/v1/models?output_modalities=decisions",
    ]
    assert {p["served_model_id"] for p in prices} == {"z-ai/glm-5.2"}


def test_openrouter_discovery_stamps_capability_flags_for_meets_req():
    # the core's meets_req filters on capabilities.supports_{tools,vision,...};
    # discovery must translate OpenRouter's supported_parameters into those flags
    # or the whole live long tail is unroutable for any tools/vision/json request.
    body = {"data": [
        {"id": "z-ai/glm-5.2", "context_length": 200000,
         "pricing": {"prompt": "0.0000004", "completion": "0.0000016"},
         "architecture": {"input_modalities": ["text", "image"]},
         "supported_parameters": ["tools", "tool_choice", "response_format", "seed"]},
        {"id": "plain/text-only",
         "pricing": {"prompt": "0.000001", "completion": "0.000002"},
         "supported_parameters": ["temperature"]},
    ]}
    s = _or_source({"/models": FakeResponse(200, body)})
    asyncio.run(s.pricing())
    offers = {o["model_family"]: o for o in s.offers_sync("openrouter_market")}
    caps = offers["glm-5.2"]["capabilities"]
    assert caps.get("supports_tools") is True
    assert caps.get("supports_json_mode") is True
    assert caps.get("supports_seed") is True
    assert caps.get("supports_vision") is True
    # a model that does not declare tools must NOT claim the capability
    assert "supports_tools" not in offers["text-only"]["capabilities"]


def test_openrouter_market_book_rows_carry_offer_capabilities():
    body = {"data": [
        {"id": "z-ai/glm-5.2", "pricing": {"prompt": "0.0000004", "completion": "0.0000016"},
         "architecture": {"input_modalities": ["text", "image"]}},
        {"id": "plain/text-only", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    ]}
    s = _or_source({"/models": FakeResponse(200, body)})
    asyncio.run(s.pricing())
    s.offers_sync("openrouter_market")
    rows = {r["model_family"]: r for r in s.market_book()["rows"]}
    assert rows["glm-5.2"]["capabilities"].get("supports_vision") is True
    assert not rows["text-only"]["capabilities"].get("supports_vision")


# ---- bedrock source --------------------------------------------------------

BEDROCK_PRICE_BODY = {
    "products": {
        "IN": {"attributes": {
            "servicename": "Claude Opus 4.8 (Amazon Bedrock Edition)",
            "usagetype": "USE1-MP:USE1_InputTokenCount-Units",
        }},
        "OUT": {"attributes": {
            "servicename": "Claude Opus 4.8 (Amazon Bedrock Edition)",
            "usagetype": "USE1-MP:USE1_OutputTokenCount-Units",
        }},
        # Should be ignored: not on-demand token pricing.
        "CACHE": {"attributes": {
            "servicename": "Claude Opus 4.8 (Amazon Bedrock Edition)",
            "usagetype": "USE1-MP:USE1_CacheReadInputTokenCount-Units",
        }},
    },
    "terms": {"OnDemand": {
        "IN": {"t": {"priceDimensions": {"d": {
            "description": "Price per 1 million input tokens Units",
            "pricePerUnit": {"USD": "5.0"},
        }}}},
        "OUT": {"t": {"priceDimensions": {"d": {
            "description": "Million Response Tokens Regional Units",
            "pricePerUnit": {"USD": "27.5"},
        }}}},
        "CACHE": {"t": {"priceDimensions": {"d": {
            "description": "Million Cache Read Input Tokens Regional Units",
            "pricePerUnit": {"USD": "0.5"},
        }}}},
    }},
}

BEDROCK_GENERAL_PRICE_BODY = {
    "products": {
        "QIN": {"attributes": {
            "model": "Qwen3 Coder Next",
            "provider": "Qwen",
            "inferenceType": "Input tokens",
            "usagetype": "USE1-qwen.qwen3-coder-next-mantle-input-tokens-standard",
        }},
        "QOUT": {"attributes": {
            "model": "Qwen3 Coder Next",
            "provider": "Qwen",
            "inferenceType": "Output tokens",
            "usagetype": "USE1-qwen.qwen3-coder-next-mantle-output-tokens-standard",
        }},
    },
    "terms": {"OnDemand": {
        "QIN": {"t": {"priceDimensions": {"d": {
            "description": "$0.0005 per 1K input tokens for Qwen3 Coder Next",
            "unit": "1K tokens",
            "pricePerUnit": {"USD": "0.0005"},
        }}}},
        "QOUT": {"t": {"priceDimensions": {"d": {
            "description": "$0.0012 per 1K output tokens for Qwen3 Coder Next",
            "unit": "1K tokens",
            "pricePerUnit": {"USD": "0.0012"},
        }}}},
    }},
}

EMPTY_PRICE_BODY = {"products": {}, "terms": {"OnDemand": {}}}


class FakeBedrockControlClient:
    def __init__(self, availability=None):
        self.model_summaries = [
            {
                "modelId": "anthropic.claude-opus-4-8",
                "modelName": "Claude Opus 4.8",
                "providerName": "Anthropic",
            },
            {
                "modelId": "qwen.qwen3-coder-next",
                "modelName": "Qwen3 Coder Next",
                "providerName": "Qwen",
            },
        ]
        self.availability = availability or {}
        self.profile_summaries = [{
            "inferenceProfileId": "us.anthropic.claude-opus-4-8",
            "status": "ACTIVE",
            "models": [{
                "modelArn": (
                    "arn:aws:bedrock:us-east-1::foundation-model/"
                    "anthropic.claude-opus-4-8"
                ),
            }],
        }]

    def list_foundation_models(self):
        return {"modelSummaries": self.model_summaries}

    def list_inference_profiles(self):
        return {"inferenceProfileSummaries": self.profile_summaries}

    def get_foundation_model_availability(self, modelId):
        return self.availability.get(modelId) or {
            "modelId": modelId,
            "agreementAvailability": {"status": "AVAILABLE"},
            "authorizationStatus": "AUTHORIZED",
            "entitlementAvailability": "AVAILABLE",
            "regionAvailability": "AVAILABLE",
        }


def _bedrock_price_routes(general=BEDROCK_GENERAL_PRICE_BODY,
                          service=EMPTY_PRICE_BODY,
                          foundation=BEDROCK_PRICE_BODY):
    routes = {}
    for offer, body in (
        ("AmazonBedrock", general),
        ("AmazonBedrockService", service),
        ("AmazonBedrockFoundationModels", foundation),
    ):
        routes[f"/{offer}/current/region_index.json"] = FakeResponse(200, {
            "regions": {"us-east-1": {"currentVersionUrl": f"/prices/{offer}/us-east-1.json"}},
        })
        routes[f"/prices/{offer}/us-east-1.json"] = FakeResponse(200, body)
    return routes


def test_bedrock_source_builds_marketplace_offers_from_models_and_prices():
    from sources.bedrock import BedrockSource

    catalog = {
        "providers": {
            "bedrock_market": {
                "source": "bedrock",
                "discovery": "marketplace",
                "discovery_id": "bedrock_market",
                "api_kind": "bedrock",
            },
        },
        "models": {
            "claude-opus-4-8": {
                "static_quality_hint": 0.93,
                "capabilities": {"context": 200000, "supports_tools": True},
                "served_by": [],
            },
            "qwen3-coder-next": {
                "static_quality_hint": 0.88,
                "capabilities": {"context": 262000, "supports_tools": True},
                "served_by": [],
            },
        },
    }
    source = BedrockSource(
        catalog,
        env_get={"BEDROCK_REGION": "us-east-1"}.get,
        client=FakeClient(_bedrock_price_routes()),
        bedrock_client=FakeBedrockControlClient(),
        pricing_base="https://pricing.test",
    )

    prices = asyncio.run(source.pricing())
    offers = source.offers_sync("bedrock_market")

    by_family = {p["model_family"]: p for p in prices}
    assert by_family["claude-opus-4-8"] == {
        "provider_id": "bedrock_market",
        "served_model_id": "us.anthropic.claude-opus-4-8",
        "model_family": "claude-opus-4-8",
        "price_in_usd_per_mtok": 5.0,
        "price_out_usd_per_mtok": 27.5,
    }
    assert by_family["qwen3-coder-next"] == {
        "provider_id": "bedrock_market",
        "served_model_id": "qwen.qwen3-coder-next",
        "model_family": "qwen3-coder-next",
        "price_in_usd_per_mtok": 0.5,
        "price_out_usd_per_mtok": 1.2,
    }
    offer_by_family = {o["model_family"]: o for o in offers}
    assert offer_by_family["claude-opus-4-8"]["wire_model_id"] == \
        "us.anthropic.claude-opus-4-8"
    assert offer_by_family["qwen3-coder-next"]["wire_model_id"] == \
        "qwen.qwen3-coder-next"


def test_bedrock_source_keeps_previous_offers_when_price_refresh_fails():
    from sources.bedrock import BedrockSource

    catalog = {
        "providers": {
            "bedrock_market": {
                "source": "bedrock",
                "discovery": "marketplace",
                "api_kind": "bedrock",
            },
        },
        "models": {
            "claude-opus-4-8": {
                "capabilities": {"context": 200000},
                "served_by": [],
            },
        },
    }
    client = FakeClient(_bedrock_price_routes(general=EMPTY_PRICE_BODY))
    source = BedrockSource(
        catalog,
        env_get={"BEDROCK_REGION": "us-east-1"}.get,
        client=client,
        bedrock_client=FakeBedrockControlClient(),
        pricing_base="https://pricing.test",
    )
    asyncio.run(source.pricing())
    previous = source.offers_sync("bedrock_market")
    assert previous

    client.routes["/prices/AmazonBedrockFoundationModels/us-east-1.json"] = \
        FakeResponse(500, {})

    with pytest.raises(RuntimeError):
        asyncio.run(source.pricing())
    assert source.offers_sync("bedrock_market") == previous


def test_bedrock_source_filters_unavailable_account_models():
    from sources.bedrock import BedrockSource

    catalog = {
        "providers": {"bedrock_market": {
            "source": "bedrock",
            "discovery": "marketplace",
            "api_kind": "bedrock",
        }},
        "models": {
            "claude-opus-4-8": {
                "static_quality_hint": 0.93,
                "capabilities": {"context": 200000},
                "served_by": [],
            },
            "qwen3-coder-next": {
                "static_quality_hint": 0.88,
                "capabilities": {"context": 262000},
                "served_by": [],
            },
        },
    }
    source = BedrockSource(
        catalog,
        env_get={"BEDROCK_REGION": "us-east-1"}.get,
        client=FakeClient(_bedrock_price_routes()),
        bedrock_client=FakeBedrockControlClient(availability={
            "anthropic.claude-opus-4-8": {
                "modelId": "anthropic.claude-opus-4-8",
                "agreementAvailability": {"status": "NOT_AVAILABLE"},
                "authorizationStatus": "AUTHORIZED",
                "entitlementAvailability": "AVAILABLE",
                "regionAvailability": "AVAILABLE",
            },
        }),
        pricing_base="https://pricing.test",
    )

    prices = asyncio.run(source.pricing())
    families = {p["model_family"] for p in prices}

    assert "claude-opus-4-8" not in families
    assert "qwen3-coder-next" in families


def test_pushed_price_lands_in_dump_state():
    from llm_router_host import LLMRouterHost
    host = LLMRouterHost(
        router_path=ROOT / "core" / "router.lua",
        config_path=ROOT / "core" / "config.example.lua",
        metrics_path=ROOT / "core" / "metrics.example.lua",
        now_ms=lambda: 1_000_000,
    )
    host.init()
    cat = host.catalog()
    provider, family = next((s["provider"], f) for f, m in cat["models"].items()
                            for s in m["served_by"])
    pushed = src.push_prices(host, cat, [{
        "provider_id": provider, "served_model_id": family,
        "model_family": family,
        "price_in_usd_per_mtok": 123.0, "price_out_usd_per_mtok": 456.0,
    }])
    assert pushed == 1
    ema = host.dump_state()["ema_metrics"][f"{provider}|{family}"]
    assert ema["price_in"] == 123.0 and ema["price_out"] == 456.0
    auth_env = (cat["providers"].get(provider) or {}).get("auth_env")
    if auth_env:
        host.set_env(auth_env, "sk-test")
    ranked, _ = host.rank({"prompt": "x", "profile": "default"})
    assert ranked  # ranking still functions on the updated store


def test_attach_sources_starts_and_stops_refresh_tasks(monkeypatch):
    """serve.attach_sources must wire the refresh loop into the app lifespan
    on the FastAPI/Starlette version actually installed (regression: the
    first deploy used the removed add_event_handler API)."""
    import time as _time
    from fastapi.testclient import TestClient
    from llm_router_host import LLMRouterHost
    import serve
    from shim import create_app

    host = LLMRouterHost(
        router_path=ROOT / "core" / "router.lua",
        config_path=ROOT / "core" / "config.example.lua",
        metrics_path=ROOT / "core" / "metrics.example.lua",
        now_ms=lambda: 1_000_000,
    )
    host.init()
    app = create_app(host, default_profile="default")

    src.SOURCE_STATE.clear()
    fake = FakeSource(prices=[], balances={"openrouter": {
        "kind": "credits_usd", "value": 1.0, "detail": {}, "fetched_at": 1}})
    monkeypatch.setattr(providers, "build_source_registry", lambda catalog, env_get=None: [fake])

    serve.attach_sources(app, host)
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200  # lifespan ran, app serves
        deadline = _time.time() + 3
        while _time.time() < deadline and "fake" not in src.SOURCE_STATE:
            _time.sleep(0.05)
        assert src.SOURCE_STATE["fake"]["last_ok"] is not None
    src.SOURCE_STATE.clear()


def test_attach_sources_can_disable_singleton_work_and_closes_clients(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import serve
    import wallet_keeper

    class Host:
        def catalog(self):
            return {"providers": {}, "models": {}}

        def update_metrics(self, *_args, **_kwargs):
            pass

    class Closeable:
        closed = False

        async def aclose(self):
            self.closed = True

    closeable = Closeable()
    monkeypatch.setenv("RUN_SOURCE_REFRESHERS", "0")
    monkeypatch.setenv("RUN_WALLET_KEEPER", "0")
    monkeypatch.setattr(
        src, "start_refresh_tasks",
        lambda *_args, **_kwargs: pytest.fail("refreshers must stay disabled"))
    monkeypatch.setattr(
        wallet_keeper, "start",
        lambda *_args, **_kwargs: pytest.fail("keeper must stay disabled"))

    app = FastAPI()
    serve.attach_sources(app, Host(), catalog={"providers": {}, "models": {}},
                         registry=[], closeables=[closeable])
    with TestClient(app) as client:
        assert client.get("/not-found").status_code == 404
    assert closeable.closed is True


class CreditsSource:
    name = "credits"
    provider_ids = ["antseed"]
    poll_interval_s = 300

    def __init__(self, *values):
        self.values = list(values)

    def credits(self):
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return {"antseed": {"kind": "deposits_usdc", "value": value, "detail": {}, "fetched_at": 1}}


def test_credits_refresh_publishes_credits_and_never_raises():
    from decimal import Decimal
    host = FakeHost()
    source = CreditsSource(RuntimeError("store down"), Decimal("6.89"))
    asyncio.run(src.refresh_credits_once(host, source))
    assert host.pushed == []
    asyncio.run(src.refresh_credits_once(host, source))
    assert host.pushed == [("__credits", "antseed", {"free_credits_remaining_usd": 6.89})]
    # only sources that publish credits get a loop
    assert src.start_credits_refresh(host, [FakeSource()]) == []


@pytest.mark.parametrize(("env", "credits_loop", "full_refresh"), [
    ({"RUN_SOURCE_REFRESHERS": "0"}, True, False),
    ({"RUN_SOURCE_REFRESHERS": "0", "RUN_CREDITS_REFRESHER": "0"}, False, False),
    # the full refreshers publish credits themselves
    ({"RUN_SOURCE_REFRESHERS": "1"}, False, True),
])
def test_attach_sources_refreshes_credits_without_the_full_refreshers(monkeypatch, env, credits_loop, full_refresh):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import serve

    host = FakeHost()
    host.catalog = lambda: {"providers": {}, "models": {}}
    monkeypatch.delenv("RUN_CREDITS_REFRESHER", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("RUN_WALLET_KEEPER", "0")
    monkeypatch.setattr(src, "CREDITS_REFRESH_S", 0.01)
    started = []
    monkeypatch.setattr(src, "start_refresh_tasks", lambda *_a: started.append("full") or [])
    source = CreditsSource(*[5.0] * 1000)
    app = FastAPI()
    serve.attach_sources(app, host, catalog={"providers": {}, "models": {}}, registry=[source])
    with TestClient(app):
        deadline = time.time() + 3
        while credits_loop and time.time() < deadline and len(source.values) > 997:
            time.sleep(0.01)
    assert (len(source.values) <= 997) is credits_loop, "a loop refreshes repeatedly"
    assert (started == ["full"]) is full_refresh
    # stopped with the app
    left = len(source.values)
    time.sleep(0.05)
    assert len(source.values) == left


# ---- adapter error_map ------------------------------------------------------

def test_error_map_overrides_status_classification():
    from llm_router_host import _parse_openai_response

    class Resp:
        status_code = 502
        text = ""
        def json(self):
            return {"error": "Pinned peer 1d90f467 is outside your buyer routing policy."}

    plain = _parse_openai_response(Resp(), 10)
    assert plain["error_kind"] == "server_error"          # status fallback

    mapped = _parse_openai_response(Resp(), 10, error_map={
        "outside your buyer routing policy": "model_unavailable",
    })
    assert mapped["error_kind"] == "model_unavailable"     # substring map wins


def test_parse_surfaces_real_upstream_message_from_openrouter_envelope():
    # OpenRouter relays an upstream failure as a generic "Provider returned
    # error" envelope, stashing the real reason in metadata.raw. The adapter
    # must surface THAT reason (so the caller learns max_tokens was too small),
    # and classify on it — a max_output_tokens floor is a bad_request that falls
    # through, never a context_overflow that aborts.
    from llm_router_host import _parse_openai_response

    upstream = ('{"error": {"message": "Invalid \'max_output_tokens\': integer '
                'below minimum value. Expected a value >= 16, but got 4 '
                'instead.", "type": "invalid_request_error", "param": '
                '"max_output_tokens", "code": "integer_below_min_value"}}')

    class Resp:
        status_code = 400
        text = ""
        def json(self):
            return {"error": {"message": "Provider returned error", "code": 400,
                              "metadata": {"raw": upstream, "provider_name": "Azure"}}}

    r = _parse_openai_response(Resp(), 10)
    assert "max_output_tokens" in r["error_message"]        # real reason surfaced
    assert "Provider returned error" not in r["error_message"]  # not the envelope
    assert r["error_kind"] == "bad_request"                 # falls through, not abort


# ---- antseed source ---------------------------------------------------------

ANTSEED_CATALOG = {
    "providers": {
        "antseed_free": {
            "discovery": "marketplace", "discovery_id": "antseed_free",
            "base_url": "http://localhost:8377/v1",
            "market_price_cap": {"input": 0, "output": 0},
            "service_aliases": {"qwen3-235b-instruct": "qwen3-235b-a22b"},
        },
        "antseed_cheap": {
            "discovery": "marketplace", "discovery_id": "antseed_cheap",
            "base_url": "http://localhost:8379/v1",
            "market_price_cap": {"input": 2, "output": 10},
            "service_aliases": {"qwen3-235b-instruct": "qwen3-235b-a22b"},
        },
    },
    "models": {
        "qwen3-235b-a22b": {"static_quality_hint": 0.90,
                             "capabilities": {"context": 262000}, "served_by": []},
        "claude-sonnet-4-6": {"static_quality_hint": 0.88,
                               "capabilities": {"context": 200000}, "served_by": []},
    },
}


def _antseed_source(tmp_path, market_body=None, pins=None, observed_at=None,
                    available="25.0"):
    import json as _json
    from conftest import require_host_store, seed_peer_offers, seed_buyer_status
    from sources.antseed import AntSeedSource
    if market_body is None:
        market_body = (Path(__file__).parent / "fixtures" / "antseed_market.json").read_text()
    market = market_body if isinstance(market_body, dict) else _json.loads(market_body)
    # the market book + buyer status both live in the host store now (peer_offers
    # / buyer_status); seed them as the sidecar would. No status files.
    require_host_store()
    seed_peer_offers(market.get("peers") or [], observed_at)
    # each buyer proxy is a session pinned to ONE peer; offers are restricted
    # to that peer (live finding: an unpinned buyer errors "no_peer_pinned")
    default_pins = {"antseed_free": "1d90f467689d499dc435e5744b4613c3203eb0aa",
                    "antseed_cheap": "1d90f467689d499dc435e5744b4613c3203eb0aa"}
    for pid, peer in (pins if pins is not None else default_pins).items():
        # FUNDED by default: offers_sync now suppresses a buyer whose escrow
        # cannot cover one channel reserve (antseed.min_available_usdc), and
        # these tests are about offer admission, not funding. The funding gate
        # has its own tests below.
        seed_buyer_status(pid, pinned_peer_id=peer,
                          deposits_available=available,
                          deposits_reserved="0.0", wallet_address="0x0")
    return AntSeedSource(ANTSEED_CATALOG)


def test_antseed_offers_gate_caps_aliases_and_min_price(tmp_path):
    s = _antseed_source(tmp_path)

    free = s.offers_sync("antseed_free")
    assert len(free) == 1, "only the $0 service fits the 0/0 cap"
    offer = free[0]
    assert offer["model_family"] == "qwen3-235b-a22b"      # alias-mapped
    assert offer["wire_model_id"] == "qwen3-235b-instruct" # wire name preserved
    assert offer["quality_hint"] == 0.90                   # curated, injected
    assert offer["seller_endpoint"] == "http://localhost:8377/v1"
    assert offer["price_in_usd_per_mtok"] == 0
    assert offer["peer_id"], "offer carries the peer to pin per request"

    cheap = s.offers_sync("antseed_cheap")
    fams = {o["model_family"]: o for o in cheap}
    # offers come only from the pinned peer (1d90f467...): sonnet at its
    # 0.5/2.5 price (NOT peer 0329's 0.6/3); chainscout over cap -> dropped
    assert set(fams) == {"qwen3-235b-a22b", "claude-sonnet-4-6"}
    assert fams["claude-sonnet-4-6"]["price_in_usd_per_mtok"] == 0.5
    assert fams["claude-sonnet-4-6"]["price_out_usd_per_mtok"] == 2.5


def test_antseed_offers_restricted_to_pinned_peer(tmp_path):
    s = _antseed_source(tmp_path, pins={
        "antseed_free": "0329c5d3920e301740f78d6e17b8d1a11cca9b2c",  # sells nothing free
        "antseed_cheap": "0329c5d3920e301740f78d6e17b8d1a11cca9b2c",
    })
    assert s.offers_sync("antseed_free") == []      # peer 0329 has no $0 services
    cheap = {o["model_family"]: o for o in s.offers_sync("antseed_cheap")}
    # peer 0329's sonnet price, not the cheaper one on the other peer
    assert cheap["claude-sonnet-4-6"]["price_in_usd_per_mtok"] == 0.6


def test_antseed_unpinned_buyer_uses_all_peers(tmp_path):
    # no status file yet (dump lag) -> fall back to the whole market
    s = _antseed_source(tmp_path, pins={})
    fams = {o["model_family"] for o in s.offers_sync("antseed_cheap")}
    assert "claude-sonnet-4-6" in fams


def test_antseed_pricing_rows_match_offers(tmp_path):
    s = _antseed_source(tmp_path)
    prices = asyncio.run(s.pricing())
    rows = {(p["provider_id"], p["model_family"]) for p in prices}
    assert ("antseed_free", "qwen3-235b-a22b") in rows
    assert ("antseed_cheap", "claude-sonnet-4-6") in rows


def test_canon_service_folds_separators_but_never_removes_them():
    from sources.antseed import canon_service
    # every run of non-alphanumerics -> a single dash; case folded
    assert canon_service("opus-4.8") == "opus-4-8"
    assert canon_service("Anthropic/Claude_Opus-4.8") == "anthropic-claude-opus-4-8"
    assert canon_service("OpenAI-GPT-OSS-120B") == "openai-gpt-oss-120b"
    # separators are FOLDED, not REMOVED: a digit-run difference survives, so
    # `gpt55` can never become `gpt-5.5`
    assert canon_service("gpt-5.5") == "gpt-5-5"
    assert canon_service("gpt55") == "gpt55"
    # and it no longer strips vendors — that is what used to file a curated
    # family under a vendor-free residue any other vendor could reach
    assert canon_service("claude-opus-4-8") == "claude-opus-4-8"
    assert canon_service("deepseek-v4-pro") == "deepseek-v4-pro"


# The four cross-vendor mis-binds observed against the live catalog: each wire
# name reached a curated family belonging to a DIFFERENT vendor, because the
# family was indexed under its vendor-stripped residue. Silent wrong-model
# routing — the peer's own vendor token must veto the match.
CROSS_VENDOR_MISBINDS = [
    ("x-ai-v4-pro", "deepseek-v4-pro"),
    ("openai-fable-5", "claude-fable-5"),
    ("google-sonnet-4-6", "claude-sonnet-4-6"),
    ("meta-opus-4-8", "claude-opus-4-8"),
]


@pytest.mark.parametrize("wire,used_to_bind", CROSS_VENDOR_MISBINDS)
def test_family_for_refuses_cross_vendor_wire_name(wire, used_to_bind):
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
        "models": {fam: {"served_by": [], "capabilities": {}}
                   for _w, fam in CROSS_VENDOR_MISBINDS},
    }
    s = AntSeedSource(cat)
    assert used_to_bind in cat["models"], "the family it wrongly reached is curated"
    assert s._family_for(cat["providers"]["antseed"], wire) is None


# ---- the SHIPPED catalog, probed name by name --------------------------------
#
# The four cases above were refused only because the family they reached happens
# to be named with a vendor token. Most curated families are not: `glm-5.1`,
# `qwen3-coder`, `gemma-3-27b`. For those the vendor check had nothing to compare
# and waved the claim through, so the cross-vendor hole stayed open one layer
# down. It is now closed by the RULE (an unknown family vendor refuses every
# vendor claim) plus the `vendor` annotations that re-open the true spellings —
# and an annotation quietly deleted is exactly how this regresses, so these run
# against config.live.lua itself, not a hand-built stand-in.
LIVE_CROSS_VENDOR_MISBINDS = [
    ("x-ai-glm-5.1", "glm-5.1"),                  # GLM is z-ai's, not x-ai's
    ("claude-glm-5.1", "glm-5.1"),
    ("deepseek-llama-3.3-70b", "llama-3.3-70b"),  # the naming shape of a REAL
                                                  # distill: different weights
    ("openai-qwen3-coder", "qwen3-coder"),
    ("meta-mistral-large", "mistral-large"),
    ("openai-gemma-3-27b", "gemma-3-27b"),
]

# What the annotations exist to KEEP reachable: a peer naming the family's TRUE
# vendor still binds. These mirror the OpenRouter slugs in each family's own
# `served_by`, i.e. the spellings peers actually resell under.
LIVE_SAME_VENDOR_BINDS = [
    ("z-ai-glm-5.1", "glm-5.1"),
    ("google-gemma-3-27b", "gemma-3-27b"),
    ("openai-gpt-5.5", "gpt-5.5"),
    ("openai-gpt-oss-120b", "gpt-oss-120b"),
    ("qwen-qwen3-coder", "qwen3-coder"),
    ("mistralai-mistral-large", "mistral-large"),
    ("moonshot-kimi-k2.6", "kimi-k2.6"),
    # vendor read off the family's OWN name — no annotation needed
    ("minimax-minimax-m2.7", "minimax-m2.7"),
    ("deepseek-deepseek-v4-pro", "deepseek-v4-pro"),
    # the two forms that must never break: same vendor spelled two ways, and a
    # wire name making no vendor claim at all
    ("anthropic-claude-sonnet-4.6", "claude-sonnet-4-6"),
    ("opus-4.8", "claude-opus-4-8"),
]


@pytest.fixture(scope="module")
def live_catalog_antseed():
    """An AntSeedSource over the catalog the router actually ships."""
    from llm_router_host import LLMRouterHost
    from sources.antseed import AntSeedSource
    host = LLMRouterHost(router_path=ROOT / "core" / "router.lua",
                         config_path=ROOT / "config.live.lua",
                         metrics_path=ROOT / "metrics.live.lua", now_ms=lambda: 1)
    cat = host.catalog()
    cfg = {"discovery": "marketplace", "discovery_id": "antseed_probe"}
    cat["providers"]["antseed_probe"] = cfg
    return AntSeedSource(cat), cfg


@pytest.mark.parametrize("wire,used_to_bind", LIVE_CROSS_VENDOR_MISBINDS)
def test_live_catalog_refuses_a_foreign_vendor_claim(live_catalog_antseed, wire,
                                                     used_to_bind):
    s, cfg = live_catalog_antseed
    assert used_to_bind in s._models, "the family it wrongly reached is curated"
    assert s._family_for(cfg, wire) is None


@pytest.mark.parametrize("wire,family", LIVE_SAME_VENDOR_BINDS)
def test_live_catalog_keeps_the_true_vendor_spelling(live_catalog_antseed, wire,
                                                     family):
    s, cfg = live_catalog_antseed
    assert s._family_for(cfg, wire) == family


# M-2: `sources/antseed.py` special-cased a DIGIT-leading residue with the
# rationale "a bare version number names no model" — which is equally true of the
# `v`/`m`-leading ones it let through. `v4-pro` is the identical residue from the
# production incident, reachable again the moment the wire name claims no vendor
# (nothing then contradicts it). Generalized to the rule the comment states.
@pytest.mark.parametrize("wire", ["v4-pro", "v3.2", "m2.7", "v4-flash",
                                  "3-1-pro-preview"])
def test_bare_version_residue_never_binds(live_catalog_antseed, wire):
    s, cfg = live_catalog_antseed
    assert s._family_for(cfg, wire) is None


# The other half of the same rule: a residue leading with a real NAME word is
# still a name, and still binds. Losing these would trade one silent mis-route
# for a silent loss of every bare Anthropic spelling peers sell.
@pytest.mark.parametrize("wire,family", [
    ("opus-4.8", "claude-opus-4-8"), ("opus-4.7", "claude-opus-4-7"),
    ("sonnet-4.6", "claude-sonnet-4-6"), ("haiku-4.5", "claude-haiku-4-5"),
    ("fable-5", "claude-fable-5"),
])
def test_named_residue_still_binds(live_catalog_antseed, wire, family):
    s, cfg = live_catalog_antseed
    assert s._family_for(cfg, wire) == family


def test_vendor_annotation_is_what_reopens_a_vendor_prefixed_spelling():
    """The hybrid rule, both halves. Unannotated, `glm-5.1`'s vendor is UNKNOWN
    and every vendor claim is refused — safe by default, and the offer stays
    routable under its raw wire name. Annotated, the ONE true vendor binds and
    every other is still refused."""
    from sources.antseed import AntSeedSource
    providers = {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}}
    cfg = providers["antseed"]

    bare = AntSeedSource({"providers": providers,
                          "models": {"glm-5.1": {"served_by": []}}})
    assert bare._family_for(cfg, "glm-5.1") == "glm-5.1"      # no claim, no problem
    assert bare._family_for(cfg, "z-ai-glm-5.1") is None      # unknown -> refuse
    assert bare._family_for(cfg, "x-ai-glm-5.1") is None

    annotated = AntSeedSource({"providers": providers,
                               "models": {"glm-5.1": {"served_by": [],
                                                      "vendor": "z-ai"}}})
    assert annotated._family_for(cfg, "z-ai-glm-5.1") == "glm-5.1"
    assert annotated._family_for(cfg, "x-ai-glm-5.1") is None
    assert annotated._family_for(cfg, "claude-glm-5.1") is None


def test_vendor_annotation_accepts_a_wire_token_or_its_canonical_id():
    # `mistralai` (what a peer spells) and `mistral` (the id it resolves to) name
    # one vendor; an operator should not have to know which is which.
    from sources.antseed import AntSeedSource
    providers = {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}}
    cfg = providers["antseed"]
    for spelling in ("mistralai", "mistral"):
        s = AntSeedSource({"providers": providers,
                           "models": {"mistral-large": {"served_by": [],
                                                        "vendor": spelling}}})
        assert s._family_for(cfg, "mistralai-mistral-large") == "mistral-large"
        assert s._family_for(cfg, "meta-mistral-large") is None


def test_unrecognised_vendor_annotation_is_loud_and_inert(caplog):
    # A peer can only ever claim one of the tokens this module knows, so an
    # annotation outside that set can never match — it is a typo that silently
    # leaves the family refusing every vendor-prefixed name. Fails SAFE, but an
    # operator has to be able to see it.
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
        "models": {"glm-5.1": {"served_by": [], "vendor": "zed-ai"}},
    }
    with caplog.at_level("WARNING", logger="unhardcoded.sources.antseed"):
        stats = AntSeedSource(cat).snapshot_stats()
    assert stats["vendor_unknown"] == ["glm-5.1=zed-ai"]
    assert "NO effect" in caplog.text


def test_family_for_binds_double_prefixed_wire_name():
    # The form the old docstring CLAIMED to bridge and did not: stripping one
    # vendor off the wire name left `claude-opus-4-8`, but the index key was the
    # doubly-stripped `opus-4-8`. Now the index keeps the family's own name, so a
    # single strip lands exactly.
    from sources.antseed import AntSeedSource
    s = AntSeedSource(ANTSEED_CATALOG)
    cfg = ANTSEED_CATALOG["providers"]["antseed_cheap"]
    assert s._family_for(cfg, "anthropic-claude-sonnet-4.6") == "claude-sonnet-4-6"
    assert s._family_for(cfg, "anthropic/claude-sonnet-4.6") == "claude-sonnet-4-6"


def test_family_for_canonicalizes_vendor_prefix_and_separators():
    # A2: a peer naming a curated model with a bare/dotted form folds into the
    # curated family instead of being exposed under its raw wire name.
    from sources.antseed import AntSeedSource
    s = AntSeedSource(ANTSEED_CATALOG)
    cfg = ANTSEED_CATALOG["providers"]["antseed_cheap"]
    assert s._family_for(cfg, "sonnet-4.6") == "claude-sonnet-4-6"        # bare + dotted
    assert s._family_for(cfg, "claude-sonnet-4-6") == "claude-sonnet-4-6"  # exact
    assert s._family_for(cfg, "Claude_Sonnet-4.6") == "claude-sonnet-4-6"  # any separator
    assert s._family_for(cfg, "anthropic-sonnet-4-6") == "claude-sonnet-4-6"  # same vendor
    assert s._family_for(cfg, "qwen3-235b-instruct") == "qwen3-235b-a22b"  # static alias wins
    assert s._family_for(cfg, "some-unknown-model") is None


def test_family_for_drops_ambiguous_residue():
    # Two curated families whose vendor-stripped residues collide must NOT
    # auto-match a bare wire name (it would risk routing to the wrong model);
    # each family's own full name still resolves exactly.
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed_cheap": {"discovery": "marketplace",
                                        "discovery_id": "antseed_cheap"}},
        "models": {"claude-opus-4-8": {"served_by": []},
                   "anthropic-opus-4-8": {"served_by": []}},  # both -> "opus-4-8"
    }
    s = AntSeedSource(cat)
    cfg = cat["providers"]["antseed_cheap"]
    assert s._family_for(cfg, "opus-4.8") is None                      # ambiguous -> raw
    assert s._family_for(cfg, "claude-opus-4-8") == "claude-opus-4-8"  # exact still ok
    # and the drop is LOUD: a catalog that silently unbinds a working family is
    # exactly what this has to surface
    assert s.snapshot_stats()["ambiguous"] == ["opus-4-8"]


def test_ambiguous_family_index_is_logged(caplog):
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
        "models": {"claude-opus-4-8": {"served_by": []},
                   "anthropic-opus-4-8": {"served_by": []}},
    }
    with caplog.at_level("WARNING", logger="unhardcoded.sources.antseed"):
        AntSeedSource(cat).snapshot_stats()
    warned = [r for r in caplog.records
              if "opus-4-8" in r.getMessage() and "UNBOUND" in r.getMessage()]
    assert warned
    # and it is THAT logger's record. Naming a logger that does not exist still
    # passes by propagation to root, so the level filter this test thinks it is
    # applying would silently not be the one under test.
    assert warned[0].name == "unhardcoded.sources.antseed"


def test_gpt55_never_merges_with_gpt_5_5():
    # A removed separator would make these one model. They are two.
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
        "models": {"gpt-5.5": {"served_by": [], "capabilities": {}}},
    }
    s = AntSeedSource(cat)
    cfg = cat["providers"]["antseed"]
    assert s._family_for(cfg, "gpt-5.5") == "gpt-5.5"
    assert s._family_for(cfg, "gpt_5_5") == "gpt-5.5"
    assert s._family_for(cfg, "gpt55") is None
    assert s._family_for(cfg, "gpt-55") is None


# Serving-MODE markers: same weights, different serving switch. Each earns its own
# `<family>@<variant>` family — merging into the base would silently land an
# existing family_eq("glm-5.1") policy on a different product.
VARIANT_CASES = [
    ("glm-5.1:web", "glm-5.1@web", "web"),
    ("glm-5.1@web", "glm-5.1@web", "web"),
    ("e2ee-glm-5.1", "glm-5.1@e2ee", "e2ee"),
    ("glm-5.1-thinking", "glm-5.1@thinking", "thinking"),
    ("glm-5.1-non-thinking", "glm-5.1@non-thinking", "non-thinking"),
    ("claude-opus-4-8-fast", "claude-opus-4-8@fast", "fast"),
    # a variant of a spelling that itself needs canonicalizing still lands
    ("opus-4.8-fast", "claude-opus-4-8@fast", "fast"),
    ("e2ee-anthropic/claude-opus-4.8", "claude-opus-4-8@e2ee", "e2ee"),
]


@pytest.fixture
def variant_source():
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
        "models": {
            "glm-5.1": {"served_by": [], "capabilities": {"context": 200000},
                        "static_quality_hint": 0.84},
            "claude-opus-4-8": {"served_by": [], "capabilities": {"context": 200000},
                                "static_quality_hint": 0.93},
            "gemma-3-27b": {"served_by": [], "capabilities": {"context": 96000}},
        },
    }
    return AntSeedSource(cat), cat["providers"]["antseed"]


@pytest.mark.parametrize("wire,family,variant", VARIANT_CASES)
def test_variant_gets_its_own_family_anchored_to_the_base(variant_source, wire,
                                                          family, variant):
    s, cfg = variant_source
    assert s._bind(cfg, wire) == {"family": family,
                                  "base_family": family.split("@")[0],
                                  "variant": variant}


# NEVER variant-stripped: `-uncensored` and `-it` are different WEIGHTS (a fold
# would be a correctness AND a safety bug, and prod policies name `...-it` with the
# suffix); `-p` has no known meaning and a one-letter rule would eat real segments.
@pytest.mark.parametrize("wire", ["glm-5.1-uncensored", "gemma-3-27b-it",
                                  "glm-5.1-p", "glm-5.1-instruct"])
def test_never_folded_suffix_stays_its_own_family(variant_source, wire):
    s, cfg = variant_source
    assert s._bind(cfg, wire) is None, "must stay exposed under its raw wire name"


def test_stacked_variant_markers_stay_raw(variant_source):
    """L-7: at most ONE marker comes off, suffix first — so the base of
    `e2ee-glm-5.1:web` is `e2ee-glm-5.1`, which is not curated, and the offer
    keeps its raw wire name. The docstring used to say it "keeps the outer one",
    which reads as a bind that does not happen."""
    from sources.antseed import _split_variant
    s, cfg = variant_source
    assert _split_variant("e2ee-glm-5.1:web") == ("e2ee-glm-5.1", "web")
    assert s._bind(cfg, "e2ee-glm-5.1:web") is None


def test_variant_inherits_capabilities_but_never_the_quality_hint(variant_source):
    """M-1: `-fast` is asserted to be a serving-mode switch on the same weights;
    in marketplace practice it routinely means quantized or distilled. Context is
    architecture and is inherited (withholding it would drop the variant from
    every min_context request for no gain); the quality hint is a claim about
    WEIGHTS and is not, or any peer could clear min_quality by spelling a suffix."""
    s, cfg = variant_source
    variant = s._bind(cfg, "glm-5.1-fast")
    meta = s._model_meta({**variant, "service": "glm-5.1-fast"})
    assert meta["capabilities"]["context"] == 200000
    assert meta["quality_hint"] is None
    # the base family itself is untouched — it earned its number
    plain = s._bind(cfg, "glm-5.1")
    assert s._model_meta({**plain, "service": "glm-5.1"})["quality_hint"] == 0.84


def test_variant_of_an_uncurated_base_stays_raw(variant_source):
    # `@variant` families are anchored to a CURATED base (that is what they inherit
    # capabilities from). A variant of something uncurated is left raw, as before.
    s, cfg = variant_source
    assert s._bind(cfg, "e2ee-some-unknown-model") is None


def test_letter_digit_boundary_is_left_to_an_alias(variant_source):
    # `gemma4-31b` vs `gemma-4-31b` is a letter/digit boundary the canonicalizer
    # deliberately does not bridge — guessing there is how `gpt55` would become
    # `gpt-5.5`. The operator's service_aliases is the sanctioned bridge.
    from sources.antseed import AntSeedSource
    cat = {
        "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed",
                                  "service_aliases": {"gemma4-31b-it": "gemma-4-31b-it"}}},
        "models": {"gemma-4-31b-it": {"served_by": [], "capabilities": {}}},
    }
    s = AntSeedSource(cat)
    cfg = cat["providers"]["antseed"]
    assert s._family_for(cfg, "gemma4-31b-it") == "gemma-4-31b-it"     # alias bridges it
    assert s._family_for(cfg, "gemma4-31b") is None                    # nothing guesses
    # and the alias reaches through a variant marker too
    assert s._family_for(cfg, "gemma4-31b-it-fast") == "gemma-4-31b-it@fast"


def test_antseed_drops_offer_when_cached_input_exceeds_input(tmp_path):
    # The buyer's @antseed/router-local rejects an offer whose cached-input price
    # exceeds its input price (cachedInput must be <= input) as malformed — the
    # proxy answers 502 "…outside your buyer routing policy". The router must not
    # advertise such a peer-service: it would pin a candidate the buyer refuses to
    # route to (and, for a single-seller family, make the family unavailable).
    # This is the exact prod shape that made `family:claude-fable-5` (one seller,
    # cachedInput 1.2 > input 0.54) look like "antseed is broken".
    peer = "aa11bb22cc33dd44ee55ff66aa11bb22cc33dd44"
    body = {
        "peers": [{
            "peerId": peer,
            "providers": ["openai"],
            "maxConcurrency": 4,
            "lastSeen": 1,
            "providerPricing": {"openai": {"services": {
                # valid: no cached price → admissible (under antseed_cheap cap)
                "qwen3-235b-instruct": {"inputUsdPerMillion": 1.0,
                                        "outputUsdPerMillion": 2.0},
                # malformed: cachedInput 1.2 > input 0.54 → buyer rejects it
                "claude-sonnet-4-6": {"inputUsdPerMillion": 0.54,
                                      "outputUsdPerMillion": 2.7,
                                      "cachedInputUsdPerMillion": 1.2},
            }}},
        }],
    }
    s = _antseed_source(tmp_path, market_body=body, pins={"antseed_cheap": peer})
    fams = {o["model_family"] for o in s.offers_sync("antseed_cheap")}
    assert "qwen3-235b-a22b" in fams           # valid offer kept (alias-mapped)
    assert "claude-sonnet-4-6" not in fams     # malformed cached price → dropped
    assert s.snapshot_stats()["rejected_by_buyer"] == 1


def _rep_peer(pid, rep, service="qwen3-235b-instruct"):
    d = {"peerId": pid, "providers": ["openai"], "lastSeen": 1,
         "providerPricing": {"openai": {"services": {
             service: {"inputUsdPerMillion": 1.0, "outputUsdPerMillion": 2.0}}}}}
    if rep is not None:
        d["onChainReputationScore"] = rep
    return d


def test_antseed_offer_carries_onchain_reputation(tmp_path):
    peer = "aa11bb22cc33dd44ee55ff66aa11bb22cc33dd44"
    s = _antseed_source(tmp_path, market_body={"peers": [_rep_peer(peer, 73.5)]},
                        pins={"antseed_cheap": peer})
    offer = s.offers_sync("antseed_cheap")[0]
    assert offer["model_family"] == "qwen3-235b-a22b"   # alias-mapped
    assert offer["reputation_score"] == 73.5            # carried from the dump


def test_antseed_reputation_absent_is_none_not_zero(tmp_path):
    # cold-start: an unreported reputation must stay None (never coerced to 0,
    # which a `>= floor` gate would wrongly exclude).
    peer = "aa11bb22cc33dd44ee55ff66aa11bb22cc33dd44"
    s = _antseed_source(tmp_path, market_body={"peers": [_rep_peer(peer, None)]},
                        pins={"antseed_cheap": peer})
    assert s.offers_sync("antseed_cheap")[0]["reputation_score"] is None


def test_antseed_reputation_min_drops_low_keeps_unrated(tmp_path, monkeypatch):
    import settings
    monkeypatch.setattr(settings, "_overrides", {"antseed.reputation_min": 50.0})
    lo, hi, nul = "11" * 20, "22" * 20, "33" * 20
    body = {"peers": [_rep_peer(lo, 30), _rep_peer(hi, 80), _rep_peer(nul, None)]}
    s = _antseed_source(tmp_path, market_body=body, pins={})  # unpinned -> all peers
    peers = {o["peer_id"] for o in s.offers_sync("antseed_cheap")}
    assert lo not in peers            # known-and-below-floor -> dropped
    assert hi in peers                # above floor -> kept
    assert nul in peers               # unrated -> kept (cold-start safe)
    assert s.snapshot_stats()["rejected_by_reputation"] == 1


def test_reputation_min_knob_registered_under_antseed():
    import settings
    knobs = {k["key"]: k for k in settings.current()}
    k = knobs.get("antseed.reputation_min")
    assert k is not None and k["provider"] == "antseed" and k["default"] == 0


def test_antseed_denylist_excludes_peer(tmp_path, monkeypatch):
    import settings
    a, b = "11" * 20, "22" * 20
    monkeypatch.setattr(settings, "_overrides", {"antseed.peer_denylist": [a]})
    s = _antseed_source(tmp_path, pins={},
                        market_body={"peers": [_rep_peer(a, None), _rep_peer(b, None)]})
    peers = {o["peer_id"] for o in s.offers_sync("antseed_cheap")}
    assert a not in peers and b in peers
    assert s.snapshot_stats()["denied"] == 1


def test_antseed_allowlist_restricts_to_members(tmp_path, monkeypatch):
    import settings
    a, b = "11" * 20, "22" * 20
    monkeypatch.setattr(settings, "_overrides", {"antseed.peer_allowlist": [a]})
    s = _antseed_source(tmp_path, pins={},
                        market_body={"peers": [_rep_peer(a, None), _rep_peer(b, None)]})
    peers = {o["peer_id"] for o in s.offers_sync("antseed_cheap")}
    assert a in peers and b not in peers


def test_antseed_empty_allow_deny_is_noop(tmp_path):
    a, b = "11" * 20, "22" * 20
    s = _antseed_source(tmp_path, pins={},
                        market_body={"peers": [_rep_peer(a, None), _rep_peer(b, None)]})
    assert {a, b} <= {o["peer_id"] for o in s.offers_sync("antseed_cheap")}


def test_settings_list_knob_coerces_csv_dedupes_and_validates():
    import settings
    assert settings._coerce("antseed.peer_denylist", "a, b ,a,, c") == ["a", "b", "c"]
    assert settings._coerce("antseed.peer_denylist", ["x", "x", "y"]) == ["x", "y"]
    assert settings._coerce("antseed.peer_denylist", 5) is None      # wrong shape
    knobs = {k["key"]: k for k in settings.current()}
    assert knobs["antseed.peer_allowlist"]["type"] == "list"
    assert knobs["antseed.peer_allowlist"]["default"] == []


def test_settings_validate_and_write_list_roundtrip(host_store_clean):
    import settings
    settings.reload()
    new, errs = settings.validate_and_write({"antseed.peer_denylist": "p1, p2, p1"})
    assert errs == [] and new["antseed.peer_denylist"] == ["p1", "p2"]
    assert settings.get("antseed.peer_denylist") == ["p1", "p2"]
    new, errs = settings.validate_and_write({"antseed.peer_denylist": None})  # clear
    assert errs == [] and "antseed.peer_denylist" not in new


def test_antseed_stale_market_returns_no_offers(tmp_path):
    # rows last observed past the window (here ~1h ago) fall outside the read-time
    # filter -> no offers, stale flag set (was: a backdated market.json mtime).
    old = int(time.time() * 1000) - 3600 * 1000
    s = _antseed_source(tmp_path, observed_at=old)
    assert s.offers_sync("antseed_free") == []
    assert s.snapshot_stats()["stale"] is True


# ---- the funds tourniquet (offers_sync) --------------------------------------

def test_offers_suppressed_when_escrow_cannot_cover_one_channel_reserve(tmp_path):
    """Opening a payment channel RESERVES ~1 USDC, so below one reserve every
    routed call 402s `insufficient_deposits` — prod burned 5,432 attempts in 24h
    that way. Offering a route that provably cannot pay spends the caller's
    request on a certain failure AND poisons the peer's reliability score, so the
    provider is suppressed instead."""
    import settings
    s = _antseed_source(tmp_path, available="0.231")   # the live prod reading
    assert float(settings.get("antseed.min_available_usdc")) == 1.1
    assert s.offers_sync("antseed_cheap") == []
    stats = s.snapshot_stats()
    assert stats["suppressed_no_funds"] == 1
    assert stats["deposits_available"] == 0.231
    assert stats["offers"] == 0


_OPEN_PEER = "0329c5d3920e301740f78d6e17b8d1a11cca9b2c"
_OTHER_PEER = "1d90f467689d499dc435e5744b4613c3203eb0aa"


def _channel(peer, signed_micro_usdc, status="active", age_s=60, channel="0x1", day_offset=0,
             opened_at=1, polled_age_s=30, pid="antseed_cheap", reserve=1_000_000, deadline_in_s=3600):
    import host_store
    from datetime import datetime, timedelta, timezone
    polled_at = None if polled_age_s is None else int((time.time() - polled_age_s) * 1000)
    with host_store._get_pool().connection() as conn:
        deadline_at = None if deadline_in_s is None else int((time.time() + deadline_in_s) * 1000)
        conn.execute("INSERT INTO seller_channels VALUES (%s, %s, %s, %s, NULL, %s, %s, %s, %s, %s, %s, %s)",
                     (f"{peer} {channel}", datetime.now(timezone.utc).date() - timedelta(days=day_offset),
                      peer, signed_micro_usdc, status, int((time.time() - age_s) * 1000),
                      opened_at, polled_at, pid, reserve, deadline_at))


def test_below_the_tourniquet_sellers_with_funded_open_channels_stay_offered(tmp_path):
    # Prod: 9 USDC locked in 9 open channels, 0.9 free. Calls on an open channel
    # are paid from its reserve, so only sellers needing a new channel must go.
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    _channel(_OPEN_PEER, 400_000)
    offers = s.offers_sync("antseed_cheap")
    assert offers and {o["peer_id"] for o in offers} == {_OPEN_PEER}
    assert all(o["channel_funded"] is True and o["channel_headroom_micro_usdc"] == 600_000 for o in offers)
    stats = s.snapshot_stats()
    assert stats["suppressed"] is True and stats["suppressed_no_funds"] == 1
    assert stats["funded_channel_sellers"] == 1
    assert stats["offers"] == len(offers)


@pytest.mark.parametrize("channels", [
    # less than two requests left: the signed total lags spend by a poll
    [dict(signed_micro_usdc=500_000)],
    [dict(status="settled")],
    [dict(status="timeout")],
    [dict(age_s=2 * 86400, day_offset=2)],                     # idle past the bound
    [dict(polled_age_s=3600)],                                 # the sidecar stopped writing it
    [dict(polled_age_s=None)],                                 # written before the heartbeat existed
    [dict(reserve=650_000, signed_micro_usdc=100_000)],        # a small channel is not the 1 USDC one
    [dict(reserve=None)],                                      # written before the reserve was read
    [dict(deadline_in_s=-1)],                                  # the deadline passed, still marked active
    [dict(deadline_in_s=None)],                                # written before the deadline was kept
    [dict(pid=None)],                                          # written before the owner was kept
    [dict(pid="antseed_other")],                               # another buyer proxy's channel
    # the channel's newest row is what counts
    [dict(age_s=3600, day_offset=1), dict(status="settled")],
    # so is the peer's newest channel, the one the buyer pays through
    [dict(channel="0x1", opened_at=1), dict(channel="0x2", opened_at=2, signed_micro_usdc=900_000)],
    [dict(channel="0x1", opened_at=1), dict(channel="0x2", opened_at=2, status="settled")],
])
def test_below_the_tourniquet_unusable_channels_keep_the_seller_hidden(tmp_path, channels):
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    for kwargs in channels:
        _channel(_OPEN_PEER, **{"signed_micro_usdc": 100_000, **kwargs})
    assert s.offers_sync("antseed_cheap") == []
    stats = s.snapshot_stats()
    assert stats["suppressed"] is True and stats["funded_channel_sellers"] == 0


def test_headroom_is_the_channels_own_reserve_less_what_is_signed(tmp_path, host_store_clean):
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000, reserve=800_000)
    offers = s.offers_sync("antseed_cheap")
    assert offers and all(o["channel_headroom_micro_usdc"] == 700_000 for o in offers)


def test_a_channel_counts_only_for_the_buyer_proxy_that_owns_it(host_store_clean):
    import host_store
    import sources.antseed as antseed
    _channel(_OPEN_PEER, 100_000, pid="antseed_cheap")
    _channel(_OTHER_PEER, 100_000, pid="antseed_other")
    args = (antseed.CHANNEL_IDLE_MAX_MS, antseed.STALE_AFTER_S * 1000)
    read = host_store.funded_channels(*args, ["antseed_cheap", "antseed_other", "antseed"])
    assert set(read["antseed_cheap"]) == {_OPEN_PEER}
    assert set(read["antseed_other"]) == {_OTHER_PEER}
    assert read["antseed"] == {}


def test_a_drained_channel_of_one_buyer_is_not_restored_by_another_buyers_read(tmp_path):
    import sources.antseed as antseed
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None, "antseed_free": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000, pid="antseed_cheap", channel="0x1")
    _channel(_OPEN_PEER, 0, pid="antseed_free", channel="0x2")
    antseed.channel_drained("antseed_cheap", _OPEN_PEER, 900_000)
    # the other buyer reads 1 000 000 left, more than the drained 900 000: it must not
    # readmit the first buyer, whose own headroom is unchanged
    assert s._funded_channel_peers("antseed_free")[_OPEN_PEER][0] == 1_000_000
    assert s._funded_channel_peers("antseed_cheap") == {}
    assert ("antseed_cheap", _OPEN_PEER) in antseed._drained
    assert _OPEN_PEER in s._funded_channel_peers("antseed_free")


def test_a_cached_read_does_not_outlive_the_channel_deadline(tmp_path):
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000, deadline_in_s=1)
    offers = s.offers_sync("antseed_cheap")
    assert offers and all(o["expires_at_ms"] > time.time() * 1000 for o in offers)
    time.sleep(1.2)
    assert s._funded_expire > time.monotonic()          # the 15 s cache still holds the read
    assert s.offers_sync("antseed_cheap") == []


def test_below_the_tourniquet_a_store_error_hides_every_seller(tmp_path, monkeypatch):
    import host_store
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000)
    monkeypatch.setattr(host_store, "funded_channels", lambda *_a: None)
    assert s.offers_sync("antseed_cheap") == []
    assert s.snapshot_stats()["suppressed"] is True


def test_a_drained_channel_drops_its_seller_until_a_read_shows_more_headroom(tmp_path):
    import host_store
    import sources.antseed as antseed
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000)
    _channel(_OTHER_PEER, 100_000)
    assert {o["peer_id"] for o in s.offers_sync("antseed_cheap")} == {_OPEN_PEER, _OTHER_PEER}
    antseed.channel_drained("antseed_cheap", _OPEN_PEER, 900_000)
    # immediately, though the 15 s channel cache still holds the old read
    assert {o["peer_id"] for o in s.offers_sync("antseed_cheap")} == {_OTHER_PEER}
    s._funded_expire = 0
    assert {o["peer_id"] for o in s.offers_sync("antseed_cheap")} == {_OTHER_PEER}
    # a new channel to that seller has more headroom: it is back
    _channel(_OPEN_PEER, 0, channel="0x2", opened_at=2)
    s._funded_expire = 0
    assert {o["peer_id"] for o in s.offers_sync("antseed_cheap")} == {_OPEN_PEER, _OTHER_PEER}
    assert host_store.funded_channels(antseed.CHANNEL_IDLE_MAX_MS, antseed.STALE_AFTER_S * 1000,
                                      ["antseed_cheap"])["antseed_cheap"][_OPEN_PEER][0] == 1_000_000


def test_above_the_tourniquet_channels_change_nothing(tmp_path):
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="5")
    _channel(_OPEN_PEER, 100_000)
    offers = s.offers_sync("antseed_cheap")
    assert {o["peer_id"] for o in offers} == {_OPEN_PEER, _OTHER_PEER}
    assert not any("channel_funded" in o for o in offers)
    assert s.snapshot_stats()["suppressed"] is False


def test_funded_channels_are_read_once_per_tick(tmp_path, monkeypatch):
    import host_store
    s = _antseed_source(tmp_path, pins={"antseed_cheap": None}, available="0.9")
    _channel(_OPEN_PEER, 100_000)
    _channel(_OTHER_PEER, 100_000)
    reads = []
    real = host_store.funded_channels
    monkeypatch.setattr(host_store, "funded_channels", lambda *a, **k: reads.append(1) or real(*a, **k))
    assert len({o["peer_id"] for o in s.offers_sync("antseed_cheap")}) == 2
    assert len(reads) == 1


def test_offers_still_served_just_above_the_tourniquet(tmp_path):
    # 1.1 is the floor: at/above it the provider keeps trading.
    s = _antseed_source(tmp_path, available="1.1")
    assert s.offers_sync("antseed_cheap")
    assert s.snapshot_stats()["suppressed_no_funds"] == 0


def test_funds_gate_fails_OPEN_when_the_status_is_missing(tmp_path):
    # No buyer_status row at all (cold start, sidecar lag). That is a READ error,
    # not evidence of an empty escrow — suppressing on it would black out routing
    # every time the DB hiccups. The keeper's twin decision fails CLOSED.
    s = _antseed_source(tmp_path, pins={})
    assert s.offers_sync("antseed_cheap")
    assert s.snapshot_stats()["suppressed_no_funds"] == 0


def test_funds_gate_fails_OPEN_when_the_status_is_unparseable(tmp_path):
    from conftest import seed_buyer_status
    _antseed_source(tmp_path)
    seed_buyer_status("antseed_cheap", pinned_peer_id=None,
                      deposits_available="not-a-number", deposits_reserved="0")
    from sources.antseed import AntSeedSource
    s = AntSeedSource(ANTSEED_CATALOG)
    assert s.offers_sync("antseed_cheap")
    assert s.snapshot_stats()["suppressed_no_funds"] == 0


def test_funds_gate_fails_OPEN_when_the_store_is_unreadable(tmp_path, monkeypatch):
    import host_store
    s = _antseed_source(tmp_path)
    monkeypatch.setattr(host_store, "buyer_status", lambda pid: None)
    assert s.offers_sync("antseed_cheap"), "a store error must not kill routing"


def test_dropped_unmapped_stat_is_gone(tmp_path):
    # It was assigned a literal 0 and never incremented: uncurated services are
    # exposed under their raw wire name, not dropped, so the counter described a
    # behaviour that does not exist. `uncurated` is the real one.
    s = _antseed_source(tmp_path)
    s.offers_sync("antseed_cheap")
    stats = s.snapshot_stats()
    assert "dropped_unmapped" not in stats
    assert "uncurated" in stats


# ---- wedge detection + stats surfacing ---------------------------------------

def test_wallet_health_flags_a_wedged_provider(tmp_path, caplog):
    """Offers were ranked, yet every routed attempt failed. The funds gate cannot
    see that (the escrow is healthy), so it gets its own flag: a dead proxy, a
    wedged peer or a stale pin looks exactly like this.

    The observations are seeded under the PROVIDER ID that was ranked. They used
    to be seeded under `antseed` — the SOURCE name — while the source ranks
    `antseed_cheap`, and the assertion passed anyway because the lookup also used
    the source name. Two wrongs: the test demonstrated the bug instead of
    catching it, and a second buyer proxy's attempts were invisible."""
    from sources.antseed import WEDGE_CONSECUTIVE_FAILURES
    from conftest import seed_route_obs
    s = _antseed_source(tmp_path)
    s.offers_sync("antseed_cheap")
    seed_route_obs("antseed_cheap", "qwen3-235b-a22b", "peerA", ok=False,
                   n=WEDGE_CONSECUTIVE_FAILURES)
    with caplog.at_level("WARNING"):
        assert s._refresh_wallet_health() == "wedged"
    assert "antseed wedged" in caplog.text
    assert s.snapshot_stats()["wallet_health"] == "wedged"


def test_wallet_health_reads_every_buyer_proxy_not_just_the_source_name(tmp_path):
    """A second proxy's attempts must count. `route_observations` is keyed by
    provider id, so looking up `self.name` found rows only for the proxy that
    happens to share the source's name — `antseed_free` could fail every call
    forever and the source would report `unknown`."""
    from sources.antseed import WEDGE_CONSECUTIVE_FAILURES
    from conftest import seed_route_obs
    s = _antseed_source(tmp_path)
    s.offers_sync("antseed_cheap")
    # Nothing under `antseed` (the source name); everything under a real proxy.
    seed_route_obs("antseed_free", "qwen3-235b-a22b", "peerA", ok=False,
                   n=WEDGE_CONSECUTIVE_FAILURES)
    assert s._refresh_wallet_health() == "wedged"


def test_wallet_health_is_ok_when_some_attempts_succeed(tmp_path):
    from conftest import seed_route_obs
    s = _antseed_source(tmp_path)
    s.offers_sync("antseed_cheap")
    seed_route_obs("antseed_cheap", "qwen3-235b-a22b", "peerA", ok=False, n=9)
    seed_route_obs("antseed_cheap", "qwen3-235b-a22b", "peerA", ok=True, n=1)
    assert s._refresh_wallet_health() == "ok"


def test_wallet_health_does_not_blame_a_suppressed_provider(tmp_path):
    # Suppressed by the funds gate -> no offers went out -> failures cannot be
    # blamed on us handing out unpayable routes.
    from sources.antseed import WEDGE_CONSECUTIVE_FAILURES
    from conftest import seed_route_obs
    s = _antseed_source(tmp_path, available="0.1")
    s.offers_sync("antseed_cheap")
    seed_route_obs("antseed_cheap", "qwen3-235b-a22b", "peerA", ok=False,
                   n=WEDGE_CONSECUTIVE_FAILURES)
    assert s._refresh_wallet_health() == "suppressed"


def test_suppression_is_a_current_state_not_a_lifetime_counter(tmp_path):
    """`suppressed_no_funds` only ever grows, so reading it as a flag made every
    later diagnosis inherit it: once the escrow had dipped for a single tick, a
    sidecar that died hours afterwards still reported `suppressed` — a FUNDS
    problem — when the real cause was staleness or an idle hour. The counter is
    still there (it counts), but the classification reads the flag."""
    from conftest import seed_buyer_status
    s = _antseed_source(tmp_path, available="0.1")
    s.offers_sync("antseed_cheap")
    assert s.snapshot_stats()["suppressed_no_funds"] == 1
    assert s._refresh_wallet_health() == "suppressed"

    # The escrow recovers and the provider goes quiet. The lifetime counter is
    # unchanged, so the old code kept saying "suppressed" forever.
    seed_buyer_status("antseed_cheap", pinned_peer_id="peerA",
                      deposits_available="25.0", deposits_reserved="0.0")
    seed_buyer_status("antseed_free", pinned_peer_id="peerA",
                      deposits_available="25.0", deposits_reserved="0.0")
    s.offers_sync("antseed_cheap")
    s._stats["offers"] = 0                       # ranked nothing this tick
    assert s.snapshot_stats()["suppressed_no_funds"] == 1, "the counter still counts"
    assert s._refresh_wallet_health() == "idle", "but the diagnosis is current"


def test_refresh_once_surfaces_source_stats(tmp_path):
    """snapshot_stats() had no non-test caller. It rides the same refresh tick as
    `balances`, which is what puts it on /x/runtime."""
    import sources as src
    src.SOURCE_STATE.clear()
    s = _antseed_source(tmp_path)
    asyncio.run(src.refresh_once(FakeHost(), ANTSEED_CATALOG, s))
    stats = src.SOURCE_STATE["antseed"]["stats"]
    assert stats["offers"] > 0 and stats["stale"] is False
    assert stats["wallet_health"] in ("ok", "idle", "unknown", "wedged")
    src.SOURCE_STATE.clear()


# ---- credits push ------------------------------------------------------------

class _CreditHost:
    """Records update_metrics writes — the boundary sources.push_credits uses."""

    def __init__(self):
        self.metrics: dict[tuple[str, str], dict] = {}

    def invalidate_discovery(self, discovery_id):
        pass

    def update_metrics(self, provider, model, delta):
        self.metrics.setdefault((provider, model), {}).update(delta)


def test_push_credits_publishes_escrow_into_the_engine_credits_slot():
    import sources as src
    h = _CreditHost()
    n = src.push_credits(h, {"antseed": {
        "kind": "deposits_usdc", "value": 12.5, "detail": {}, "fetched_at": 1}})
    assert n == 1
    assert h.metrics[("__credits", "antseed")] == {
        "free_credits_remaining_usd": 12.5}


def test_push_credits_ignores_quota_windows_and_missing_values():
    # A subscription's used-FRACTION is not a dollar balance; publishing it as
    # credits would compare a ratio against a USD floor.
    import sources as src
    h = _CreditHost()
    assert src.push_credits(h, {
        "openai_codex": {"kind": "quota_window", "value": 0.8, "detail": {}},
        "openrouter": {"kind": "credits_usd", "value": None, "detail": {}},
        "x": {"kind": "credits_usd", "value": True, "detail": {}},
    }) == 0
    assert h.metrics == {}


def test_refresh_once_pushes_credits_every_tick(tmp_path):
    import sources as src
    from conftest import seed_buyer_status
    src.SOURCE_STATE.clear()
    s = _antseed_source(tmp_path)
    seed_buyer_status("antseed_free", pinned_peer_id=None,
                      deposits_available="3.25", deposits_reserved="0.0",
                      wallet_address="0x0")
    h = _CreditHost()
    h.catalog = lambda: ANTSEED_CATALOG
    asyncio.run(src.refresh_once(h, ANTSEED_CATALOG, s))
    assert h.metrics[("__credits", "antseed_free")]["free_credits_remaining_usd"] \
        == 3.25
    assert src.SOURCE_STATE["antseed"]["credits_pushed"] >= 1
    src.SOURCE_STATE.clear()


def test_seed_credits_reads_only_durable_state(tmp_path):
    # Cold start must not depend on the network: credits_seed() reads the
    # buyer_status row the sidecar already wrote, nothing else.
    import sources as src
    s = _antseed_source(tmp_path)
    h = _CreditHost()
    assert src.seed_credits(h, [s]) == 2         # both pinned buyer proxies
    assert h.metrics[("__credits", "antseed_free")]["free_credits_remaining_usd"] \
        == 25.0


def test_seed_credits_never_raises_on_a_broken_source():
    import sources as src

    class _Broken:
        name = "broken"

        def credits_seed(self):
            raise RuntimeError("db down")

    assert src.seed_credits(_CreditHost(), [_Broken()]) == 0


def test_antseed_balances_from_status_files(tmp_path):
    from conftest import seed_buyer_status
    s = _antseed_source(tmp_path)
    seed_buyer_status("antseed_free", deposits_available="1.5",
                      deposits_reserved="0.2", wallet_address="0x7C39")
    balances = asyncio.run(s.balances())
    b = balances["antseed_free"]
    assert b["kind"] == "deposits_usdc" and b["value"] == 1.5
    assert b["detail"]["wallet"] == "0x7C39"


def test_a_missing_or_stale_status_publishes_zero_credits_rather_than_nothing(host_store_clean):
    """The engine's `__credits|<pid>` slot has NO TTL: `push_credits` only ever
    overwrites, so a pid this function skips keeps its last published value
    forever. Skipping on a missing/stale row therefore left the host envelope
    gating on a balance that could be hours old and long since spent — belt and
    braces failing open together, which is how the 402 storm comes back.

    Publishing 0 is the TTL. `credits` means money we can PROVE is spendable,
    and a row nobody is writing proves nothing."""
    import time as _time

    import host_store
    from conftest import require_host_store, seed_buyer_status
    from sources.antseed import AntSeedSource, STALE_AFTER_S
    require_host_store()
    catalog = {"providers": {"antseed": {
        "discovery": "marketplace", "discovery_id": "antseed"}}, "models": {}}
    s = AntSeedSource(catalog)

    # No row at all.
    out = asyncio.run(s.balances())
    assert out["antseed"]["value"] == 0.0
    assert out["antseed"]["detail"]["unproven"] is True

    # A row the sidecar stopped updating, still reporting a healthy escrow.
    seed_buyer_status("antseed", deposits_available="42.0", deposits_reserved="0.0")
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE buyer_status SET fetched_at=%s WHERE pid=%s",
                     (int((_time.time() - STALE_AFTER_S - 60) * 1000), "antseed"))
    out = asyncio.run(s.balances())
    assert out["antseed"]["value"] == 0.0, \
        "a stale row must not publish the escrow it happens to remember"
    assert out["antseed"]["detail"]["reason"] == "stale buyer_status"

    # ...and a fresh row publishes the truth again.
    seed_buyer_status("antseed", deposits_available="42.0", deposits_reserved="0.0")
    assert asyncio.run(s.balances())["antseed"]["value"] == 42.0


def test_antseed_credits_are_the_balances_escrow_without_wallet_reads(host_store_clean, monkeypatch, caplog):
    """What the credits refresher publishes every tick: the same values
    and stale => 0 rule as balances(), but no on-chain RPC and no wallet health."""
    import time as _time
    from decimal import Decimal

    import host_store
    import sources.antseed as antseed
    from conftest import seed_buyer_status
    catalog = {"providers": {"antseed": {
        "discovery": "marketplace", "discovery_id": "antseed"}}, "models": {}}
    s = antseed.AntSeedSource(catalog)

    async def no_rpc(*_a):
        pytest.fail("credits must not read the chain")
    monkeypatch.setattr(antseed, "_fetch_chain_balances", no_rpc)
    monkeypatch.setattr(s, "_refresh_wallet_health", lambda: pytest.fail("credits must not classify wallet health"))
    assert s.credits()["antseed"]["value"] == 0
    seed_buyer_status("antseed", deposits_available="6.89", deposits_reserved="9", wallet_address="0x0")
    out = s.credits()["antseed"]
    assert out["kind"] == "deposits_usdc" and out["value"] == Decimal("6.89")
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE buyer_status SET fetched_at=%s WHERE pid=%s",
                     (int((_time.time() - antseed.STALE_AFTER_S - 60) * 1000), "antseed"))
    with caplog.at_level("WARNING", logger="unhardcoded.sources.antseed"):
        assert s.credits()["antseed"]["value"] == 0
        assert s.credits()["antseed"]["detail"]["reason"] == "stale buyer_status"
    # warned once per stale spell, not on every tick
    assert sum("is stale" in r.getMessage() for r in caplog.records) == 1


def test_credits_seed_skips_a_stale_row_so_the_cold_start_gate_stays_closed(host_store_clean):
    """`credits_seed` exists specifically to defeat the envelope's fail-closed
    cold start, which makes it the one place a dead sidecar can re-open the gate
    on a pod that has observed nothing at all. Leaving the gate closed is the
    safe direction — the first healthy refresh tick opens it minutes later."""
    import time as _time

    import host_store
    from conftest import require_host_store, seed_buyer_status
    from sources.antseed import AntSeedSource, STALE_AFTER_S
    require_host_store()
    catalog = {"providers": {"antseed": {
        "discovery": "marketplace", "discovery_id": "antseed"}}, "models": {}}
    s = AntSeedSource(catalog)

    seed_buyer_status("antseed", deposits_available="12.5", deposits_reserved="1.0")
    assert s.credits_seed() == {"antseed": 12.5}

    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE buyer_status SET fetched_at=%s WHERE pid=%s",
                     (int((_time.time() - STALE_AFTER_S - 1) * 1000), "antseed"))
    assert s.credits_seed() == {}, "a stale row must not seed the gate open"


def test_wallet_rpc_url_default_and_disable(monkeypatch):
    from sources import antseed as a
    monkeypatch.delenv("ANTSEED_WALLET_RPC_URL", raising=False)
    assert a._wallet_rpc_url() == a._DEFAULT_BASE_RPC
    monkeypatch.setenv("ANTSEED_WALLET_RPC_URL", "")  # copied template -> still default
    assert a._wallet_rpc_url() == a._DEFAULT_BASE_RPC
    for off in ("off", "none", "disabled"):
        monkeypatch.setenv("ANTSEED_WALLET_RPC_URL", off)
        assert a._wallet_rpc_url() is None
    monkeypatch.setenv("ANTSEED_WALLET_RPC_URL", "https://my.rpc")
    assert a._wallet_rpc_url() == "https://my.rpc"


def test_fetch_chain_balances_rejects_bad_address():
    from sources import antseed as a
    # a short/non-0x address never triggers a network call (returns {} offline).
    assert asyncio.run(a._fetch_chain_balances(a._DEFAULT_BASE_RPC, "0x7C39")) == {}
    assert asyncio.run(a._fetch_chain_balances(a._DEFAULT_BASE_RPC, "")) == {}


def test_fetch_chain_balances_parses_eth_and_usdc(monkeypatch):
    from sources import antseed as a
    addr = "0x" + "ab" * 20  # valid 42-char address

    class _Resp:
        def raise_for_status(self): pass
        def json(self):
            # 1 ETH (1e18 wei) and 12.5 USDC (12_500_000 at 6 decimals).
            return [{"id": 1, "result": hex(10 ** 18)},
                    {"id": 2, "result": hex(12_500_000)}]

    class _Client:
        def __init__(self, *a_, **k_): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a_): return False
        async def post(self, url, json=None): return _Resp()

    import httpx as _httpx  # the helper does its own `import httpx`; patch the module
    monkeypatch.setattr(_httpx, "AsyncClient", _Client)
    out = asyncio.run(a._fetch_chain_balances("https://rpc", addr))
    assert out == {"wallet_eth": 1.0, "wallet_usdc": "12.500000"}


def test_balances_enriched_with_wallet_chain(tmp_path, monkeypatch):
    from conftest import seed_buyer_status
    from sources import antseed as a
    s = _antseed_source(tmp_path)
    seed_buyer_status("antseed_free", deposits_available="1.5",
                      deposits_reserved="0.0", wallet_address="0x" + "cd" * 20)

    async def _fake(rpc, address):
        return {"wallet_usdc": 7.0, "wallet_eth": 0.0}
    monkeypatch.setattr(a, "_fetch_chain_balances", _fake)
    monkeypatch.setenv("ANTSEED_WALLET_RPC_URL", a._DEFAULT_BASE_RPC)

    b = asyncio.run(s.balances())["antseed_free"]
    assert b["detail"]["wallet_usdc"] == 7.0
    assert b["detail"]["wallet_eth"] == 0.0

    # disabled RPC -> no on-chain fields, escrow still present
    monkeypatch.setenv("ANTSEED_WALLET_RPC_URL", "off")
    b2 = asyncio.run(s.balances())["antseed_free"]
    assert "wallet_usdc" not in b2["detail"] and b2["value"] == 1.5


def test_served_pairs_includes_marketplace_families():
    pairs = src._served_pairs(ANTSEED_CATALOG)
    assert ("antseed_free", "qwen3-235b-a22b") in pairs
    assert ("antseed_cheap", "claude-sonnet-4-6") in pairs


def test_discover_hook_serves_antseed_offers(tmp_path):
    s = _antseed_source(tmp_path)
    import serve
    hook = serve.make_discover_hook([s])
    r = hook("antseed_free")
    assert r["ok"] is True
    assert r["offers"][0]["model_family"] == "qwen3-235b-a22b"
    assert isinstance(r["fetched_at_ms"], int)
    assert hook("nope") == {"ok": False, "error": "unknown discovery_id"}
    # empty results must NOT be cached as ok (the core caches ok results for
    # the discovery TTL — a router that starts before the first market dump
    # would otherwise serve no antseed offers until the TTL expires)
    import host_store
    host_store.truncate_all_for_tests()        # empty the market book
    r2 = hook("antseed_free")
    assert r2["ok"] is False and "no offers" in r2["error"]


def test_discover_hook_returns_raw_offer_prices_without_mutating_raw():
    import serve

    raw_offer = {
        "model_family": "claude-sonnet-4-6",
        "wire_model_id": "us.anthropic.claude-sonnet-4-6",
        "seller_endpoint": "bedrock:us-east-1",
        "price_in_usd_per_mtok": 3.0,
        "price_out_usd_per_mtok": 15.0,
    }

    class FakeBedrockSource:
        name = "bedrock"
        provider_ids = ["bedrock_market"]

        def offers_sync(self, provider_id):
            assert provider_id == "bedrock_market"
            return [raw_offer]

    hook = serve.make_discover_hook([FakeBedrockSource()])
    r = hook("bedrock_market")

    assert r["ok"] is True
    offer = r["offers"][0]
    assert offer["price_in_usd_per_mtok"] == 3.0
    assert offer["price_out_usd_per_mtok"] == 15.0
    assert "effective_price_in_usd_per_mtok" not in offer
    assert "ranking_price_multiplier" not in offer
    assert "effective_price_in_usd_per_mtok" not in raw_offer


# ---- codex passive source ---------------------------------------------------

def test_codex_source_aggregates_signals_into_quota_balance():
    from sources.codex import CodexSource
    src.SOURCE_STATE.clear()
    s = CodexSource("openai")
    now = int(time.time())
    s.ingest("openai", {"status": 200, "headers": {"x-codex-primary-used-percent": "37.5"}, "ts": now})
    s.ingest("openai", {"status": 429, "headers": {}, "ts": now})
    balances = asyncio.run(s.balances())
    b = balances["openai"]
    assert b["kind"] == "quota_window"
    assert b["value"] == 0.375                      # parsed *used-percent header / 100
    assert b["detail"]["recent_429_count"] == 1     # 429 within the recent window
    assert b["detail"]["last_429_at"] == now
    # passive sources publish synchronously — no refresh task exists for them
    assert src.SOURCE_STATE["codex"]["balances"]["openai"]["kind"] == "quota_window"


def test_codex_source_without_parseable_headers_has_none_value():
    from sources.codex import CodexSource
    src.SOURCE_STATE.clear()
    s = CodexSource("openai")
    s.ingest("openai", {"status": 200, "headers": {}, "ts": 1})
    b = asyncio.run(s.balances())["openai"]
    assert b["value"] is None                       # honest: unknown fraction
    assert b["detail"]["recent_429_count"] == 0


def test_build_source_registry_adds_codex_for_openai_codex_api_kind():
    cat = {"providers": {"openai_codex": {"api_kind": "openai_codex"}}, "models": {}}
    reg = providers.build_source_registry(cat)
    assert [s.name for s in reg] == ["codex"]
    assert reg[0].poll_interval_s == 30             # local self-refresh tick (no endpoint probe)


def test_codex_scarcity_prices_ramp():
    from sources.codex import CodexSource
    src.SOURCE_STATE.clear()
    host = FakeHost()
    s = CodexSource("openai")
    s.bind(host, ["gpt-5.5", "gpt-5.3-codex-spark"])

    def last_prices():
        out = {}
        for provider, family, delta in host.pushed:
            out[family] = (delta["price_in"], delta["price_out"])
        return out

    now = int(time.time())
    # 0% used (below demote start): price stays 0
    s.ingest("openai", {"status": 200, "headers": {"x-codex-primary-used-percent": "0"}, "ts": now})
    assert last_prices() == {"gpt-5.5": (0.0, 0.0),
                              "gpt-5.3-codex-spark": (0.0, 0.0)}

    # 75% used with start=0.5: halfway up the ramp -> 2.5 / 12.5
    host.pushed.clear()
    s.ingest("openai", {"status": 200, "headers": {"x-codex-primary-used-percent": "75"}, "ts": now})
    assert last_prices()["gpt-5.5"] == (2.5, 12.5)

    # 100%: full imputed price 5 / 25
    host.pushed.clear()
    s.ingest("openai", {"status": 200, "headers": {"x-codex-primary-used-percent": "100"}, "ts": now})
    assert last_prices()["gpt-5.5"] == (5.0, 25.0)

    # header back to 0 (and no recent 429s): price decays back DOWN to 0
    host.pushed.clear()
    s.ingest("openai", {"status": 200, "headers": {"x-codex-primary-used-percent": "0"}, "ts": now})
    assert last_prices()["gpt-5.5"] == (0.0, 0.0)


def test_quota_demotion_sheds_codex_from_cheap_bands():
    from llm_router_host import LLMRouterHost
    host = LLMRouterHost(
        router_path=ROOT / "core" / "router.lua",
        config_path=ROOT / "config.live.lua",
        metrics_path=ROOT / "metrics.live.lua",
        now_ms=lambda: 1,
    )
    host.init()

    # No tiers: a caller expresses its own price ceiling in its policy
    # (cmp price_out <= cap). Same scarcity mechanism, now per-call.
    def policy(cap):
        return ["policy",
                ["and", ["meets_req"], ["not", ["is", "disabled"]],
                 ["cmp", "price_out", "le", cap]],
                ["neg", ["normalize", ["field", "price_in"]]],
                ["argmax"], ["id"], ["always", {"action": "next_candidate"}]]

    def pairs(cap):
        ranked, _ = host.rank({"policy_ir": policy(cap), "requirements": {"context": 8000}})
        return [(r["candidate"]["provider_id"], r["candidate"]["model_family"]) for r in ranked]

    assert ("openai_codex", "gpt-5.3-codex-spark") in pairs(5)   # free quota: under a $5 ceiling
    # quota exhausted: imputed full price on every codex family (gpt-5.5 is the
    # codex ROUTE of the unified family; spark is its own family)
    for fam in ("gpt-5.5", "gpt-5.3-codex-spark"):
        host.update_metrics("openai_codex", fam, {"price_in": 5.0, "price_out": 25.0})
    assert ("openai_codex", "gpt-5.3-codex-spark") not in pairs(5)   # $25 out > $5 ceiling
    assert ("openai_codex", "gpt-5.5") in pairs(25)                  # admitted under a $25 ceiling


# ---- full-market book (dashboard) -----------------------------------------

def test_antseed_market_book_full_market_with_tradability(tmp_path):
    s = _antseed_source(tmp_path)
    book = s.market_book()
    rows = {(r["model_family"], r["seller"]): r for r in book["rows"]}
    # the pinned peer's sonnet is tradable only via the buyer whose cap admits it
    pinned = rows[("claude-sonnet-4-6", "1d90f467689d499dc435e5744b4613c3203eb0aa")]
    assert set(pinned["pinned_by"]) == {"antseed_free", "antseed_cheap"}
    assert pinned["tradable_via"] == ["antseed_cheap"]  # 0.5/2.5 over free's 0/0 cap
    other = rows[("claude-sonnet-4-6", "0329c5d3920e301740f78d6e17b8d1a11cca9b2c")]
    assert other["pinned_by"] == [] and other["tradable_via"] == []
    qwen = rows[("qwen3-235b-a22b", "1d90f467689d499dc435e5744b4613c3203eb0aa")]
    assert "antseed_free" in qwen["tradable_via"]
    assert book["families"]["claude-sonnet-4-6"]["sellers_total"] == 2
    # uncurated services are exposed under their raw wire name, not hidden:
    # chainscout has no curated family, so it enters the book keyed by service.
    chainscout = rows[("chainscout", "1d90f467689d499dc435e5744b4613c3203eb0aa")]
    assert chainscout["price_in"] == 4 and chainscout["price_out"] == 24
    # it's over both buyers' caps (0/0 and 2/10), so tradable via none of them
    assert chainscout["tradable_via"] == []
    # peer announcement freshness is carried through for the dashboard view
    assert pinned["last_seen"] == 1781091331928


def test_antseed_market_book_caps_at_top3_plus_pinned(tmp_path):
    peers = [{"peerId": f"peer-{i}", "providerPricing": {"openai": {
        "services": {"claude-sonnet-4-6": {
            "inputUsdPerMillion": 0.1 * (i + 1), "outputUsdPerMillion": 1}}}}}
        for i in range(5)]
    s = _antseed_source(tmp_path, market_body={"peers": peers},
                        pins={"antseed_cheap": "peer-4"})
    book = s.market_book()
    sellers = [r["seller"] for r in book["rows"]
               if r["model_family"] == "claude-sonnet-4-6"]
    # 3 cheapest plus the pinned peer (what the router can actually call),
    # even though it is the most expensive of the five
    assert sellers == ["peer-0", "peer-1", "peer-2", "peer-4"]
    assert book["families"]["claude-sonnet-4-6"]["sellers_total"] == 5


def test_refresh_once_stores_market_book(tmp_path):
    s = _antseed_source(tmp_path)
    host = FakeHost()
    asyncio.run(src.refresh_once(host, ANTSEED_CATALOG, s))
    book = src.SOURCE_STATE["antseed"]["book"]
    assert book["rows"] and isinstance(book["fetched_at"], int)
    src.SOURCE_STATE.clear()


def test_openrouter_balance_preserves_small_remainder_on_wire():
    from decimal import Decimal
    import httpx

    response = httpx.Response(200, content=b'{"data":{"total_credits":100000.000000000001,"total_usage":100000}}')
    balances = asyncio.run(_or_source({"/credits": response}).balances())
    assert balances["openrouter"]["value"] == Decimal("1e-12")
    host = FakeHost()
    asyncio.run(src.refresh_once(host, CATALOG, FakeSource(balances=balances)))
    assert src.SOURCE_STATE["fake"]["balances"]["openrouter"]["value"] == "0.000000000001"
    assert host.pushed[-1][-1]["free_credits_remaining_usd"] == 1e-12
    src.SOURCE_STATE.clear()
