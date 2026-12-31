"""AntSeed inherits model metadata from a trait oracle, and a router that runs no
price refreshers keeps that oracle current without making it a discovery source."""
import asyncio

import httpx

import sources as sources_mod
from sources import refresh_traits_once, start_traits_refresh
from sources.antseed import AntSeedSource
from sources import openrouter as openrouter_mod
from sources.openrouter import OpenRouterSource


class _FakeOracle:
    name = "openrouter"

    def __init__(self, offers):
        self._offers = []
        self._next_offers = offers
        self.polled = 0

    def live_offers(self):
        return self._offers

    async def refresh_traits(self):
        self.polled += 1
        self._offers = list(self._next_offers)


class _FakeHost:
    def __init__(self):
        self.invalidated = []

    def invalidate_discovery(self, pid):
        self.invalidated.append(pid)


CATALOG = {
    "providers": {"antseed": {"discovery": "marketplace", "discovery_id": "antseed"}},
    "models": {"curated-model": {"capabilities": {"context": 64000, "supports_tools": True},
                                 "static_quality_hint": 0.7}},
}

ASTRA = {
    "model_family": "gpt-6.3-astra",
    "wire_model_id": "openai/gpt-6.3-astra",
    "capabilities": {"context": 256000, "supports_tools": True, "supports_json_mode": True,
                     "supports_vision": True},
    "traits": {"bench_intelligence": 0.61, "bench_intelligence_rank": 1},
}


def test_uncurated_name_inherits_benchmarks_and_capabilities_after_a_refresh():
    src = AntSeedSource(CATALOG)
    oracle = _FakeOracle([ASTRA])
    src.bind_trait_source(oracle)

    # Before the oracle is read there is nothing to inherit.
    assert src._model_meta({"service": "gpt-6.3-astra"}) == {
        "capabilities": {}, "quality_hint": None, "traits": None,
    }

    host = _FakeHost()
    asyncio.run(refresh_traits_once(host, oracle, [src]))
    assert oracle.polled == 1
    assert host.invalidated == ["antseed"]

    meta = src._model_meta({"service": "gpt-6.3-astra"})
    assert meta["traits"] == {"bench_intelligence": 0.61, "bench_intelligence_rank": 1}
    assert meta["capabilities"] == {"context": 256000, "supports_tools": True,
                                    "supports_json_mode": True, "supports_vision": True}
    assert meta["quality_hint"] is None


def test_a_capability_the_oracle_does_not_report_is_not_invented():
    src = AntSeedSource(CATALOG)
    src.bind_trait_source(_FakeOracle([]))
    src._trait_source._offers = [{**ASTRA, "capabilities": {"context": 8000, "supports_tools": False}}]
    assert src._model_meta({"service": "gpt-6.3-astra"})["capabilities"] == {"context": 8000}


def test_curated_family_keeps_its_capabilities_and_takes_live_traits():
    src = AntSeedSource(CATALOG)
    oracle = _FakeOracle([])
    oracle._offers = [{"model_family": "curated-model", "wire_model_id": "lab/curated-model",
                       "capabilities": {"context": 999}, "traits": {"bench_intelligence": 0.4}}]
    src.bind_trait_source(oracle)

    meta = src._model_meta({"service": "curated-model", "base_family": "curated-model"})
    assert meta == {"capabilities": {"context": 64000, "supports_tools": True},
                    "quality_hint": 0.7, "traits": {"bench_intelligence": 0.4}}

    # A variant is another wire name. The oracle does not list it, so it takes
    # neither the quality hint nor the benchmark of the base family.
    variant = src._model_meta({"service": "curated-model-fast", "base_family": "curated-model",
                               "variant": "fast"})
    assert variant == {"capabilities": {"context": 64000, "supports_tools": True},
                       "quality_hint": None, "traits": None}


def test_a_failed_refresh_keeps_the_last_traits_and_does_not_raise():
    class Broken(_FakeOracle):
        async def refresh_traits(self):
            raise RuntimeError("openrouter GET /models -> 503")

    host = _FakeHost()
    asyncio.run(refresh_traits_once(host, Broken([]), [AntSeedSource(CATALOG)]))
    assert host.invalidated == []


def test_one_loop_per_oracle_and_none_for_a_source_without_one(monkeypatch):
    oracle = _FakeOracle([ASTRA])
    a, b, plain = AntSeedSource(CATALOG), AntSeedSource(CATALOG), AntSeedSource(CATALOG)
    a.bind_trait_source(oracle)
    b.bind_trait_source(oracle)
    seen = []

    async def once(host, source, consumers):
        seen.append((source, consumers))

    async def run():
        monkeypatch.setattr(sources_mod, "refresh_traits_once", once)
        monkeypatch.setattr(sources_mod, "TRAITS_REFRESH_S", 3600)
        tasks = start_traits_refresh(_FakeHost(), [a, plain, b, oracle])
        await asyncio.sleep(0)
        for task in tasks:
            task.cancel()
        return tasks

    assert len(asyncio.run(run())) == 1
    assert seen == [(oracle, [a, b])]


MODELS = [
    {"id": "newlab/brand-new-model", "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
     "context_length": 131072, "supported_parameters": ["tools", "response_format"],
     "architecture": {"input_modalities": ["text", "image"]},
     "benchmarks": {"artificial_analysis": {"intelligence_index": 61}},
     "links": {"details": "/api/v1/models/newlab/brand-new-model/endpoints"}},
]


def test_openrouter_traits_refresh_is_not_a_price_refresh():
    """The refresh reads one public listing. It makes no model routable through
    OpenRouter discovery and publishes no price."""
    paths = []

    def network(request):
        paths.append(request.url.path + ("?" + request.url.query.decode() if request.url.query else ""))
        return httpx.Response(200, json={"data": MODELS})

    client = httpx.AsyncClient(transport=httpx.MockTransport(network))
    source = OpenRouterSource({"providers": {"openrouter": {}}, "models": {}},
                              env_get=lambda _key: None, client=client, route_stats=lambda: {})
    before = dict(reference_rates_snapshot())
    asyncio.run(source.refresh_traits())

    assert paths == ["/api/v1/models"]
    assert source.offers_sync("openrouter") == []
    assert reference_rates_snapshot() == before
    offer, = source.live_offers()
    assert offer["wire_model_id"] == "newlab/brand-new-model"
    assert offer["capabilities"] == {"context": 131072, "supports_tools": True,
                                     "supports_json_mode": True, "supports_vision": True}
    assert offer["traits"]["bench_intelligence_rank"] == 1

    antseed = AntSeedSource(CATALOG)
    antseed.bind_trait_source(source)
    meta = antseed._model_meta({"service": "NewLab/Brand-New-Model"})
    assert meta["capabilities"]["supports_tools"] is True
    assert meta["traits"]["bench_intelligence"] == offer["traits"]["bench_intelligence"]


def reference_rates_snapshot():
    return {origin: dict(rates) for origin, rates in openrouter_mod._reference_rates.items()}
