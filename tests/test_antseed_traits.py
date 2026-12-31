"""Tests for AntSeed live trait/benchmark inheritance and traits-only refresh."""
import asyncio

from sources import refresh_traits_once
from sources.antseed import AntSeedSource


class _FakeOracle:
    name = "openrouter"

    def __init__(self, offers):
        self._offers = []
        self._next_offers = offers
        self.polled = 0

    def live_offers(self):
        return self._offers

    async def pricing(self):
        self.polled += 1
        self._offers = list(self._next_offers)
        return []


class _FakeHost:
    def __init__(self):
        self.invalidated = []

    def invalidate_discovery(self, pid):
        self.invalidated.append(pid)


def test_antseed_inherits_benchmarks_and_capabilities_from_oracle():
    catalog = {"providers": {"antseed": {"models": {}}}, "models": {}}
    src = AntSeedSource(catalog)
    oracle = _FakeOracle([
        {
            "model_family": "gpt-6.3-astra",
            "wire_model_id": "openai/gpt-6.3-astra",
            "capabilities": {
                "context": 256000,
                "supports_tools": True,
                "supports_json_mode": True,
                "supports_vision": True,
            },
            "traits": {"bench_intelligence": 0.61, "bench_intelligence_rank": 1},
        }
    ])
    src.bind_trait_source(oracle)

    # Before oracle poll, live_offers() is empty -> no traits
    assert src._model_meta({"service": "gpt-6.3-astra"}) == {
        "capabilities": {}, "quality_hint": None, "traits": None,
    }

    host = _FakeHost()
    asyncio.run(refresh_traits_once(host, oracle, [src]))
    assert oracle.polled == 1
    assert host.invalidated == list(src.provider_ids)

    meta = src._model_meta({"service": "gpt-6.3-astra"})
    assert meta["traits"]["bench_intelligence"] == 0.61
    assert meta["traits"]["bench_intelligence_rank"] == 1
    assert meta["capabilities"]["context"] == 256000
    assert meta["capabilities"]["supports_tools"] is True
    assert meta["capabilities"]["supports_json_mode"] is True
    assert meta["capabilities"]["supports_vision"] is True
