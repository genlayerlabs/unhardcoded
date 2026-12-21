"""Published model verification verdicts: what the router does with the SAME and DIFF
that AntSeed's auditors record on the chain (read into the store by the sidecar's
write-verdicts.js, tested in antseed/write-verdicts.test.js)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import host_store  # noqa: E402
import seller_score  # noqa: E402
from sources.antseed import AntSeedSource  # noqa: E402
from conftest import seed_peer_offers as _seed_market, seed_route_obs, seed_verdicts  # noqa: E402

DAY_MS = 24 * 3600 * 1000
FAMILY = "qwen3-235b-a22b"
CATALOG = {
    "providers": {"antseed": {
        "discovery": "marketplace", "discovery_id": "antseed",
        "base_url": "http://antseed:8378/v1", "market_price_cap": {"input": 1000, "output": 1000}}},
    "models": {FAMILY: {"capabilities": {"context": 32000}, "static_quality_hint": 0.90},
               "other-model": {"capabilities": {"context": 32000}, "static_quality_hint": 0.80}},
}


@pytest.fixture(autouse=True)
def _clean(host_store_clean):
    yield


def _peer(pid, price_in, *services):
    return {"peerId": pid, "maxConcurrency": 5, "lastSeen": 1, "onChainAgentId": 7,
            "providerPricing": {"x": {"services": {
                s: {"inputUsdPerMillion": price_in, "outputUsdPerMillion": price_in * 2}
                for s in (services or (FAMILY,))}}}}


def _peers(offers, family=FAMILY):
    return [o["peer_id"] for o in offers if o["model_family"] == family]


# ---- the table ---------------------------------------------------------------------

def test_diff_excludes_a_seller_even_when_free_and_matching():
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    seed_route_obs("antseed", FAMILY, "cheap", ok=True, n=3)
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)])
    assert _peers(AntSeedSource(CATALOG).offers_sync("antseed")) == ["other"]


def test_the_seller_is_offered_again_once_the_verdict_is_cleared_or_expired():
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)])
    assert _peers(AntSeedSource(CATALOG).offers_sync("antseed")) == ["other"]
    # cleared or expired on the chain: the sidecar's next complete read removes the row
    with host_store._get_pool().connection() as conn:
        conn.execute("DELETE FROM seller_verdicts")
    assert set(_peers(AntSeedSource(CATALOG).offers_sync("antseed"))) == {"cheap", "other"}


def test_a_verdict_read_over_24_hours_ago_has_no_effect():
    """The last good read stands while the chain cannot be read, but for 24 hours only."""
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    now = int(time.time() * 1000)
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)], read_at=now - DAY_MS + 60_000)
    assert _peers(AntSeedSource(CATALOG).offers_sync("antseed")) == ["other"]
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE seller_verdicts SET read_at = %s", (now - DAY_MS - 60_000,))
    assert set(_peers(AntSeedSource(CATALOG).offers_sync("antseed"))) == {"cheap", "other"}


def test_diff_on_any_name_of_a_family_excludes_the_seller_for_that_family_only():
    # `qwen3_235b_a22b` and `qwen3-235b-a22b` are two names of one family
    _seed_market([_peer("twice", 0, FAMILY, "qwen3_235b_a22b", "other-model"), _peer("other", 2)])
    seed_verdicts([("twice", "qwen3_235b_a22b", "DIFF", 38)])
    offers = AntSeedSource(CATALOG).offers_sync("antseed")
    assert _peers(offers) == ["other"]
    assert _peers(offers, "other-model") == ["twice"]


def test_a_verdict_of_one_seller_does_not_touch_another_selling_the_same_name():
    _seed_market([_peer("a", 1), _peer("b", 1)])
    seed_verdicts([("a", FAMILY, "DIFF", 38)])
    assert _peers(AntSeedSource(CATALOG).offers_sync("antseed")) == ["b"]


def test_same_ranks_a_seller_as_trusted_without_matches_of_our_own():
    _seed_market([_peer("plain", 1), _peer("zz-audited", 1)])
    seed_verdicts([("zz-audited", FAMILY, "SAME", 38)])
    assert _peers(AntSeedSource(CATALOG).offers_sync("antseed"))[0] == "zz-audited"


def test_two_local_mismatches_exclude_a_seller_despite_a_live_same():
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    seed_verdicts([("cheap", FAMILY, "SAME", 38)])
    assert "cheap" in _peers(AntSeedSource(CATALOG).offers_sync("antseed"))
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO route_observations (ts, provider_id, model_family, served_by, ok, model_match)"
                     " SELECT %s, 'antseed', %s, 'cheap', true, false FROM generate_series(1, 2)",
                     (int(time.time() * 1000), FAMILY))
    assert _peers(AntSeedSource(CATALOG).offers_sync("antseed")) == ["other"]


def test_no_verdict_changes_nothing():
    _seed_market([_peer("a", 1), _peer("b", 2)])
    plain = AntSeedSource(CATALOG).offers_sync("antseed")
    assert _peers(plain) == ["a", "b"]


# ---- the ranking rule --------------------------------------------------------------

def _row(peer, price, service=FAMILY, verdict=None, matches=0, mismatches=0):
    return {"peer_id": peer, "service": service, "price_in": price, "price_out": price,
            "_price_ratio": 1.0, "_health_tier": 0, "_verdict": verdict,
            "_route_health": {"model_matches": matches, "model_mismatches": mismatches,
                              "successes": 0, "failures": 0}}


def test_model_trust_table():
    trust = seller_score.model_trust
    assert trust({}, "DIFF") == 0
    assert trust({"model_matches": 9}, "DIFF") == 0          # our own matches do not outweigh it
    assert trust({}, "SAME") == 1
    assert trust({"model_mismatches": 1}, "SAME") == 1
    assert trust({"model_mismatches": 2}, "SAME") == 0
    for none in (None, "UNDETERMINED", "NONE", ""):         # no effect: our own check decides
        assert trust({}, none) is None
        assert trust({"model_matches": 2}, none) == 1
        assert trust({"model_mismatches": 2}, none) == 0


def test_select_drops_diff_and_prefers_same_over_unexplored():
    rows = [_row("diff", 0, verdict="DIFF", matches=5), _row("zsame", 1, verdict="SAME"), _row("anone", 1)]
    kept = [r["peer_id"] for r in seller_score.select(rows, 3)]
    assert kept == ["zsame", "anone"]


def test_same_applies_only_to_the_exact_service_name():
    # the seller's cheapest name carries no verdict, so the seller is not trusted
    rows = [_row("p", 1, service="cheap-name"), _row("p", 2, service="audited-name", verdict="SAME"),
            _row("q", 1.5, verdict="SAME")]
    first = seller_score.select(rows, 2)[0]
    assert first["peer_id"] == "q"


# ---- the store and the dashboard -----------------------------------------------------

def test_seller_verdicts_returns_live_reads_within_the_age_limit():
    now = int(time.time() * 1000)
    seed_verdicts([("fresh", "m", "SAME", 38)], read_at=now - 1000)
    seed_verdicts([("old", "m", "DIFF", 38)], read_at=now - DAY_MS - 1000)
    got = host_store.seller_verdicts()
    assert set(got["verdicts"]) == {("fresh", "m")}
    assert got["verdicts"][("fresh", "m")]["verdict"] == "SAME"
    assert host_store.seller_verdict_reads()["old"] == now - DAY_MS - 1000   # shown, though it has no effect


def test_market_book_shows_the_published_verdict_and_read_time_also_for_an_excluded_offer():
    _seed_market([_peer("bad", 0), _peer("good", 1), _peer("unknown", 2)])
    now = int(time.time() * 1000)
    seed_verdicts([("bad", FAMILY, "DIFF", 38), ("good", FAMILY, "SAME", 38)], read_at=now - 5000,
                  reads={"unknown": now - 9000})
    from conftest import seed_buyer_status
    seed_buyer_status("antseed", pinned_peer_id="bad")
    book = {r["seller"]: r for r in AntSeedSource(CATALOG).market_book()["rows"]}
    assert book["bad"]["published_verdict"] == {
        "verdict": "DIFF", "excluded": True, "valid_until_epoch": 38, "read_at": now - 5000}
    assert book["bad"]["model_verification"]["antseed"]["trust"] == 0
    assert book["bad"]["tradable_via"] == []
    assert book["good"]["published_verdict"]["verdict"] == "SAME"
    assert book["good"]["model_verification"]["antseed"]["trust"] == 1
    assert book["unknown"]["published_verdict"] == {
        "verdict": None, "excluded": False, "valid_until_epoch": None, "read_at": now - 9000}


def test_a_cleared_verdict_row_is_not_returned():
    seed_verdicts([("a", "m", "SAME", 38)])
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE seller_verdicts SET verdict = 'NONE'")
    assert host_store.seller_verdicts()["verdicts"] == {}


def test_the_source_checks_the_age_of_its_cached_verdicts_at_every_use():
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    now = int(time.time() * 1000)
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)], read_at=now - DAY_MS + 5_000)
    source = AntSeedSource(CATALOG)
    assert _peers(source.offers_sync("antseed")) == ["other"]
    # no refresh happens, yet 24 hours after the read the verdict stops counting
    source._verdict_cache = {k: {**v, "read_at": now - DAY_MS - 1} for k, v in source._verdict_cache.items()}
    assert set(_peers(source.offers_sync("antseed"))) == {"cheap", "other"}


def test_a_new_read_reaches_the_source_only_through_its_refresh():
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    source = AntSeedSource(CATALOG)
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)])
    assert set(_peers(source.offers_sync("antseed"))) == {"cheap", "other"}
    source.refresh_verdicts()
    assert _peers(source.offers_sync("antseed")) == ["other"]


def test_a_dropped_alias_keeps_excluding_the_seller_in_routing_and_in_the_market():
    # the DIFF is on a name the seller no longer advertises: only the other name is listed
    _seed_market([_peer("twice", 0, FAMILY), _peer("other", 2)])
    seed_verdicts([("twice", "qwen3_235b_a22b", "DIFF", 38)])
    from conftest import seed_buyer_status
    seed_buyer_status("antseed", pinned_peer_id="twice")
    source = AntSeedSource(CATALOG)
    assert _peers(source.offers_sync("antseed")) == []     # pinned to the excluded seller
    row = next(r for r in source.market_book()["rows"] if r["seller"] == "twice")
    assert row["published_verdict"]["excluded"] is True and row["published_verdict"]["verdict"] is None
    assert row["tradable_via"] == [] and row["model_verification"]["antseed"]["trust"] == 0


def test_an_inconclusive_audit_is_shown_with_its_read_time_and_changes_nothing():
    _seed_market([_peer("unsure", 1), _peer("plain", 1)])
    now = int(time.time() * 1000)
    seed_verdicts([("unsure", FAMILY, "UNDETERMINED", 38)], read_at=now - 3000)
    source = AntSeedSource(CATALOG)
    assert set(_peers(source.offers_sync("antseed"))) == {"unsure", "plain"}
    assert _peers(source.offers_sync("antseed")) == ["plain", "unsure"]       # as without it: by name
    book = {r["seller"]: r for r in source.market_book()["rows"]}
    assert book["unsure"]["published_verdict"] == {
        "verdict": "UNDETERMINED", "excluded": False, "valid_until_epoch": 38, "read_at": now - 3000}
    assert book["unsure"]["model_verification"]["antseed"]["trust"] is None


# ---- a buyer's snapshot carries the verdicts too -----------------------------------------

def _snapshot(peers, verdicts, read_at=None):
    from tenant_providers import BuyerSnapshot
    now = int(time.time() * 1000)
    at = now if read_at is None else read_at
    offers = [{"peer_id": p["peerId"], "service": s, "price_in": sp["inputUsdPerMillion"],
               "price_out": sp["outputUsdPerMillion"], "price_cached_in": None, "max_concurrency": 5,
               "reputation": None, "last_seen": 1, "last_reached_at": None, "observed_at": now}
              for p in peers for pr in p["providerPricing"].values() for s, sp in pr["services"].items()]
    return BuyerSnapshot({"peer_offers": offers, "buyer_status": None, "seller_verdicts": [
        {"peer_id": peer, "service": service, "verdict": verdict, "valid_until_epoch": 38, "read_at": at}
        for peer, service, verdict in verdicts]})


def test_a_snapshot_excludes_a_diff_seller_and_ranks_an_exact_same():
    peers = [_peer("cheap", 0), _peer("other", 2), _peer("plain", 1), _peer("zz-audited", 1)]
    plain = AntSeedSource(CATALOG, store=_snapshot(peers, []))
    assert _peers(plain.offers_sync("antseed"))[:2] == ["cheap", "plain"]
    store = _snapshot(peers, [("cheap", FAMILY, "DIFF"), ("zz-audited", FAMILY, "SAME")])
    offers = _peers(AntSeedSource(CATALOG, store=store).offers_sync("antseed"))
    assert "cheap" not in offers
    assert offers.index("zz-audited") < offers.index("plain")


def test_a_snapshot_verdict_works_for_the_exact_name_and_expires_after_24_hours():
    peers = [_peer("p", 1, "qwen3_235b_a22b", FAMILY), _peer("q", 1)]
    # a DIFF on the other name of one family excludes the seller for the family
    store = _snapshot(peers, [("p", "qwen3_235b_a22b", "DIFF")])
    assert _peers(AntSeedSource(CATALOG, store=store).offers_sync("antseed")) == ["q"]
    stale = _snapshot(peers, [("p", "qwen3_235b_a22b", "DIFF")], read_at=int(time.time() * 1000) - DAY_MS - 1000)
    assert set(_peers(AntSeedSource(CATALOG, store=stale).offers_sync("antseed"))) == {"p", "q"}


# ---- a failed refresh, expiry by epoch, and what the market says of freshness --------------

def _seed_epoch(epoch):
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO seller_verdict_epoch (id, epoch, observed_at) VALUES (TRUE, %s, 0)"
                     " ON CONFLICT (id) DO UPDATE SET epoch = EXCLUDED.epoch", (epoch,))


def test_a_failed_refresh_keeps_a_fresh_exclusion_and_a_clear_removes_it(monkeypatch):
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    now = int(time.time() * 1000)
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)], read_at=now - 3_600_000)
    source = AntSeedSource(CATALOG)
    assert _peers(source.offers_sync("antseed")) == ["other"]

    def broken():
        raise RuntimeError("database offline")
    monkeypatch.setattr(host_store, "_get_pool", broken)
    assert host_store.seller_verdicts() is None            # unreadable, not empty
    source.refresh_verdicts()
    monkeypatch.undo()
    assert _peers(source.offers_sync("antseed")) == ["other"]

    # a successful read that finds the verdict cleared removes it
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE seller_verdicts SET verdict = 'NONE'")
    source.refresh_verdicts()
    assert set(_peers(source.offers_sync("antseed"))) == {"cheap", "other"}


def test_a_failed_refresh_does_not_extend_the_24_hour_limit(monkeypatch):
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    now = int(time.time() * 1000)
    seed_verdicts([("cheap", FAMILY, "DIFF", 38)], read_at=now - DAY_MS + 5_000)
    source = AntSeedSource(CATALOG)
    monkeypatch.setattr(host_store, "seller_verdicts", lambda *a, **k: None)
    source.refresh_verdicts()
    assert _peers(source.offers_sync("antseed")) == ["other"]
    source._verdict_cache = {k: {**v, "read_at": now - DAY_MS - 1} for k, v in source._verdict_cache.items()}
    source.refresh_verdicts()
    assert set(_peers(source.offers_sync("antseed"))) == {"cheap", "other"}


def test_the_latest_epoch_ends_a_verdict_that_was_not_read_again():
    _seed_market([_peer("cheap", 0), _peer("other", 2), _peer("sure", 1)])
    seed_verdicts([("cheap", FAMILY, "DIFF", 38), ("sure", FAMILY, "SAME", 40)])
    _seed_epoch(37)
    source = AntSeedSource(CATALOG)
    assert "cheap" not in _peers(source.offers_sync("antseed"))
    _seed_epoch(38)                                         # the DIFF expired; the SAME is still live
    source.refresh_verdicts()
    offers = _peers(source.offers_sync("antseed"))
    assert "cheap" in offers and offers.index("sure") < offers.index("other")
    assert set(source._verdicts()) == {("sure", FAMILY)}
    _seed_epoch(5)                                          # never moves back
    source.refresh_verdicts()
    assert set(source._verdicts()) == {("sure", FAMILY)}


def test_a_snapshot_applies_the_epoch_too():
    peers = [_peer("cheap", 0), _peer("other", 2)]
    store = _snapshot(peers, [("cheap", FAMILY, "DIFF")])
    assert _peers(AntSeedSource(CATALOG, store=store).offers_sync("antseed")) == ["other"]
    store.data["seller_verdict_epoch"] = 38
    assert set(_peers(AntSeedSource(CATALOG, store=store).offers_sync("antseed"))) == {"cheap", "other"}


def test_the_market_shows_when_the_verdict_was_read_not_when_the_seller_was():
    _seed_market([_peer("bad", 0)])
    now = int(time.time() * 1000)
    # the counts were read a moment ago, the service an hour ago (its read since failed)
    seed_verdicts([("bad", FAMILY, "DIFF", 38)], read_at=now - 3_600_000, reads={"bad": now - 1000})
    row = AntSeedSource(CATALOG).market_book()["rows"][0]
    assert row["published_verdict"]["verdict"] == "DIFF"
    assert row["published_verdict"]["read_at"] == now - 3_600_000


@pytest.mark.parametrize(("refreshers", "expected"), [("0", ["other"]), ("1", ["cheap", "other"])])
def test_a_running_router_rereads_verdicts_without_the_full_refreshers(monkeypatch, refreshers, expected):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import serve
    import sources

    class Host:
        invalidated = []

        def set_discover_hook(self, hook):
            self.discover = hook

        def update_metrics(self, *_args):
            pass

        def invalidate_discovery(self, discovery_id):
            self.invalidated.append(discovery_id)

    monkeypatch.setenv("RUN_SOURCE_REFRESHERS", refreshers)
    monkeypatch.setenv("RUN_WALLET_KEEPER", "0")
    monkeypatch.setattr(sources, "VERDICTS_REFRESH_S", 0.01)
    monkeypatch.setattr(sources, "start_refresh_tasks", lambda *_a: [])   # they reread verdicts themselves
    _seed_market([_peer("cheap", 0), _peer("other", 2)])
    source, host, app = AntSeedSource(CATALOG), Host(), FastAPI()
    serve.attach_sources(app, host, catalog=CATALOG, registry=[source])
    with TestClient(app):
        assert set(_peers(source.offers_sync("antseed"))) == {"cheap", "other"}
        seed_verdicts([("cheap", FAMILY, "DIFF", 38)])   # the first poll of the sidecar comes later
        deadline = time.time() + 1
        while time.time() < deadline and _peers(source.offers_sync("antseed")) != ["other"]:
            time.sleep(0.02)
        assert sorted(_peers(source.offers_sync("antseed"))) == expected
    assert ("antseed" in host.invalidated) is (refreshers == "0")


def test_a_failed_verdict_refresh_does_not_stop_the_loop():
    import asyncio
    import sources

    class Source:
        name, provider_ids = "antseed", ["antseed"]

        def refresh_verdicts(self):
            raise RuntimeError("store down")

    asyncio.run(sources.refresh_verdicts_once(None, Source()))
    assert sources.start_verdicts_refresh(None, [object()]) == []
