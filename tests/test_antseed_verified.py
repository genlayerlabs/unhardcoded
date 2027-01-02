"""`model_verified`: a policy can require sellers whose offered service has a live
published SAME verdict, and the shortlist makes sure such sellers are offered."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import host_store  # noqa: E402
import seller_score  # noqa: E402
from llm_router_host import LLMRouterHost  # noqa: E402
from sources.antseed import AntSeedSource  # noqa: E402
from conftest import seed_buyer_status, seed_peer_offers as _seed_market, seed_route_obs, seed_verdicts  # noqa: E402
from test_antseed_verdicts import CATALOG, DAY_MS, FAMILY, _peer, _row  # noqa: E402

STRICT = ["policy", ["and", ["meets_req"],
                     ["or", ["not", ["provider_eq", "antseed"]], ["is", "model_verified"]]],
          ["neg", ["normalize", ["field", "price_in"]]],
          ["argmax"], ["id"], ["always", {"action": "next_candidate"}]]
PLAIN = ["policy", ["and", ["meets_req"], ["provider_eq", "antseed"]], *STRICT[2:]]


@pytest.fixture(autouse=True)
def _clean(host_store_clean):
    yield


def _offers(**kw):
    return {o["peer_id"]: o for o in AntSeedSource(CATALOG).offers_sync("antseed") if o["model_family"] == FAMILY}


def _mismatches(peer, n=2):
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO route_observations (ts, provider_id, model_family, served_by, ok, model_match)"
                     " SELECT %s, 'antseed', %s, %s, true, false FROM generate_series(1, %s)",
                     (int(time.time() * 1000), FAMILY, peer, n))


# ---- the field -------------------------------------------------------------------------

def test_only_a_live_published_same_makes_an_offer_verified():
    _seed_market([_peer(p, 1) for p in ("same", "diff", "unknown", "none")])
    seed_verdicts([("same", FAMILY, "SAME", 38), ("diff", FAMILY, "DIFF", 38),
                   ("unknown", FAMILY, "UNDETERMINED", 38)])
    assert {p: o["model_verified"] for p, o in _offers().items()} == {
        "same": True, "unknown": False, "none": False}  # a DIFF seller is not offered at all


def test_our_own_matches_never_verify():
    _seed_market([_peer("ours", 1)])
    seed_route_obs("antseed", FAMILY, "ours", ok=True, n=5)
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE route_observations SET model_match = true")
    assert _offers()["ours"]["model_verified"] is False


def test_an_expired_or_stale_verdict_does_not_verify():
    _seed_market([_peer("a", 1), _peer("b", 1)])
    now = int(time.time() * 1000)
    seed_verdicts([("a", FAMILY, "SAME", 38)], read_at=now - DAY_MS - 60_000)  # read over 24 hours ago
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO seller_verdict_epoch (id, epoch, observed_at) VALUES (TRUE, 38, 0)")
    seed_verdicts([("b", FAMILY, "SAME", 38)])  # read now, but its epoch has passed
    assert [o["model_verified"] for o in _offers().values()] == [False, False]


def test_two_local_mismatches_override_a_same():
    _seed_market([_peer("liar", 1), _peer("fine", 1)])
    seed_verdicts([("liar", FAMILY, "SAME", 38), ("fine", FAMILY, "SAME", 38)])
    assert _offers()["liar"]["model_verified"] is True
    _mismatches("liar")
    assert "liar" not in _offers()
    assert _offers()["fine"]["model_verified"] is True


def test_one_local_mismatch_does_not_override_a_same():
    _seed_market([_peer("a", 1)])
    seed_verdicts([("a", FAMILY, "SAME", 38)])
    _mismatches("a", 1)
    assert _offers()["a"]["model_verified"] is True


# ---- the shortlist ---------------------------------------------------------------------

def test_the_best_verified_sellers_are_added_to_the_best_of_all():
    _seed_market([_peer(f"cheap{i}", 1 + i / 10) for i in range(3)] + [_peer("verified", 50), _peer("verified2", 60)])
    seed_verdicts([("verified", FAMILY, "SAME", 38), ("verified2", FAMILY, "SAME", 38)])
    offers = _offers()
    assert {"verified", "verified2"} <= set(offers)  # N = 3 of each group: 2 verified exist, so both are in
    assert len(offers) <= 6


def test_a_family_has_at_most_twice_n_offers_and_a_seller_in_both_groups_counts_once():
    # p0-p4 are unverified and cheap, p5-p9 are verified and 100 times dearer
    _seed_market([_peer(f"p{i}", 1 + i / 10 if i < 5 else 100 + i) for i in range(10)])
    assert set(_offers()) == {"p0", "p1", "p2"}
    seed_verdicts([(f"p{i}", FAMILY, "SAME", 38) for i in range(5, 10)])
    offers = _offers()
    assert {"p5", "p6", "p7"} <= set(offers) and len(offers) <= 6
    assert {p for p, o in offers.items() if o["model_verified"]} == {"p5", "p6", "p7"}
    seed_verdicts([(f"p{i}", FAMILY, "SAME", 38) for i in range(5)])  # every seller verified: one group
    assert len(_offers()) == 3


def test_a_seller_with_two_names_is_offered_once_under_its_verified_name():
    # `qwen3_235b_a22b` and `qwen3-235b-a22b` are two names of one family
    _seed_market([_peer("twice", 1, FAMILY, "qwen3_235b_a22b"), _peer("other", 5)])
    seed_verdicts([("twice", "qwen3_235b_a22b", "SAME", 38)])
    rows = [o for o in AntSeedSource(CATALOG).offers_sync("antseed") if o["peer_id"] == "twice"]
    assert [(o["wire_model_id"], o["model_verified"]) for o in rows] == [("qwen3_235b_a22b", True)]
    # without a verdict the cheaper name keeps winning, and nothing is verified
    with host_store._get_pool().connection() as conn:
        conn.execute("DELETE FROM seller_verdicts")
    rows = [o for o in AntSeedSource(CATALOG).offers_sync("antseed") if o["peer_id"] == "twice"]
    assert [o["model_verified"] for o in rows] == [False] and len(rows) == 1


def test_select_unit_rules():
    unverified = [_row(f"c{i}", 1 + i / 10) for i in range(3)]
    kept = [r["peer_id"] for r in seller_score.select(unverified + [_row("v", 40, verdict="SAME")], 3)]
    assert "v" in kept and len(kept) == 3  # it takes the place of a proven seller
    kept = [r["peer_id"] for r in seller_score.select(unverified + [_row(f"v{i}", 40 + i, verdict="SAME") for i in range(5)], 3)]
    assert len(kept) <= 6 and {"v0", "v1", "v2"} <= set(kept)
    assert [r["peer_id"] for r in seller_score.select(unverified, 3)] == ["c0", "c1", "c2"]
    for verdict in ("DIFF", "UNDETERMINED", None):
        assert not seller_score.verified(_row("x", 1, verdict=verdict))
    assert seller_score.verified(_row("x", 1, verdict="SAME", mismatches=1))
    assert not seller_score.verified(_row("x", 1, verdict="SAME", mismatches=2))
    assert not seller_score.verified(_row("x", 1, matches=5))
    # the verified name wins over a cheaper one of the same seller
    both = [_row("s", 1, service="cheap-name"), _row("s", 9, service="good-name", verdict="SAME")]
    assert [r["service"] for r in seller_score.select(both, 3)] == ["good-name"]


# ---- the policy ------------------------------------------------------------------------

def _host(source, clock=None):
    host = LLMRouterHost(router_path=ROOT / "core" / "router.lua", config_path=ROOT / "config.live.lua",
                         metrics_path=ROOT / "metrics.live.lua",
                         env=__import__("test_live_wiring").LIVE_TEST_ENV.copy(), now_ms=clock or (lambda: int(time.time() * 1000)))

    def discover(did):
        if did == "antseed":
            return {"ok": True, "fetched_at_ms": int(time.time() * 1000), "offers": source.offers_sync(did)}
        return {"ok": False, "error": "x"}
    host.set_discover_hook(discover)
    host.init()
    host.update_metrics("__credits", "antseed", {"free_credits_remaining_usd": 5})
    return host


def _rank(host, policy, invalidate=True):
    if invalidate:
        host.invalidate_discovery("antseed")
    ranked, _ = host.rank({"policy_ir": policy, "requirements": {"context": 8000}})
    return [r["candidate"]["offer"]["peer_id"] for r in ranked
            if (r["candidate"].get("offer") or {}).get("model_family") == FAMILY]


def test_a_strict_policy_reaches_the_verified_seller_behind_three_cheaper_ones():
    _seed_market([_peer(f"cheap{i}", 1 + i / 10) for i in range(3)] + [_peer("verified", 50)])
    seed_buyer_status("antseed", deposits_available="5", deposits_reserved="0", wallet_address="0x0")
    host = _host(AntSeedSource(CATALOG))
    assert _rank(host, STRICT) == []  # nothing verified yet
    seed_verdicts([("verified", FAMILY, "SAME", 38)])
    host = _host(AntSeedSource(CATALOG))
    assert _rank(host, STRICT) == ["verified"]
    # a policy that does not use the field is not filtered by it, and sees the extra seller
    plain = set(_rank(host, PLAIN))
    assert "verified" in plain and plain <= {"cheap0", "cheap1", "cheap2", "verified"} and len(plain) > 1


def test_the_field_is_in_the_vocabulary_and_admitted_in_a_route_policy():
    import raw_policy
    import policy_schema
    host = _host(AntSeedSource(CATALOG))
    assert {"const": "model_verified", "description": "Model verified. Defaults to false when absent."} \
        in policy_schema.policy_schema(host)["$defs"]["BoolField"]["oneOf"]
    normalized, _ = raw_policy.admit(host, {"policy_ir": STRICT})
    assert normalized["policy_ir"][0] == "policy"


def test_a_cached_offer_stops_being_verified_at_the_read_deadline_and_ordinary_policies_keep_it():
    _seed_market([_peer("a", 5), _peer("b", 1)])
    seed_buyer_status("antseed", deposits_available="5", deposits_reserved="0", wallet_address="0x0")
    seed_verdicts([("a", FAMILY, "SAME", 38)], read_at=int(time.time() * 1000) - DAY_MS + 3000)
    skew = [0]
    host = _host(AntSeedSource(CATALOG), clock=lambda: int(time.time() * 1000) + skew[0])
    assert _rank(host, STRICT) == ["a"]
    skew[0] = 3500  # the same host and discovery cache; the verdict is now over 24 hours old
    assert _rank(host, STRICT, invalidate=False) == []
    assert set(_rank(host, PLAIN, invalidate=False)) == {"a", "b"}


def _warm(peers, verdicts, clock=None, read_at=None):
    """A host whose discovery cache is warm after an initial refresh, so that a missed
    invalidation by the next refresh cannot be hidden by the constructor's own state."""
    import asyncio
    import sources as sources_mod
    _seed_market(peers)
    seed_buyer_status("antseed", deposits_available="5", deposits_reserved="0", wallet_address="0x0")
    seed_verdicts(verdicts, read_at=read_at)
    source = AntSeedSource(CATALOG)
    host = _host(source, clock=clock)
    asyncio.run(sources_mod.refresh_once(host, CATALOG, source))
    assert _rank(host, STRICT) == [verdicts[0][0]]
    return host, source, lambda: asyncio.run(sources_mod.refresh_once(host, CATALOG, source))


def test_a_refresh_that_ends_a_verdict_drops_the_cached_offers():
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO seller_verdict_epoch (id, epoch, observed_at) VALUES (TRUE, 37, 0)")
    host, _, refresh = _warm([_peer("a", 5), _peer("b", 1)], [("a", FAMILY, "SAME", 38)])
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE seller_verdict_epoch SET epoch = 38")
    assert _rank(host, STRICT, invalidate=False) == ["a"]  # the cache still holds it until a refresh
    refresh()
    assert _rank(host, STRICT, invalidate=False) == []
    assert set(_rank(host, PLAIN, invalidate=False)) == {"a", "b"}


def test_a_refresh_that_excludes_a_seller_drops_the_cached_offers_whatever_the_cause():
    two_names = [_peer("a", 5, FAMILY, "qwen3_235b_a22b"), _peer("b", 1)]
    host, _, refresh = _warm(two_names, [("a", FAMILY, "SAME", 38)])
    _mismatches("a")  # 2 of our own mismatches override the SAME
    assert _rank(host, STRICT, invalidate=False) == ["a"]
    refresh()
    assert _rank(host, STRICT, invalidate=False) == []
    assert _rank(host, PLAIN, invalidate=False) == ["b"]


def test_a_refresh_that_adds_a_diff_on_another_name_drops_the_cached_offers():
    two_names = [_peer("a", 5, FAMILY, "qwen3_235b_a22b"), _peer("b", 1)]
    host, _, refresh = _warm(two_names, [("a", FAMILY, "SAME", 38)])
    with host_store._get_pool().connection() as conn:
        conn.execute("INSERT INTO seller_verdicts (peer_id, service, verdict, valid_until_epoch, epoch, read_at)"
                     " VALUES ('a', 'qwen3_235b_a22b', 'DIFF', 38, 0, %s)", (int(time.time() * 1000),))
    assert _rank(host, STRICT, invalidate=False) == ["a"]
    refresh()
    assert _rank(host, STRICT, invalidate=False) == []
    assert _rank(host, PLAIN, invalidate=False) == ["b"]


def test_a_renewed_verdict_replaces_the_deadline_of_the_cached_offers():
    skew = [0]
    host, _, refresh = _warm([_peer("a", 5), _peer("b", 1)], [("a", FAMILY, "SAME", 38)],
                             clock=lambda: int(time.time() * 1000) + skew[0],
                             read_at=int(time.time() * 1000) - DAY_MS + 30_000)
    with host_store._get_pool().connection() as conn:
        conn.execute("UPDATE seller_verdicts SET read_at = %s", (int(time.time() * 1000),))  # renewed
    refresh()
    skew[0] = 30_500  # past the old deadline, within the 60 s discovery cache
    assert _rank(host, STRICT, invalidate=False) == ["a"]


@pytest.mark.parametrize("verified_share", [0, 1])
def test_scoring_work_is_bounded_when_the_groups_overlap(monkeypatch, verified_share):
    calls = []
    real = seller_score._surcharge
    monkeypatch.setattr(seller_score, "_surcharge", lambda row: calls.append(1) or real(row))
    rows = [_row(f"p{i}", 1 + i / 1000, verdict="SAME" if verified_share else None) for i in range(1000)]
    assert len(seller_score.select(rows, 3)) == 3
    assert len(calls) == 1000  # one score per seller, whatever the groups are


@pytest.mark.parametrize("cause", ["diff", "mismatches"])
def test_a_seller_that_appears_between_refreshes_is_dropped_by_the_next_one(cause):
    import asyncio
    import sources as sources_mod
    _seed_market([_peer("b", 1)])
    seed_buyer_status("antseed", deposits_available="5", deposits_reserved="0", wallet_address="0x0")
    seed_verdicts([("a", FAMILY, "SAME", 38)])
    source = AntSeedSource(CATALOG)
    host = _host(source)
    refresh = lambda: asyncio.run(sources_mod.refresh_once(host, CATALOG, source))  # noqa: E731
    refresh()  # a is not in the market yet: the background shortlist omits it
    _seed_market([_peer("a", 5), _peer("b", 1)])
    assert _rank(host, STRICT) == ["a"]  # a request caches a shortlist that holds it
    if cause == "diff":
        with host_store._get_pool().connection() as conn:
            conn.execute("UPDATE seller_verdicts SET verdict = 'DIFF'")
    else:
        _mismatches("a")
    refresh()  # the background shortlist omits a again, equal to the previous one
    assert _rank(host, STRICT, invalidate=False) == []
    assert _rank(host, PLAIN, invalidate=False) == ["b"]
