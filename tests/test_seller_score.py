import seller_score


def _seller(peer, price, *, reputation=50, successes=0, failures=0, peer_successes=None,
            peer_failures=None, latency_ms=None, reachability=1):
    return {"peer_id": peer, "service": "m", "_health_tier": 0 if successes else 1, "price_in": price, "price_out": price,
            "reputation": reputation, "_price_ratio": 1.0, "_latency_ms": latency_ms,
            "_reachability_tier": reachability,
            "_route_health": {"successes": successes, "failures": failures},
            "_peer_health": {"successes": successes if peer_successes is None else peer_successes,
                             "failures": failures if peer_failures is None else peer_failures}}


def _keep(rows, top_n):
    return [r["peer_id"] for r in seller_score.select(rows, top_n)]


def test_reputation_cannot_outweigh_a_60_times_lower_price():
    rows = [_seller("famous", 1.13, reputation=100), _seller("cheap", 0.018, reputation=0)]
    assert _keep(rows, 1) == ["cheap"]


def test_reputation_decides_between_similar_prices():
    rows = [_seller("unknown", 0.10, reputation=5), _seller("famous", 0.12, reputation=65)]
    assert _keep(rows, 1) == ["famous"]


def test_a_missing_reputation_counts_as_0():
    rows = [_seller("none", 0.1, reputation=None), _seller("some", 0.1, reputation=10)]
    assert _keep(rows, 1) == ["some"]


def test_own_calls_outweigh_reputation():
    rows = [_seller("famous", 0.1, reputation=100, failures=5),
            _seller("proven", 0.1, reputation=0, successes=20)]
    assert _keep(rows, 1) == ["proven"]


def test_failures_on_other_models_count_until_this_model_has_calls():
    rows = [_seller("failing", 0.1, peer_failures=10), _seller("new", 0.15)]
    assert _keep(rows, 1) == ["new"]
    rows[0] = _seller("failing", 0.1, successes=20, peer_successes=20, peer_failures=10)
    assert _keep(rows, 1) == ["failing"]


def test_slow_and_unreachable_sellers_cost_more():
    assert _keep([_seller("slow", 0.1, latency_ms=80_000), _seller("fast", 0.12, latency_ms=3_000)], 1) == ["fast"]
    assert _keep([_seller("gone", 0.1, reachability=2), _seller("here", 0.15, reachability=0)], 1) == ["here"]


def test_the_real_price_counts():
    rows = [{**_seller("overbilling", 0.10), "_price_ratio": 1.4}, _seller("honest", 0.12)]
    assert _keep(rows, 1) == ["honest"]


def test_a_free_seller_that_fails_does_not_win():
    rows = [_seller("free", 0, failures=20), _seller("a", 0.1), _seller("b", 0.1)]
    assert _keep(rows, 1) == ["a"]
    rows[0] = _seller("free", 0)
    assert _keep(rows, 1) == ["free"]


def test_cheap_unknown_sellers_cannot_take_every_place():
    rows = [_seller(f"dead{i:02}", 0.001) for i in range(30)] + [_seller("proven", 8, successes=3)]
    kept = _keep(rows, 10)
    assert "proven" in kept and len(kept) == 10


def test_a_seller_that_just_failed_gets_no_reserved_place():
    rows = [_seller(f"new{i:02}", 0.001) for i in range(30)]
    rows.append({**_seller("failing", 8, successes=3, failures=1), "_health_tier": 2})
    assert "failing" not in _keep(rows, 10)


def test_keeps_the_best_service_of_each_seller():
    rows = [_seller("a", 0.1), _seller("a", 0.05), _seller("b", 0.2)]
    kept = seller_score.select(rows, 3)
    assert [(r["peer_id"], r["price_in"]) for r in kept] == [("a", 0.05), ("b", 0.2)]


def test_one_failure_does_not_hide_a_60_times_cheaper_seller():
    rows = [_seller(f"famous{i}", 1.13, reputation=100) for i in range(10)]
    rows.append({**_seller("cheap", 0.018, reputation=0, failures=1, reachability=2), "_health_tier": 2})
    assert "cheap" in _keep(rows, 3) and "cheap" in _keep(rows, 10)


def test_without_proven_sellers_the_least_risky_one_gets_a_place():
    rows = [_seller(f"new{i:02}", 0.001, reputation=0) for i in range(30)]
    rows.append(_seller("famous", 1, reputation=100))
    assert "famous" in _keep(rows, 10) and "famous" in _keep(rows, 2)


def test_many_services_of_one_seller_do_not_move_the_middle_price():
    rows = [_seller("cheap", 0.01, reputation=0), _seller("other", 0.5, reputation=100)]
    rows += [{**_seller("flood", 100), "service": f"m{i}"} for i in range(5)] + [_seller("flood", 0.5)]
    assert _keep(rows, 1) == ["cheap"]


def test_risk_decides_between_free_sellers():
    rows = [_seller(f"dead{i}", 0, failures=30) for i in range(3)] + [_seller("famous", 0, reputation=100)]
    assert _keep(rows, 1) == ["famous"]


def test_keeps_a_proven_seller_even_with_2_places():
    rows = [_seller(f"new{i}", 0.001) for i in range(5)] + [_seller("proven", 8, successes=60)]
    assert "proven" in _keep(rows, 2)


def test_model_evidence_is_separate_from_success_or_reputation():
    a, b = [_seller(peer, price, successes=100, reputation=100)
            for peer, price in (("unverified", 1), ("verified", 1.2))]
    assert seller_score.model_trust(a["_route_health"]) is None
    b["_route_health"]["model_matches"] = 2
    assert _keep([a, b], 1) == ["verified"]
    b["_route_health"]["model_mismatches"] = 2
    assert _keep([a, b], 3) == ["unverified"]
