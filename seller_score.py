"""Which AntSeed sellers of a model the router offers to the policy.

Sellers are compared by what an answer is expected to cost: the real price times
a surcharge for each risk. Only repeated failures can outweigh a price that is
many times lower."""
from __future__ import annotations

from statistics import median

# Reputation stands in for this many calls until we have our own.
_PRIOR_CALLS = 2
# The assumed success rate at reputation 0. It is 1 at reputation 100.
_UNKNOWN_SUCCESS_RATE = 0.5
# A failed call also costs time, hence more than its share of the price.
_FAILURE_EXPONENT = 2
_MIN_SUCCESS_RATE = 0.15
_FAST_MS = 20_000
_MAX_SLOW = 2.0
_STALE = 2.0
# Input is usually the larger part of a call.
_INPUT_WEIGHT = 0.75
# Below this part of the middle price, sellers differ only by risk.
_PRICE_FLOOR = 0.05
_FAILED_TIER = 2


def _success_rate(successes: int, failures: int, prior: float) -> float:
    return (successes + _PRIOR_CALLS * prior) / (successes + failures + _PRIOR_CALLS)


def _price(row: dict) -> float:
    blended = _INPUT_WEIGHT * row["price_in"] + (1 - _INPUT_WEIGHT) * row["price_out"]
    return blended * row["_price_ratio"]


def model_trust(route: dict, verdict: str | None = None) -> int | None:
    """What is known of whether a seller serves the model it advertises.
    `verdict` is the live published verdict for this exact service name, or None.
    A DIFF excludes whatever our own check saw. Two contradictions of our own
    override a SAME and any number of prior matches. No evidence (including
    pre-migration successes) leaves model identity unexplored."""
    misses = route.get("model_mismatches", 0)
    if verdict == "DIFF" or misses >= 2:
        return 0
    if verdict == "SAME":
        return 1
    if not misses and route.get("model_matches", 0) >= 2:
        return 1
    return None


def _trust(row: dict) -> int | None:
    return model_trust(row.get("_route_health") or {}, row.get("_verdict"))


def verified(row: dict) -> bool:
    """True only for a live published SAME on the offered name that our own check
    does not override. Matches of our own check never make it true."""
    return row.get("_verdict") == "SAME" and _trust(row) == 1


def _surcharge(row: dict) -> float:
    reputation = min(max(row.get("reputation") or 0, 0), 100) / 100
    prior = _UNKNOWN_SUCCESS_RATE + (1 - _UNKNOWN_SUCCESS_RATE) * reputation
    route, peer = row.get("_route_health") or {}, row.get("_peer_health") or {}
    counts = [(route.get(key) or 0, peer.get(key) or 0) for key in ("successes", "failures")]
    other_models = _success_rate(*(max(total - own, 0) for own, total in counts), prior)
    rate = _success_rate(*(own for own, _ in counts), other_models)
    slow = min(max((row.get("_latency_ms") or 0) / _FAST_MS, 1), _MAX_SLOW)
    stale = _STALE if row.get("_reachability_tier") == 2 else 1
    # Transport reliability and evidence about the model are independent.
    identity_risk = 1 if _trust(row) == 1 else 2
    return identity_risk * slow * stale / max(rate, _MIN_SUCCESS_RATE) ** _FAILURE_EXPONENT


def _rank(cheapest: dict[str, dict], floor: float, surcharge: dict[str, float]) -> list[str]:
    return sorted(cheapest, key=lambda p: (
        max(_price(cheapest[p]), floor) * surcharge[p], surcharge[p], _price(cheapest[p]), p))


def _pick(cheapest: dict[str, dict], top_n: int) -> set[str]:
    """The `top_n` places among sellers (one row each): a third to proven
    sellers, the rest by expected cost."""
    floor = _PRICE_FLOOR * median(map(_price, cheapest.values()))
    surcharge = {peer: _surcharge(row) for peer, row in cheapest.items()}
    ranked = _rank(cheapest, floor, surcharge)
    places = max(1, top_n // 3) if top_n > 1 else 0
    safe = sorted((p for p in ranked if cheapest[p]["_health_tier"] != _FAILED_TIER),
                  key=lambda p: (_trust(cheapest[p]) != 1,
                                 cheapest[p]["_health_tier"], 0 if cheapest[p]["_health_tier"] == 0 else surcharge[p]))
    reserved = set(safe[:places])
    return reserved | set([p for p in ranked if p not in reserved][:top_n - len(reserved)])


def select(rows: list[dict], top_n: int) -> list[dict]:
    """One row of each of at most `top_n` sellers, lowest expected cost first,
    plus the best `top_n` sellers with a verified row, ranked the same way: a
    family has at most twice `top_n` offers. A seller is offered once, under a
    verified name when it has one, else under its cheapest. A third of the places
    of each group goes to proven sellers, then to the least risky untried ones,
    so that cheap dead sellers cannot hide every working one."""
    cheapest: dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: (not verified(r), _price(r), r["service"])):
        if _trust(row) == 0:
            continue
        cheapest.setdefault(row["peer_id"], row)
    if not cheapest:
        return []
    kept = _pick(cheapest, top_n)
    strict = {p: r for p, r in cheapest.items() if verified(r)}
    if strict:
        kept |= _pick(strict, top_n)
    floor = _PRICE_FLOOR * median(map(_price, cheapest.values()))
    surcharge = {peer: _surcharge(row) for peer, row in cheapest.items()}
    return [cheapest[p] for p in _rank(cheapest, floor, surcharge) if p in kept]
