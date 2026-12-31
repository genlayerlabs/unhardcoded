"""Real-engine checks of product routing, not snapshots of the compiler."""
import pytest

from auto_policies import build_bundle, catalog, compile_policy
from test_policy_templates import template_host


def test_catalog_compiles_and_identity_is_stable(template_host):
    ids = [p["id"] for p in catalog()]
    assert len(ids) == len(set(ids)) == 15
    assert {"simple", "normal", "frontier"}.issubset(ids)
    a = build_bundle(template_host, ids)
    assert a == build_bundle(template_host, ids)
    assert all(len(p["policy_id"]) == 64 for p in a.values())


def test_difficulty_tiers_trade_benchmark_against_cost(template_host):
    """The same three models, the same limits: only the tier changes which wins.
    The host reads bench_intelligence per model family, as the live one does."""
    # cheap-low: free, 0.1. value: 0.8. frontier-expensive: 0.9, and here the dearest.
    template_host.update_metrics("openrouter", "frontier-expensive", {"price_in": 4, "price_out": 4})
    limits = {"allowed_models": ["openai_codex|cheap-low", "antseed|value",
                                 "openrouter|frontier-expensive"],
              "max_price_in": 5, "max_price_out": 5}

    def order(tier):
        ranked, _ = template_host.rank({"policy_ir": compile_policy(tier, limits)})
        return [row["candidate"]["model_family"] for row in ranked]

    assert order("simple")[0] == "cheap-low"
    assert order("frontier") == ["frontier-expensive", "value", "cheap-low"]
    # In between, the best benchmark is not worth twice the price of the next one.
    assert order("normal")[0] == "value"
    # A price limit still decides first: the frontier tier does not exceed it.
    ranked, _ = template_host.rank({"policy_ir": compile_policy("frontier", {**limits, "max_price_in": 3})})
    assert [row["candidate"]["model_family"] for row in ranked] == ["value", "cheap-low"]


def test_all_policies_preserve_price_and_provider_restrictions(template_host):
    for policy in catalog():
        term = compile_policy(policy["id"], {"max_price_in": 2, "max_price_out": 2,
                                          "allowed_models": ["antseed|family-a"]})
        ranked, _ = template_host.rank({"policy_ir": term})
        assert all(r["candidate"]["provider_id"] == "antseed" and
                   r["candidate"]["model_family"] == "family-a" for r in ranked)
    ranked, _ = template_host.rank({"policy_ir": compile_policy("general", {
        "max_price_in": 0, "max_price_out": 0, "allowed_models": ["antseed|family-a"]})})
    assert ranked == []


def test_unknown_prices_and_missing_capabilities_do_not_qualify(template_host):
    for name in ("general", "extraction", "vision"):
        ranked, _ = template_host.rank({"policy_ir": compile_policy(name)})
        assert all(r["candidate"]["provider_id"] != "unpriced" for r in ranked)
        if name != "general":
            assert ranked == []


def test_new_candidates_can_qualify_without_changing_policy(template_host):
    term = compile_policy("general")
    candidate = {"provider_id": "new-provider", "model_family": "new-model", "price_in": .01,
                 "price_out": .01, "capabilities": {"context": 128000}}
    before = template_host.normalize_policy(term, admit=True)
    ranked, _ = template_host.rank({"policy_ir": term, "extra_candidates": [candidate]})
    assert any(r["candidate"]["provider_id"] == "new-provider" for r in ranked)
    assert template_host.normalize_policy(term, admit=True) == before


def test_provider_order_respects_breakers_and_preserves_unlisted_scores(template_host):
    models = [f"{provider}|family-a" for provider in
              ("openai_codex", "antseed", "bedrock", "openrouter")]
    limits = {"allowed_models": models, "max_price_in": 5,
              "required_capabilities": ["supports_tools"]}

    def providers(constraints):
        ranked, _ = template_host.rank({"policy_ir": compile_policy("general", constraints)})
        return [row["candidate"]["provider_id"] for row in ranked]

    baseline = providers(limits)
    assert set(baseline) == {"openai_codex", "antseed", "bedrock", "openrouter"}
    preferred = baseline[-2:][::-1]
    ordered = {**limits, "provider_order": ["unpriced", *preferred]}
    assert providers(ordered) == preferred + baseline[:-2]
    assert providers({**ordered, "max_price_in": 2}) == baseline[:2]
    assert providers({**ordered, "required_capabilities": ["supports_vision"]}) == []

    state = template_host.dump_state()
    state["circuit_breakers"] = {preferred[0]: {
        "open": True, "opened_at_ms": 1000, "consecutive_failures": 4}}
    template_host.restore_state(state)
    assert providers(ordered) == [preferred[1], *baseline[:-2], preferred[0]]


def test_greybox_keeps_filters_scores_and_provider_order(template_host):
    limits = {"max_price_in": 2, "allowed_models": ["antseed|family-a", "bedrock|family-a"],
              "provider_order": ["bedrock", "antseed"]}
    plain = compile_policy("coding-agent", limits)
    # No mode and "none" are the same limits: the identities of routes already
    # published do not move.
    assert compile_policy("coding-agent", {**limits, "greybox_mode": "none"}) == plain
    timeout, recipe = ["set_param", "timeout_ms", 8000], ["filter_text", ["NFKC", "RmZeroWidth", "NormalizeWS"]]

    defensive = compile_policy("coding-agent", {**limits, "greybox_mode": "defensive"})
    assert defensive[:4] == plain[:4] and defensive[5] == plain[5]
    assert defensive[4] == ["seq", timeout, recipe, ["jitter", "temperature", .2]]

    stochastic = compile_policy("coding-agent", {**limits, "greybox_mode": "stochastic"})
    assert stochastic[:3] == plain[:3] and stochastic[5] == plain[5]
    assert stochastic[4] == ["seq", timeout, recipe]
    # Only the choice among equals is sampled. The breaker and the order of
    # providers still wrap it.
    assert stochastic[3] == ["prefer", ["not", ["is", "breaker_open"]],
                             ["prefer", ["provider_eq", "bedrock"],
                              ["prefer", ["provider_eq", "antseed"], ["sample", 1.0]]]]

    ids = set()
    for mode in ("none", "defensive", "stochastic"):
        term = compile_policy("coding-agent", {**limits, "greybox_mode": mode})
        ids.add(template_host.normalize_policy(term, admit=True)["policy_id"])
        ranked, _ = template_host.rank({"policy_ir": term})
        assert [row["candidate"]["provider_id"] for row in ranked] == ["bedrock", "antseed"]
    assert len(ids) == 3


@pytest.mark.parametrize("limits", [{"max_price_in": float("nan")}, {"max_price_out": -1},
    {"timeout_seconds": True}, {"priority": "ignore"}, {"required_capabilities": ["shell"]},
    {"allowed_models": ["invalid"]}, {"unknown": 1}, [], False, 0, "",
    {"provider_order": "openai"}, {"provider_order": ["openai", "openai"]},
    {"provider_order": [42]}, {"provider_order": [""]}, {"provider_order": ["a|b"]},
    {"provider_order": [str(i) for i in range(17)]},
    {"greybox_mode": "chain"}, {"greybox_mode": "DEFENSIVE"}, {"greybox_mode": 1}])
def test_invalid_limits_rejected(limits):
    with pytest.raises(ValueError):
        compile_policy("general", limits)
