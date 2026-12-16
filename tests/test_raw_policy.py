"""Routes written as a raw policy term, admitted and ranked by the real engine."""
import asyncio
import copy
import json

import pytest

from llm_router_host import LLMRouterHost
from saas_routes import compile_intent, preview
from tests.test_saas_routes import ROOT, intent, tenant_host  # noqa: F401

ABORT = ["always", {"action": "abort"}]


def term(gate=("meets_req",), scorer=("zero",), selector=("ordered",), xform=("id",), failure=ABORT):
    return ["policy", list(gate), list(scorer), list(selector), list(xform), failure]


def raw(policy=None, **kwargs):
    return {"kind": "policy_ir", "policy_ir": term() if policy is None else policy, "timeout_seconds": 8, **kwargs}


def weighted(*families):
    weights = [100, 10, 1]
    return term(
        ["and", ["meets_req"], ["not", ["is", "disabled"]], ["cmp", "success_rate", "ge", .2],
         ["or", *(["family_eq", family] for family in families)]],
        ["add", *(["scale", weight, ["gate", ["family_eq", family], ["lit", 1]]]
                  for weight, family in zip(weights, families)),
         ["scale", .25, ["neg", ["normalize", ["field", "price_in"]]]]],
        ["argmax"], ["id"], ["always", {"action": "next_candidate"}])


def test_weighted_families_rank_by_preference(tenant_host):  # noqa: F811
    out = preview(tenant_host, raw(weighted("basic", "primary", "backup")))
    assert [row["family"] for row in out["ranked"]] == ["basic", "primary", "backup"]
    assert out["excluded"] == [] and out["task_previews"] == []
    assert out["execution"] == {"timeout_ms": 8000, "first_token_timeout_ms": 8000, "task_policies": {}}


def test_compiled_guided_policy_keeps_its_identity(tenant_host):  # noqa: F811
    guided = preview(tenant_host, intent(goal="cost"))
    pasted = preview(tenant_host, raw(guided["policy_ir"]))
    assert pasted["policy_id"] == guided["policy_id"]
    assert pasted["ranked"] == guided["ranked"]


def test_timeouts(tenant_host):  # noqa: F811
    out = preview(tenant_host, raw(timeout_seconds=22, first_token_timeout_seconds=7))
    assert out["execution"]["timeout_ms"] == 22000
    assert out["execution"]["first_token_timeout_ms"] == 7000


@pytest.mark.parametrize("change", [
    {"timeout_seconds": 0}, {"timeout_seconds": 51}, {"timeout_seconds": True}, {"timeout_seconds": 1.5},
    {"first_token_timeout_seconds": 9}, {"first_token_timeout_seconds": 0}, {"goal": "cost"},
    {"targets": "all"}])
def test_invalid_settings_are_refused(tenant_host, change):  # noqa: F811
    with pytest.raises(ValueError):
        preview(tenant_host, raw(**change))


def deep(levels, gate=("meets_req",)):
    gate = list(gate)
    for _ in range(levels):
        gate = ["not", gate]
    return term(gate)


@pytest.mark.parametrize("policy, message", [
    ({}, "policy"), ("policy", "policy"), ([], "policy"), (["flow", {}], "policy"), (["meets_req"], "policy"),
    (term(["unknown_op"]), "unknown op 'unknown_op'"),
    (term(["cmp", "no_such_field", "ge", 1]), "no_such_field"),
    (term(["cmp", "price_in", "le", float("inf")]), "number"),
    (term(["cmp", "price_in", "le", 10 ** 400]), "number"),
    (term(xform=["custom", "nothing"]), "nothing"),
    (term(xform=["set_param", "base_url", "http://example.test"]), "base_url"),
    (term()[:5], "argument"),
    (term(["and", ["meets_req"], None, ["cmp", "price_in", "le", 1]]), "null"),
    (term(["or", *[["meets_req"]] * 300]), "256"),
    (term(["family_eq", "x" * 100_000]), "large"),
    (deep(40), "depth"), (deep(5000), "depth"),
    (term(["cmp", "price_in", "le", 1e19]), "number"), (term(["cmp", "price_in", "ge", -(2 ** 63)]), "number"),
    (term(["is", "fact:internal"]), "fact:internal"), (term(["not", ["cmp", "credits", "ge", 1]]), "credits"),
    (term(scorer=["field", "credits"]), "credits"),
    (deep(28, ["unknown_op"]), "unknown op"),
    (term(failure=["always", {"action": "x.lua: y"}]), "Action.action invalid"),
    (term(failure=["always", {"action": [1]}]), "Action.action invalid"),
])
def test_invalid_policies_are_refused_with_a_reason(tenant_host, policy, message):  # noqa: F811
    with pytest.raises(ValueError, match=message) as caught:
        preview(tenant_host, raw(policy))
    text = str(caught.value)
    assert "0x" not in text
    assert "stack traceback" not in text and ".lua:" not in text.partition("invalid")[0] and len(text) < 400


@pytest.mark.parametrize("xform", [
    ["set_param", "timeout_ms", 50_001], ["set_param", "timeout_ms", 0], ["set_param", "timeout_ms", "soon"],
    ["set_param", "first_token_timeout_ms", 50_001], ["jitter", "timeout_ms", 5],
    ["inject_seed", "timeout_ms"], ["clamp_param", "timeout_ms", 1, 1e9],
    ["seq", ["set_param", "temperature", 0], ["when", ["meets_req"], ["set_param", "timeout_ms", 1e9]]]])
def test_a_policy_cannot_lift_the_attempt_limit(tenant_host, xform):  # noqa: F811
    with pytest.raises(ValueError, match="timeout"):
        preview(tenant_host, raw(term(xform=xform)))


@pytest.mark.parametrize("name, value", [
    ("max_tokens", "many"), ("max_tokens", 0), ("max_tokens", 1.5), ("seed", True), ("top_k", "x"),
    ("temperature", "hot"), ("top_p", True), ("reasoning_effort", 3), ("reasoning_effort", "from_ctx")])
def test_parameters_have_the_type_the_provider_expects(tenant_host, name, value):  # noqa: F811
    with pytest.raises(ValueError, match=name):
        preview(tenant_host, raw(term(xform=["seq", ["id"], ["when", ["meets_req"], ["set_param", name, value]]])))


@pytest.mark.parametrize("xform, message", [
    (["clamp_param", "max_tokens", 1.5, 1.5], "max_tokens"), (["clamp_param", "max_tokens", -5, -1], "max_tokens"),
    (["clamp_param", "reasoning_effort", 1, 2], "reasoning_effort"), (["jitter", "max_tokens", 3], "max_tokens"),
    (["jitter", "reasoning_effort", 1], "reasoning_effort"), (["inject_seed", "max_tokens"], "seed")])
def test_transforms_keep_the_parameter_type(tenant_host, xform, message):  # noqa: F811
    with pytest.raises(ValueError, match=message):
        preview(tenant_host, raw(term(xform=xform)))


def test_arguments_that_are_not_operations(tenant_host):  # noqa: F811
    preview(tenant_host, raw(term(xform=["seq", ["filter_text", ["is"]], ["filter_image", ["field"]]])))
    preview(tenant_host, raw(term(selector=["chain", [{"provider": "openai", "model": "basic"}]])))
    preview(tenant_host, raw(term(selector=["chain", []])))


def test_parameters_are_accepted(tenant_host):  # noqa: F811
    preview(tenant_host, raw(term(xform=["seq", ["set_param", "max_tokens", 400], ["set_param", "temperature", 0],
                                         ["set_param", "top_p", .5], ["set_param", "reasoning_effort", "low"],
                                         ["clamp_param", "max_tokens", 1, 400], ["clamp_param", "top_p", 0, .9],
                                         ["jitter", "temperature", .2], ["inject_seed", "seed"]])))


def test_numbers_survive_postgresql(tenant_host):  # noqa: F811
    """JSONB stores 1e15 as an integer and drops a negative zero."""
    sent = preview(tenant_host, raw(term(["and", ["cmp", "price_in", "le", 1e15], ["cmp", "price_out", "ge", -0.0],
                                          ["cmp", "context", "le", 9e18]])))
    stored = json.loads(json.dumps(sent["policy_ir"]).replace("1000000000000000.0", "1000000000000000")
                        .replace("9e+18", str(int(9e18))).replace("-0.0", "0.0"))
    again = preview(tenant_host, raw(stored))
    assert again["policy_id"] == sent["policy_id"]
    assert tenant_host.rank({"policy_ir": stored})[0]


def test_the_policy_never_reaches_another_provider(tenant_host):  # noqa: F811
    out = preview(tenant_host, raw(term(["provider_eq", "platform_only"])))
    assert out["ranked"] == []


def test_execution_follows_the_policy(tenant_host):  # noqa: F811
    calls = []

    async def provider(request):
        calls.append((request["model_family"], request["timeout_ms"]))
        if request["model_family"] == "basic":
            return {"ok": False, "error": "unavailable", "error_kind": "server_error"}
        return {"ok": True, "latency_ms": 10, "response": {"text": "ok", "tokens_in": 2, "tokens_out": 2}}

    tenant_host.set_async_call_hook(provider)
    out = preview(tenant_host, raw(weighted("basic", "backup", "primary"), timeout_seconds=22))
    result = asyncio.run(tenant_host.execute_async({
        "policy_ir": out["policy_ir"], "timeout_ms": out["execution"]["timeout_ms"],
        "messages": [{"role": "user", "content": "hello"}]}))
    assert result["ok"], result
    assert calls == [("basic", 22000), ("backup", 22000)]


def test_preview_does_not_change_the_intent(tenant_host):  # noqa: F811
    sent = raw(weighted("primary", "backup"))
    before = copy.deepcopy(sent)
    preview(tenant_host, sent)
    assert sent == before


def test_live_configuration_fields_and_seller_gate():
    base = LLMRouterHost(ROOT / "core/router.lua", ROOT / "config.live.lua", enforce_provider_auth=False)
    base.init()
    host = base.for_tenant(7, {"OPENAI_API_KEY": "test"})
    gate = ["and", ["meets_req"], ["not", ["is", "disabled"]], ["cmp", "bench_intelligence", "ge", .35],
            ["or", ["not", ["provider_eq", "antseed"]], ["cmp", "reputation_score", "gt", 95],
             ["served_by_eq", "peer"]]]
    scorer = ["gate", ["not", ["is", "breaker_open"]], ["neg", ["normalize", ["field", "price_out"]]]]
    out = preview(host, raw(term(gate, scorer, ["top_k", 4, ["argmax"]])))
    assert len(out["policy_id"]) == 64


def test_guided_intents_are_not_affected():
    with pytest.raises(ValueError):
        compile_intent(raw())
