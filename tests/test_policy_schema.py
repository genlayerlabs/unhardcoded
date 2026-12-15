"""Differential checks against the pinned engine and the host's live vocabulary."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from lupa import LuaError

import auto_policies
import control_plane_client as cp
import policy_templates
from llm_router_host import LLMRouterHost, _to_py
from policy_schema import policy_schema, render
from saas_routes import compile_intent
from shim import _DEFAULT_COMPACT_POLICY, create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def host():
    return LLMRouterHost(ROOT / "core/router.lua", ROOT / "config.live.lua", env={})


@pytest.fixture(scope="module")
def validator(host):
    return Draft202012Validator(policy_schema(host))


def test_committed_schema(host):
    Draft202012Validator.check_schema(policy_schema(host))
    assert (ROOT / "policy.schema.json").read_text() == render(host), (
        "Run python policy_schema.py > policy.schema.json"
    )


def policy(slot, value):
    term = ["policy", ["top"], ["zero"], ["ordered"], ["id"], ["always", {"action": "abort"}]]
    term[slot] = value
    return term


def test_golden_and_shipped_policies(host, validator):
    vectors = json.loads((ROOT / "core/tests/golden/sigma_pol_v2.json").read_text())
    terms = [_DEFAULT_COMPACT_POLICY]
    for vector in vectors["vectors"]:
        term = vector["term"]
        sort = host.router.ir.sig.ops[term[0]].out
        slots = {"Pred": 1, "Scorer": 2, "Selector": 3, "Xform": 4, "FailPlan": 5}
        terms.append(term if sort == "Policy" else policy(slots[sort], term))

    terms.extend(json.loads(path.read_text()) for path in (ROOT / "policies").glob("*.json"))
    terms.extend(_to_py(p.policy_ir) for p in host.config.profiles.values() if p.policy_ir)
    for template in policy_templates.template_catalog():
        options = {"family": "test"} if template["id"] == "cheapest-family" else {}
        terms.append(policy_templates.build_policy_template(template["id"], options)[0])
    terms.extend(auto_policies.compile_policy(p["id"]) for p in auto_policies.catalog())
    for goal in ("reliability", "speed", "quality", "cost"):
        for targets in ("all", ["openai|primary", "anthropic|backup"]):
            terms.append(compile_intent({"targets": targets, "goal": goal, "workload": "agent"}))
    for term in terms:
        normalized = host.normalize_policy(term, admit=True)
        validator.validate(term)
        validator.validate(normalized["policy_ir"])


@pytest.mark.parametrize(
    "slot,value",
    [
        (1, ["is", "fact:review.v2-ok"]),
        (1, ["is", "cache_hot"]),
        (2, ["clamp", 3, -1, ["lit", -2.5]]),
        (3, ["sample", -0.5]),
        (3, ["chain", [{"provider_id": "p", "model_family": "m"}]]),
        (3, ["chain", [{"provider": "p", "provider_id": 1, "model": "m"}]]),
        (3, ["chain", {}]),
        (3, ["chain", {"ignored": 1}]),
        (5, ["always", {"action": "abort", "backoff_ms": {"first": 1}}]),
        (3, ["chain", []]),
        (4, ["filter_text", ["step", {"x": -1}]]),
        (4, ["set_param", "seed", False]),
        (
            5,
            [
                "always",
                {
                    "action": "abort",
                    "attempts": 0,
                    "backoff_ms": 1.5,
                    "open_breaker_ms": -1,
                    "extra": 0.1,
                },
            ],
        ),
        (5, ["always", {"action": "retry_same", "attempts": 10, "backoff_ms": [0, 60000]}]),
    ],
)
def test_admitted(host, validator, slot, value):
    term = policy(slot, value)
    normalized = host.normalize_policy(term, admit=True)
    validator.validate(term)
    validator.validate(normalized["policy_ir"])


@pytest.mark.parametrize(
    "slot,value",
    [
        (0, "unknown"),
        (1, ["zero"]),
        (1, ["top", True]),
        (1, ["and"]),
        (1, ["not"]),
        (1, ["or", ["top"], ["zero"]]),
        (1, ["is", "missing"]),
        (1, ["is", "fact:-bad"]),
        (1, ["is", "price_in"]),
        (1, ["tier_eq", "missing"]),
        (1, ["cmp", "context", "=", 1]),
        (1, ["cmp", "context", "eq", True]),
        (2, ["field", "disabled"]),
        (2, ["field", "unknown"]),
        (2, ["lit", "1"]),
        (3, ["top_k", 0, ["ordered"]]),
        (3, ["top_k", 1.5, ["ordered"]]),
        (3, ["chain", [{"provider": "p"}]]),
        (3, ["chain", [{"provider": "p", "model": "m", "extra": 1}]]),
        (4, ["inject_seed", "unknown"]),
        (4, ["set_param", "seed", []]),
        (4, ["filter_image", [{"nested": {}}]]),
        (4, ["filter_text", ["x"] * 65]),
        (5, ["always", {}]),
        (5, ["always", {"action": "unknown"}]),
        *(
            (5, ["always", {"action": "abort", key: value}])
            for key, value in [
                ("extra", True),
                ("then_action", "unknown"),
                ("attempts", -1),
                ("attempts", 11),
                ("attempts", 0.5),
                ("backoff_ms", -1),
                ("backoff_ms", [60001]),
                ("backoff_ms", [0] * 17),
            ]
        ),
    ],
)
def test_rejected(host, validator, slot, value):
    term = policy(slot, value)
    with pytest.raises(LuaError):
        host.normalize_policy(term, admit=True)
    assert not validator.is_valid(term)


def test_engine_only_limits(host, validator):
    deep = ["top"]
    for _ in range(64):
        deep = ["not", deep]
    for reason, term in [
        ("depth", policy(1, deep)),
        ("node count", policy(1, ["and"] + [["top"]] * 4096)),
        ("byte length", policy(1, ["family_eq", "é" * 129])),
        ("custom", policy(4, ["custom", "unregistered"])),
    ]:
        assert reason in validator.schema["description"]
        with pytest.raises(LuaError):
            host.normalize_policy(term, admit=True)
        assert validator.is_valid(term)


def test_endpoint_uses_authenticated_router_config(monkeypatch, tmp_path):
    cfg = tmp_path / "custom.lua"
    cfg.write_text(
        f'local c = dofile("{ROOT}/tests/fixtures/saas.lua")\n'
        'c.fields.special = {sort="Bool", default=false}\n'
        'c.tier_order = {"local"}\nreturn c'
    )
    host = LLMRouterHost(ROOT / "core/router.lua", cfg, env={})
    host.init()
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "http://unused.test")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", "test")
    client = TestClient(create_app(host))
    path = "/x/saas/policy-schema"
    tenant = {"x-llm-router-tenant": "1"}
    secret = {"x-internal-secret": "test"}
    for headers in ({}, tenant, secret, {**tenant, "x-internal-secret": "wrong"}):
        assert client.get(path, headers=headers).status_code == 403
    response = client.get(path, headers={**tenant, **secret})
    assert response.status_code == 200
    validator = Draft202012Validator(response.json())
    term = policy(1, ["and", ["is", "special"], ["tier_eq", "local"]])
    host.normalize_policy(term, admit=True)
    validator.validate(term)
    assert not validator.is_valid(policy(1, ["tier_eq", "partner"]))
    assert not validator.is_valid(policy(2, ["field", "bench_coding"]))
