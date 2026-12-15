"""Regenerate with python policy_schema.py > policy.schema.json."""

import json

from internal_api import _FACT_NAME
from llm_router_host import LLMRouterHost


# Only help text lives here. The signature owns membership and argument sorts.
HELP = {
    "top": "Accept every candidate.",
    "bot": "Reject every candidate.",
    "and": "Require all predicates.",
    "or": "Require at least one predicate.",
    "not": "Invert a predicate.",
    "meets_req": "Check the request requirements.",
    "scope_matches": "Check the requested routing scope.",
    "is": "Test a boolean field.",
    "cmp": "Compare a numeric field with a constant.",
    "tier_eq": "Match a provider tier.",
    "min_tier": "Require at least this tier.",
    "family_eq": "Match a model family.",
    "provider_eq": "Match a provider ID.",
    "served_by_eq": "Match the serving peer or direct provider.",
    "has_cap": "Require a named capability.",
    "zero": "Assign zero score.",
    "add": "Sum scores.",
    "scale": "Multiply a score by a constant.",
    "gate": "Score zero when the predicate fails.",
    "neg": "Subtract the score from one.",
    "normalize": "Rescale scores across candidates by their minimum and maximum.",
    "clamp": "Bound the score between two values.",
    "field": "Read a numeric field as a score.",
    "lit": "Assign a constant score.",
    "argmax": "Order by descending score.",
    "ordered": "Keep the input order.",
    "sample": "Sample by rank at the supplied temperature.",
    "chain": "Try listed provider and model pairs in order.",
    "prefer": "Put matching candidates first using the inner ordering.",
    "top_k": "Keep the first k candidates from the inner ordering.",
    "id": "Leave the request unchanged.",
    "seq": "Apply transformations in order.",
    "set_param": "Set a request parameter.",
    "inject_seed": "Set a parameter from the request seed.",
    "clamp_param": "Bound a parameter between two values.",
    "jitter": "Perturb a numeric parameter.",
    "filter_text": "Apply a text filter recipe.",
    "filter_image": "Apply an image filter recipe.",
    "custom": "Apply a host-registered transformation.",
    "when": "Transform only when the predicate holds.",
    "always": "Use this action for every failure.",
    "override": "Replace the action for one failure reason.",
    "policy": "Filter, score, select, transform and handle failures.",
}


def ref(sort):
    return {"$ref": f"#/$defs/{sort}"}


def _fields(schema, sort):
    choices = []
    for name, decl in sorted(schema.decls.items()):
        if decl.sort == sort:
            label = name.replace("_", " ").capitalize()
            fallback = "infinity" if decl.default == float("inf") else json.dumps(decl.default)
            choices.append(
                {"const": name, "description": f"{label}. Defaults to {fallback} when absent."}
            )
    if sort == "Bool":
        # The host resolves these lazily through the declarations' metatable.
        choices.append(
            {
                "type": "string",
                "pattern": rf"^fact:{_FACT_NAME.pattern}(?![\s\S])",
                "description": "A named provider fact.",
            }
        )
    return {"oneOf": choices}


def _parameters(ir, schema, actions):
    """Translate term.lua's check_param and record checks to JSON constraints."""
    limits = ir.term.LIMITS
    size = limits.max_param_entries
    string = {"type": "string", "maxLength": limits.max_string_len}
    number = {"type": "number"}
    backoff = {**number, "minimum": 0, "maximum": limits.max_backoff_ms}
    tiers = sorted(schema.tier_rank)
    verb = {"enum": sorted(actions)}
    action = {
        "type": "object",
        "required": ["action"],
        "maxProperties": size,
        "propertyNames": string,
        "additionalProperties": number,
        "properties": {
            "action": verb,
            "then_action": verb,
            "attempts": {"type": "integer", "minimum": 0, "maximum": limits.max_retry_attempts},
            "open_breaker_ms": number,
            "backoff_ms": {
                "oneOf": [
                    backoff,
                    {"type": "array", "items": backoff, "maxItems": limits.max_backoff_entries},
                    # check_action iterates tables with pairs, including maps.
                    {
                        "type": "object",
                        "additionalProperties": backoff,
                        "maxProperties": limits.max_backoff_entries,
                    },
                ]
            },
        },
    }
    # check_chain reads primary or alias, ignoring a shadowed alias.
    pairs = [("provider", "provider_id"), ("model", "model_family")]
    entry = {
        "type": "object",
        "additionalProperties": False,
        "properties": {key: {} for pair in pairs for key in pair},
        "allOf": [
            {
                "if": {"required": [primary], "properties": {primary: {"not": {"const": False}}}},
                "then": {"properties": {primary: string}},
                "else": {"required": [alias], "properties": {alias: string}},
            }
            for primary, alias in pairs
        ],
    }
    step = {
        "oneOf": [
            string,
            {
                "type": "object",
                "maxProperties": size,
                "propertyNames": string,
                "additionalProperties": number,
            },
            {"type": "array", "maxItems": 0},
        ]
    }

    def sequence(item):
        # ipairs sees a string-keyed table as an empty sequence. Empty Lua
        # arrays also round-trip through the host as {}.
        return {
            "oneOf": [
                {"type": "array", "items": item, "maxItems": size},
                {"type": "object", "maxProperties": size},
            ]
        }

    return {
        "Num": number,
        "Count": {"type": "integer", "minimum": 1},
        "Rel": {"enum": sorted(ir.sig.RELS)},
        "Tier": {"enum": tiers} if tiers else False,
        "NumField": _fields(schema, "Num"),
        "BoolField": _fields(schema, "Bool"),
        "ParamName": {"enum": sorted(ir.term.PARAM_NAMES)},
        "Scalar": {**string, "type": ["string", "number", "boolean"]},
        **{
            sort: string
            for sort in ("Family", "Provider", "ServedBy", "Capability", "Sym", "FailReason")
        },
        "Action": action,
        "Recipe": sequence(step),
        "Chain": sequence(entry),
    }


def policy_schema(host):
    ir = host.router.ir
    defs = _parameters(ir, host.policy_field_schema(), host.router.dsl.sequence.ACTIONS)
    defs.update({sort: {"oneOf": []} for sort in ir.sig.OP_SORTS})
    for name, op in sorted(ir.sig.ops.items()):
        prefix = [{"const": name}]
        rule = {"type": "array", "prefixItems": prefix}
        if op.variadic:
            rule.update(minItems=2, items=ref(op.variadic))
        else:
            prefix.extend(ref(op.ins[i]) for i in range(1, len(op.ins) + 1))
            rule.update(minItems=len(prefix), items=False)
        # Validators collecting all oneOf errors otherwise descend into the
        # same subtree for every nonmatching recursive op (exponential cost).
        if op.variadic or any(ir.sig.OP_SORTS[arg] for arg in op.ins.values()):
            rule = {"if": {"type": "array", "prefixItems": prefix[:1]}, "then": rule, "else": False}
        rule["description"] = HELP[name]
        defs[op.out]["oneOf"].append(rule)

    limits = ir.term.LIMITS
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{ir.VERSION} routing policy",
        "description": (
            f"Engine admission is final. It checks maximum depth ({limits.max_depth}), "
            f"total node count ({limits.max_nodes}), UTF-8 byte length of short strings "
            f"({limits.max_string_len} bytes), finite machine numbers and registration "
            "of custom transforms."
        ),
        "$defs": defs,
        **ref("Policy"),
    }


def render(host):
    return json.dumps(policy_schema(host), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(render(LLMRouterHost("core/router.lua", "config.live.lua", env={})), end="")
