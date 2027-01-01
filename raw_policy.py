"""Admit a route's Σ_pol term as its owner wrote it."""
import json
import re

from lupa import LuaError

import provider_spend

KIND = "policy_ir"
ERROR_CODE = "invalid_policy"
MAX_TIMEOUT_SECONDS = 50  # shim.DEFAULT_REQUEST_DEADLINE_MS
# Ranking runs on the event loop for every candidate, and adds the host envelope to the term.
_MAX_NODES = 256
_MAX_DEPTH = 32
_MAX_BYTES = 64 * 1024
_MAX_NUMBER = 2 ** 63  # PostgreSQL returns larger floats as integers that Lua cannot hold.
_FIELDS = {"kind", "policy_ir", "timeout_seconds", "first_token_timeout_seconds", "protocol",
           "fallback_max_price_ratio"}
_PROTOCOLS = ("chat", "decisions")
_TIMEOUTS = ("timeout_ms", "first_token_timeout_ms")
_DATA = {"filter_text", "filter_image", "chain"}  # Their arguments are not operations.
_INTEGERS = {"max_tokens": 1, "top_k": 0, "seed": None}
_LUA_PREFIX = re.compile(r"^.*?\.lua:\d+: (ir: )?")
_LUA_ADDRESS = re.compile(r"\b(table|function|userdata|thread): 0x[0-9a-f]+")


class PolicyError(ValueError):
    """A reason that is safe to show to the policy's author."""


def _check_shape(value):
    """Bound the value before any recursive code reads it."""
    level, nodes = [value], 0
    for _ in range(_MAX_DEPTH + 2):  # An operation can end in a record that holds a list.
        children = []
        for item in level:
            if item is None:
                # Lua drops nil, so ["and", gate, null, gate] could lose a gate.
                raise PolicyError("The policy must not contain null.")
            if isinstance(item, (dict, list)):
                nodes += 1
                children.extend(item.values() if isinstance(item, dict) else item)
            elif isinstance(item, (int, float)) and not abs(item) < _MAX_NUMBER:
                raise PolicyError("The policy contains a number that is too large.")
        if nodes > _MAX_NODES:
            raise PolicyError(f"The policy has too many operations. The limit is {_MAX_NODES}.")
        if not children:
            break
        level = children
    else:
        raise PolicyError(f"The policy exceeds the maximum depth of {_MAX_DEPTH}.")
    if len(json.dumps(value)) > _MAX_BYTES:
        raise PolicyError(f"The policy is too large. The limit is {_MAX_BYTES // 1024} KiB.")


def _check_fields(term):
    """Refuse fields that describe the operator's accounts instead of a model."""
    op, args = term[0], term[1:]
    if op in ("is", "cmp", "field") and (args[0] == "credits" or args[0].startswith("fact:")):
        raise PolicyError(f"A route cannot use the field '{args[0]}'.")
    if op in _DATA:
        return
    for arg in args:
        if isinstance(arg, list):
            _check_fields(arg)


def _seconds(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise PolicyError(f"{name} must be a whole number of seconds from 1 to {maximum}.")
    return value * 1000


def _check_parameter(name, value):
    if name in _INTEGERS:
        minimum = _INTEGERS[name]
        if type(value) is not int or minimum is not None and value < minimum:
            raise PolicyError(f"{name} must be a whole number{'' if minimum is None else f' of at least {minimum}'}.")
    elif name == "reasoning_effort":
        if not isinstance(value, str) or value == "from_ctx":  # The engine reads "from_ctx" as the seed.
            raise PolicyError(f"{name} must be an effort level.")
    elif type(value) not in (int, float):
        raise PolicyError(f"{name} must be a number.")


def _check_xform(xform):
    op, args = xform[0], xform[1:]
    if op == "seq":
        for step in args:
            _check_xform(step)
    elif op == "when":
        _check_xform(args[1])
    elif args and args[0] in _TIMEOUTS:
        maximum = MAX_TIMEOUT_SECONDS * 1000
        if op != "set_param" or type(args[1]) not in (int, float) or not 1 <= args[1] <= maximum:
            raise PolicyError(f"A policy can only set {args[0]} with set_param, from 1 to {maximum}.")
    elif op == "set_param":
        _check_parameter(*args)
    elif op == "clamp_param":
        for bound in args[1:]:
            _check_parameter(args[0], bound)
    elif op == "inject_seed" and args[0] != "seed":
        raise PolicyError("inject_seed can only set seed.")
    elif op == "jitter" and (args[0] in _INTEGERS or args[0] == "reasoning_effort"):
        raise PolicyError(f"A policy cannot use jitter with {args[0]}.")


def _reason(exc):
    reason = _LUA_PREFIX.sub("", str(exc).splitlines()[0])
    reason = _LUA_ADDRESS.sub(lambda match: f"a {match[1]}", reason)
    # The reason follows the path to the mistake, which can be long.
    return reason if len(reason) <= 300 else f"…{reason[-300:]}"


def admit(host, intent):
    """Return the normalized policy and the execution settings of its attempts."""
    if unknown := intent.keys() - _FIELDS:
        raise PolicyError(f"A route written as JSON does not support: {', '.join(sorted(unknown))}.")
    protocol = intent.get("protocol", "chat")
    if protocol not in _PROTOCOLS:
        raise PolicyError(f"protocol must be one of: {', '.join(_PROTOCOLS)}.")
    timeout = _seconds(intent.get("timeout_seconds", 8), "timeout_seconds", MAX_TIMEOUT_SECONDS)
    first_token = intent.get("first_token_timeout_seconds")
    first_token = timeout if first_token is None else _seconds(
        first_token, "first_token_timeout_seconds", timeout // 1000)
    try:
        price_ratio = provider_spend.price_ratio(intent.get("fallback_max_price_ratio"))
    except ValueError as exc:
        raise PolicyError(str(exc)) from None
    term = intent.get("policy_ir")
    if not isinstance(term, list) or not term or term[0] != "policy":
        raise PolicyError('The policy must be a JSON array that starts with "policy".')
    _check_shape(term)
    try:
        normalized = host.normalize_policy(term, admit=True)
    except LuaError as exc:
        raise PolicyError(f"Invalid policy: {_reason(exc)}") from None
    _check_fields(normalized["policy_ir"])
    _check_xform(normalized["policy_ir"][4])
    return normalized, {"timeout_ms": timeout, "first_token_timeout_ms": first_token,
                        **({"protocol": protocol} if protocol != "chat" else {}),
                        **({"fallback_max_price_ratio": price_ratio} if price_ratio is not None else {})}
