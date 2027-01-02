"""
llm_router_host.py — reference Python embedding of router.lua via lupa.

Loads `router.lua` + `config.lua` (+ optional `metrics.lua`) into a Lua VM,
installs the `host` table the router needs for I/O, and exposes a small
Python API: init / info / rank / execute / dump_state.

`call_provider` defaults to a mock that returns canned responses keyed by
(provider_id, model_family). Tests inject responses via set_mock_response().
A real HTTP backend can be plugged in by passing call_provider=... .

Dependencies:
    pip install lupa>=2.0
    (real provider backends, optional: httpx boto3)
"""
from __future__ import annotations

from amounts import decimal_amount, token_cost, token_rates

import asyncio
import contextvars
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

import host_store
import provider_spend
import seller_bills
import seller_verification
from provider_facts import ProviderFacts
import route_reliability as _route_reliability
from request_needs import with_derived_needs
from byo_http import is_byo_buyer
from provider_adapters.anthropic import make_anthropic_async_call_provider
from provider_adapters.bedrock import make_bedrock_async_call_provider
from provider_adapters.common import (
    AsyncCallProviderHook,
    CallProviderHook,
    TokenProvider,
    _cached_tokens,
    _classify_from_map,
    _classify_status,
    _elapsed_ms,
    _err,
    _provider_error_message,
)
from provider_adapters.dispatcher import make_api_kind_dispatcher
from provider_adapters.diagnostics import bounded_diagnostics
from provider_adapters.google import make_google_async_call_provider
from provider_adapters.openai_compatible import (
    _PEER_GATES,
    _parse_openai_response,
    _prepare_openai_call,
    _resolve_auth_headers,
    make_async_call_provider,
    make_http_call_provider,
)

import lupa
from lupa import LuaRuntime

_PROVIDER_FACT_MAX_AGE_ENV = "ROUTER_PROVIDER_FACT_MAX_AGE_S"
_log = logging.getLogger(__name__)

__all__ = [
    "LLMRouterHost",
    "FlowAdmissionError",
    "CallProviderHook",
    "AsyncCallProviderHook",
    "DiscoverHook",
    "Logger",
    "Clock",
    "TokenProvider",
    "make_api_kind_dispatcher",
    "make_async_call_provider",
    "make_http_call_provider",
    "make_anthropic_async_call_provider",
    "make_bedrock_async_call_provider",
    "make_google_async_call_provider",
    "_PEER_GATES",
    "_cached_tokens",
    "_classify_from_map",
    "_classify_status",
    "_elapsed_ms",
    "_err",
    "_parse_openai_response",
    "_prepare_openai_call",
    "_provider_error_message",
    "_resolve_auth_headers",
]

DiscoverHook = Callable[[str], dict]
Logger = Callable[[str, str, dict], None]
Clock = Callable[[], int]

_AUTH_UNCONFIGURED = "auth_unconfigured"
# Host-side backstop for the engine's per-execution cap (core DEFAULTS).
_MAX_PROVIDER_ATTEMPTS = 32
_SECRET_PLACEHOLDERS = {"", "CHANGE_ME", "TODO", "TODO_CHANGE_ME", "PLACEHOLDER"}
_RELAY_API_KINDS = frozenset({"openai_compatible", "anthropic", "google"})


def _supports_relay(provider) -> bool:
    if (provider.discovery != "static" or provider.api_kind not in _RELAY_API_KINDS
            or not isinstance(provider.base_url, str)):
        return False
    try:
        url = urlsplit(provider.base_url)
        return url.scheme in {"http", "https"} and bool(url.hostname)
    except ValueError:
        return False


def _operator_local(provider: dict) -> bool:
    """Whether a provider endpoint is on the operator's own network."""
    import ipaddress
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(str(provider.get("base_url") or ""))
        host = (parts.hostname or "").rstrip(".").lower()
    except ValueError:
        return True
    if parts.scheme not in ("http", "https") or not host:
        return False  # no HTTP endpoint: the adapter's fixed public API (bedrock://, ...)
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return ("." not in host or host.endswith((".localhost", ".local", ".internal", ".svc"))
                or ".svc." in host)


def _secret_configured(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().upper() not in _SECRET_PLACEHOLDERS


class ManagedProviderUnavailable(ValueError):
    """A scoped grant names a provider the operator does not share."""


class FlowAdmissionError(ValueError):
    """A Σ_flow term rejected at admission (flow.check). The message is prefixed
    'flow: ' so the shim can classify it to 400 invalid_flow without importing
    this module — the flow twin of the core's 'ir: ' policy-admission errors."""


def _last_user_text(messages: list) -> str:
    """The flow's input: the last user message's text (string or content
    parts). The DAG's input node carries this verbatim."""
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(p.get("text", "") for p in c
                                if isinstance(p, dict) and p.get("type") == "text")
    return ""


# Discovery results read ahead (off the event loop) for the rank running in this
# context; None means every discover call goes to the hook, as for any request.
DISCOVERY_PREFETCH: contextvars.ContextVar = contextvars.ContextVar("discovery_prefetch", default=None)


class LLMRouterHost:
    def __init__(
        self,
        router_path: str | Path,
        config_path: str | Path,
        metrics_path: str | Path | None = None,
        *,
        call_provider: CallProviderHook | None = None,
        call_provider_async: AsyncCallProviderHook | None = None,
        discover: DiscoverHook | None = None,
        env: dict[str, str] | None = None,
        now_ms: Clock | None = None,
        logger: Logger | None = None,
        enforce_provider_auth: bool | None = None,
        provider_facts: ProviderFacts | None = None,
        provider_spend_config: provider_spend.SpendConfig | None = None,
    ):
        self._source_paths = (router_path, config_path, metrics_path)
        self._tenant_id = None
        self._tenant_allowed = None
        self._tenant_managed = None
        self.max_output_tokens: int | None = None  # cap for every provider call
        self.lua = LuaRuntime(unpack_returned_tuples=True)

        self._custom_call_hook = call_provider is not None
        self._custom_async_call_hook = call_provider_async is not None
        self._enforce_provider_auth = enforce_provider_auth
        self._call_hook: CallProviderHook = call_provider or _default_mock_call
        self._async_call_hook: AsyncCallProviderHook | None = call_provider_async
        self._discover_hook: DiscoverHook | None = discover
        self._discovery_epochs: dict[str, int] = {}
        self._env: dict[str, str] = env if env is not None else dict(os.environ)
        self._provider_spend_config = (provider_spend_config if provider_spend_config is not None
            else provider_spend.load(self._env.get("ROUTER_PROVIDER_DAILY_SPEND", "{}")))
        self._provider_spend_limits, self._provider_spend_ids, self._tenant_spend_limits = self._provider_spend_config
        self._fallback_price_ratio_default = provider_spend.price_ratio(
            self._env.get("ROUTER_FALLBACK_MAX_PRICE_RATIO") or None)
        self.provider_facts = provider_facts if provider_facts is not None else ProviderFacts()
        try:
            fact_max_age_s = int(self._env.get(_PROVIDER_FACT_MAX_AGE_ENV, "300"))
        except ValueError:
            fact_max_age_s = 0
        self._fact_max_age_ms = fact_max_age_s * 1000 if 0 < fact_max_age_s < 2**31 else 0
        self._now_ms: Clock = now_ms or (lambda: int(time.time() * 1000))
        self._logger: Logger = logger or _noop_logger
        self._mock_responses: dict[tuple[str, str], dict] = {}
        self._provider_relays: dict[str, str] = {}
        self.log_records: list[tuple[str, str, dict]] = []

        # Install host table BEFORE loading router (router.init logs to host.log).
        self._install_host_table()

        # The core is the `llm_policy` package; make it require-able from the
        # directory holding router.lua (the compat shim does require("llm_policy")).
        self._add_to_lua_path(Path(router_path).resolve().parent)
        self.router = self._dofile(Path(router_path))
        self.config = self._dofile(Path(config_path))
        self.metrics = self._dofile(Path(metrics_path)) if metrics_path else None
        self._inject_host_fields()

    def _inject_host_fields(self) -> None:
        """Declare host-universal observation fields that every catalog gets for
        free because they denote host measurements: marketplace peer signals and
        the per-session cache-affinity Bool `cache_hot`. Done here (once, after the
        config loads, before router.init and the flow schema read cfg.fields) so no
        catalog .lua repeats the getter and the field exists for example/live/any
        config alike.

        Zero engine change: this is the fields.lua extension seam
        (`schema{ extensions }`). The getter builds each candidate's route key
        through the SAME `route_reliability.route_key` that `_fold_route_outcome`
        uses — bridged into Lua as the `host_route_key` global, so the
        serialization (`provider|family|peer`, peer falling back to provider for
        peerless routes) has exactly one source and cannot drift across the
        Python/Lua boundary. It compares that key to the hot route the host
        resolved into `ctx.request.cache_hot_route` per request (see
        `host_store.hot_route`). The algebra observes only the Bool; the route
        key never enters the signature."""
        # One source of truth for the route-key serialization: the getter must
        # build a candidate's key identically to the fold, or affinity is silently
        # lost. Bridge the host's route_key into Lua instead of re-serializing.
        self.lua.globals().host_route_key = _route_reliability.route_key
        self.lua.eval("""
function(cfg)
    cfg.fields = cfg.fields or {}
    for _, name in ipairs({"reputation_score", "success_rate", "latency_ms",
                           "price_in", "price_out", "seller_stake_ants"}) do
        cfg.fields["peer_" .. name] = {
            sort = "Num", default = -1, group = "route",
            get = function(c)
                if not c.offer or not c.offer.peer_id then return nil end
                local value
                if name == "price_in" or name == "price_out" then
                    value = c[name]
                else
                    value = c.offer[name]
                end
                if type(value) == "number" and value >= 0 and value < math.huge then
                    return value
                end
            end,
        }
    end
    cfg.fields.cache_hot = {
        sort = "Bool", default = false, group = "route",
        get = function(c, ctx)
            local hot = ctx and ctx.request and ctx.request.cache_hot_route
            if hot == nil then return false end
            local pid, fam = c.provider_id, c.model_family
            if pid == nil or fam == nil then return false end
            local peer = (c.offer and c.offer.peer_id) or pid
            return host_route_key(pid, fam, peer) == hot
        end,
    }
end
""")(self.config)

        # Routing and flow admission share this runtime-local schema factory.
        # Resolve fact names without registering them from storage or retaining
        # arbitrary names supplied by policy authors.
        self.lua.eval("""
function(fields, fact_is_true)
    local build_schema = fields.schema
    fields.schema = function(opts)
        local schema = build_schema(opts)
        for name in pairs(schema.decls) do
            if name:sub(1, 5) == "fact:" then
                error("fields: fact: is reserved for provider facts")
            end
        end
        setmetatable(schema.decls, {
            __index = function(_, field)
                if type(field) ~= "string" or field:sub(1, 5) ~= "fact:" then return nil end
                local name = field:sub(6)
                -- Keep the name grammar aligned with the internal API.
                if #name > 64 or not name:match("^[A-Za-z0-9_][A-Za-z0-9_.%-]*$") then
                    return nil
                end
                return { sort = "Bool", default = false, source = "host", get = function(c, ctx)
                    if not c.provider_id or not ctx or not ctx.now_ms then return false end
                    return fact_is_true(name, c.provider_id, ctx.now_ms)
                end }
            end,
        })
        return schema
    end
end
""")(self.router.ir.fields, self._fact_is_true)

    def _fact_is_true(self, name: str, provider_id: str, now_ms: int) -> bool:
        return self._fact_max_age_ms > 0 and self.provider_facts.is_true(
            name, provider_id, now_ms, self._fact_max_age_ms)

    # ---- public API -----------------------------------------------------

    def init(self) -> None:
        ok, err = self.router.init(self.config, self.metrics)
        if not ok:
            raise RuntimeError(f"router.init failed: {err}")

    def info(self) -> dict:
        return _to_py(self.router.info())

    def rank(self, contract: dict) -> tuple[list[dict], list[dict]]:
        """Return (ranked_survivors, rejected). Raises on error."""
        if self._should_enforce_provider_auth():
            self._sync_provider_auth_state()
        ranked, err, rejected = self.router.rank(_to_lua(self.lua, with_derived_needs(contract)))
        if err:
            raise RuntimeError(f"rank failed: {err}")
        return _to_py(ranked) or [], _to_py(rejected) or []

    def build_policy(self, spec: dict) -> dict:
        """Lower a declarative policy spec to a Σ_pol term via the core's
        elaborate — the vocabulary's ONE compiler; nothing is lowered
        host-side. Returns {term, fingerprint, version}. The term here is
        normalized but NOT admitted: admission (with the live field schema
        and the host envelope) happens where the term is USED — rank
        preview or execution — so there is exactly one admission point."""
        # (sigma-pol/v2) weighted scoring was removed; a profile carries its
        # ranking as a raw Σ_pol `scorer` term (field/normalize/neg/scale/add).
        # A stray `weights` key is dropped — there is nothing to lower it to.
        profile = {k: v for k, v in spec.items() if k != "weights"}
        elaborate = self.router.ir.elaborate
        term = elaborate.profile(
            _to_lua(self.lua, profile),
            _to_lua(self.lua, {"retry_table": spec.get("retry_table") or {}}),
        )
        nf = self.router.ir.term.normalize(term)
        return {
            "policy_ir": _to_py(nf),
            "fingerprint": self.router.ir.term.fingerprint(nf),
            "version": self.router.ir.VERSION,
        }

    def normalize_policy(self, policy_ir: list, *, admit: bool = False) -> dict:
        """Normalize a raw Σ_pol term and stamp its identity — the builder's
        download/identify step when the frontend composes the IR directly.
        Optional admission uses the engine's field schema; execution additionally
        applies the host envelope. The default retains the existing normalize-only
        API. SHA-256 hashes the engine's canonical encoding."""
        import hashlib
        term = _to_lua(self.lua, policy_ir)
        if admit:
            self._flow_module()
            nf = self.router.ir.compile(term, _to_lua(self.lua, {"schema": self._flow_schema})).term
        else:
            nf = self.router.ir.term.normalize(term)
        encoded = self.router.ir.term.encode(nf)
        return {
            "policy_ir": _to_py(nf),
            "fingerprint": self.router.ir.term.fingerprint(nf),
            "version": self.router.ir.VERSION,
            "policy_id": hashlib.sha256(encoded.encode()).hexdigest(),
        }

    def tenant_provider_config(self, catalog, tenant_id, env, managed_providers=(),
                               connections=None, *, project_id=None, environment_id=None):
        """Resolve the same tenant credential scope for traffic and diagnostics."""
        from provider_connections import auth_env, shared_provider_ids
        requested = set(managed_providers)
        managed = requested.intersection(shared_provider_ids(catalog))
        unavailable = requested - managed
        scoped_env = dict(env)
        scoped_env.pop(_PROVIDER_FACT_MAX_AGE_ENV, None)
        scoped_env.pop('SAAS_MANAGED_AWS', None)  # only the router decides this
        if _PROVIDER_FACT_MAX_AGE_ENV in self._env:
            scoped_env[_PROVIDER_FACT_MAX_AGE_ENV] = self._env[_PROVIDER_FACT_MAX_AGE_ENV]
        scoped_env['SAAS_TENANT_SCOPE'] = str(tenant_id)
        if environment_id is not None:
            scoped_env['SAAS_TENANT_SCOPE'] = f"{tenant_id}:{project_id}:{environment_id}"
        allowed = set(managed)
        for pid, provider in (catalog.get('providers') or {}).items():
            key = auth_env(provider)
            # A tenant key never unlocks an operator-local endpoint (e.g. a
            # keyless local Ollama): only an explicit operator share can.
            if key and env.get(key) and not _operator_local(provider):
                allowed.add(pid)
                managed.discard(pid)  # BYO credentials take precedence for this provider.
            elif key and env.get(key):
                # One environment holds one value per key: never send the tenant's
                # to the operator's endpoint, or the operator's as the tenant's.
                allowed.discard(pid)
                managed.discard(pid)
            elif key and pid in managed and self._env.get(key):
                scoped_env[key] = self._env[key]
        from tenant_providers import configure
        byo = connections or {}
        byo_ids = configure(catalog, scoped_env, byo)
        allowed.update(byo_ids)
        managed.difference_update(byo_ids)
        providers = catalog.get('providers') or {}
        if any((providers.get(pid) or {}).get('api_kind') == 'bedrock' for pid in managed):
            # A shared Bedrock provider is called with the operator's AWS credentials,
            # which are neither in the tenant's environment nor in its connections.
            scoped_env['SAAS_MANAGED_AWS'] = '1'
            if self._env.get('BEDROCK_REGION'):
                scoped_env['BEDROCK_REGION'] = self._env['BEDROCK_REGION']
        if project_id is not None and unavailable and allowed == managed:
            raise ManagedProviderUnavailable("Scoped provider grant unavailable.")
        return scoped_env, allowed, managed

    def for_tenant(self, tenant_id: int, env: dict, managed_providers=(), connections=None, *, project_id=None,
                   environment_id=None, connection_refs=None):
        """A request-local engine: credential failures cannot disable other tenants.

        Reuses the same engine, catalog files, live discovery and HTTP adapters.
        Only the Lua runtime and credential set are isolated. No tenant VM cache
        retains secrets after the request finishes.
        """
        catalog = self.catalog()
        byo = connections or {}
        scoped_env, allowed, managed = self.tenant_provider_config(
            catalog, tenant_id, env, managed_providers, byo,
            project_id=project_id, environment_id=environment_id,
        )
        child = type(self)(*self._source_paths, env=scoped_env, now_ms=self._now_ms,
                           call_provider_async=self._async_call_hook,
                           call_provider=self._call_hook, discover=self._discover_hook,
                           enforce_provider_auth=True, provider_facts=self.provider_facts,
                           provider_spend_config=self._provider_spend_config)
        # Include runtime-added providers/models, not just the initial files.
        child.config.providers = _to_lua(child.lua, catalog.get('providers') or {})
        child.config.models = _to_lua(child.lua, catalog.get('models') or {})
        child._tenant_id = tenant_id
        child._tenant_byo_auth = frozenset(key for key, value in env.items() if value)
        child._project_id = project_id
        child._environment_id = environment_id
        child._tenant_allowed = allowed
        child._tenant_managed = managed
        child._tenant_connections = byo
        child._tenant_connection_refs = connection_refs or {}
        child._endpoint_snapshots = {pid: None for pid in allowed if catalog["providers"][pid].get("endpoint_name")}
        child._tenant_offers = {pid: [] for pid in child._endpoint_snapshots}
        child._mock_responses = self._mock_responses
        child._provider_relays = self._provider_relays
        child.init()
        # Copy model observations only; operator credential health is unrelated.
        state = child.dump_state()
        live = self.dump_state()
        state["ema_metrics"] = {key: value for key, value in (live.get("ema_metrics") or {}).items()
                                if not key.startswith('__credits|') or key.split('|', 1)[1] in managed}
        # A seller's breaker names its provider.
        for slot in ('circuit_breakers', 'disabled_providers'):
            state.setdefault(slot, {}).update({key: value for key, value in (live.get(slot) or {}).items()
                                              if (isinstance(value, dict) and value.get('provider_id') or key) in managed})
        child.restore_state(state)
        return child

    def connection_ref(self, provider_id):
        """The control plane's ID of the tenant connection behind a provider, if it sent one."""
        from provider_connections import auth_env
        if provider_id not in (self._tenant_allowed or ()) or provider_id in self._tenant_managed:
            return None
        if provider_id in self._endpoint_snapshots:
            return self._tenant_connection_refs.get(f"provider:{provider_id}")
        provider = (self.catalog().get("providers") or {}).get(provider_id) or {}
        structured = "bedrock" if provider.get("api_kind") == "bedrock" else provider_id
        slot = (f"provider:{structured}" if self._tenant_connections.get(structured)
                else f"env:{auth_env(provider)}")
        return self._tenant_connection_refs.get(slot)

    # ---- Σ_flow: composition over Σ_pol ---------------------------------

    def policy_field_schema(self):
        """Build the engine vocabulary shared by admission and editor tooling."""
        return self.router.ir.fields.schema(self.lua.table(
            extensions=self.config.fields, tier_order=self.config.tier_order))

    def _flow_module(self):
        """The core's llm_policy.flow, plus the host's field schema (so each
        node's embedded policy admits against config.fields, exactly as a
        per-call policy_ir does). Built once, lazily."""
        if getattr(self, "_flow_mod", None) is None:
            # parens truncate require's (module, loaderdata) to one value
            self._flow_mod = self.lua.eval('(require("llm_policy.flow"))')
            self._flow_schema = self.policy_field_schema()
        return self._flow_mod

    def flow_admit(self, flow_ir) -> dict:
        """Admit a Σ_flow term: check (graph validity + every node's policy),
        normalize, and stamp identity. Raises FlowAdmissionError on refusal —
        the shim maps it to 400 invalid_flow, the flow twin of invalid_policy.
        Admission is the core's job (one boundary), like policy_ir."""
        F = self._flow_module()
        from flow_data import bounded, is_typed
        try:
            if is_typed(flow_ir):
                bounded(flow_ir)
        except (ValueError, TypeError, RecursionError) as exc:
            raise FlowAdmissionError("flow: " + str(exc)) from exc
        lf = _to_lua(self.lua, flow_ir)
        # flow.check returns `true` (one value) or `nil, err` (two); lupa hands
        # back a bare value or a tuple accordingly.
        res = F.check(lf, self._flow_schema)
        ok = res[0] if isinstance(res, tuple) else res
        if not ok:
            err = res[1] if isinstance(res, tuple) and len(res) > 1 else "invalid flow"
            raise FlowAdmissionError("flow: " + str(err))
        nf = F.normalize(lf)
        return {
            "flow_ir": _to_py(nf),
            "encoded": F.encode(nf),            # host hashes this for identity
            "fingerprint": F.fingerprint(nf),
            "version": F.VERSION,
        }

    async def execute_flow_async(self, flow_ir, base_contract,
                                 call_override=None) -> dict:
        """Run a Σ_flow: admit, then schedule the DAG (flow_runner), running
        each llm node as a normal routed call — its policy + system prompt —
        through execute_async, so a node inherits the whole catalog / cascade /
        pricing / trace machinery. The return is shaped like a router result so
        the shim translates it identically, with a per-node trace under
        trace.flow_nodes (the flow-level twin of decision_trace)."""
        from flow_runner import run_flow

        admitted = self.flow_admit(flow_ir)
        fp = admitted["fingerprint"]
        from decision_protocol import validate_payload, validate_response
        from flow_data import bounded, is_typed
        for node in admitted['flow_ir'][1].values():
            if node['kind'] == 'decision':
                try:
                    validate_payload({'state': {}, 'questions': node['questions']})
                except (ValueError, TypeError) as exc:
                    raise FlowAdmissionError("flow: " + str(exc)) from exc
        typed = is_typed(admitted['flow_ir']) or 'flow_input' in base_contract
        input_data = base_contract.get('flow_input')
        if input_data is not None:
            try:
                bounded(input_data)
            except (ValueError, TypeError, RecursionError) as exc:
                raise FlowAdmissionError("flow: " + str(exc)) from exc
        input_text = _last_user_text(base_contract.get("messages") or [])
        carry = {k: base_contract[k] for k in
                 ("max_tokens", "tools", "tool_choice", "response_format",
                  "temperature", "seed", "reasoning", "reasoning_effort", "session", "cache_hot_route")
                 if k in base_contract}

        async def run_node(nid, node, prompt):
            # Give the node the FULL conversation (system, history, tool results)
            # so a flow can act in an agent loop — not just the last user text.
            # The node's own system is appended as an extra system turn; the
            # assembled prompt (input passthrough, or the template'd drafts for a
            # synthesizer) is the final user turn. Cost: each node sees the whole
            # conversation, so an N-node flow is ~N× the input tokens.
            msgs = [] if node.get("context") == "inputs" else list(base_contract.get("messages") or [])
            if node.get("system"):
                msgs.append({"role": "system", "content": node["system"]})
            msgs.append({"role": "user", "content": prompt})
            routing_trace = None
            try:
                policy = node["policy"]
                if node.get("routing"):
                    from flow_routing import select_node_policy
                    policy, routing_trace = await select_node_policy(
                        self, node["routing"], msgs, prompt,
                        session=base_contract.get("session"), call_override=call_override)
                if node['kind'] == 'decision':
                    payload = validate_payload({'state': prompt, 'questions': node['questions']})
                    contract = {'protocol': 'decisions', 'decision': payload, 'policy_ir': policy,
                                'session': base_contract.get('session'), 'timeout_ms': node.get('timeout_ms', 7000)}
                else:
                    contract = {**carry, 'messages': msgs, 'policy_ir': policy}
                    for key in ('max_tokens', 'timeout_ms'):
                        if key in node:
                            contract[key] = node[key]
                    if node.get('output_format') == 'json':
                        contract['response_format'] = {'type': 'json_object'}
                        contract.pop('tools', None)
                        contract.pop('tool_choice', None)
                if 'timeout_ms' in node or node['kind'] == 'decision':
                    async with asyncio.timeout(contract['timeout_ms'] / 1000):
                        res = await self.execute_async(contract, call_override=call_override)
                else:
                    res = await self.execute_async(contract, call_override=call_override)
            except Exception as exc:
                # A node's routed call must NEVER crash the whole flow: an
                # unhandled exception here bubbles past the shim and surfaces as a
                # gateway 502. Degrade to a clean node failure instead.
                return {"ok": False, "text": None, "tool_calls": None,
                        "error": f"node_exception: {type(exc).__name__}: {exc}",
                        "node_trace": {"node": nid, "error": str(exc)}}
            resp, chosen, tr = (res.get("response") or {},
                                res.get("chosen") or {}, res.get("trace") or {})
            data, invalid = None, None
            if node['kind'] == 'decision' and res.get('ok'):
                try:
                    data = validate_response(resp.get('decision'), payload)['answers']
                except (ValueError, TypeError) as exc:
                    invalid = str(exc)
            return {
                "ok": bool(res.get("ok")) and invalid is None,
                **({'data': data} if data is not None else {}),
                "finish_reason": resp.get('finish_reason'),
                "text": resp.get("text"),
                # Proposals from a non-terminal node travel as data to the
                # synthesizer; the terminal node's are emitted to the caller.
                "tool_calls": resp.get("tool_calls"),
                "error": invalid or res.get("error") or tr.get("exhausted_reason"),
                "node_trace": {
                    "policy_fingerprint": tr.get("policy_fingerprint"),
                    "provider": chosen.get("provider_id"),
                    "served_model_id": chosen.get("served_model_id"),
                    "price_in": chosen.get("price_in"),
                    "price_out": chosen.get("price_out"),
                    "raw_price_in": chosen.get("raw_price_in"),
                    "raw_price_out": chosen.get("raw_price_out"),
                    "price_multiplier": chosen.get("price_multiplier"),
                    "tokens_in": resp.get("tokens_in"),
                    "tokens_out": resp.get("tokens_out"),
                    "tokens_cached": resp.get("tokens_cached"),
                    "cost_reported": resp.get("cost_reported"),
                    # this node's own latency, so the dashboard shows WHICH node is
                    # the slow one in a flow (e.g. a 12s antseed glm-5.2 node vs a
                    # 0.9s gpt-5.5 node).
                    "latency_ms": tr.get("total_latency_ms"),
                    "decision_trace": tr or None,
                    **({"routing": routing_trace} if routing_trace is not None else {}),
                },
            }

        # Typed flows share one host deadline. Individual node fallbacks retain
        # their trace; cancellation from the caller still propagates.
        if typed:
            fr = await run_flow(admitted["flow_ir"], input_text, run_node, input_data=input_data, timeout_seconds=40)
        else:
            fr = await run_flow(admitted["flow_ir"], input_text, run_node)
        nodes = fr.get("trace") or []
        tok_in = sum((n.get("tokens_in") or 0) for n in nodes) or None
        tok_out = sum((n.get("tokens_out") or 0) for n in nodes) or None
        tok_cached = sum((n.get("tokens_cached") or 0) for n in nodes) or None
        # The flow's synthetic chosen ("flow") has no price, so the shim can't
        # compute cost — aggregate it here, per node, the same way shim's
        # _executed_cost_usd does: prefer the provider-reported cost, else compute
        # from the node's ranked price discounting cache-read tokens (~10x). Sum
        # is surfaced as the flow's cost_reported so the shim uses it verbatim.
        def _node_cost(n):
            rep = n.get("cost_reported")
            if isinstance(rep, (int, float)) and not isinstance(rep, bool) and rep >= 0:
                return decimal_amount(rep)
            rates = token_rates(n, n.get("price_multiplier"))
            if rates == (None, None) or n.get("tokens_in") is None or n.get("tokens_out") is None:
                return None
            return token_cost(n, rates)
        _costs = [c for c in (_node_cost(n) for n in nodes) if c is not None]
        routing_traces = [n["routing"] for n in nodes if n.get("routing") is not None]
        routing_costs = [r["cost_usd"] for r in routing_traces if r.get("cost_usd") is not None]
        # Keep the trace JSON-compatible after collecting the exact amounts.
        for trace in routing_traces:
            if trace.get("cost_usd") is not None:
                trace["cost_usd"] = float(trace["cost_usd"])
        # A timed-out decision may still be billable; never report its cost as zero.
        cost_known = len(routing_costs) == len(routing_traces) and len(_costs) == len(nodes)
        flow_cost = sum(_costs) + sum(routing_costs) if _costs and cost_known else None
        tok_in = (tok_in or 0) + sum(r.get("tokens_in") or 0 for r in routing_traces) or None
        tok_out = (tok_out or 0) + sum(r.get("tokens_out") or 0 for r in routing_traces) or None
        base_trace = {"policy_fingerprint": None, "flow_fingerprint": fp,
                      "flow_nodes": nodes}
        if not fr.get("ok"):
            # Surface the failed node's REAL error kind (e.g. "no_candidates",
            # "exhausted: <kind>") so the OpenAI error translator maps it like the
            # single-model path does (503/4xx). The generic "flow_node_failed"
            # string is unknown to _openai_error_from_router and falls through to
            # its 502 catch-all — THE actual cause of the observed flow+tools 502
            # (a node with no tool-capable candidate fails clean with
            # no_candidates, but the wrapper hid it behind a 502). Keep the flow
            # context in the trace.
            return {"ok": False, "error": fr.get("error") or "flow_node_failed",
                    "response": {"tokens_in": tok_in, "tokens_out": tok_out,
                                 "tokens_cached": tok_cached, "cost_reported": flow_cost},
                    # carry chosen + the per-node trace on FAILURE too, so a failed
                    # flow is visible in Activity (provider:"flow" + which node
                    # failed) instead of an empty row — the shim emits this as the
                    # final chunk's x_router even on the error path.
                    "chosen": {"provider_id": "flow", "model_family": "flow:" + fp,
                               "served_model_id": "flow:" + fp},
                    "trace": {**base_trace, "failed_node": fr.get("failed_node"),
                              "flow_error": "flow_node_failed"}}
        final_tool_calls = fr.get("tool_calls")
        return {
            "ok": True,
            "response": {"text": fr.get("text") or "",
                         **({"data": fr["data"]} if "data" in fr else {}),
                         "tool_calls": final_tool_calls or None,
                         "finish_reason": "tool_calls" if final_tool_calls else "stop",
                         "tokens_in": tok_in, "tokens_out": tok_out,
                         "tokens_cached": tok_cached, "cost_reported": flow_cost},
            "chosen": {"provider_id": "flow", "model_family": "flow:" + fp,
                       "served_model_id": "flow:" + fp},
            "trace": base_trace,
        }

    # The core observation vocabulary (fields.lua CORE) + which builder group
    # each belongs to (model property vs provider/pair property). Stable spec.
    # KNOWN DEBT: this is a hand-copy of `core/llm_policy/fields.lua` Fl.CORE
    # (names + sorts). It only de-drifts the low-churn core list — the part that
    # grows append-only (config.fields) is already read live below. Reading
    # Fl.CORE from the core would kill the copy but couples the host to a core
    # internal and still needs a host-side name->group map (group is a builder/UI
    # concept absent from Fl.CORE). Revisit if core fields start changing.
    _CORE_FIELDS = [
        ("price_in", "Num", "provider"), ("price_out", "Num", "provider"),
        ("latency_ms", "Num", "provider"), ("tok_s", "Num", "provider"),
        ("success_rate", "Num", "provider"), ("credits", "Num", "provider"),
        # (sigma-pol/v2) quality/quality_hint removed — neither denoted anything
        # observable (static hand-written placeholders); score on real fields.
        ("context", "Num", "model"),
        ("has_tee", "Bool", "provider"), ("no_log", "Bool", "provider"),
        ("breaker_open", "Bool", "provider"), ("disabled", "Bool", "provider"),
    ]

    def field_schema(self) -> list:
        """The observable fields a policy may gate/score over: the core
        vocabulary plus this host's config.fields extensions, each tagged with
        its sort and builder group (model vs provider). Drives the data-driven
        builder dropdowns (GET /x/fields)."""
        out = [{"name": n, "sort": s, "group": g, "core": True}
               for (n, s, g) in self._CORE_FIELDS]
        extract = self.lua.eval(
            "function(cfg) local o = {} for k, v in pairs(cfg.fields or {}) do "
            "o[#o + 1] = { name = k, sort = v.sort, group = v.group or 'model' } "
            "end return o end")
        for d in (_to_py(extract(self.config)) or []):
            out.append({"name": d["name"], "sort": d["sort"],
                        "group": d["group"], "core": False})
        return out

    def model_meta(self) -> dict:
        """Per-family values of the config.fields model-group traits — the
        registered model-level facts (OpenRouter benchmarks/modalities/
        capabilities) the builder gates on, surfaced for the dashboard Market
        view. Reads each field's own getter (the same source the policy sees),
        so it stays correct for any config.fields, not just model_meta.lua.
        Provider/pair-level fields are skipped (they have no per-family value)."""
        families = list((self.catalog().get("models") or {}).keys())
        extract = self.lua.eval(
            "function(cfg, families) local out = {} "
            "for _, fam in ipairs(families) do local row = {} "
            "local c = { model_family = fam } "
            "for k, v in pairs(cfg.fields or {}) do "
            "if (v.group or 'model') == 'model' and type(v.get) == 'function' then "
            "local ok, val = pcall(v.get, c) "
            "if ok and val ~= nil then row[k] = val end end end "
            "out[fam] = row end return out end")
        return _to_py(extract(self.config, _to_lua(self.lua, families))) or {}

    def execute(self, contract: dict) -> dict:
        if self._should_enforce_provider_auth():
            self._sync_provider_auth_state()
        return _to_py(self.router.execute(_to_lua(self.lua, with_derived_needs(contract))))

    async def execute_async(self, contract: dict, call_override=None, *, prepare_call=None, on_attempt=None) -> dict:
        """Drive router.execute_step cooperatively, awaiting provider HTTP off
        the Lua lock so one LuaRuntime can overlap many in-flight requests.

        The Lua VM is touched only inside each (synchronous) execute_step call;
        all waiting happens at `await` points, where other coroutines are free
        to step. Since asyncio is single-threaded, concurrent requests never
        run Lua simultaneously, so shared RUNTIME state stays race-free.

        `call_override` replaces the configured call hook for THIS run only
        (the streaming path uses it to thread a per-request delta channel);
        mock responses still take precedence per (provider, family) pair.
        A prepare_call hook can supply an override for a pinned attempt or deny
        the candidate before provider spend admission.
        on_attempt receives the provider and prices of each attempt before its call.
        A failed response marked `output_sent` ends the run, whatever the policy plans.
        """
        if self._should_enforce_provider_auth():
            self._sync_provider_auth_state()
        # Session id (if the caller named one) rides host-side from here to the
        # fold so route_cache learns which peer served this conversation. It is a
        # local of this coroutine, so concurrent executes never share it.
        contract = with_derived_needs(contract)  # an image needs a vision model, on every route kind
        session = contract.get("session")
        provider_diagnostics = []
        spend_denials = {}
        provider_attempt = 0
        price_ratio = self._fallback_price_ratio(contract)
        family_prices = {}
        engine_contract = contract
        if contract.get('protocol') == 'decisions':
            # Lua tables cannot represent JSON null or distinguish [] from {}.
            # The engine only carries this payload; encode it as an opaque scalar
            # and restore its exact JSON structure for each provider attempt.
            engine_contract = {**contract, 'decision': json.dumps(contract.get('decision'), allow_nan=False)}
        step = self.router.execute_step(None, _to_lua(self.lua, engine_contract), None)
        while True:
            # A provider hook that fails without awaiting (and a zero-backoff
            # retry) would otherwise spin here without ever yielding, so the
            # request deadline could never cancel it.
            await asyncio.sleep(0)
            status = step["status"]
            if status == "done":
                result = _to_py(step["result"])
                if provider_diagnostics:
                    result.setdefault("trace", {})["provider_diagnostics"] = provider_diagnostics
                return result

            handle = step["state_handle"]
            if status == "call":
                provider_attempt += 1
                if provider_attempt > _MAX_PROVIDER_ATTEMPTS:
                    return {"ok": False, "error": "exhausted: attempt_cap",
                            "trace": {"provider_diagnostics": provider_diagnostics}}
                req = self._pin_route(_to_py(step["request"]) or {})
                if req.get('protocol') == 'decisions':
                    req['decision'] = json.loads(req['decision'])
                    req['allow_refusal'] = contract.get('allow_refusal', False)
                if (contract.get("first_token_timeout_ms") is not None
                        and req.get("first_token_timeout_ms") is None):
                    req["first_token_timeout_ms"] = contract["first_token_timeout_ms"]
                if self.max_output_tokens is not None and req.get("protocol") != "decisions":
                    # After the policy, whose transforms can set max_tokens too.
                    asked = req.get("max_tokens")
                    req["max_tokens"] = (min(asked, self.max_output_tokens) if asked and asked > 0
                                         else self.max_output_tokens)
                # A retry plan can retain an already ranked, now denied model.
                snapshot = getattr(self, "_endpoint_snapshots", {}).get(req.get("provider_id"))
                if snapshot and not snapshot.permits((req.get("offer") or {}).get("wire_model_id")
                                                     or req.get("served_model_id")):
                    self._skip_candidate(handle, req, "model_unavailable")
                    provider_attempt -= 1  # never sent
                    step = self.router.execute_step(handle, None, None)
                    continue
                if price_ratio is not None:
                    # The first candidate the policy ranks for a model sets what
                    # that model costs on this route, also when it is then denied.
                    price = _blended_price(handle["pending_cand"])
                    family = req.get("model_family")
                    usual = family_prices.get(family)
                    if usual is None:
                        family_prices[family] = price
                    elif usual > 0 and price is not None and price > usual * price_ratio:
                        self._skip_candidate(handle, req, "fallback_price_denied")
                        provider_attempt -= 1  # never sent
                        step = self.router.execute_step(handle, None, None)
                        continue
                attempt_call = call_override
                if prepare_call is not None:
                    attempt_call = prepare_call(req)
                    if attempt_call is None:
                        self._skip_candidate(handle, req, "shared_cost_denied")
                        provider_attempt -= 1  # never sent
                        step = self.router.execute_step(handle, None, None)
                        continue
                identity = self._provider_spend_identity(req)
                day = None
                if identity is not None:
                    spend = self._provider_spend_limits[identity]
                    tenant_limit = self._tenant_spend_limit(identity)
                    spend_tenant = self._tenant_id if tenant_limit is not None else None
                    if identity not in spend_denials:
                        denial = "provider_spend_denied"
                        try:
                            day = await asyncio.wait_for(asyncio.to_thread(
                                host_store.reserve_provider_spend, identity, *spend, spend_tenant, tenant_limit),
                                timeout=1.5)
                        except host_store.TenantSpendDenied:
                            denial = "tenant_spend_denied"
                        except Exception as exc:
                            _log.warning("Provider spend admission unavailable (%s)", type(exc).__name__)
                        if day is None:
                            spend_denials[identity] = denial
                    if day is None:
                        self._skip_candidate(handle, req, spend_denials[identity])
                        provider_attempt -= 1  # never sent
                        step = self.router.execute_step(handle, None, None)
                        continue
                if on_attempt is not None:
                    candidate = handle["pending_cand"]
                    on_attempt({key: candidate[key] for key in ("provider_id", "price_in", "price_out", "raw_price_in",
                                                                "raw_price_out", "price_multiplier")})
                resp = await self._resolve_call_async(req, attempt_call, session=session)
                seller_cost = None if is_byo_buyer(req, self._env.get) else await seller_bills.settle(
                    req, resp, wait=contract.get("wait_for_seller_bill") is not False)
                if day is not None:
                    actual = provider_spend.usd(seller_cost, reported=True) if seller_cost is not None else provider_spend.actual_cost(resp)
                    if actual is None and not is_byo_buyer(req, self._env.get):
                        # An attempt without a confirmed cost keeps what the seller
                        # could still collect for it, when that is below the bound.
                        signed = seller_bills.most_signed(req)
                        if signed is not None and signed < spend[1]:
                            actual = provider_spend.usd(signed, reported=True)
                    if actual is not None:
                        if actual > spend[1]:
                            _log.warning("Reported cost exceeds the configured attempt bound for %s", identity)
                        host_store.settle_provider_spend_async(identity, day, actual - spend[1], spend_tenant)
                diagnostic = bounded_diagnostics(resp.get("diagnostics"))
                if diagnostic and len(provider_diagnostics) < 32:
                    diagnostic.update(bounded_diagnostics({
                        "attempt": provider_attempt,
                        "provider_id": req.get("provider_id"),
                        "model_family": req.get("model_family"),
                        "error_kind": resp.get("error_kind"),
                    }))
                    provider_diagnostics.append(diagnostic)
                step = self.router.execute_step(handle, None, _to_lua(self.lua, resp))
                if resp.get("output_sent") and not resp.get("ok") and step["status"] != "done":
                    # The caller already has text that another attempt would repeat.
                    trace = _to_py(handle["trace"])
                    trace["total_latency_ms"] = self._now_ms() - trace["started_at_ms"]
                    if provider_diagnostics:
                        trace["provider_diagnostics"] = provider_diagnostics
                    return {"ok": False, "error": resp.get("error_kind") or "unknown", "trace": trace}
            elif status == "wait":
                until_ms = step["until_ms"] or 0
                delay_s = max(0.0, (until_ms - self._now_ms()) / 1000.0)
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
                step = self.router.execute_step(handle, None, None)
            else:
                return {"ok": False, "error": f"internal: bad step status {status}", "trace": {}}

    def _fallback_price_ratio(self, contract):
        """How many times the usual price of a model a later candidate for it may
        cost. The route's own value comes first, then the operator's default."""
        value = contract.get("fallback_max_price_ratio")
        if value is None:
            value = self._fallback_price_ratio_default
        return value

    def funding_accounts(self, providers):
        return provider_spend.accounts(providers, self._provider_spend_ids)

    def provider_spend_limit(self, identity):
        return self._provider_spend_limits.get(identity)

    def _tenant_spend_limit(self, identity):
        if self._tenant_id is None:
            return None
        default, overrides = self._tenant_spend_limits[identity]
        return overrides.get(self._tenant_id, default)

    def _uses_managed_credentials(self, request):
        return self._tenant_id is None or (
            request.get("provider_id") in (self._tenant_managed or ())
            and not is_byo_buyer(request, self._env.get))

    def _observe_provider_outcome(self, request, result):
        pid = request.get("provider_id")
        if pid in getattr(self, "_endpoint_snapshots", {}):
            # Dynamic endpoint identities never enter global funding metrics.
            state = self._endpoint_snapshots[pid]
            if state is not None and result.get("http_status") in (403, 404):
                from tenant_endpoints import deny
                model = (request.get("offer") or {}).get("wire_model_id") or request.get("served_model_id")
                deny(state, model)
                self._tenant_offers[pid] = [o for o in self._tenant_offers[pid] if state.permits(o["wire_model_id"])]
                self.invalidate_discovery(pid)
            return
        if not pid or self.config.providers[pid] is None:
            return  # exclude arbitrary per-call candidates from durable labels
        if not result.get("ok") and result.get("error_kind") != "payment_required":
            return
        managed = self._uses_managed_credentials(request)
        host_store.observe_provider_outcome_async(
            pid, "managed" if managed else "tenant", not result.get("ok"))

    def _provider_spend_identity(self, request):
        provider_id = request.get("provider_id")
        identity = self._provider_spend_ids.get(provider_id)
        if identity is not None and self._uses_managed_credentials(request):
            return identity
        return None

    def _skip_candidate(self, handle, request, reason):
        # The pinned engine's resumable driver advances when no response is
        # pending. Advance the same cursor as next_candidate without recording
        # an upstream failure or letting a caller's failure plan override admission.
        path = handle["trace"]["decision_path"]
        path[len(path) + 1] = _to_lua(self.lua, {
            "event": "skipped", "reason": reason,
            "provider_id": request.get("provider_id"), "model_family": request.get("model_family"),
        })
        handle["last_error_kind"] = reason
        handle["pending_cand"] = None
        handle["awaiting"] = None
        handle["cursor"] += 1
        handle["attempts"] = 0
        # A skipped candidate was never sent. It must not count towards the
        # engine's limit of calls per request, or a provider with more sellers
        # than that limit hides every candidate ranked after it.
        handle["calls"] -= 1

    def _pin_route(self, req: dict) -> dict:
        """Where a call goes and which credential it carries come from the
        catalog, never from the engine's (policy-transformed) request."""
        provider = self.config.providers[req["provider_id"]] if req.get("provider_id") else None
        if provider is None:
            return req  # per-call extra candidate: no catalog row to pin to
        for key in ("auth_env", "auth", "api_kind", "aws_region", "error_map"):
            req[key] = _to_py(provider[key])
        if provider.endpoint_name:
            req["base_url"] = provider.base_url
            return req
        offer = req.get("offer")
        req["base_url"] = ((offer.get("seller_endpoint") if isinstance(offer, dict) else None)
                           if provider.discovery == "marketplace"
                           else self._provider_relays.get(req["provider_id"])) or provider.base_url
        return req

    async def call_configured_provider(self, request):
        if self._async_call_hook is not None:
            return await self._async_call_hook(request)
        return self._call_hook(request)

    async def _resolve_call_async(self, request: dict, call_override=None,
                                  session: "str | None" = None) -> dict:
        """Resolve one provider call for the async driver: mock first (so the
        same set_mock_response works for sync and async), then a per-run
        override, then the async hook, then the sync hook as a last resort."""
        key = (request.get("provider_id"), request.get("model_family"))
        if key in self._mock_responses:
            result = self._mock_responses[key]
        elif call_override is not None:
            result = await call_override(request)
        else:
            result = await self.call_configured_provider(request)
        if result.get("output_sent") and "seller_unreached" in result:
            # The caller got output, so a seller was reached.
            result = {key: value for key, value in result.items() if key != "seller_unreached"}
        self._observe_provider_outcome(request, result)
        # Record the outcome here (not in the hook) so the streaming/override path —
        # all of opencode's traffic, and every flow node — writes a route
        # observation too, the host-owned perf the algebra reads (derived) and the
        # market view surfaces (#15/#4a). Mocks record as well, so a mocked call
        # is measured exactly like a live one.
        # Shared route_observations are operator evidence. A tenant outcome counts
        # only on an operator-managed route (operator credential and endpoint):
        # BYO gateways/keys are tenant-controlled and could forge peer health,
        # cooldowns or tool capability for everyone.
        if self._drop_drained_channel(request, result):
            return result
        if self._tenant_id is None or (
                self._uses_managed_credentials(request)
                and result.get("error_kind") not in {"auth_error", "rate_limit", "payment_required"}):
            _fold_route_outcome(request, result, session=session)
        return result

    def _drop_drained_channel(self, request: dict, result: dict) -> bool:
        """A payment failure through an offer admitted for its open channel means
        that channel is spent: drop the seller now instead of at the next channel
        read. It says nothing about the seller, so it is not route evidence."""
        offer = request.get("offer")
        if (result.get("ok") or result.get("error_kind") != "payment_required"
                or not isinstance(offer, dict) or not offer.get("channel_funded")
                or not offer.get("peer_id")):
            return False
        from sources.antseed import channel_drained
        channel_drained(request.get("provider_id") or "", offer["peer_id"],
                        int(offer.get("channel_headroom_micro_usdc") or 0))
        provider = self.config.providers[request["provider_id"]] if request.get("provider_id") else None
        if provider is not None and provider["discovery_id"]:
            self.invalidate_discovery(provider["discovery_id"])
        return True

    def dump_state(self) -> dict:
        return _to_py(self.router.dump_state())

    def restore_state(self, snapshot: dict) -> None:
        """Restore breakers/disabled/EMA after a re-init (hot config change)."""
        self.router.restore_state(_to_lua(self.lua, snapshot or {}))

    def set_env(self, name: str, value: str) -> None:
        """Inject a credential into the host's env view at runtime (the env
        dict is captured at construction, so hot-added provider keys must be
        pushed here as well as into os.environ)."""
        self._env[str(name)] = str(value)

    def _provider_auth_configured(self, provider_id: str, provider: dict) -> bool:
        """Whether this host has the credential material a provider declares.

        This is intentionally a pre-routing admission check, not a provider
        health signal: a missing env var is deterministic local config, so the
        router should not waste a request discovering it as an auth_error.
        OAuth providers that do not expose an env-backed token are left to their
        adapter because their readiness is backend-specific and refreshable.
        """
        if self._tenant_allowed is not None and provider_id not in self._tenant_allowed:
            return False
        auth = provider.get("auth") if isinstance(provider.get("auth"), dict) else None
        kind = auth.get("kind") if auth else None
        env = provider.get("auth_env") or (auth.get("env") if auth else None)

        if provider_id == "ollama" and self._env.get("OLLAMA_CLOUD") != "1":
            # Local Ollama deliberately runs without an API key. The cloud path
            # sets OLLAMA_CLOUD=1 and is gated by OLLAMA_API_KEY as usual.
            return True

        if kind in (None, "bearer") and env:
            return _secret_configured(self._env.get(str(env)))
        if kind in (None, "none") and not env:
            return True
        if kind == "none":
            return True
        if kind == "bearer":
            return _secret_configured(self._env.get(str(env))) if env else False
        if kind == "oauth":
            # Codex and future OAuth adapters can refresh/read outside the host
            # env snapshot. Do not pre-disable them unless they declare an env.
            return _secret_configured(self._env.get(str(env))) if env else True
        return False

    def _should_enforce_provider_auth(self) -> bool:
        if self._enforce_provider_auth is not None:
            return bool(self._enforce_provider_auth)
        return self._custom_call_hook or self._custom_async_call_hook

    def _sync_provider_auth_state(self) -> None:
        """Reflect missing provider credentials into the core's disabled set.

        The core already knows how to filter disabled providers and how to skip
        them during execution. We mark only deterministic local config misses
        with a distinct kind, and remove only that kind when a key appears. Real
        runtime auth_error disables, breakers, and EMAs are preserved.
        """
        catalog = self.catalog()
        providers = catalog.get("providers") or {}
        if not providers:
            return

        missing = {
            pid for pid, provider in providers.items()
            if isinstance(provider, dict) and not self._provider_auth_configured(pid, provider)
        }
        # This runs before every request. Only the disabled set crosses into
        # Python: the whole state holds one entry per provider, model and
        # seller, and converting it took longer than ranking the request.
        state = self.router.dump_state()
        disabled = dict(_to_py(state["disabled_providers"]) or {}) if state is not None else {}
        changed = False
        now = self._now_ms()

        for pid in missing:
            cur = disabled.get(pid)
            if cur is None:
                disabled[pid] = {"kind": _AUTH_UNCONFIGURED, "at_ms": now}
                changed = True
            elif isinstance(cur, dict) and cur.get("kind") == _AUTH_UNCONFIGURED:
                # Keep it fresh so the normal disabled-provider TTL cannot make
                # an unset env var intermittently routable.
                cur["at_ms"] = now
                changed = True

        for pid, cur in list(disabled.items()):
            if pid in missing:
                continue
            if isinstance(cur, dict) and cur.get("kind") == _AUTH_UNCONFIGURED:
                del disabled[pid]
                changed = True

        if changed:
            # restore_state replaces only the keys it is given.
            self.restore_state({"disabled_providers": disabled})

    def catalog(self) -> dict:
        """The loaded config as plain Python (providers/models/profiles)."""
        return _to_py(self.config) or {}

    def relay_provider_ids(self) -> list[str]:
        return [pid for pid, provider in self.config.providers.items() if _supports_relay(provider)]

    def set_provider_relays(self, relays: dict[str, str]) -> None:
        # Replace the snapshot so request-local hosts can share it without copying.
        self._provider_relays = relays

    def set_async_call_hook(self, hook: "AsyncCallProviderHook | None") -> None:
        """Replace the async provider-call hook (e.g. once provider rules
        derived from the loaded catalog are available)."""
        self._async_call_hook = hook
        self._custom_async_call_hook = hook is not None

    def update_metrics(self, provider: str, model: str, delta: dict) -> None:
        self.router.update_metrics(provider, model, _to_lua(self.lua, delta))

    def invalidate_discovery(self, discovery_id: str) -> None:
        self._discovery_epochs[discovery_id] = self._discovery_epochs.get(discovery_id, 0) + 1
        self.router.invalidate_discovery(discovery_id)

    def discovery_epochs(self) -> dict:
        """How many times each discovery id has been invalidated. A caller that
        read offers ahead of time compares epochs to learn that they went stale
        before it used them."""
        return dict(self._discovery_epochs)

    # ---- mock control (for tests) --------------------------------------

    def set_mock_response(self, provider: str, model: str, response: dict) -> None:
        self._mock_responses[(provider, model)] = response

    def clear_mocks(self) -> None:
        self._mock_responses.clear()

    def set_discover_hook(self, hook: DiscoverHook | None) -> None:
        self._discover_hook = hook

    # ---- internals -----------------------------------------------------

    def _dofile(self, path: Path):
        # Pass the path through a Lua global to avoid quoting bugs.
        self.lua.globals()["__path"] = str(path.resolve())
        return self.lua.eval("dofile(__path)")

    def _add_to_lua_path(self, directory: Path):
        # Prepend a directory to package.path so require() resolves modules
        # there (both `?.lua` and `?/init.lua` forms).
        self.lua.globals()["__dir"] = str(directory)
        self.lua.execute(
            'package.path = __dir.."/?.lua;"..__dir.."/?/init.lua;"..package.path'
        )
        self.lua.globals()["__dir"] = None

    def _install_host_table(self):
        self.lua.globals()["host"] = self.lua.table_from({
            "now_ms":        self._h_now_ms,
            "log":           self._h_log,
            "env":           self._h_env,
            "call_provider": self._h_call_provider,
            "discover":      self._h_discover,
            "price_multiplier": self._h_price_multiplier,
            "sleep_ms":      self._h_sleep_ms,
        })

    def _h_now_ms(self) -> int:
        return self._now_ms()

    def _h_log(self, level, event, fields):
        py_fields = _to_py(fields) or {}
        self.log_records.append((level, event, py_fields))
        self._logger(level, event, py_fields)

    def _h_env(self, key):
        return self._env.get(key)

    def _h_call_provider(self, request):
        py_req = self._pin_route(_to_py(request) or {})
        if self._provider_spend_identity(py_req) is not None:
            # The synchronous embedding has no async admission path.
            return _to_lua(self.lua, {"ok": False, "error_kind": "provider_spend_denied"})
        provider = py_req.get("provider_id")
        model = py_req.get("model_family")
        if (provider, model) in self._mock_responses:
            resp = self._mock_responses[(provider, model)]
        else:
            resp = self._call_hook(py_req)
        self._observe_provider_outcome(py_req, resp)
        self._drop_drained_channel(py_req, resp)
        return _to_lua(self.lua, resp)

    def _h_discover(self, discovery_id):
        if discovery_id in getattr(self, '_tenant_offers', {}):
            return _to_lua(self.lua, {'ok': True, 'offers': self._tenant_offers[discovery_id]})
        if self._tenant_allowed is not None:
            allowed = any(pid in self._tenant_allowed and p.discovery_id == discovery_id
                          for pid, p in self.config.providers.items())
            if not allowed:
                return _to_lua(self.lua, {"ok": False, "error": "provider_not_connected"})
        if not self._discover_hook:
            return _to_lua(self.lua, {"ok": False, "error": "no_discover_hook"})
        prefetched = DISCOVERY_PREFETCH.get()
        if prefetched is not None:
            # A caller that read discovery off the loop ranks from that result;
            # an id it did not read is simply absent (never a database wait here).
            return _to_lua(self.lua, prefetched.get(discovery_id)
                           or {"ok": False, "error": "not_prefetched"})
        return _to_lua(self.lua, self._discover_hook(discovery_id))

    def prefetch_discovery(self) -> dict:
        """Run the discover hook for every marketplace provider of the catalog and
        return {discovery_id: result}. The hooks read the database, so call this
        from a worker thread; it is pure Python and never enters the Lua runtime.
        Bind the result with DISCOVERY_PREFETCH around a rank to use it."""
        hook = self._discover_hook
        if not hook:
            return {}
        ids = {p.get("discovery_id") for p in (self.catalog().get("providers") or {}).values()
               if isinstance(p, dict) and p.get("discovery") == "marketplace"}
        return {i: hook(i) for i in sorted(i for i in ids if i)}

    def _h_price_multiplier(self, provider_id, source_name=None) -> float:
        if self._tenant_id is not None:
            # Operator subsidies/shadow prices do not describe BYO token bills.
            return 1.0
        import settings

        for name in (provider_id, source_name):
            if not name:
                continue
            key = f"{name}.price_multiplier"
            if key in settings.SCHEMA:
                return float(settings.get(key))
        return 1.0

    def _h_sleep_ms(self, ms):
        time.sleep(float(ms) / 1000.0)


# ---- marshaling helpers -------------------------------------------------

def _blended_price(candidate) -> float | None:
    """One price for a candidate, weighted like the cost of a usual call."""
    try:
        return 0.8 * float(candidate["price_in"]) + 0.2 * float(candidate["price_out"])
    except (TypeError, ValueError, KeyError):
        return None


def _to_py(obj):
    """Recursively convert lupa Lua tables to Python dicts/lists."""
    if obj is None:
        return None
    t = lupa.lua_type(obj)
    if t is None:
        return obj
    if t != "table":
        return obj
    keys = list(obj.keys())
    if keys and all(isinstance(k, int) for k in keys) \
            and set(keys) == set(range(1, len(keys) + 1)):
        return [_to_py(obj[i]) for i in range(1, len(keys) + 1)]
    return {k: _to_py(v) for k, v in obj.items()}


def _to_lua(lua: LuaRuntime, obj):
    if isinstance(obj, dict):
        return lua.table_from({k: _to_lua(lua, v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return lua.table_from([_to_lua(lua, x) for x in obj])
    return obj


def _default_mock_call(request: dict) -> dict:
    return {
        "ok": False,
        "error_kind": "no_mock_set",
        "http_status": 0,
        "latency_ms": 0,
    }


def _noop_logger(level, event, fields):
    pass


def _fold_route_outcome(request: dict, result: dict,
                        session: "str | None" = None) -> None:
    """Fold ONE call outcome into the host-side per-route measurements:
    reliability (success EMA), latency (EMA), and learned tool capability. Called
    from _resolve_call_async for BOTH the direct hook and the streaming/override
    path — the streaming result carries `ok` + `latency_ms` too — so opencode's
    streamed traffic and every Σ_flow node feed the same route_observations the
    algebra reads derived (offer.success_rate / offer.latency_ms). Previously this
    lived inside the direct hook only, so reliability/latency stayed empty for the
    streaming traffic that is, in practice, all of it."""
    # The route's identity is at the request TOP LEVEL (provider_id / model_family
    # / peer_id) — the core stamps it there for every call. The per-call `offer`
    # dict is only attached by some sources (antseed marketplace) and is None for
    # openrouter / static / partner routes. Reading family from `offer` alone meant
    # those routes NEVER folded, so latency_ms / success_rate stayed empty for them
    # and a policy could not rank them by speed. Read top level, fall back to offer.
    offer = request.get("offer") or {}
    fam = request.get("model_family") or offer.get("model_family")
    pid = request.get("provider_id")
    if not fam or not pid:
        return
    # An attempt that never reached its seller is evidence against the provider,
    # except a rate limit: our own in-flight cap held it back, which says nothing
    # about anyone. The engine's failure_breaker_key (core/llm_policy.lua) mirrors this.
    if result.get("seller_unreached") and result.get("error_kind") == "rate_limit":
        return
    peer_id = None if result.get("seller_unreached") else request.get("peer_id") or offer.get("peer_id")
    ok = bool(result.get("ok"))
    # One route identity for reliability, latency and the call count: the peer for
    # marketplace routes, or the provider itself for partner/gateway routes (no
    # peer_id), so OpenRouter/OpenAI is comparable to a peer's. The engine no
    # longer folds reliability for ANY route (#15), so the host folds it for all
    # of them — not just marketplace — and the market perf view reads it back.
    rkey = _route_reliability.route_key(pid, fam, peer_id or pid)
    # #4a/#4c: record the per-ATTEMPT raw observation (every provider call,
    # including failed fallbacks — a grain `calls` lacks). reliability, latency AND
    # learned tool capability are derived on the fly from route_observations, not
    # folded in-process. served_by = the peer for marketplace routes, else the
    # provider — the identity route_stats / tool_incapable_routes key on. The tool
    # signals carry only on tools-requests (capability is a marketplace concern).
    host_store.observe_route_call_async({
        "ts": int(time.time() * 1000), "provider_id": pid, "model_family": fam,
        "served_by": peer_id or pid, "ok": ok, "latency_ms": result.get("latency_ms"),
        "model_sample": (seller_verification.sample(offer, result.get("response") or {})
                         if ok and peer_id and offer.get("seller_prices") and request.get("protocol") != "decisions"
                         else None),
        "error_kind": None if ok else result.get("error_kind"),
        "http_status": None if ok else result.get("http_status"),
        "tools_requested": bool(request.get("tools")),
        "tool_calls_emitted": bool((result.get("response") or {}).get("tool_calls"))})
    # Cache affinity + the per-session meter are DERIVED on the fly from `calls`
    # now (#4b): the route_observation above + the ingress's call ledger carry
    # everything (session, route, outcome, tokens, cost), so no per-session fold.
