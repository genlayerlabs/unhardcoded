"""Intent-to-term adapter. All admission, ranking and execution belong to Σ_pol."""
from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import re
from functools import cache

from fastapi import Request
from fastapi.responses import JSONResponse, Response

import control_plane_client as cp
import raw_policy
import shared_cost

from llm_router_host import ManagedProviderUnavailable

_log = logging.getLogger(__name__)


def _unavailable_reason(exc: Exception) -> str:
    """Why a tenant got no credentials, without the URL or the body of the answer."""
    cause = exc.__cause__ or exc
    response = getattr(cause, "response", None)
    if response is not None:
        return f"control plane answered {response.status_code}"
    if isinstance(cause, ManagedProviderUnavailable):
        return "managed provider grant"
    return f"control plane: {type(cause).__name__}"
from policy_schema import render as render_policy_schema
from provider_connections import connections, credential_names, label

_GOALS = ("reliability", "cost", "speed", "quality")
# Signal bounds also define the scale of each weighted contribution.
_PEER_SIGNALS = {
    "reputation_score": ("ge", 100),
    "success_rate": ("ge", 1),
    "latency_ms": ("le", 120_000),
    "price_in": ("le", 1_000),
    "price_out": ("le", 1_000),
    "seller_stake_ants": ("ge", 1_000_000),
}
_MAX_PROVIDERS = 4
_MAX_PEER_EXPLANATIONS = 20

_active = contextvars.ContextVar("saas_host", default=None)
_revision = contextvars.ContextVar("saas_revision", default=None)
_automatic = contextvars.ContextVar("saas_automatic", default=None)
_decision_trace = contextvars.ContextVar("saas_decision_trace", default=None)


def automatic_trace():
    decision = _decision_trace.get()
    return ({**(_revision.get() or {}), "automatic": dict(decision),
             "policy_id": decision.get("policy_id")} if decision else {})


class ScopedHost:
    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(_active.get() or self.base, name)

    def credential_origin(self, provider):
        host = _active.get() or self.base
        if not provider:
            return None
        if host._tenant_id is None:
            return "managed"
        if provider not in host._tenant_allowed:
            return None
        return "managed" if provider in host._tenant_managed else "tenant"

    async def execute_async(self, contract, *, shared_allowance=None, **kwargs):
        host = _active.get() or self.base
        if host._tenant_id is not None and contract.get("session"):
            scope_id = host._env.get('SAAS_TENANT_SCOPE', str(host._tenant_id))
            contract = {**contract, "session": f"tenant:{scope_id}:{contract['session']}"}
        if execution := _automatic.get():
            from decision_providers import DecisionError
            from policy_selection import select_policy
            if shared_allowance is not None and host._discover_hook is not None:
                # The first eligibility rank runs off-loop. Reuse that request's
                # discovery snapshot, including misses, for rechecks and inference.
                host._discover_hook = cache(host._discover_hook)
            try:
                contract, _ = await select_policy(host, contract, execution, trace=_decision_trace.get(),
                                                  allowance=shared_allowance)
            except (ValueError, DecisionError):
                return {"ok": False, "error": "no_candidates", "trace": automatic_trace()}
        result = await host.execute_async(contract, **kwargs)
        provider = (result.get("chosen") or {}).get("provider_id")
        if origin := self.credential_origin(provider):
            result["credential_origin"] = origin
            if origin == "tenant":
                result["connection_ref"] = host.connection_ref(provider)
        if revision := _revision.get():
            result.setdefault("trace", {}).update(revision)
        if _automatic.get():
            result.setdefault("trace", {}).update(automatic_trace())
        return result


def _provider_label(host, pid):
    if pid in getattr(host, "_endpoint_snapshots", {}):
        return host.config.providers[pid].endpoint_label
    return label(pid)


def choices(host):
    """Read candidate identities from the engine, never a second catalog."""
    term = ["policy", ["and", ["meets_req"], ["not", ["is", "disabled"]]],
            ["zero"], ["ordered"], ["id"], ["always", {"action": "abort"}]]
    ranked, _ = host.rank({"policy_ir": term})
    out = {}
    for row in ranked:
        c = row["candidate"]
        pid, family = c["provider_id"], c["model_family"]
        if pid not in (host._tenant_allowed or set()):
            continue
        key = f"{pid}|{family}"
        out[key] = {"id": key, "provider": pid, "family": family,
                    "label": f"{family} · {_provider_label(host, pid)}",
                    "tools": bool((c.get("capabilities") or {}).get("supports_tools")),
                    "price_in": finite(c.get("raw_price_in", c.get("price_in"))),
                    "price_out": finite(c.get("raw_price_out", c.get("price_out")))}
    # A curated family and its marketplace twin (`openrouter` / `openrouter_market`)
    # are one choice for the user: keep the curated identity, which carries the
    # benchmark ranking, and drop the duplicate label.
    for key, row in list(out.items()):
        if row["provider"] == "openrouter_market" and f"openrouter|{row['family']}" in out:
            del out[key]
    return sorted(out.values(), key=lambda c: (_provider_label(host, c["provider"]), c["family"]))


def finite(value):
    # Per-token source prices scaled to $/Mtok carry float noise (0.19999999999999998).
    return round(value, 6) if isinstance(value, (float, int)) and math.isfinite(value) else None


def _provider_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", value)


def _peer_controls(intent, gates):
    controls = intent.get("peer_signals", {})
    if not isinstance(controls, dict) or len(controls) > _MAX_PROVIDERS:
        raise ValueError("Configure peer signals for up to four providers.")
    scores = []
    for provider, config in controls.items():
        if not _provider_id(provider) or not isinstance(config, dict) or config.keys() - {"thresholds", "weights"}:
            raise ValueError("Choose valid provider peer signal settings.")
        scope = ["provider_eq", provider]
        for kind in ("thresholds", "weights"):
            values = config.get(kind, {})
            if not isinstance(values, dict) or values.keys() - _PEER_SIGNALS.keys():
                raise ValueError("Choose supported peer signals.")
            for signal, value in values.items():
                direction, maximum = _PEER_SIGNALS[signal]
                limit = 1 if kind == "weights" else maximum
                if type(value) not in (int, float) or not 0 <= value <= limit:
                    raise ValueError(f"{kind.capitalize()} for {signal} must be between 0 and {limit}.")
                field = f"peer_{signal}"
                known = ["cmp", field, "ge", 0]
                if kind == "thresholds":
                    gates.append(["or", ["not", scope], ["and", known, ["cmp", field, direction, value]]])
                elif value:
                    score = ["clamp", 0, 1, ["scale", 1 / maximum, ["field", field]]]
                    if direction == "le":
                        score = ["neg", score]
                    scores.append(["scale", value, ["gate", ["and", scope, known], score]])
    return scores


def compile_intent(intent):
    """Compile explicit provider/model targets or the opt-in "all" target scope."""
    if not isinstance(intent, dict):
        raise ValueError("Choose a route configuration.")
    goal = intent.get("goal", "reliability")
    preferences = intent.get('allowed_preferences', [])
    if (not isinstance(preferences, list) or len(preferences) > len(_GOALS)
            or any(p not in _GOALS for p in preferences)):
        raise ValueError('Choose supported task preferences.')
    workload = intent.get("workload", "chat")
    if goal not in _GOALS or workload not in {"chat", "agent", "extraction"}:
        raise ValueError("Choose a supported task and goal.")
    targets = intent.get("targets")
    gates = ["and", ["meets_req"], ["not", ["is", "disabled"]]]
    scorer, selector = ["zero"], ["ordered"]
    predicates = []
    if targets != "all":
        if not isinstance(targets, list) or not 1 <= len(targets) <= 4:
            raise ValueError("Choose all eligible models, or a primary model and up to three alternatives.")
        pairs = []
        for value in targets:
            if not isinstance(value, str) or len(value) > 240 or value.count("|") != 1:
                raise ValueError("Choose models from your connected providers.")
            provider, family = value.split("|", 1)
            if not _provider_id(provider) or not family:
                raise ValueError("Choose a valid provider and model from the dataplane catalog.")
            pairs.append({"provider": provider, "model": family})
        if len(set(targets)) != len(targets):
            raise ValueError("Choose each model only once.")
        predicates = [["and", ["provider_eq", p["provider"]], ["family_eq", p["model"]]] for p in pairs]
        gates.append(["or", *predicates])
        selector = ["chain", pairs]
    timeout = intent.get("timeout_seconds", 8)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 20:
        raise ValueError("Response timeout must be between 1 and 20 seconds.")
    if workload == "agent":
        gates.append(["has_cap", "supports_tools"])
    if workload == "extraction":
        gates.append(["has_cap", "supports_json_mode"])
    for field in ("price_in", "price_out"):
        value = intent.get(f"max_{field}")
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1000:
                raise ValueError("Price limits must be positive numbers up to $1,000 per million tokens.")
            gates.append(["cmp", field, "le", value])
    if goal == "cost":
        # Token-price estimate for a stated 80% input / 20% output mix.
        scorer = ["neg", ["normalize", ["add",
                   ["scale", .8, ["field", "price_in"]],
                   ["scale", .2, ["field", "price_out"]]]]]
        gates.extend([["cmp", "price_in", "le", 1e9], ["cmp", "price_out", "le", 1e9]])
        selector = ["argmax"]
    elif goal == "speed":
        scorer = ["neg", ["normalize", ["field", "latency_ms"]]]
        selector = ["argmax"]
    elif goal == "quality":
        scorer = ["field", "bench_intelligence"]
        selector = ["argmax"]
    peer_scores = _peer_controls(intent, gates)
    if peer_scores:
        if selector[0] == "chain":
            # Keep explicit model order while scoring peers within each model.
            selector = ["argmax"]
            for predicate in reversed(predicates):
                selector = ["prefer", predicate, selector]
        else:
            selector = ["argmax"]
        scorer = ["add", scorer, *peer_scores]
    priority = intent.get("provider_priority", [])
    if (not isinstance(priority, list) or len(priority) > _MAX_PROVIDERS
            or any(not _provider_id(provider) for provider in priority)
            or len(set(priority)) != len(priority)):
        raise ValueError("Prioritize up to four distinct providers.")
    for provider in reversed(priority):
        selector = ["prefer", ["provider_eq", provider], selector]
    # Never retry refusals, invalid requests or a stream already delivered.
    failure = ["always", {"action": "abort"}]
    for reason in ("timeout", "server_error", "network_error", "rate_limit",
                   "auth_error", "payment_required", "model_unavailable", "context_overflow"):
        failure = ["override", failure, reason, {"action": "next_candidate"}]
    return ["policy", gates, scorer, selector,
            ["set_param", "timeout_ms", timeout * 1000], failure]


def preview(host, intent):
    if isinstance(intent, dict) and intent.get("kind") == "automatic":
        from policy_selection import compile_automatic
        return compile_automatic(host, intent)
    protocol = "chat"
    if isinstance(intent, dict) and intent.get("kind") == raw_policy.KIND:
        normalized, execution = raw_policy.admit(host, intent)
        targets, protocol = "all", execution.get("protocol", protocol)
    else:
        term = compile_intent(intent)
        if intent.get("peer_signals"):
            providers = host.catalog().get("providers", {})
            if any(providers.get(provider, {}).get("discovery") != "marketplace"
                   for provider in intent["peer_signals"]):
                raise ValueError("Choose marketplace providers for peer signal settings.")
        normalized = host.normalize_policy(term, admit=True)
        execution = dict.fromkeys(("timeout_ms", "first_token_timeout_ms"), intent.get("timeout_seconds", 8) * 1000)
        targets = intent["targets"]
    ranked, rejected = host.rank({"policy_ir": normalized["policy_ir"], "protocol": protocol})
    rows = []
    explained = 0
    for r in ranked:
        c = r["candidate"]
        rows.append({"id": f"{c['provider_id']}|{c['model_family']}",
                     "provider": c["provider_id"], "family": c["model_family"],
                     "label": f"{c['model_family']} · {_provider_label(host, c['provider_id'])}",
                     "price_in": finite(c.get("raw_price_in", c.get("price_in"))),
                     "price_out": finite(c.get("raw_price_out", c.get("price_out")))})
        offer = c.get("offer") or {}
        if offer.get("peer_id") and explained < _MAX_PEER_EXPLANATIONS:
            rows[-1]["peer_signals"] = {
                name: finite(c.get(name) if name in {"price_in", "price_out"} else offer.get(name))
                for name in _PEER_SIGNALS
            }
            rows[-1]["peer_id"] = offer["peer_id"]
            rows[-1]["score"] = finite(r.get("score"))
            explained += 1
    excluded_targets = set()
    if targets != "all":
        excluded_targets = set(targets) - {r["id"] for r in rows}
    reasons = {f"{r.get('provider')}|{r.get('model', r.get('model_family'))}": r.get("reason", "requirements")
               for r in rejected} if excluded_targets else {}
    exclusions = []
    for target in excluded_targets:
        reason = reasons.get(target, "not_available")
        if "price" in reason:
            explanation = "Above your price limit, or its price is unknown."
        elif "capability" in reason or "tools" in reason:
            explanation = "Does not support the capabilities required by this task."
        elif "disabled" in reason or reason in {"not_available", "not"}:
            explanation = "Not available through your connected provider accounts."
        else:
            explanation = "Does not meet the mandatory requirements."
        pid, _, family = target.partition("|")
        exclusions.append({"id": target, "label": f"{family} · {_provider_label(host, pid)}", "reason": explanation})
    warnings = []
    if len(rows) == 1:
        warnings.append("Only one model qualifies. There is no fallback if it fails.")
    if intent.get("goal") == "speed":
        warnings.append("Speed uses observed response latency. New models may have no measurements yet; this is not a latency guarantee.")
    if intent.get("goal") == "cost":
        warnings.append("Price ranking assumes 80% input and 20% output tokens. Your actual token mix and provider discounts can change the cost.")
    if intent.get("goal") == "quality":
        warnings.append("Quality uses the model intelligence benchmark. Models without a benchmark remain eligible.")
    task_policies, task_previews = {}, []
    for preference in intent.get('allowed_preferences', []):
        variant = host.normalize_policy(compile_intent({**intent, 'goal': preference,
                                                        'allowed_preferences': []}), admit=True)
        task_policies[preference] = {'policy_ir': variant['policy_ir'], 'policy_id': variant['policy_id']}
        candidates, _ = host.rank({'policy_ir': variant['policy_ir']})
        task_previews.append({'preference': preference, 'eligible': len(candidates),
            'first': (_provider_label(host, candidates[0]['candidate']['provider_id']) + ' · ' + candidates[0]['candidate']['model_family']) if candidates else None})
    return {**normalized, "ranked": rows, "excluded": exclusions, "warnings": warnings, 'task_previews': task_previews,
            "execution": {**execution, "task_policies": task_policies}}


def install(app, scoped, handle_chat, chat_request, handle_decisions, decisions_request):
    @app.middleware("http")
    async def tenant_context(request: Request, call_next):
        raw = request.headers.get("x-llm-router-tenant")
        scope_headers = [request.headers.get(name) for name in (
            "x-unhardcoded-scope-version", "x-unhardcoded-project", "x-unhardcoded-environment")]
        if raw is None:
            if any(value is not None for value in scope_headers):
                return JSONResponse({"error": {"message": "Scope requires trusted tenant context"}}, status_code=403)
            return await call_next(request)
        if not cp.enabled() or not cp.internal_secret_ok(request.headers):
            return JSONResponse({"error": {"message": "Untrusted tenant context"}}, status_code=403)
        try:
            tenant_id = int(raw)
            if tenant_id <= 0:
                raise ValueError()
        except ValueError:
            return JSONResponse({"error": {"message": "Invalid tenant"}}, status_code=400)
        own_keys_only = request.scope["path"].startswith(cp.OWN_KEYS_PREFIX + "/")
        if own_keys_only:
            request.scope["path"] = request.scope["path"][len(cp.OWN_KEYS_PREFIX):]
        request.scope["own_keys_only"] = own_keys_only
        scope = {}
        if any(value is not None for value in scope_headers):
            try:
                version, project, environment = scope_headers
                if version != "2" or any(not value or not value.isascii() or not value.isdigit() for value in (project, environment)):
                    raise ValueError()
                scope = {"project_id": int(project), "environment_id": int(environment)}
                if min(scope.values()) <= 0:
                    raise ValueError()
            except (ValueError, TypeError):
                return JSONResponse({"error": {"message": "Invalid project/environment scope"}}, status_code=400)
        output_cap = request.headers.get(cp.MAX_OUTPUT_HEADER)
        if output_cap is not None and not cp.MAX_OUTPUT_RE.fullmatch(output_cap):
            return JSONResponse({"error": {"message": "Invalid output token cap"}}, status_code=400)
        # Schema depends only on router configuration. Keep the trusted tenant
        # gate without fetching credentials or building a tenant VM.
        if request.url.path == "/x/saas/policy-schema":
            token = _active.set(scoped.base)
            try:
                return await call_next(request)
            finally:
                _active.reset(token)
        allowed = {shared_cost.PATH, shared_cost.ORIGIN_PATH, "/v1/chat/completions", "/v1/responses", "/v1/compact", "/v1/decisions", "/v1/systemone",
                   "/x/saas/catalog", "/x/saas/preview", "/x/saas/test", "/x/saas/connections"}
        if request.url.path not in allowed:
            return JSONResponse({"error": {"message": "Unsupported tenant endpoint"}}, status_code=404)
        def no_own_credential():
            return JSONResponse({"error": {"message": "No own credential can serve this call",
                                           "type": "budget_error", "code": "own_keys_unavailable"}},
                                status_code=402, headers={cp.OWN_KEYS_UNAVAILABLE_HEADER: "1"})

        # Read current credentials for each request: revocation/rotation is immediate.
        # The bounded request-local VM cannot retain stale tenant secrets/health.
        try:
            env, connections_config, managed, refs = await cp.tenant_connections(
                tenant_id, credential_names(scoped.base.catalog()), require_fresh=own_keys_only, **scope)
            if own_keys_only:
                managed = ()
            child = await asyncio.to_thread(
                scoped.base.for_tenant, tenant_id, env, managed, connections_config,
                connection_refs=refs, **scope)
            child.max_output_tokens = int(output_cap) if output_cap else None
        except (cp.RouteUnavailable, ManagedProviderUnavailable) as exc:
            if own_keys_only and isinstance(exc, cp.CredentialsWithheld):
                return no_own_credential()
            # Every call of the tenant fails while this lasts, and nothing else
            # records why: the answer carries no detail and no provider is tried.
            _log.warning("scoped credentials unavailable for tenant %s (%s)", tenant_id, _unavailable_reason(exc))
            return JSONResponse({"error": {"message": "Scoped credentials unavailable", "type": "unavailable",
                                           "code": "scoped_credentials_unavailable"}}, status_code=503)
        if own_keys_only and not child._tenant_allowed:
            return no_own_credential()
        if request.url.path not in {'/x/saas/connections', shared_cost.PATH}:
            from tenant_providers import prepare
            await prepare(child)
        env_token = cp.activate_tenant_env(child._env)
        try:
            host_token = _active.set(child)
            auto_payload = None
            if request.url.path in ("/v1/chat/completions", "/v1/responses", shared_cost.PATH, shared_cost.ORIGIN_PATH):
                try:
                    payload = await request.json()
                    auto_payload = payload.get("_auto_contract") if isinstance(payload, dict) else None
                except ValueError:
                    pass  # request validation returns the normal bad-body error
            auto_token = _automatic.set(auto_payload)
            decision_token = _decision_trace.set({})
            rev_token = _revision.set({
                "route": request.headers.get("x-unhardcoded-route"),
                "route_revision": request.headers.get("x-unhardcoded-revision"),
                "policy_id": request.headers.get("x-unhardcoded-policy-id"),
                'routing_preference': request.headers.get('x-unhardcoded-preference'),
                **scope,
            })
            try:
                response = await call_next(request)
                if child._tenant_allowed and not child._tenant_managed:
                    response.headers[cp.CREDENTIAL_ORIGIN_HEADER] = "tenant"
                return response
            finally:
                _revision.reset(rev_token)
                _automatic.reset(auto_token)
                _decision_trace.reset(decision_token)
                _active.reset(host_token)
        finally:
            cp.reset_tenant_env(env_token)

    def gate(request):
        return cp.internal_secret_ok(request.headers) and _active.get() is not None

    @cache
    def schema_bytes():
        return render_policy_schema(scoped.base).encode()

    @app.get("/x/saas/policy-schema")
    def policy_schema(request: Request):
        if not gate(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return Response(schema_bytes(), media_type="application/schema+json")

    @app.get("/x/saas/catalog")
    def catalog(request: Request):
        if not gate(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        from auto_policies import catalog as automatic_catalog
        from policy_selection import enabled
        return {"models": choices(scoped), "connection_errors": getattr(scoped, '_connection_errors', {}),
                "automatic_policies": automatic_catalog() if enabled() else []}

    @app.get("/x/saas/connections")
    def connection_catalog(request: Request):
        if not gate(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return {"connections": connections(scoped)}

    @app.post("/x/saas/preview")
    async def preview_route(request: Request):
        if not gate(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        try:
            return await asyncio.to_thread(preview, scoped, await request.json())
        except raw_policy.PolicyError as exc:
            return JSONResponse({"error": {"message": str(exc), "code": raw_policy.ERROR_CODE}}, status_code=400)
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)

    @app.post("/x/saas/test")
    async def test_route(request: Request):
        if not gate(request):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        body = await request.json()
        intent = body.get("intent")
        if (isinstance(intent, dict) and intent.get("kind") == raw_policy.KIND
                and intent.get("protocol") == "decisions"):
            decision = body.get("decision")
            if not isinstance(decision, dict) or decision.keys() != {"state", "questions"}:
                return JSONResponse({"error": {"message": "Enter a test decision with state and questions."}},
                                    status_code=400)
            try:
                built = await asyncio.to_thread(preview, scoped, intent)
            except (ValueError, TypeError, KeyError) as exc:
                return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
            return await handle_decisions(decisions_request(
                **decision, policy_ir=built["policy_ir"],
                **{name: built["execution"][name] for name in ("timeout_ms", "first_token_timeout_ms")}))
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
            return JSONResponse({"error": {"message": "Enter a test prompt of up to 8,000 characters."}}, status_code=400)
        try:
            built = await asyncio.to_thread(preview, scoped, body.get("intent"))
            req = chat_request(model="", policy_ir=built["policy_ir"], max_tokens=512,
                               messages=[{"role": "user", "content": prompt}],
                               **{k: v for k, v in built['execution'].items() if k not in ('task_policies', 'automatic')})
            token = _automatic.set({**built['execution'], 'automatic_mode': 'active'}
                                  if 'automatic' in built['execution'] else None)
            try:
                return await handle_chat(req)
            finally:
                _automatic.reset(token)
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
