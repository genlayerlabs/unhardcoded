"""Internal API for an external control plane.

Served by the ingress, gated by the same shared secret the control-plane
client sends outbound (`x-internal-secret`); see control_plane_client for the
overall contract. Hidden entirely (404) while the secret is unconfigured, so
the surface does not exist on operator-only deployments.

  GET /internal/usage?caller=<slug>&since_ts=<epoch>[&until_ts=<epoch>]
      [&bucket=day][&group_by=key|model|route|day|hour]
  GET /internal/usage/report?caller=<slug>&project_id=<id>&environment_id=<id>
      &since_ts=<hour>&until_ts=<hour>
  GET /internal/usage/recent?caller=<slug>&limit=<n<=500>
  GET /internal/usage/route-outcomes?tenant_id=<id>&route=route:<slug>
      &since_ts=<hour>&until_ts=<hour>[&environment_id=<id>]
  GET /internal/usage/refusals?tenant_id=<id>&since_ts=<hour>&until_ts=<hour>
  GET /internal/usage/export?caller=<slug>&after_id=<id>&limit=<n<=5000>
  GET /internal/budgets?tenant_id=<id>&period=YYYY-MM&subject=<g:N|k:N>...
  GET /internal/budgets/shared/{tenant_id}/{scope}
  PUT /internal/budgets/shared/{tenant_id}/{scope}

  GET /internal/provider-facts/{provider_id}/{name}
  PUT /internal/provider-facts/{provider_id}/{name}

The usage endpoints accept project_id+environment_id (both, positive) and then
filter by the recorded routing scope BEFORE aggregating or paging. Windows are
half-open: since_ts <= ts < until_ts. Usage and export responses carry
`watermark_ts` (host_store.ledger_watermark): the ledger is complete below it.
Each `group_by=key` row includes `last_call_ts`, the latest retained call's Unix
timestamp in seconds within the requested scope and window.

Route outcomes return sparse UTC hours for admitted published-route calls,
keyed by tenant, environment (0 for legacy traffic), and route slug. The window
is half-open and hour-aligned, with the same retention as refusal counts.
Successes, upstream errors and timeouts describe the terminal outcome. A call
counts once toward fallbacks when its execution trace records another candidate. Full-answer
latency measures successful calls at ingress. First-token latency is sampled
when the shim observes a live output delta and reports its timing. Histogram
counts are disjoint and aligned with inclusive upper bounds (null for overflow).
Rollups are best-effort and may lag or drop samples under backpressure.

The usage ledger (`calls`) only records LLM calls that reached the router.
"""

from __future__ import annotations

import re
import time
import asyncio
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import control_plane_client
import host_store

router = APIRouter()
fact_router = APIRouter()

CONNECTION_CHECK_PATH = "/internal/tenants/{tenant_id}/provider-connections/{provider_id}/check"
_CONNECTION_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_POSITIVE_ID = re.compile(r"[1-9][0-9]{0,17}")

_RECENT_LIMIT_MAX = 500
_EXPORT_LIMIT_MAX = 5000
_BUDGET_SUBJECTS_MAX = 500
_SUBJECT_RE = re.compile(r"[gk]:[1-9][0-9]{0,17}")
_PERIOD_RE = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")
_MAX_TS = 253402300799  # 9999-12-31T23:59:59Z: beyond it the ledger's to_timestamp overflows


def _gate(request: Request) -> JSONResponse | None:
    if not control_plane_client.CONTROL_PLANE_INTERNAL_SECRET:
        return JSONResponse({"error": "not_found"}, status_code=404)
    if not control_plane_client.internal_secret_ok(request.headers):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    return None


# Keep the name grammar aligned with the Lua policy field resolver.
_FACT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_PROVIDER_ID = re.compile(r"[^\s\x00]{1,256}")
_FACT_PATH = "/internal/provider-facts/{provider_id}/{name}"


class _FactObservation(BaseModel):
    value: bool = Field(strict=True)
    observed_at_ms: int = Field(strict=True, ge=0)
    detail: Any = None


def _fact_gate(request: Request, provider_id: str, name: str) -> JSONResponse | None:
    denied = _gate(request)
    if denied is not None:
        return denied
    if not _PROVIDER_ID.fullmatch(provider_id) or not _FACT_NAME.fullmatch(name):
        return JSONResponse({"error": "invalid_provider_or_fact_name"}, status_code=400)
    return None


@fact_router.get(_FACT_PATH)
async def internal_get_provider_fact(request: Request, provider_id: str, name: str) -> JSONResponse:
    denied = _fact_gate(request, provider_id, name)
    if denied is not None:
        return denied
    try:
        row = await asyncio.to_thread(host_store.get_provider_fact, provider_id, name)
    except Exception:
        return JSONResponse({"error": "provider_fact_store_unavailable"}, status_code=503)
    if row is None:
        return JSONResponse({"error": "not_found"}, status_code=404)
    return JSONResponse(row)


@fact_router.put(_FACT_PATH)
async def internal_put_provider_fact(request: Request, provider_id: str, name: str) -> JSONResponse:
    denied = _fact_gate(request, provider_id, name)
    if denied is not None:
        return denied
    forward = getattr(request.app.state, "forward_provider_fact", None)
    if forward is not None:
        return await forward(provider_id, name, await request.body())
    try:
        observation = _FactObservation.model_validate_json(await request.body())
        if observation.observed_at_ms > int(time.time() * 1000):
            return JSONResponse({"error": "invalid_observation"}, status_code=400)
        response = JSONResponse(
            {"provider_id": provider_id, "name": name, **observation.model_dump()}
        )
    except ValueError:
        return JSONResponse({"error": "invalid_observation"}, status_code=400)
    facts = request.app.state.provider_facts
    try:
        saved = await asyncio.to_thread(
            facts.write,
            provider_id,
            name,
            observation.value,
            observation.observed_at_ms,
            observation.detail,
        )
    except Exception:
        return JSONResponse({"error": "provider_fact_store_unavailable"}, status_code=503)
    if not saved:
        return JSONResponse({"error": "older_observation"}, status_code=409)
    return response


def _scope(project_id: int | None, environment_id: int | None) -> dict | None:
    """{} unscoped, the scope when both are positive, None when invalid."""
    if project_id is None and environment_id is None:
        return {}
    if project_id is None or environment_id is None or min(project_id, environment_id) <= 0:
        return None
    return {"project_id": project_id, "environment_id": environment_id}


def connection_check_scope(request: Request, tenant_id: str, provider_id: str) -> dict | None:
    if not _POSITIVE_ID.fullmatch(tenant_id) or not _CONNECTION_ID.fullmatch(provider_id):
        return None
    scope = {}
    for name in ("project_id", "environment_id"):
        values = request.query_params.getlist(name)
        if values:
            if len(values) != 1 or not _POSITIVE_ID.fullmatch(values[0]):
                return None
            scope[name] = int(values[0])
    refs = request.query_params.getlist("connection_ref")
    if refs:
        if scope or len(refs) != 1 or not control_plane_client.CONNECTION_REF_RE.fullmatch(refs[0]):
            return None
        return {"connection_ref": refs[0]}
    return scope if len(scope) in (0, 2) else None


@router.post(CONNECTION_CHECK_PATH)
async def internal_connection_check(request: Request, tenant_id: str, provider_id: str):
    denied = _gate(request)
    if denied is not None:
        return denied
    scope = connection_check_scope(request, tenant_id, provider_id)
    if scope is None:
        return JSONResponse({"error": "invalid_connection_check"}, status_code=400)
    forward = request.app.state.forward_connection_check
    return await forward(tenant_id, provider_id, scope)


@router.get("/internal/usage")
async def internal_usage(
    request: Request,
    caller: str = "",
    since_ts: int | None = None,
    until_ts: int | None = None,
    bucket: str | None = None,
    group_by: str | None = None,
    project_id: int | None = None,
    environment_id: int | None = None,
) -> JSONResponse:
    denied = _gate(request)
    if denied is not None:
        return denied
    scope = _scope(project_id, environment_id)
    if scope is None:
        return JSONResponse({"error": "invalid_scope"}, status_code=400)
    caller = caller.strip()
    if not caller:
        return JSONResponse({"error": "caller_required"}, status_code=400)
    if group_by is not None and group_by not in host_store._USAGE_GROUPS:
        return JSONResponse({"error": "invalid_group_by"}, status_code=400)
    if any(ts is not None and not 0 <= ts <= _MAX_TS for ts in (since_ts, until_ts)) or (
        since_ts is not None and until_ts is not None and until_ts < since_ts
    ):
        return JSONResponse({"error": "invalid_window"}, status_code=400)
    window = {"since_ts": since_ts, "until_ts": until_ts}
    try:
        totals = await asyncio.to_thread(
            host_store.usage_totals, caller=caller, strict=True, **window, **scope
        )
        by_day = (
            (
                await asyncio.to_thread(
                    host_store.usage_aggregate, caller=caller, strict=True, **window, **scope
                )
            )["by_day"]
            if bucket == "day"
            else {}
        )
        groups = (
            await asyncio.to_thread(
                host_store.usage_groups, group_by, caller=caller, **window, **scope
            )
            if group_by
            else None
        )
    except Exception:
        return JSONResponse({"error": "ledger_unavailable"}, status_code=503)
    out: dict[str, Any] = {
        "caller": caller,
        **({"scope_version": 2, **scope} if scope else {}),
        "window": {
            "since_ts": since_ts,
            "until_ts": until_ts if until_ts is not None else int(time.time()),
        },
        # Calls with ts < watermark_ts are all in the ledger: a window whose
        # until_ts <= watermark_ts is closed and will not change.
        "watermark_ts": host_store.ledger_watermark(),
        "runs": totals["requests"],
        "errors": totals["errors"],
        "tokens_in": totals["tokens_in"],
        "tokens_out": totals["tokens_out"],
        "tokens_cached": totals["tokens_cached"],
        "tokens_total": totals["tokens_total"],
        "cost_usd": totals["cost_usd"],
    }
    if bucket == "day":
        out["buckets"] = [
            {"date": day, "runs": counter["requests"], "cost_usd": counter["cost_usd"]}
            for day, counter in sorted(by_day.items())
        ]
    if groups is not None:
        out["group_by"] = group_by
        out["groups"] = groups
    return JSONResponse(out)


@router.get("/internal/usage/report")
async def internal_usage_report(
    request: Request,
    caller: str = "",
    project_id: int | None = None,
    environment_id: int | None = None,
    since_ts: int | None = None,
    until_ts: int | None = None,
) -> JSONResponse:
    denied = _gate(request)
    if denied is not None:
        return denied
    scope = _scope(project_id, environment_id)
    if not scope:
        return JSONResponse({"error": "invalid_scope"}, status_code=400)
    caller = caller.strip()
    if not caller:
        return JSONResponse({"error": "caller_required"}, status_code=400)
    now = int(time.time())
    if (
        since_ts is None
        or until_ts is None
        or since_ts % 3600
        or until_ts % 3600
        or not host_store.scoped_usage_floor(now) <= since_ts < until_ts <= now
    ):
        return JSONResponse({"error": "invalid_window"}, status_code=400)
    try:
        report = await asyncio.to_thread(
            host_store.scoped_usage_report, caller, **scope, since_ts=since_ts, until_ts=until_ts
        )
    except Exception:
        return JSONResponse({"error": "ledger_unavailable"}, status_code=503)
    return JSONResponse(
        {
            "caller": caller,
            "scope_version": 2,
            **scope,
            "window": {"since_ts": since_ts, "until_ts": until_ts},
            **report,
        }
    )


@router.get("/internal/usage/refusals")
async def internal_usage_refusals(
    request: Request, tenant_id: int = 0, since_ts: int = -1, until_ts: int = -1
) -> JSONResponse:
    denied = _gate(request)
    if denied is not None:
        return denied
    if not 0 < tenant_id <= 2**63 - 1:
        return JSONResponse({"error": "invalid_tenant"}, status_code=400)
    if (
        not 0 <= since_ts < until_ts <= _MAX_TS
        or since_ts % host_store.REFUSAL_BUCKET_SECONDS
        or until_ts % host_store.REFUSAL_BUCKET_SECONDS
    ):
        return JSONResponse({"error": "invalid_window"}, status_code=400)
    try:
        groups = await asyncio.to_thread(host_store.ingress_refusals, tenant_id, since_ts, until_ts)
    except Exception:
        return JSONResponse({"error": "refusal_store_unavailable"}, status_code=503)
    return JSONResponse(
        {
            "tenant_id": tenant_id,
            "window": {"since_ts": since_ts, "until_ts": until_ts},
            "groups": groups,
        }
    )


@router.get("/internal/usage/route-outcomes")
async def internal_route_outcomes(
    request: Request,
    tenant_id: int = 0,
    environment_id: int = 0,
    route: str = "",
    since_ts: int = -1,
    until_ts: int = -1,
) -> JSONResponse:
    denied = _gate(request)
    if denied is not None:
        return denied
    if not (
        0 < tenant_id <= 2**63 - 1
        and 0 <= environment_id <= 2**63 - 1
        and re.fullmatch(r"route:[a-z0-9][a-z0-9-]{0,79}", route)
    ):
        return JSONResponse({"error": "invalid_route_scope"}, status_code=400)
    if (
        not 0 <= since_ts < until_ts <= _MAX_TS
        or since_ts % host_store.HOUR_SECONDS
        or until_ts % host_store.HOUR_SECONDS
    ):
        return JSONResponse({"error": "invalid_window"}, status_code=400)
    try:
        hours = await asyncio.to_thread(
            host_store.route_outcomes, tenant_id, environment_id, route, since_ts, until_ts
        )
    except Exception:
        return JSONResponse({"error": "route_outcome_store_unavailable"}, status_code=503)
    return JSONResponse(
        {
            "tenant_id": tenant_id,
            "environment_id": environment_id,
            "route": route,
            "window": {"since_ts": since_ts, "until_ts": until_ts},
            "latency_upper_bounds_ms": [*host_store.ROUTE_LATENCY_BOUNDS_MS, None],
            "hours": hours,
        }
    )


@router.get("/internal/usage/recent")
async def internal_usage_recent(
    request: Request,
    caller: str = "",
    limit: int = 50,
    project_id: int | None = None,
    environment_id: int | None = None,
) -> JSONResponse:
    denied = _gate(request)
    if denied is not None:
        return denied
    scope = _scope(project_id, environment_id)
    if scope is None:
        return JSONResponse({"error": "invalid_scope"}, status_code=400)
    caller = caller.strip()
    if not caller:
        return JSONResponse({"error": "caller_required"}, status_code=400)
    limit = max(1, min(int(limit), _RECENT_LIMIT_MAX))
    calls = []
    try:
        rows = await asyncio.to_thread(
            host_store.recent_calls, limit=limit, caller=caller, strict=True, **scope
        )
    except Exception:
        return JSONResponse({"error": "ledger_unavailable"}, status_code=503)
    for row in rows:
        calls.append(
            {
                "ts": row.get("ts"),
                "status": row.get("status"),
                "requested_model": row.get("requested_model"),
                "model_family": row.get("model_family"),
                "provider": row.get("provider_id"),
                "served_model_id": row.get("served_model_id"),
                "latency_ms": row.get("latency_ms"),
                "tokens_in": row.get("tokens_in"),
                "tokens_out": row.get("tokens_out"),
                "tokens_total": row.get("tokens_total"),
                "tokens_cached": row.get("tokens_cached"),
                "cost_usd": row.get("cost_usd"),
                "input_usd_per_million": row.get("input_usd_per_million"),
                "output_usd_per_million": row.get("output_usd_per_million"),
                "error_type": row.get("error_type"),
                "routing_summary": row.get("routing_summary"),
                "key_sha256_prefix": (row.get("consumer_sha") or "")[:12] or None,
                **(
                    {
                        "admission_scope": row["admission_scope"],
                        "admission_hold_usd": format(row["admission_hold_usd"], "f"),
                        **(
                            {"admission_charge_usd": format(row["admission_charge_usd"], "f")}
                            if row.get("admission_charge_usd") is not None
                            else {}
                        ),
                    }
                    if row.get("admission_scope") is not None
                    else {}
                ),
            }
        )
    return JSONResponse(
        {"caller": caller, "calls": calls, **({"scope_version": 2, **scope} if scope else {})}
    )


@router.get("/internal/usage/export")
async def internal_usage_export(
    request: Request,
    caller: str = "",
    after_id: int = 0,
    limit: int = 1000,
    project_id: int | None = None,
    environment_id: int | None = None,
) -> JSONResponse:
    """Raw ledger rows by id cursor — the reconciliation source of truth. Page
    until `rows` is empty; periods ending before `watermark_ts` are complete."""
    denied = _gate(request)
    if denied is not None:
        return denied
    scope = _scope(project_id, environment_id)
    if scope is None:
        return JSONResponse({"error": "invalid_scope"}, status_code=400)
    caller = caller.strip()
    if not caller:
        return JSONResponse({"error": "caller_required"}, status_code=400)
    if after_id < 0:
        return JSONResponse({"error": "invalid_cursor"}, status_code=400)
    limit = max(1, min(int(limit), _EXPORT_LIMIT_MAX))
    try:
        page = await asyncio.to_thread(host_store.usage_export, caller, after_id, limit, **scope)
    except Exception:
        return JSONResponse({"error": "ledger_unavailable"}, status_code=503)
    return JSONResponse(
        {"caller": caller, **({"scope_version": 2, **scope} if scope else {}), **page}
    )


@router.get("/internal/budgets")
async def internal_budgets(
    request: Request, tenant_id: int | None = None, period: str = ""
) -> JSONResponse:
    """Spent/reserved per key subject for one tenant and UTC month. Subjects
    are namespaced by tenant, so another tenant's identical subject never
    leaks into this answer."""
    denied = _gate(request)
    if denied is not None:
        return denied
    subjects = request.query_params.getlist("subject")
    if tenant_id is None or tenant_id <= 0:
        return JSONResponse({"error": "tenant_required"}, status_code=400)
    if not _PERIOD_RE.fullmatch(period):
        return JSONResponse({"error": "invalid_period"}, status_code=400)
    if (
        not subjects
        or len(subjects) > _BUDGET_SUBJECTS_MAX
        or any(not _SUBJECT_RE.fullmatch(s) for s in subjects)
    ):
        return JSONResponse({"error": "invalid_subject"}, status_code=400)
    try:
        rows = await asyncio.to_thread(host_store.subject_budgets, tenant_id, period, subjects)
    except Exception:
        return JSONResponse({"error": "budget_store_unavailable"}, status_code=503)
    return JSONResponse({"tenant_id": tenant_id, "period": period, "subjects": rows})


_ALLOWANCE_AMOUNT = re.compile(r"[0-9]{1,18}(?:\.[0-9]{1,12})?")
_CORRECTION_AMOUNT = re.compile(r"-?[0-9]{1,18}(?:\.[0-9]{1,12})?")


@router.get("/internal/budgets/shared/{tenant_id}/{scope}")
@router.put("/internal/budgets/shared/{tenant_id}/{scope}")
async def internal_shared_budget(request: Request, tenant_id: str, scope: str) -> JSONResponse:
    denied = _gate(request)
    if denied is not None:
        return denied
    if not _POSITIVE_ID.fullmatch(
        tenant_id
    ) or not control_plane_client.CONNECTION_REF_RE.fullmatch(scope):
        return JSONResponse({"error": "invalid_scope"}, status_code=400)
    change = None
    if request.method == "PUT":
        try:
            body = await request.json()
            revision = body["revision"]
            allowance = body["allowance_usd"]
            correction = body["correction_usd"]
            expires_at = body.get("expires_at")
            if (
                type(revision) is not int
                or not 0 <= revision < 2**63 - 1
                or (
                    allowance is not None
                    and (
                        not isinstance(allowance, str) or not _ALLOWANCE_AMOUNT.fullmatch(allowance)
                    )
                )
                or not isinstance(correction, str)
                or not _CORRECTION_AMOUNT.fullmatch(correction)
                or (
                    expires_at is not None
                    and (type(expires_at) is not int or not 0 < expires_at < 2**62)
                )
            ):
                raise ValueError("invalid settings")
            change = (
                revision,
                Decimal(allowance) if allowance is not None else None,
                Decimal(correction),
                expires_at,
            )
        except (ValueError, TypeError, KeyError):
            return JSONResponse({"error": "invalid_allowance"}, status_code=400)
    try:
        state = await asyncio.to_thread(
            host_store.shared_budget_account, int(tenant_id), scope, change=change
        )
    except Exception:
        return JSONResponse({"error": "budget_store_unavailable"}, status_code=503)
    if state is None:
        return JSONResponse({"error": "revision_conflict"}, status_code=409)
    return JSONResponse({"tenant_id": int(tenant_id), "scope": scope, **state})


router.include_router(fact_router)
