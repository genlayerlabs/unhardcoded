# Tenant request allowances

Set `REQUEST_ALLOWANCES_ENABLED=1` on each ingress replica that shares the
admission database. The setting defaults to off. When enabled, the operator's
internal route resolver can include this optional top-level field in a tenant's
route resolution response:

```json
{
  "request_allowance": {
    "period_start": 1796083200,
    "period_end": 1798761600,
    "request_count": 1000
  }
}
```

The timestamps are integer Unix seconds in UTC. The example permits 1,000
requests during December 2026. The start is inclusive and the end is exclusive.
Use the same period boundaries and current count for every route and key of the
tenant. The count can change during the period without resetting usage. Give
the next period a new start. Omit the field for unlimited requests, or set the
count to zero to refuse all requests until the period ends. An invalid or stale
period returns 503.

All replicas reserve against the same PostgreSQL counter before forwarding a
request. When the allowance is full, ingress responds with HTTP 429 and a
`Retry-After` delay in seconds, rounded up to the end of the period. Admission
store failures return HTTP 503.

Upstream failures release their slot when the background writer processes the
settlement. Successful
responses consume a slot, including a stream cut short by bounded draining
after the client disconnects. An unsettled slot can be reclaimed after an hour,
including when a replica exits or the background writer drops a settlement.
Each period has one counter and only outstanding requests have reservation
rows. The store's retention sweep removes ended periods and their reservations.

## Settlement by serving credential

For [bounded text chat](HORIZONTAL-SCALING.md#shared-scope-request-cost),
a route resolver can opt in by adding a positive `tenant_fallback_usd` to
`limits.shared_budget` alongside the existing key identity and request
allowance. For example, the following limits authorize a fixed 0.02 USD
fallback and require a live shared account.

```json
{
  "limits": {
    "shared_budget": {
      "scope": "team",
      "require_allowance": true,
      "monthly_budget_usd": "100",
      "max_call_cost_usd": "0.05",
      "tenant_fallback_usd": "0.02"
    }
  }
}
```

The fixed amount must fit the call ceiling and supports up to 12 decimal
places. Enable request allowances on every ingress and update all router
replicas before publishing the field. Missing or disabled request allowances
return 503 in this mode. A count of zero goes directly to budget admission.

Ingress tries to hold both a slot and a budget because a retry can change
credential origin. If the ceiling does not fit, the same transaction tries
the fixed amount against the key, scope and account limits. Managed attempts
must fit the actual hold and the configured attempt bounds. With only a slot,
the router skips every managed candidate. With neither authorization, ingress
returns 429. Unused holds are released asynchronously.

Reconcile `GET /internal/usage/export` once per ledger row `id`. The stored
`settlement` describes the decision submitted to the background writers.
The exact shared charge is in `admission_charge_usd`.

| Settlement | Request slots consumed | Shared charge |
| --- | ---: | --- |
| `request_allowance` | 1 | Zero |
| `tenant_fallback` | 0 | Fixed amount |
| `managed` | 0 | Winning inference cost only |
| `unmeasured` | 0 | Zero, managed inference cost unavailable |
| `none` | 0 | Zero, no successful serving provider identified |

The original cost fields still describe usage. A decision can appear before
the asynchronous settlement completes. Omit `tenant_fallback_usd` to keep
the independent request and budget checks and the original export format.
