# SaaS project/environment bridge (version 2)

This extends the existing control-plane bridge; it does not introduce a router,
policy algebra or evaluator. Legacy operator authentication and non-tenant calls
are unchanged. The engine submodule is unchanged.

## Authentication and scope

The ingress advertises `scope_version=2` when resolving a consumer key. A scoped
response must contain positive integer `project_id` and `environment_id`, with
`scope_version: 2` and the existing `tenant_id`. Partial or unknown versions are
inactive, never downgraded to tenant-wide access. Old control planes that return
the original tenant-only response remain supported.

The cloud must reject scoped keys when this capability is absent. Deploy this
dataplane before activating scoped keys in cloud; an old ingress cannot safely
serve a scoped key.

On every inference request the ingress resolves:

```text
GET /internal/tenants/{tenant}/projects/{project}/environments/{environment}/routes/{name}
    ?key_sha256={authenticated_key_digest}
```

The cloud checks that the key still exists, is unrevoked/unexpired and belongs to
that exact scope, then resolves the active unpaused revision. This check is not
cached: stale ingress authentication cannot bypass key revocation. Requests that
already passed authorization may finish; revocation is not cancellation.

The ingress strips client-supplied scope headers and stamps only resolved values:
`x-unhardcoded-scope-version`, `x-unhardcoded-project`,
`x-unhardcoded-environment`, plus the existing trusted tenant/internal headers.
Chat Completions and Responses follow the same contract resolver and Lua engine.

The shim validates the scope and fetches fresh credentials from the corresponding
`.../provider-env` endpoint. Both route and credential responses must echo the
matching version, tenant, project and environment. Missing/mismatched scopes or
control-plane failures reject scoped requests; no legacy credential fallback is
allowed. Sessions and provider-discovery caches include the environment identity.
The bounded routing summary records project/environment IDs, not secrets.

The version 2 credential response may include a `managed_providers` array of
up to 128 distinct, exact provider IDs. Each ID must exist in the router catalog
and be configured in `SAAS_SHARED_PROVIDERS`. Malformed grants reject the entire
scoped request with 503. Missing or empty grants preserve tenant credential
routing. Legacy tenant-wide responses cannot grant operator access.

Grants can accompany tenant credentials in `env` and `connections`. Tenant
credentials take precedence: a provider that has them never uses the operator's.
`credential_origin` in the usage export tells which ones served a call. When the
router does not share a granted provider, it ignores that grant if the scope has
tenant credentials, and rejects the request with 503 if it has none. The router
checks grants on each credential lookup, so removal applies to the next request.

The credential response may also include `connection_refs`, an object that names
the connection behind each credential: `{"env:OPENAI_API_KEY": "12",
"provider:bedrock": "13"}`. Values are opaque IDs of up to 128 letters, digits,
`_` or `-`. The router returns them as `connection_ref` in the usage export.
They only label usage, so the router ignores missing or malformed entries.

## Scoped model discovery

For version 2 keys, `GET /v1/models` lists explicitly callable routes. Each
model has an `id` of `route:<slug>`, `object` of `model`, and `owned_by` set to
the resolved consumer slug. A matching default also has `"default": true`.

The ingress fetches one page from the scoped `.../routes` collection with
`key_sha256` and an optional `after` cursor. The bridge returns the scope,
up to 100 callable slugs in `routes`, a nullable `default_route` and a nullable
`next_after`. It applies publication, pause, binding and alias rules. The
ingress also applies local route restrictions. If the response includes
`next_after`, pass it as `?after=<slug>` to continue, even on an empty page.
Discovery results are never cached or supplemented with provider models.

## Rollout boundary

This protocol is only one delivery block. The cloud must also enforce project
permissions in the dashboard, assign all issued keys/routes to environments and
restrict provider assignments by development/production grants before claiming
complete environment isolation. Do not expose a UI-only project boundary.

Cloud migration and deployment need a coordinated SaaS-only write pause so an old
control-plane instance cannot keep editing the original credential tables after
their encrypted blobs are migrated. Preserve originals for recovery; do not roll
back across subsequent project configuration changes without a validated restore
plan. No production deployment is authorized by these changes.

## Scoped usage and activity

The internal `/internal/usage` and `/internal/usage/recent` endpoints accept
`project_id` and `environment_id` together with the required caller slug. Partial
or nonpositive scopes are rejected. PostgreSQL applies all three filters before
aggregation or the recent-call limit; historical rows without a scope do not
appear in environment reports. Responses echo `scope_version: 2` and both IDs so
Cloud can reject an old ingress that ignores the new filters. Database errors
return 503; reads run off the ingress event loop and have a statement deadline.
The ledger is best-effort telemetry, not billing-grade accounting.

The companion Cloud #3 now wires scope through the entire dashboard. It includes
an opt-in two-process test using the actual Django bridge and this dataplane,
with concurrent Chat Completions/Responses, streaming/fallback, scope forgery,
revoked cached keys and removed connection assignments. Provider calls are fake;
this verifies isolation/recovery rather than a production throughput target.

## Bridge transport

HTTPS is required by default for all control-plane HTTP requests and the ingress
hop that carries trusted tenant headers to the shim. TLS certificate verification
remains enabled. Configure trusted internal certificates (including a CA bundle
where needed); do not expose the shim or internal control-plane endpoints publicly.

`CP_ALLOW_INSECURE_HTTP=1` is an explicit exception for isolated local development
or an operator-managed transport boundary. It does not add encryption. The local
Compose/test fixtures set it deliberately; SaaS production must leave it disabled.
Cloud's production settings also reject plaintext router/ingress URLs. Existing
operator-only deployments are unaffected because their control-plane integration
is disabled. Existing HTTP control-plane deployments must configure HTTPS or
explicitly opt into their existing insecure transport before adopting this release.

## Refusing a key that may not use a route

A scoped route lookup answers `403` with `"reason": "route_not_allowed"` when the
route is live but the calling key may not use it. A key that is bound to one
route names it in `allowed_route`:

```json
{"error": "This key is bound to another route",
 "reason": "route_not_allowed", "allowed_route": "compact"}
```

The ingress turns that into `403 caller_route_not_allowed` (the same code as the
per-caller route allow-list) with the message `This key can call only
route:compact.`; nothing is retried by well-behaved clients. `allowed_route` must
be a route slug; anything else is dropped and the message does not name a route.

A `404` with a `reason` is also the caller's to fix:

| `reason` | When | The ingress answers |
| --- | --- | --- |
| `no_default_route` | The call names no `model` and the key has no default route | `400 model_required` |
| `route_not_found` | The route does not exist, is unpublished or is paused. `route` names it, and `bound` is true when it is the only route the key can call | `404 route_not_found` |
| `route_alias_unavailable` | The key group replaces the route with one that is unpublished or paused | `404 route_not_found` |

A `404` without a known `reason`, and any other failure of the lookup, stays
`503 route_unavailable`.

Cost of a refusal, on top of the route lookup the ingress already makes (the
lookup count is unchanged and the lookup stays uncached): the client reads the
response body, which is a small JSON object, and the ingress records the rejection in
memory (one small event, a metrics counter and the stats counter under their
locks, appended to the dashboard's recent-rejections deque, which holds at most
`DASHBOARD_RECENT_LIMIT` entries, default 200). It makes no store query and no
log write, so a slow database or log sink does not slow it, and replicas share
no state for it.

## Limiting a key to addresses

A resolved key can carry `allowed_ips`, a list of IP addresses and CIDR ranges
(IPv4 or IPv6). The router asks for it with `allowed_ips_version=1` on the resolve
call. A control plane that does not know the parameter must answer `{"active": false}`
for a restricted key, so a router without support never admits one. A response
without the field, or with an empty list, leaves the key unrestricted. A list
that is not an array of valid addresses or ranges (at most 256 entries), an
explicit `null` included, makes the
key inactive, never unrestricted.

The router checks the list on **every request**, after the key resolves and
before any rate limit or budget, because the cached answer is shared by callers at
different addresses. A call from another address gets `403` with code
`ip_not_allowed`. The message names the address the router saw, never the list. The
refusal is counted with the other ingress refusals under the reason
`ip_not_allowed`. It applies to every endpoint that takes the key: `/v1/*`
(streaming included), `/v1/models`, `/v1/usage`, `/v1/session/*`, `/skill` and the key-authenticated
`/x/*` reads. The `/v1/connector` relay is not covered.

The caller's address comes from `TRUSTED_PROXY_COUNT` (default `0`):

- `0`: the connection's peer address. `X-Forwarded-For` is ignored. The ingress must then
  run with `--no-proxy-headers` (the image and `compose.yml` do), as Uvicorn would otherwise
  replace the peer by the forwarded address for a loopback client.
- `N > 0`: the Nth entry from the **right** of `X-Forwarded-For` (all header lines
  joined in order). The leftmost entries are the caller's to forge and are never used.
  With fewer than N entries, or an entry that is not an address, the address is
  unknown.

Each entry must be exactly an address (`1.2.3.4`, `1.2.3.4:80`, `2001:db8::1`, `[2001:db8::1]:80`,
optionally with a `%zone`); anything after it makes the address unknown.

A restricted key whose caller address is unknown is refused. IPv4-mapped IPv6
addresses (`::ffff:203.0.113.5`) are compared as IPv4.

Request path: the check adds one parse of the header and a scan of at most 256
networks on the request, with no query, call or lock. The parsed list lives in the
cached resolve entry, which is already bounded, so nothing new grows with traffic.
When the database is slow or down nothing changes: the list needs no database. A
refusal adds one counter write on the existing bounded background queue, which drops
when full. Replicas share nothing new; each decides from its own cached entry. A
changed list reaches a replica once its cached entry expires (`CP_RESOLVE_TTL_S`,
default 60 seconds, plus a stale grace of `CP_RESOLVE_STALE_GRACE_S`, default 300
seconds, if the control plane is unreachable).

## Key limits, budgets and reconciliation

The route response may carry the calling key's identity and limits:

```json
"key": {"id": 42, "subject": "g:7", "labels": {"team": "search"}},
"limits": {"monthly_budget_usd": "40.00", "rate_per_min": 120, "burst": 40}
```

`subject` (`g:<group id>` or `k:<key id>`) is the unit that limits apply to; any
limit may be `null`. Both objects absent means no key limits (older control
planes). A present but malformed object makes the route unavailable (`503
route_unavailable`): a limit is never silently dropped.

After the plan rate check the ingress enforces, in order:

1. the subject token bucket `"{caller}|{subject}"` (`429 key_rate_limit` with
   `Retry-After`);
2. an atomic PostgreSQL reservation of `CLOUD_BUDGET_RESERVATION_USD` (default
   0.05, capped at the budget itself) against `(tenant, subject, period)`,
   admitted only if `spent + reserved + reservation <= budget`
   (`402 key_budget_exhausted` with `budget_usd`, `budget_period` and `spent_usd`);
3. the per-pod capacity permit.

An unavailable store fails closed (`503 key_rate_limit_unavailable` /
`key_budget_unavailable`). Settlement runs on a bounded background queue.
For the key-only reservation, a successful call with unknown cost books the
reservation. A failed call with unknown cost books zero. A lost reservation
releases after 15 minutes and reported actual cost can exceed the estimate.
The recorded `routing_summary` includes `key_id` and `subject`.

### Daily and weekly limits

`limits.budget_periods` gives the period of `monthly_budget_usd` (`key`) and of
each level in `scope_budgets`:

```json
"budget_periods": {"key": "daily", "organization": "weekly"}
```

The periods are `daily` (UTC day), `weekly` (ISO week, from Monday 00:00 UTC)
and `monthly` (UTC month), the default. An unknown level or period makes the
route unavailable. The scoped route lookup sends `budget_periods=1`, which tells
the control plane that this router enforces them.

Every call counts in the day, the week and the month of its reservation, so a
limit whose period changes counts what the new period already spent. Days and
weeks do not include calls settled by a router without this feature. Their
totals are deleted after 35 days; months are kept.

While replicas of 2 versions run, an older one that names months only does not
see the calls that newer ones have in flight. A limit can be exceeded by those
calls until the older replicas are gone.

### Environment, project and organization caps

`limits.scope_budgets` caps the spend of all scoped keys below a level.
Unscoped keys count toward the organization's spend but are not refused by its cap:

```json
"scope_budgets": {"environment": "10.00", "project": null, "organization": "100.00"}
```

A missing or `null` level has no cap; zero refuses every call. An unknown level,
an invalid amount, or caps on an unscoped key make the route unavailable. The
scoped route lookup sends `scope_budgets=1`, which tells the control plane that
this router enforces caps. The router derives the budget subjects from the
scope it authenticated: `e:<environment id>`, `p:<project id>` and
`o:<tenant id>`.

One transaction checks the organization, project, environment, key or group, and
shared scope, and reserves the same amount on each limited one. A refusal names
the widest exhausted level with `402 organization_budget_exhausted`,
`project_budget_exhausted` or `environment_budget_exhausted`, in the shape of
`key_budget_exhausted`, and reserves nothing. The flat reservation is capped at
the smallest limit. A `shared_budget` call reserves its full
`max_call_cost_usd`, so every cap must have room for it. An exhausted cap also
refuses calls that `tenant_fallback_usd` would otherwise serve with tenant
credentials.

Settlement books the cost on every level, limited or not, so a cap set later
counts what its period already spent. It does not count calls settled by a
router without this feature. Calls without a key identity are not booked. If a
call has no reservation at all, unknown cost books nothing. If a settlement is
lost, levels without a reservation miss that call. Calls of one organization
take turns on its usage row while they reserve and settle.

A published route can also include `limits.shared_budget`:

```json
{
  "scope": "search",
  "monthly_budget_usd": "100.00",
  "max_call_cost_usd": "0.25",
  "guidance": "Contact your administrator for more capacity.",
  "help_url": "https://example.org/limits"
}
```

Keys in the same tenant and UTC month share spend when their scope IDs match.
Use a stable ID even when changing the limit. Each route resolution supplies the
current limit and ceiling. The lookup is uncached, so revocations and limit
changes apply to the next resolution. Enable shared scopes after every ingress
replica supports the field. Use decimal strings to transmit exact
amounts with up to 12 fractional digits. A zero limit rejects all calls.

The publisher must supply a positive ceiling covering the entire request,
including fallbacks and any auxiliary calls. The ingress charges that ceiling
against the scope and any key/group limit in one transaction. On exhaustion,
the ingress returns `402 shared_budget_exhausted` or `402 key_budget_exhausted`.
The shared error includes the optional `guidance` and `help_url`.

A known actual cost replaces the precharge on settlement. A request rejected
before forwarding settles at zero. Unknown cost and lost settlement leave the
full precharge in place, even after expiration. Reconciliation records become
eligible for pruning one day after expiry. An actual cost above the published
ceiling is logged and charged in full, so a publisher that supplies a ceiling
below actual upstream spend can exceed its configured budget.

### Shared allowances across months

`GET /internal/budgets/shared/{tenant_id}/{scope}` returns durable totals for
the published scope ID across UTC months. Both GET and PUT require
`x-internal-secret`. The account tracks guarded admissions made by ingress
replicas running this version. Upgrade every ingress replica before configuring
an allowance. To carry a starting balance from earlier activity, provide a
signed opening adjustment in `correction_usd`.

`PUT` replaces the allowance and cumulative correction at the supplied
settings revision. For example, the first write for a scope can use:

```json
{"revision": 0, "allowance_usd": "100.00", "correction_usd": "0"}
```

The response has the same shape as GET and advances `revision` by one.
A stale revision returns HTTP 409. Read the current state before retrying a
conflicting change. Admissions and settlements update the totals independently
of the settings revision. Use decimal strings with up to 12 fractional digits.
A null allowance disables the cross-month cap while preserving accounting.
Zero pauses admissions. A positive cap applies in addition to the published
monthly limits. An admission that would exceed the cap receives
`402 shared_allowance_exhausted`. When the cap is active, new-month admissions
can proceed with an earlier reservation still open because both charges count
toward the cross-month cap.

Monetary totals in the response are decimal strings. `precharged_usd` is the
sum of admitted ceilings. `replaced_usd` is the portion of those ceilings with
a known settlement, and `settled_usd` is the actual cost that replaced them.
Their difference `precharged_usd - replaced_usd` includes open reservations,
unknown costs and lost settlements. The total used for admission is
`committed_usd = precharged_usd - replaced_usd + settled_usd + correction_usd`.
The cumulative correction can be positive or negative and applies only to the
cross-month total. A known settlement applies once, to the scope and original
UTC month, while its reservation is retained. A correction can account for
information that arrives after the reservation is gone. These totals survive
reservation pruning and are separate from the ordinary usage export.

### Strict mode and allowance expiry

By default a `limits.shared_budget` scope with no account row or a null
allowance is admitted without a cross-month cap. A publisher that cannot reach
the router, or a restored or emptied store, therefore leaves admission open.
Set the optional boolean `require_allowance` (default `false`; any other type
invalidates the published limits, like the other fields) to fail closed:

```json
{"scope": "team", "require_allowance": true,
 "monthly_budget_usd": "100", "max_call_cost_usd": "0.05"}
```

With `require_allowance`, admission is refused with
`402 shared_allowance_exhausted` when the scope has no account row, a null
allowance, or an expired allowance. Without the field nothing changes.

`PUT /internal/budgets/shared/{tenant_id}/{scope}` also accepts an optional
`expires_at`, a positive integer in unix seconds, or `null`/absent for no
expiry. GET returns it as `expires_at` (integer or `null`). The PUT replaces or
clears the expiry atomically with the allowance, at the same revision rule, so
an operator that renews an allowance on every scan publishes a short expiry
and a scope whose publisher stops is refused once it passes. Under
`require_allowance` admission is refused once `expires_at` is at or before
PostgreSQL's `statement_timestamp()`; no replica's own clock is consulted. The
expiry is ignored without `require_allowance`.

Request path: the check reads the same `shared_budget_accounts` row, under the
same scope lock and in the same transaction, as the existing allowance check;
the expiry is one more column expression in that SELECT. It adds no query,
call, lock or allocation per request, and nothing that grows with tenants,
keys, providers or routes. The account table is bounded by the number of
scopes, as before. With two or more replicas the decision is made in
PostgreSQL, so every replica refuses at the same instant, and a replica holds
no copy of the allowance or its expiry.

When the store is slow or down, admission is bounded by two separate limits,
not one: waiting for a pooled connection is limited to 2 s, and the
transaction's statements each carry a 2 s `statement_timeout`. A request can
therefore wait longer than 2 s in total before it is refused with
`503 key_budget_unavailable` (with or without `require_allowance`); nothing is
admitted on a guess. The exposure to a store that is reachable but not updated
is bounded by the expiry: after `expires_at` a strict scope admits nothing,
and before it, calls count against the last allowance written.

### Admission provenance on the ledger

Every call admitted against a shared scope (`limits.shared_budget` or
`limits.shared_allowance`) records, in the ledger row written by the existing
background writer, `admission_scope` (the scope ID, at most 128 characters)
and `admission_hold_usd` (the amount held for the call, a decimal string with
up to 12 fractional digits; for an allowance-only scope this is the clamped
reservation, not the configured flat amount). Both fields are present in
`GET /internal/usage/export` and `GET /internal/usage/recent` rows and absent
for calls without a scope. They are stored with the row, so every re-export of a row ID
returns the same values regardless of later configuration changes or late
arrival, and a correction keyed by the row ID inherits them. Rows written before
this field existed have neither. The fields add no query or synchronous call to
the request path: two values ride on the insert that already happens.

A bounded call also records `admission_charge_usd`, the charge the bridge
reported for it and that the router submitted for asynchronous settlement, as a
decimal string with up to 12 fractional digits. Because settlement is
asynchronous, the field can be recorded before settlement succeeds (a dropped
or failed settlement leaves the reservation in the allowance totals). It is
present only when the bridge reported a charge (never for an allowance-only
scope). `cost_usd` comes from the response body, is rounded to six decimals and
is not the overrun source: a charge of `0.050000000001` against a `0.05` hold
exports `cost_usd` 0.05. Compare `admission_charge_usd` with
`admission_hold_usd`; the overrun is their difference when positive.

Amounts are handled with the column's full range (below 10**18, 12 fractional
digits). The charge is optional metadata: a value the column cannot hold or
that is not a number is left out, never dropping the usage row.

The ledger path adds constant-size work per scoped call: the hold (and charge)
are formatted to strings and one extra mapping of at most three entries is
merged into the event passed to the existing background writer, and the insert
carries three more values. Nothing is read, awaited or queued beyond what the
ledger already does, and nothing grows with traffic.

### Allowance-only scope

A route can instead publish `limits.shared_allowance`, which enforces only the
durable allowance and applies to every request shape (streaming, tools,
Responses, any path the route serves). It cannot be combined with
`limits.shared_budget`.

```json
{
  "scope": "search",
  "guidance": "Contact your administrator for more capacity.",
  "help_url": "https://example.org/limits"
}
```

There is no monthly limit and no per-call ceiling. The ingress reserves the
same flat amount as the key-only path, `min(CLOUD_BUDGET_RESERVATION_USD,
allowance - committed_usd)`, read under the scope lock in the transaction that
reserves every limit and cap. It refuses with `402 shared_allowance_exhausted`
when nothing remains, including a zero allowance and a scope whose allowance
has not been set yet (the scope fails closed; a null allowance set by `PUT`
does the same). Raising or lowering the allowance applies to the next
admission and keeps the totals exact. The request body is forwarded unchanged to
the requested path.

Optional settings, each absent by default. An invalid value or an unknown field
makes the route unavailable. The scoped route lookup sends
`shared_allowance_settings=1`, which tells the control plane that this router
enforces them. Older routers ignore them, so a control plane that needs them
must refuse a lookup without it, for example with 409:

* `hold_usd`: a positive amount reserved instead of
  `CLOUD_BUDGET_RESERVATION_USD`. A lower limit or cap on the key,
  group, environment, project or organization still lowers it.
* `require_allowance`: `true` also refuses once the allowance's `expires_at` has
  passed. Without it the expiry is ignored.
* `settle_ledger_cost`: `true` settles the allowance at what the control plane
  debits for the exported ledger row, so the two totals normally stay in step:
  * zero if `credential_origin` is `tenant`
  * the winning inference cost if only `decision_credential_origin` is `tenant`
  * otherwise `cost_usd`, or `winning_inference_cost_usd` when the total is
    unknown but that cost has a basis, or zero

  A call whose settlement is lost, for example because the process died, keeps its
  hold for 15 minutes. That is longer than the default request deadline, stream
  drain and settlement retries together. The next retention sweep, or the next
  refusal in the same allowance, then gives the hold back to the allowance and the
  caps. A settlement that arrives up to a day later still books its real cost.
  If the settlement stays lost but the ledger row was written, the control plane
  debits a cost that the allowance does not include. The control plane has to
  correct that difference with `correction_usd`.

  The cost is estimated in three cases. The ledger row carries the estimate in
  `cost_usd` and `winning_inference_cost_usd`, with the basis:
  * `estimated_stream`: a stream failed after it delivered output
  * `estimated_disconnect`: the client left before the cost was known
  * `estimated_usage`: an answer arrived from a priced model, but the provider
    reported neither a cost nor token counts

  The estimate prices the request text and the delivered text at 4 bytes per
  token. It uses the list price of the attempt that started the output, or
  `CLOUD_BUDGET_RESERVATION_USD` without one. Cached input is priced in full, so
  a call with a mostly cached prompt can be overcharged. Media, hidden reasoning
  and earlier failed attempts are not priced. A failure before any output costs
  nothing.

  Monthly limits and caps book the whole cost, whichever credentials served the
  call. If it is unknown, they book the winning inference cost, zero for a
  failed call, or else the reservation.
* `max_output_tokens`: the highest `max_tokens` any provider call of the request
  may carry. The router applies it after the policy, to every attempt, so
  neither the caller nor the policy can raise it. A lower value is kept.
  Providers that do not accept `max_tokens` (Codex) are not capped. A request
  can make several provider calls, each with its own cap.

Settlement replaces the reservation with the known cost on the bounded
background queue. Once a call has been dispatched, an unknown total keeps the
exact reservation (unless `settle_ledger_cost` is set), including after an HTTP
error or upstream timeout, and a client disconnect during a stream with missing
usage keeps it too (it is never raised to the flat amount). A call that was
never dispatched releases its reservation at zero.

Because the reservation is flat, a call can cost more than it reserved.
Overshoot already recorded by a settlement is part of `committed_usd` and
makes later admissions refuse sooner. Unsettled exposure is the sum, over
reservations not yet settled, of (actual cost - reservation). It is not
limited by `MAX_INFLIGHT_REQUESTS`: the reservation is taken before the
capacity permit, which is released once settlement is only enqueued, so
admissions waiting for capacity and calls whose settlement is still queued
count too. Settlement retries on a bounded queue and is dropped when the queue
is full or retries are exhausted; a dropped settlement leaves its
reservation, not the actual cost, in the total. Exposure is therefore bounded
by the number of unsettled reservations times the largest overshoot of one
call, and the number of unsettled reservations grows with request concurrency
and settlement lag rather than a fixed cap.

Reconciliation endpoints (same shared secret; `caller` and the complete
project/environment pair behave as for `/internal/usage`, filtering before
aggregation or paging):

* `GET /internal/usage?...&until_ts=&group_by=key|model|route|day|hour` adds a
  `groups` list (`key` groups by the full key digest). Windows are half-open
  (`since_ts <= ts < until_ts`). Every response carries `watermark_ts`
  (`now - LEDGER_WATERMARK_LAG_S`, capped by the oldest call still queued in
  this replica's ledger writer); a window with `until_ts <= watermark_ts` is
  closed.
* `GET /internal/usage/export?caller=&after_id=&limit=<=5000` returns ledger
  rows in id order with `next_after_id` and `watermark_ts`. Rows are delivered
  once they were inserted at least `LEDGER_WATERMARK_LAG_S` (default 120) ago, so
  the id cursor cannot pass a lower id still committing on another replica.
  `watermark_ts` is `now - LEDGER_WATERMARK_LAG_S`, capped by the oldest call
  still queued in this replica's ledger writer and by the oldest matching row
  not yet delivered: every call with `ts < watermark_ts` is in a page at or
  before `next_after_id`. Other replicas' writer backlogs are covered only by
  the lag.
* `GET /internal/budgets?tenant_id=&period=&subject=...` (repeatable, at most
  500) returns `spent_usd` and live `reserved_usd` per subject. `period` is a
  month (`YYYY-MM`), an ISO week (`YYYY-Www`) or a day (`YYYY-MM-DD`), in UTC.

`GET /internal/usage/refusals?tenant_id=<id>&since_ts=<epoch>&until_ts=<epoch>`
uses the same `x-internal-secret` as usage. Both timestamps are required and
must fall on UTC hour boundaries. The range includes the start hour and
excludes the end hour. The response includes `tenant_id`, the requested
`window`, and `groups` with `subject`, `reason`, `count`, `first_ts`,
and `last_ts`. The timestamps in a group are the first and last refusal
times in epoch seconds.

For authenticated SaaS tenants, the reason is the response error code
(for example `key_budget_exhausted`, `organization_budget_exhausted`,
`key_rate_limit`, `shared_budget_exhausted`, `consumer_budget_exhausted`,
or `caller_rate_limit`). A tenant-level limit without a resolved key
subject appears with `subject: null`. Unauthorized requests lack a
verified tenant and appear only in the existing reason-level
`llm_router_rejections_total` metric.

PostgreSQL keeps one counter per tenant, subject, reason, and UTC hour.
The read covers retained hours (`ROUTER_DB_RETENTION_DAYS`, default 30),
and an unavailable store returns 503 `refusal_store_unavailable`.
Recording is best effort. Counts can arrive late or be dropped during
an outage or when the bounded background queue fills.
