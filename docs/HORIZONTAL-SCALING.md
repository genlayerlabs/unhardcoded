# Horizontal scaling

The public router can run as a stateless, autoscaled pool without copying a
wallet identity or Codex refresh credentials. PostgreSQL is the shared admission
authority; one stateful control replica retains the existing RWO volumes and
serves private provider brokers.

## Runtime topology

```text
public Service / ALB
        |
        v
llm-router-api (2..N replicas, no PVC)
  nginx -> auth proxy -> router
             |            |---- normal providers
             |            |---- AntSeed private service
             |            `---- Codex private broker
             `---- PostgreSQL (key digests, rate buckets, ledger/settings)

llm-router-control (exactly 1 replica, existing RWO PVC owner)
  dashboard + synthetic probes + wallet keeper
  AntSeed sidecar (funded identity/SQLite)
  Codex broker (account files)
```

The control replica is deliberately not part of the autoscaled public Service.
Scaling it would duplicate money-moving keeper loops and contend for the RWO
volume. The API pool scales independently.

## Invariants

- Dashboard-created consumer keys are stored as exact SHA-256 digests in
  PostgreSQL. Plaintext is never added to the database. A key created or revoked
  on the control replica takes effect on every API replica in the same database
  transaction as its metadata.
- Rate limiting is a PostgreSQL-backed token bucket per consumer. Adding
  replicas does not multiply `RATE_PER_MIN` or `BURST`.
- Each API pod admits at most `MAX_INFLIGHT_REQUESTS` upstream calls and queues
  at most `MAX_PENDING_REQUESTS` briefly. Excess load receives `503
  router_overloaded` with `Retry-After`; callers can retry another ready replica
  instead of driving the pod into probe timeouts and 502s.
- `MAX_INFLIGHT_REQUESTS_PER_TENANT` bounds what 1 tenant can hold of that, queued
  requests included. `MAX_INFLIGHT_REQUESTS_BY_TENANT` overrides it by tenant ID,
  e.g. `{"12":60}`. Excess requests receive `429 tenant_concurrency_limit` with
  `Retry-After`. The limit is per pod: replicas multiply it. Zero, the default,
  means no limit; a zero override blocks the tenant. Keep it below
  `MAX_INFLIGHT_REQUESTS`, or 1 tenant can still fill the pod.
- Codex credentials stay on the control PVC. `codex_broker.py` selects an
  account and performs calls behind `CODEX_BROKER_TOKEN`; responses contain only
  canonical call results and quota headers, never tokens.
- AntSeed API replicas use the private AntSeed Service URL. Only the control
  replica runs the wallet keeper (`RUN_WALLET_KEEPER=1`); every API replica sets
  it to `0`.
- AntSeed seller concurrency is enforced with renewable PostgreSQL leases on
  both JSON and streaming calls. A peer's advertised cap therefore stays
  global as replicas are added, and a crashed pod's lease expires automatically.
- Synthetic probes have one owner. API replicas set
  `DASHBOARD_SYNTHETIC_PROBES_ENABLED=0`, so scaling does not multiply paid
  requests.
- Startup cost backfill has one owner. API replicas set `RUN_COST_BACKFILL=0`
  so a scale-out event cannot fan out the same maintenance query.

## Autoscaling signal

The auth proxy exposes low-cardinality Prometheus metrics on its private port:

- `llm_router_inflight_requests`
- `llm_router_pending_requests`
- `llm_router_capacity_requests`
- request, rejection, store-error, latency, and uptime metrics

Scrape `/metrics` directly with a PodMonitor; do not expose it through the
public nginx listener. KEDA should scale on the sum of active and pending calls,
with a target below the per-pod active cap. For example, with an active cap of
30, a target of 20 gives a new replica time to become Ready before the short
queue fills. Keep at least two replicas and add CPU as a secondary trigger.

Autoscaling does not create upstream quota. Consumer rate limits and provider
fallbacks remain the hard admission controls even when KEDA allows more pods.

## Provider alerts

Each replica reads the same operator observations from PostgreSQL. Deduplicate
across pods with `max by (provider, kind)` for balances and freshness, and
`max by (provider)` for exhaustion.

- `llm_router_provider_balance{provider,kind}` reports available funds for
  `credits_usd` and `deposits_usdc`, and the **used fraction** for `quota_window`.
- `llm_router_provider_balance_fetched_timestamp_seconds` has the same labels.
  Compare it with `time()` to detect stale readings. Unknown balances have no
  sample until the first usable observation. Failed reads leave the previous
  value and timestamp in place.
- `llm_router_provider_payment_required_timestamp_seconds{provider}` is the
  Unix time of the latest unresolved failure. Alert on values above zero.
  The next successful attempt on that provider clears it to zero.

The internal `/x/runtime` field `payment_required_at` groups active timestamps
by provider ID and credential origin (`managed` or `tenant`). Tenant attempts
share one signal per provider and never contribute to the operator gauges.

### Operator funding accounts

Open **Config → Operator funding** or read `funding_accounts` in the internal
`GET /x/runtime` response. Use the same catalog and `ROUTER_PROVIDER_DAILY_SPEND`
on ingress and router replicas. Explicit spend identities win. Otherwise a
marketplace alias uses its catalog source when that source is a provider
(e.g. `openrouter_market` shares `openrouter`), and other IDs stand alone.
Group only providers drawing on the same balance.

`remaining` is the latest successful reading in the row's unit. Codex reports
the used fraction, so the table shows one minus that reading. A ledger-only
account has no remaining amount or read time. `spent_today_usd` is separate
from the balance unit. It sums exact managed inference and decision costs
recorded since UTC midnight, excluding unknown costs and origins. It can lag
while writes are queued and is null if the one-second ledger query times out.
It excludes admission holds. Amounts are decimal strings. Times are Unix
seconds. `burn_per_day` and `days_left` are reserved and always null.

Set `funding.<account>.level` to `low` (default with a reader), `exhausted`
(default otherwise), or `off` (always visible as muted). Set
`funding.<account>.low_amount` as a decimal string with up to 12 places.
Resetting it restores the prior saved or environment threshold.

| Reader | Default low amount | Exhaustion floor |
| --- | --- | --- |
| OpenRouter | `openrouter.runway_credits_low_usd` | `openrouter.runway_credits_empty_usd` |
| AntSeed | `antseed.runway_deposits_low_usdc` | `antseed.runway_deposits_empty_usdc` |
| Codex | 1 minus `codex.runway_quota_low_fraction` | 0 |

An unresolved managed failure on any alias takes precedence over stale reads.
`exhausted_since` is the earliest active provider signal. Both enabled levels
flag missing reads or reads older than three hours for OpenRouter and 15
minutes for AntSeed and Codex. A fresh balance at or below the floor is
exhausted. Only level `low` warns below the low amount. The original provider
gauges remain available for diagnosis. One PromQL rule covers all active alerts.

```promql
max by (account, state) (llm_router_funding_alert_state{state=~"low|exhausted|stale"}) == 1
```

## Daily upstream spend ceilings

Set the same `ROUTER_PROVIDER_DAILY_SPEND` JSON on every router replica. Each key
is a stable upstream account identifier. By default it also names a catalog
provider. Use `provider_ids` to specify multiple catalog IDs for the account.
For example:

```json
{"example-provider":{"daily_usd":"50.00","max_attempt_usd":"0.25","provider_ids":["example-provider","example-provider_market"]}}
```

Set `max_attempt_usd` to an upper bound on the price of any allowed attempt,
including its maximum input and output, upstream retries, and all extras the
provider can charge. Use upstream request and account limits to establish that
bound. A zero `daily_usd` pauses dispatch by default. Amounts have up to 12
decimal places. The ceiling applies to routed inference using operator
credentials, including shared tenant routes. Tenant-supplied credentials have
their own upstream accounts.

Each admitted attempt commits its upper bound against the UTC day it starts,
before sending anything upstream. A confirmed provider-reported cost on a
successful response replaces the bound. Unmetered failures, cancellation,
missing usage, and dropped settlement writes keep the full charge. Requests
that cannot reserve take the next ranked candidate.

A call to a seller through the operator's buyer is the exception. When it ends
without a confirmed cost, it keeps what the seller could still collect for it:
every input token the request can hold and every output token it allows, at
the advertised price times the buyer's tolerance. That amount replaces the
bound only when it is lower, and only when the request sets `max_tokens`.
Without it, a failed call keeps `max_attempt_usd`: at 0.30 USD, 3,334 failed
calls fill a 1,000 USD ceiling that has spent almost nothing. The synchronous embedding
requires the async driver to use capped providers.

`tenant_daily_usd` limits each tenant on the account, and `tenants` overrides it
by tenant ID:

```json
{"example-provider":{"daily_usd":"2000.00","max_attempt_usd":"0.25","tenant_daily_usd":"50.00","tenants":{"12":"1000.00"}}}
```

An attempt has to fit both the tenant's limit and `daily_usd`, which stays the
ceiling for all tenants together. Tenant limits are shared by all replicas and
count from 00:00 UTC. A tenant over its limit takes the next ranked candidate,
and receives `429` if its limit refused the last one. Its own credentials are not
limited. Without `tenant_daily_usd`, only the listed
tenants have a limit. A release that does not know these 2 fields refuses to
start with them, so deploy the release first.

On the private router admin listener,
`GET /x/providers/{upstream_account}/daily-spend` returns today's effective ceiling,
committed spend (including in-flight charges), and reset time. Use `PUT` on the
same path with `{"override_usd":"75.00"}` to replace today's ceiling across
replicas or `{"override_usd":null}` to restore its configured value. The
override preserves all charges and expires at 00:00 UTC.

The ingress reports the same state for each account, so a ceiling that fills
can alert before the router stops using the provider:

- `llm_router_provider_daily_spend_committed_usd{account}` is what today's
  attempts booked, including what failed attempts never returned.
- `llm_router_provider_daily_spend_ceiling_usd{account}` is today's ceiling,
  with its override.
- `llm_router_provider_daily_spend_admits{account}` is 1 while another attempt
  fits, and 0 once the router skips the account until 00:00 UTC.

```promql
min by (account) (llm_router_provider_daily_spend_admits) == 0
```

## Price of a fallback

A route can list the same model at several providers, or at several sellers of
a marketplace. When the first one cannot serve (its attempt fails, its daily
ceiling is full, or shared credits ran out), the policy moves to the next
candidate, whatever it costs. The same model can cost 10 times more there.

`fallback_max_price_ratio` limits that. The first candidate the policy ranks
for a model sets the usual price of that model on the request, also when it is
then skipped. A later candidate for the same model is skipped when its price
is above the usual price times the ratio. Candidates for another model are not
compared: the route moves on to them. The price is 0.8 times the input price
plus 0.2 times the output price. A first candidate that is free sets no price.

- A route written as JSON sets `fallback_max_price_ratio`, a number from 1 to
  1000, next to `timeout_seconds`. The value of a published route replaces
  what a caller sends.
- `ROUTER_FALLBACK_MAX_PRICE_RATIO` sets it for every request without one.
  Unset, nothing is limited.

When every remaining candidate is skipped this way, the request ends with
`503` and the error `exhausted: fallback_price_denied`, and each skipped
candidate is in the decision path with that reason.

## Zero-downtime migration

1. Deploy the compatible application release to the existing single replica.
   It creates the new PostgreSQL tables idempotently and backfills configured
   key hashes.
2. Create `CODEX_BROKER_TOKEN` in the platform secret manager through IaC. Add
   the Codex broker and private AntSeed/Codex Service to the existing PVC-owning
   deployment.
3. Deploy the stateless API Deployment, PodMonitor, autoscaler, and PDB behind a
   shadow Service. Keep public traffic on the original Service while health,
   consumer-key auth, streaming, Codex, and AntSeed are exercised.
4. Route the dashboard to a control-only Service, then switch the public Service
   selector to the already-Ready API pods. No PVC is detached or handed over.
5. Observe overload rejections, p95 latency, replica count, database health, and
   provider errors before raising the maximum replica count.

Rollback is a Service-selector change back to the original control pod. The old
pod and PVC stay running during the migration, and the schema additions are
backward-compatible, so rollback does not require restoring storage.

All cluster resources, selectors, secrets, and scaling thresholds belong in the
GitOps/Terraform repositories. Do not patch the live Deployment or create the
broker token manually.

## Shared-scope request cost

The ingress reserves the published per-request ceiling in PostgreSQL before
forwarding a shared-scope request. The router deducts the configured worst-case
cost of each physical provider attempt from that request's remaining allowance
before dispatch. A retry or fallback must fit the same remaining allowance.
Unknown attempt costs retain their full bound. The trusted router returns the
aggregate charge for background settlement. A missing result keeps the ingress
precharge.

Set `SHARED_COST_ATTEMPT_LIMITS` on the router to a JSON array such as:

```json
[
  {
    "provider": "direct",
    "base_url": "https://inference.example/v1",
    "model": "text-model-version",
    "max_input_bytes": 65536,
    "max_output_tokens": 1024,
    "max_cost_usd": "0.05"
  },
  {
    "provider": "openrouter",
    "protocol": "decisions",
    "base_url": "https://openrouter.ai/api/alpha/decisions",
    "model": "typesafe/jev-1.13",
    "max_input_bytes": 16000,
    "max_cost_usd": "0.01"
  }
]
```

Each chat entry attests an upper bound for one POST to the exact HTTPS endpoint
and wire model using the operator's shared provider credentials. The limit covers
every accepted serialized JSON body up to `max_input_bytes` and all billable
output up to the enforced `max_tokens` limit. Include protocol overhead,
reasoning tokens if applicable, and any other charges in the bound. Configure
only endpoints that enforce the output limit, return trustworthy usage costs
when present, and charge within the bound even on failed or canceled calls.
Update the bound before changing the endpoint's charging or token semantics.
Keep configuration consistent on all router replicas.

Marketplace offers must match the configured provider, HTTPS seller endpoint
and wire model. Peer offers also require an exact `peer_id` match and a gateway
that honors that pin and enforces the attested bound. Peer attempts retain the
full bound at settlement because the seller can control the reported usage.
Discovery prices are used by ranking. They never authorize dispatch.

For an automatic route, a `decisions` entry attests the total charge for one
selection POST, including all output and overhead. Its `base_url` is the full
decision endpoint. The selector still requires the tenant's decision credential.
If the decision cannot be dispatched, the ordinary general-policy fallback runs
under the same guard. Selection and inference consume the same request allowance.
Reported costs can reduce settlement. The sum of the dispatch bounds must still
fit the original request ceiling.

Shared scopes support buffered text chat. Streaming, multimodal input, tools and
flow execution remain outside the supported request shape. The route's
first-token deadline applies to completion of the buffered provider call.
The default configuration allows no provider attempts for shared scopes.

During a UTC month rollover, a scope waits for the previous month's live
commitments to settle or expire. Admission uses PostgreSQL's UTC clock and a
transaction lock on the stable scope identity. A lost settlement retains the
precharge in the original month. The trusted bridge expires a request by the
reservation deadline and limits execution to 120 seconds.

Enable shared scopes only after ingress and router replicas run the version
with guarded dispatch. An upgraded ingress uses a dedicated internal endpoint
so a router that predates the guard returns an error.
