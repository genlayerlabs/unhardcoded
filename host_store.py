"""Host operational store (Postgres via psycopg3) — the call ledger + operator state.

The host's mutable operational state (operator knob overrides, the provider
overlay, dashboard-issued consumer keys, the call/usage ledger) is migrated off
the scattered JSON/JSONL files + in-process dicts into a single transactional
store.

Postgres (not SQLite) because the deployment runs the router and the ingress as
SEPARATE containers (router read-only on secrets, ingress read-write) sharing
state: a network DB both reach over TCP — no shared-file, no mount-asymmetry, no
WAL-reader-needs-RW gymnastics, and multi-pod ready. Prod = RDS; dev = a compose
`postgres` service. Connection from `DATABASE_URL`.

`calls` is the FACT TABLE: one raw row per LLM call, the source of truth from
which per-route / per-session views (reliability, latency, ttft, cost, session
totals) are DERIVED by query — not by host-side folding (combining/scoring is a
policy's job; the host stores raw and exposes raw).

Two write contracts:
- The ledger (`calls`) is best-effort TELEMETRY: fail-soft, offloaded off the
  request latency path via a bounded background queue.
- OPERATOR STATE (settings_overrides / provider_overlays / consumer_keys) is
  durable: the setters return a success bool so callers can surface a persistence
  failure — a silently-failed key revocation would be a security hole.

Schema is created idempotently under a Postgres advisory lock (race-safe across
the two containers starting at once). Retention on the ledger is bounded by
`DELETE WHERE ts < cutoff` (the discipline that fixed the usage-history OOMKilled
crashloop).
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import re
import threading
import time
import uuid
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
import functools
from decimal import Decimal, ROUND_CEILING, localcontext
from amounts import micro_usdc, usdc
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Json
from psycopg_pool import ConnectionPool

import seller_verification

_log = logging.getLogger("unhardcoded.host_store")

# A fixed 64-bit advisory-lock key for schema init (arbitrary constant).
_SCHEMA_LOCK_KEY = 0x686F7374_73746F72

_PRUNE_EVERY = 500          # run a retention sweep once per this many inserts
_WRITE_QUEUE_MAX = 10_000   # cap the background ledger-write backlog
HOUR_SECONDS = 3600
REFUSAL_BUCKET_SECONDS = HOUR_SECONDS
ROUTE_LATENCY_BOUNDS_MS = (100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000)


def _set_dashboard_statement_timeout(conn: Any) -> None:
    """Bound dashboard reads inside the current transaction at PostgreSQL level."""
    raw = os.getenv("DASHBOARD_DB_STATEMENT_TIMEOUT_MS", "10000")
    try:
        timeout_ms = max(100, min(int(raw), 60_000))
    except (TypeError, ValueError):
        timeout_ms = 10_000
    conn.execute("SELECT set_config('statement_timeout', %s, true)",
                 [str(timeout_ms)])


def _retention_days() -> int:
    """Validated retention window — a non-integer or < 1 env value must not crash
    import or compute a future cutoff that prunes the whole ledger."""
    raw = os.getenv("ROUTER_DB_RETENTION_DAYS", "30")
    try:
        d = int(raw)
    except (TypeError, ValueError):
        _log.warning("invalid ROUTER_DB_RETENTION_DAYS=%r; using 30", raw)
        return 30
    if d < 1:
        _log.warning("ROUTER_DB_RETENTION_DAYS=%r must be >= 1; using 30", raw)
        return 30
    return d


_RETENTION_DAYS = _retention_days()

_SCHEMA_STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS ingress_refusals (
        tenant_id BIGINT NOT NULL,
        hour_ts BIGINT NOT NULL,
        subject TEXT NOT NULL,
        reason TEXT NOT NULL,
        count BIGINT NOT NULL,
        first_ts BIGINT NOT NULL,
        last_ts BIGINT NOT NULL,
        PRIMARY KEY (tenant_id, hour_ts, subject, reason)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_ingress_refusals_hour ON ingress_refusals (hour_ts)",
    """CREATE TABLE IF NOT EXISTS route_outcome_hours (
        tenant_id BIGINT NOT NULL,
        environment_id BIGINT NOT NULL,
        route VARCHAR(86) NOT NULL,
        hour_ts BIGINT NOT NULL,
        calls BIGINT NOT NULL,
        successes BIGINT NOT NULL,
        upstream_errors BIGINT NOT NULL,
        timeouts BIGINT NOT NULL,
        fallbacks BIGINT NOT NULL,
        first_token_ms BIGINT[] NOT NULL,
        full_answer_ms BIGINT[] NOT NULL,
        PRIMARY KEY (tenant_id, environment_id, route, hour_ts)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_route_outcome_hours_hour ON route_outcome_hours (hour_ts)",
    """CREATE TABLE IF NOT EXISTS request_allowance_periods (
        tenant_id BIGINT NOT NULL,
        period_start BIGINT NOT NULL,
        period_end BIGINT NOT NULL,
        used BIGINT NOT NULL DEFAULT 0 CHECK (used >= 0),
        PRIMARY KEY (tenant_id, period_start)
    )""",
    """CREATE INDEX IF NOT EXISTS idx_request_allowance_period_end
       ON request_allowance_periods (period_end)""",
    """CREATE TABLE IF NOT EXISTS request_allowance_reservations (
        id TEXT PRIMARY KEY,
        tenant_id BIGINT NOT NULL,
        period_start BIGINT NOT NULL,
        expires_at BIGINT NOT NULL,
        FOREIGN KEY (tenant_id, period_start)
            REFERENCES request_allowance_periods (tenant_id, period_start) ON DELETE CASCADE
    )""",
    """CREATE INDEX IF NOT EXISTS idx_request_allowance_expiry
       ON request_allowance_reservations (tenant_id, period_start, expires_at)""",
    """CREATE TABLE IF NOT EXISTS calls (
        id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ts              BIGINT NOT NULL,
        usage_event_id  TEXT,
        session_id      TEXT,
        consumer_sha    TEXT,
        caller          TEXT,
        route_key       TEXT,
        provider_id     TEXT,
        model_family    TEXT,
        served_model_id TEXT,
        requested_model TEXT,
        status          INTEGER,
        error_type      TEXT,
        latency_ms      DOUBLE PRECISION,
        tokens_in       BIGINT,
        tokens_out      BIGINT,
        tokens_total    BIGINT,
        tokens_cached   BIGINT,
        cost_usd        DOUBLE PRECISION,
        served_by       TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS idx_calls_ts       ON calls(ts)",
    "CREATE INDEX IF NOT EXISTS idx_calls_route    ON calls(route_key, ts)",
    "CREATE INDEX IF NOT EXISTS idx_calls_session  ON calls(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_calls_consumer ON calls(consumer_sha, ts)",
    "CREATE INDEX IF NOT EXISTS idx_calls_caller   ON calls(caller, ts)",
    # Evolve the existing `calls` fact table in place — CREATE TABLE IF NOT EXISTS
    # never alters a table that already exists. Idempotent both ways: a no-op on a
    # fresh DB (the CREATE above already has these columns), the actual migration
    # on a DB that predates them. #3: the executed route identity + cache tokens.
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS tokens_cached BIGINT",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS served_by TEXT",
    # How cost_usd was determined ('reported' = the provider's own authoritative
    # cost = an INDEPENDENT signal; 'computed' = derived from the list price =
    # tautological; 'subscription' = $0). Lets the cost-accuracy panel flag only
    # rows with real signal instead of training the operator to ignore drift.
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS cost_basis TEXT",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS cost_usd_exact NUMERIC(30,12)",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS winning_inference_cost_usd_exact NUMERIC(30,12)",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS decision_cost_usd_exact NUMERIC(30,12)",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS winning_inference_cost_usd DOUBLE PRECISION",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS winning_inference_cost_basis TEXT",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS usage_cost_details JSONB",
    # Admission provenance: the shared scope a call was admitted against and the
    # amount held for it. NULL for calls without a scope and for older rows.
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS admission_scope VARCHAR(128)",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS admission_hold_usd NUMERIC(30,12)",
    # The exact reconciled charge of a bounded call, before the response body's
    # six-decimal cost rounding. NULL when the bridge reported none.
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS admission_charge_usd NUMERIC(30,12)",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS input_usd_per_million DOUBLE PRECISION",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS output_usd_per_million DOUBLE PRECISION",
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS routing_summary JSONB",
    # Per-ATTEMPT route observations (one row per provider call the engine made,
    # including failed fallback tries — a grain `calls` does NOT have: `calls` is
    # per-REQUEST, final route only). The RAW from which reliability/latency are
    # derived on the fly (route_stats), replacing the in-process EMA dicts. Written
    # by the fold site in llm_router_host; route_key identity stays host-internal
    # (provider|family|served_by), never enters the signature.
    """CREATE TABLE IF NOT EXISTS route_observations (
        id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ts                 BIGINT NOT NULL,
        provider_id        TEXT,
        model_family       TEXT,
        served_by          TEXT,
        ok                 BOOLEAN NOT NULL,
        latency_ms         DOUBLE PRECISION,
        error_kind         TEXT,
        http_status        INTEGER,
        tools_requested    BOOLEAN,
        tool_calls_emitted BOOLEAN
    )""",
    "CREATE INDEX IF NOT EXISTS idx_route_obs_ts ON route_observations(ts)",
    "CREATE INDEX IF NOT EXISTS idx_route_obs_route"
    " ON route_observations(provider_id, model_family, served_by, ts)",
    # #4c: learned tool capability is derived from these per-attempt signals.
    "ALTER TABLE route_observations ADD COLUMN IF NOT EXISTS error_kind TEXT",
    "ALTER TABLE route_observations ADD COLUMN IF NOT EXISTS http_status INTEGER",
    "ALTER TABLE route_observations ADD COLUMN IF NOT EXISTS tools_requested BOOLEAN",
    "ALTER TABLE route_observations ADD COLUMN IF NOT EXISTS tool_calls_emitted BOOLEAN",
    "ALTER TABLE route_observations ADD COLUMN IF NOT EXISTS model_match BOOLEAN",
    """CREATE TABLE IF NOT EXISTS settings_overrides (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS provider_funding (
        provider_id text NOT NULL,
        origin text NOT NULL CHECK (origin IN ('managed', 'tenant')),
        outcome_ns bigint NOT NULL DEFAULT 0,
        exhausted boolean NOT NULL DEFAULT false,
        balance_kind text,
        balance numeric,
        fetched_at bigint,
        PRIMARY KEY (provider_id, origin)
    )""",
    """CREATE TABLE IF NOT EXISTS provider_facts (
        name TEXT NOT NULL,
        provider_id TEXT NOT NULL,
        value BOOLEAN NOT NULL,
        observed_at_ms BIGINT NOT NULL CHECK (observed_at_ms >= 0),
        detail JSON,
        PRIMARY KEY (name, provider_id)
    )""",
    """CREATE TABLE IF NOT EXISTS provider_overlays (
        provider_id TEXT PRIMARY KEY, entry TEXT NOT NULL, added_at BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS provider_relays (
        provider_id TEXT PRIMARY KEY, base_url TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS consumer_keys (
        consumer TEXT PRIMARY KEY, record TEXT NOT NULL, updated_at BIGINT NOT NULL
    )""",
    # Exact, one-way API-key digests used by every ingress replica.  The JSON
    # consumer record intentionally exposes only a short fingerprint for the
    # dashboard; that is not enough to resolve a key on another pod.  Keeping
    # the full SHA-256 in a normalized table makes dashboard-created keys work
    # across a horizontally scaled auth tier without storing plaintext keys.
    """CREATE TABLE IF NOT EXISTS consumer_key_digests (
        digest TEXT PRIMARY KEY,
        consumer TEXT NOT NULL,
        created_at BIGINT NOT NULL,
        updated_at BIGINT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_consumer_key_digests_consumer"
    " ON consumer_key_digests(consumer)",
    """CREATE TABLE IF NOT EXISTS connection_check_limits (
        tenant_id BIGINT PRIMARY KEY,
        next_check TIMESTAMPTZ NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_connection_check_expiry ON connection_check_limits(next_check)",
    # A PostgreSQL-backed token bucket is the global admission authority.  The
    # old deque lived in one Python process, so N replicas multiplied every
    # caller's quota by N.  One row per consumer keeps sustained rate + burst
    # semantics stable as the ingress pool scales.
    """CREATE TABLE IF NOT EXISTS consumer_rate_buckets (
        consumer TEXT PRIMARY KEY,
        tokens DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL
    )""",
    # Short renewable leases make a marketplace seller's advertised
    # max_concurrency global across router replicas. A crashed pod stops
    # renewing and its slots become reclaimable without operator cleanup.
    """CREATE TABLE IF NOT EXISTS peer_concurrency_leases (
        lease_id TEXT PRIMARY KEY,
        peer_id TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_peer_concurrency_leases_peer_expiry"
    " ON peer_concurrency_leases(peer_id, expires_at)",
    """CREATE TABLE IF NOT EXISTS consumer_budget_usage (
        consumer TEXT PRIMARY KEY, spent_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
        updated_at BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS analytics_hourly (
        bucket_start BIGINT NOT NULL,
        caller TEXT NOT NULL, key_prefix TEXT NOT NULL, provider_id TEXT NOT NULL,
        model_family TEXT NOT NULL, requested_model TEXT NOT NULL,
        served_model_id TEXT NOT NULL, status INTEGER NOT NULL,
        requests BIGINT NOT NULL, errors BIGINT NOT NULL,
        tokens_in BIGINT NOT NULL, tokens_out BIGINT NOT NULL,
        tokens_total BIGINT NOT NULL, tokens_cached BIGINT NOT NULL DEFAULT 0,
        cost_usd DOUBLE PRECISION NOT NULL,
        priced BIGINT NOT NULL, last_seen BIGINT,
        PRIMARY KEY(bucket_start, caller, key_prefix, provider_id, model_family,
                    requested_model, served_model_id, status)
    )""",
    "ALTER TABLE analytics_hourly ADD COLUMN IF NOT EXISTS tokens_cached BIGINT NOT NULL DEFAULT 0",
    "CREATE INDEX IF NOT EXISTS idx_analytics_hourly_caller ON analytics_hourly(caller,bucket_start)",
    "CREATE INDEX IF NOT EXISTS idx_analytics_hourly_provider ON analytics_hourly(provider_id,bucket_start)",
    "CREATE INDEX IF NOT EXISTS idx_analytics_hourly_model ON analytics_hourly(model_family,bucket_start)",
    """CREATE TABLE IF NOT EXISTS analytics_rollup_state (
        name TEXT PRIMARY KEY, covered_from BIGINT, covered_until BIGINT,
        updated_at BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS scoped_usage_hours (
        caller TEXT NOT NULL, project_id TEXT NOT NULL, environment_id TEXT NOT NULL,
        bucket_start BIGINT NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL,
        requests BIGINT NOT NULL, errors BIGINT NOT NULL, cost_usd DOUBLE PRECISION NOT NULL,
        PRIMARY KEY(caller, project_id, environment_id, bucket_start, kind, label)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_scoped_usage_bucket ON scoped_usage_hours(bucket_start)",
    """CREATE TABLE IF NOT EXISTS scoped_usage_coverage (
        bucket_start BIGINT PRIMARY KEY, updated_at BIGINT NOT NULL
    )""",
    # The antseed marketplace book. One RAW row per (peer, advertised service) —
    # the seller's announced prices/caps/reputation, stored as columns, not
    # interpreted: ranking/admission stays in sources/antseed.offers_sync (host)
    # and the Σ_pol policy (core). WRITTEN by the antseed sidecar (the only
    # producer; it runs the `antseed network browse` CLI), READ by
    # sources/antseed._load_market. `observed_at` is OUR browse stamp (epoch ms),
    # distinct from the network's `last_seen`; the 15-min sliding window that
    # merge-market.js used to union by hand is now just a read-time filter on it.
    """CREATE TABLE IF NOT EXISTS peer_offers (
        peer_id         TEXT NOT NULL,
        service         TEXT NOT NULL,
        price_in        DOUBLE PRECISION,
        price_out       DOUBLE PRECISION,
        price_cached_in DOUBLE PRECISION,
        max_concurrency INTEGER,
        reputation      DOUBLE PRECISION,
        last_seen       BIGINT,
        last_reached_at BIGINT,
        observed_at     BIGINT NOT NULL,
        first_seen      BIGINT,
        fetched_at      BIGINT,
        protocols       TEXT[],
        seller_stake_ants DOUBLE PRECISION,
        seller_stake_observed_at BIGINT,
        agent_id        BIGINT,
        PRIMARY KEY (peer_id, service)
    )""",
    "ALTER TABLE peer_offers ADD COLUMN IF NOT EXISTS last_reached_at BIGINT",
    "ALTER TABLE peer_offers ADD COLUMN IF NOT EXISTS protocols TEXT[]",
    "ALTER TABLE peer_offers ADD COLUMN IF NOT EXISTS seller_stake_ants DOUBLE PRECISION",
    "ALTER TABLE peer_offers ADD COLUMN IF NOT EXISTS seller_stake_observed_at BIGINT",
    "ALTER TABLE peer_offers ADD COLUMN IF NOT EXISTS agent_id BIGINT",
    "CREATE INDEX IF NOT EXISTS idx_peer_offers_observed ON peer_offers(observed_at)",
    # What the AntSeed auditors publish on the chain about a seller's model, one row
    # per seller and service name (as announced) that the antseed sidecar
    # (write-verdicts.js) has read: verdict SAME, DIFF, UNDETERMINED or NONE (nothing
    # live). A row is REPLACED at each read of its service, which also gives its
    # read_at (MILLISECONDS), so a cleared or expired verdict becomes NONE and a failed
    # read leaves the row and its time. valid_until_epoch and epoch are the chain's,
    # epoch being the one the read saw. Bounded: the services of the sellers browsed
    # and those flagged, and rows not read for 48 hours are pruned.
    # seller_verdict_reads holds when each seller's counts were last read.
    """CREATE TABLE IF NOT EXISTS seller_verdicts (
        peer_id           TEXT NOT NULL,
        service           TEXT NOT NULL,
        verdict           TEXT NOT NULL,
        valid_until_epoch BIGINT NOT NULL,
        epoch             BIGINT NOT NULL,
        read_at           BIGINT NOT NULL,
        PRIMARY KEY (peer_id, service)
    )""",
    # The latest chain epoch the sidecar has observed (one row, only moves forward). A
    # verdict is live only below its valid_until_epoch, so every reader applies this to
    # every verdict, also to those the last poll did not read again.
    """CREATE TABLE IF NOT EXISTS seller_verdict_epoch (
        id          BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (id),
        epoch       BIGINT NOT NULL,
        observed_at BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS seller_verdict_reads (
        peer_id  TEXT PRIMARY KEY,
        agent_id BIGINT NOT NULL,
        read_at  BIGINT NOT NULL
    )""",
    # The antseed buyer's status (escrow + session pin + wallet), one row per
    # buyer pid. WRITTEN by the antseed sidecar (write-status.js on the poll loop
    # + control.js after a wallet op), READ by sources/antseed (_pinned_peer +
    # balances). Raw buyer-reported fields as columns; the deposits stay TEXT (the
    # buyer reports them as strings) and are coerced on read, as the JSON was.
    """CREATE TABLE IF NOT EXISTS buyer_status (
        pid                TEXT PRIMARY KEY,
        pinned_peer_id     TEXT,
        deposits_available TEXT,
        deposits_reserved  TEXT,
        wallet_address     TEXT,
        connection_state   TEXT,
        fetched_at         BIGINT
    )""",
    # What each antseed seller billed for each call. WRITTEN by the antseed
    # sidecar (bill-hook.mjs) when the bill arrives, usually just after the
    # answer, possibly never. request_id is the x-antseed-request-id of the
    # response. The seller names the amount and the buyer may sign less, so
    # readers must bound it. billed_at in MILLISECONDS.
    """CREATE TABLE IF NOT EXISTS seller_bills (
        peer_id           TEXT NOT NULL,
        request_id        TEXT NOT NULL,
        amount_micro_usdc BIGINT NOT NULL,
        billed_at         BIGINT NOT NULL,
        PRIMARY KEY (peer_id, request_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_seller_bills_billed ON seller_bills(billed_at)",
    # What each call to an antseed seller costs at its advertised price. WRITTEN by
    # the router. Together with seller_bills it shows which sellers overcharge.
    # ts in SECONDS.
    """CREATE TABLE IF NOT EXISTS seller_calls (
        peer_id        TEXT NOT NULL,
        request_id     TEXT NOT NULL,
        advertised_usd NUMERIC NOT NULL,
        ts             BIGINT NOT NULL,
        PRIMARY KEY (peer_id, request_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_seller_calls_ts ON seller_calls(ts)",
    "CREATE INDEX IF NOT EXISTS idx_seller_calls_peer ON seller_calls(peer_id, ts)",
    # The total signed over to each antseed seller since a payment channel opened,
    # the most it can collect, as of the last poll that saw a change on the UTC day:
    # what is signed between that poll and midnight counts for the next day. WRITTEN
    # by the antseed sidecar (write-channels.js) on the poll loop. settled is NULL
    # when the buyer did not see a settlement. Never pruned: it is a money audit
    # trail with few rows. updated_at and opened_at in MILLISECONDS. polled_at, also
    # in MILLISECONDS, is when the sidecar last wrote the row: the channel's own
    # updated_at does not move while it is idle. buyer_pid is the buyer proxy that
    # owns the channel (buyer_status.pid), reserve_micro_usdc what the buyer reserved
    # on the chain when it opened it, and deadline_at, in MILLISECONDS, the deadline
    # the buyer set on it. Rows written before these existed lack them and are not
    # trusted.
    """CREATE TABLE IF NOT EXISTS seller_channels (
        channel_id         TEXT NOT NULL,
        utc_day            DATE NOT NULL,
        peer_id            TEXT NOT NULL,
        signed_micro_usdc  BIGINT NOT NULL,
        settled_micro_usdc BIGINT,
        status             TEXT NOT NULL,
        updated_at         BIGINT NOT NULL,
        PRIMARY KEY (channel_id, utc_day)
    )""",
    "ALTER TABLE seller_channels ADD COLUMN IF NOT EXISTS opened_at BIGINT",
    "ALTER TABLE seller_channels ADD COLUMN IF NOT EXISTS polled_at BIGINT",
    "ALTER TABLE seller_channels ADD COLUMN IF NOT EXISTS buyer_pid TEXT",
    "ALTER TABLE seller_channels ADD COLUMN IF NOT EXISTS reserve_micro_usdc BIGINT",
    "ALTER TABLE seller_channels ADD COLUMN IF NOT EXISTS deadline_at BIGINT",
    # What each antseed seller charged its other buyers over the last day, relative to
    # its advertised prices, from settlements on the chain, between 1.0 and 1.4. REPLACED daily by the antseed sidecar
    # (write-history.js). updated_at in MILLISECONDS.
    """CREATE TABLE IF NOT EXISTS seller_history (
        peer_id    TEXT PRIMARY KEY,
        ratio      DOUBLE PRECISION NOT NULL,
        buyers     INTEGER NOT NULL,
        updated_at BIGINT NOT NULL
    )""",
    # The wallet keeper's operation ledger — the audit trail, the rate-cap ledger
    # and the dashboard feed in ONE table. Every row is an INTENT written BEFORE
    # the transaction fires and updated with its outcome after, so a crash between
    # the two leaves a `pending` row to reconcile instead of an invisible spend on
    # Base mainnet. The cooldown and the daily cap are DERIVED from these rows
    # (not from process memory) so a pod restart cannot reset either. Deliberately
    # NOT pruned by the retention sweep: it is a money audit trail, and it grows a
    # handful of rows per day. ts / updated_at in SECONDS.
    """CREATE TABLE IF NOT EXISTS wallet_ops (
        id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ts             BIGINT NOT NULL,
        pid            TEXT NOT NULL,
        op             TEXT NOT NULL,
        amount_usdc    DOUBLE PRECISION,
        reason         TEXT,
        pre_available  DOUBLE PRECISION,
        post_available DOUBLE PRECISION,
        pre_reserved   DOUBLE PRECISION,
        post_reserved  DOUBLE PRECISION,
        outcome        TEXT NOT NULL,
        detail         TEXT,
        updated_at     BIGINT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_wallet_ops_pid_ts ON wallet_ops(pid, ts)",
    "CREATE INDEX IF NOT EXISTS idx_wallet_ops_open ON wallet_ops(pid, op, outcome)",
    # The escrow RATCHET moves USDC from deposits_available to deposits_reserved,
    # so `available` alone cannot tell a deposit that never landed from a deposit
    # that landed and was immediately reserved by an opening channel. Both sides
    # are recorded so the money-pump breaker can score the SUM (see
    # wallet_keeper._settle_topups). Added after the table shipped, hence ALTER.
    "ALTER TABLE wallet_ops ADD COLUMN IF NOT EXISTS amount_micro_usdc BIGINT",
    "ALTER TABLE wallet_ops ADD COLUMN IF NOT EXISTS pre_available_micro_usdc BIGINT",
    "ALTER TABLE wallet_ops ADD COLUMN IF NOT EXISTS pre_reserved_micro_usdc BIGINT",
    "ALTER TABLE wallet_ops ADD COLUMN IF NOT EXISTS pre_reserved DOUBLE PRECISION",
    "ALTER TABLE wallet_ops ADD COLUMN IF NOT EXISTS post_reserved DOUBLE PRECISION",
    # Dashboard login audit (#5) — replaces dashboard-logins.jsonl. A small record
    # read whole by the dashboard, so it follows the consumer_keys pattern: the
    # row as a JSON record in TEXT (not analysed by column). ts in SECONDS.
    """CREATE TABLE IF NOT EXISTS login_history (
        id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ts     BIGINT NOT NULL,
        record TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_login_history_ts ON login_history(ts)",
    # Direct-provider list prices (openai/anthropic/google) scraped from each
    # provider's OFFICIAL pricing page by sources/official_pricing, one row per
    # (provider, curated family). The DURABLE source of truth: routing coasts on
    # this table when a scrape is stale or fails, so a redesigned pricing page
    # degrades coverage instead of zeroing a price to +inf. price_cached_in is the
    # cache-READ (hit) price — kept for effective-cost work, mirrors peer_offers.
    """CREATE TABLE IF NOT EXISTS provider_prices (
        provider_id     TEXT NOT NULL,
        model_family    TEXT NOT NULL,
        price_in        DOUBLE PRECISION,
        price_out       DOUBLE PRECISION,
        price_cached_in DOUBLE PRECISION,
        updated_at      BIGINT,
        PRIMARY KEY (provider_id, model_family)
    )""",
    # Insert time of a ledger row (DB clock, epoch seconds). `ts` is the CALL
    # time stamped by the ingress, which can precede the insert by the writer
    # queue's backlog; the usage export holds back freshly inserted rows so its
    # id cursor never passes a lower id that is still committing on another pod.
    # Nullable + a separate SET DEFAULT: a volatile default on ADD COLUMN would
    # rewrite the whole table; pre-existing rows stay NULL (= long settled).
    "ALTER TABLE calls ADD COLUMN IF NOT EXISTS recorded_at DOUBLE PRECISION",
    "ALTER TABLE calls ALTER COLUMN recorded_at SET DEFAULT extract(epoch FROM clock_timestamp())",
    # Monthly budget per control-plane key subject (`g:<group>` / `k:<key>`),
    # enforced by atomic reservation BEFORE forwarding. `spent_usd` accumulates
    # settled actual cost; `reserved_usd` mirrors the sum of live reservations
    # (admission recomputes it from the rows, so it cannot drift). Money state:
    # never pruned by the retention sweep.
    """CREATE TABLE IF NOT EXISTS provider_daily_spend (
        provider_id TEXT PRIMARY KEY,
        utc_day DATE NOT NULL,
        committed_usd NUMERIC NOT NULL DEFAULT 0 CHECK (committed_usd >= 0),
        override_usd NUMERIC
    )""",
    """CREATE TABLE IF NOT EXISTS provider_tenant_daily_spend (
        provider_id TEXT NOT NULL,
        tenant_id BIGINT NOT NULL,
        utc_day DATE NOT NULL,
        committed_usd NUMERIC NOT NULL DEFAULT 0 CHECK (committed_usd >= 0),
        PRIMARY KEY (provider_id, tenant_id)
    )""",
    """CREATE TABLE IF NOT EXISTS subject_budget_usage (
        tenant_id    BIGINT NOT NULL,
        subject      TEXT NOT NULL,
        period       TEXT NOT NULL,
        spent_usd    NUMERIC(30,12) NOT NULL DEFAULT 0,
        reserved_usd NUMERIC(30,12) NOT NULL DEFAULT 0,
        updated_at   BIGINT NOT NULL,
        PRIMARY KEY (tenant_id, subject, period)
    )""",
    # One row per in-flight call. `released` = swept after expiry (the holder
    # died): it no longer counts as reserved, but the row survives so a late
    # settle still books the actual cost exactly once. Scoped calls precharge
    # the ceiling to spent_usd and start released, so expiry preserves spend,
    # unless they are `refundable` (see _release_lost_holds).
    """CREATE TABLE IF NOT EXISTS subject_budget_reservations (
        id         TEXT PRIMARY KEY,
        tenant_id  BIGINT NOT NULL,
        subject    TEXT NOT NULL,
        period     TEXT NOT NULL,
        amount_usd NUMERIC(30,12) NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL,
        released   BOOLEAN NOT NULL DEFAULT FALSE,
        precharged BOOLEAN NOT NULL DEFAULT FALSE
    )""",
    """DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM pg_attribute
                   WHERE attrelid = 'subject_budget_usage'::regclass
                     AND attname = 'spent_usd' AND atttypid = 'float8'::regtype) THEN
            ALTER TABLE subject_budget_usage
                ALTER COLUMN spent_usd TYPE NUMERIC(30,12),
                ALTER COLUMN reserved_usd TYPE NUMERIC(30,12);
            ALTER TABLE subject_budget_reservations
                ALTER COLUMN amount_usd TYPE NUMERIC(30,12),
                ADD COLUMN IF NOT EXISTS precharged BOOLEAN NOT NULL DEFAULT FALSE;
        END IF;
    END $$""",
    """CREATE TABLE IF NOT EXISTS shared_budget_accounts (
        tenant_id BIGINT NOT NULL,
        subject TEXT NOT NULL,
        allowance_usd NUMERIC(30,12),
        correction_usd NUMERIC(30,12) NOT NULL DEFAULT 0,
        revision BIGINT NOT NULL DEFAULT 0,
        precharged_usd NUMERIC NOT NULL DEFAULT 0,
        replaced_usd NUMERIC NOT NULL DEFAULT 0,
        settled_usd NUMERIC NOT NULL DEFAULT 0,
        PRIMARY KEY (tenant_id, subject)
    )""",
    # Guarded: ADD COLUMN IF NOT EXISTS takes an exclusive table lock even when
    # the column exists, which would stall admissions on every replica start.
    """DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_attribute
                       WHERE attrelid = 'shared_budget_accounts'::regclass
                         AND attname = 'allowance_expires_at' AND NOT attisdropped) THEN
            ALTER TABLE shared_budget_accounts ADD COLUMN allowance_expires_at BIGINT;
        END IF;
    END $$""",
    "ALTER TABLE subject_budget_reservations"
    " ADD COLUMN IF NOT EXISTS tracked_scope BOOLEAN NOT NULL DEFAULT FALSE,"
    " ADD COLUMN IF NOT EXISTS refundable BOOLEAN NOT NULL DEFAULT FALSE",
    "CREATE INDEX IF NOT EXISTS idx_subject_budget_live"
    " ON subject_budget_reservations(tenant_id, subject, period, expires_at) WHERE NOT released",
    "CREATE INDEX IF NOT EXISTS idx_subject_budget_released"
    " ON subject_budget_reservations(expires_at) WHERE released",
    "CREATE INDEX IF NOT EXISTS idx_subject_budget_reservations_subject"
    " ON subject_budget_reservations(tenant_id, subject, period, expires_at)",
]

_pool_lock = threading.Lock()
_pool: "ConnectionPool | None" = None
_prune_lock = threading.Lock()
_inserts_since_prune = 0


def _dsn() -> str:
    return os.getenv("DATABASE_URL", "postgresql://localhost/hoststore")


def _pool_timeout() -> float:
    raw = os.getenv("HOST_STORE_POOL_TIMEOUT", "30")
    try:
        return max(0.1, float(raw))
    except (TypeError, ValueError):
        return 30.0


def _pool_sizes() -> tuple[int, int]:
    try:
        minimum = max(0, min(8, int(os.getenv(
            "HOST_STORE_POOL_MIN_SIZE", "1"))))
    except (TypeError, ValueError):
        minimum = 1
    try:
        maximum = max(1, min(32, int(os.getenv(
            "HOST_STORE_POOL_MAX_SIZE", "8"))))
    except (TypeError, ValueError):
        maximum = 8
    return min(minimum, maximum), maximum


def _get_pool() -> ConnectionPool:
    """The process-wide connection pool, created (and schema-applied) on first
    use. The pool is thread-safe, so operations need no extra locking."""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                minimum, maximum = _pool_sizes()
                p = ConnectionPool(
                    _dsn(),
                    min_size=minimum,
                    max_size=maximum,
                    open=True,
                    timeout=_pool_timeout(),
                )
                _init_schema(p)
                _pool = p
    return _pool


def _init_schema(pool: ConnectionPool) -> None:
    with pool.connection() as conn:
        # Serialize concurrent schema init across containers/threads; the xact
        # lock auto-releases when this transaction commits at block exit.
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK_KEY,))
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)


def _route_key(provider: "str | None", family: "str | None",
               served: "str | None") -> "str | None":
    """The denormalized route identity for indexing/derivation. provider|family|
    served (peer granularity is not in the usage row yet — a later concern)."""
    if not provider and not family:
        return None
    return f"{provider or ''}|{family or ''}|{served or ''}"


# ---- calls ledger (best-effort telemetry) --------------------------------------

def routing_summary(trace) -> dict | None:
    """Bounded explanation only: never persist prompts, output, raw error bodies
    or the full candidate catalog in the tenant activity ledger."""
    if not isinstance(trace, dict):
        return None
    summary = {key: str(trace[key])[:100] for key in ('route', 'route_revision', 'policy_id', 'routing_preference', 'project_id', 'environment_id', 'key_id', 'subject')
               if trace.get(key) is not None}
    summary['attempts'] = [
        {key: str(step[key])[:160] for key in ('provider_id', 'model_family', 'error_kind')
         if step.get(key) is not None}
        for step in (trace.get('decision_path') or [])[:32]
        if isinstance(step, dict) and step.get('event') == 'attempted'
    ]
    summary['deadline_exceeded'] = trace.get('request_deadline_exceeded') is True
    from provider_adapters.diagnostics import bounded_diagnostics
    diagnostics = trace.get('provider_diagnostics')
    if isinstance(diagnostics, list):
        summary['provider_diagnostics'] = [bounded_diagnostics(item) for item in diagnostics[:32]
                                           if isinstance(item, dict)]
    decision = trace.get('automatic')
    if isinstance(decision, dict):
        # A closed allowlist excludes payloads, instructions and arbitrary provider bodies.
        summary['automatic'] = {key: str(decision[key])[:160] for key in (
            'decision_id', 'mode', 'catalog_version', 'instruction_version', 'configuration_id',
            'selected_id', 'proposed_id', 'policy_id', 'provider', 'model', 'fallback_reason')
            if decision.get(key) is not None}
        for key in ('latency_ms', 'cost_usd', 'confidence', 'normalized_entropy', 'attempts'):
            value = decision.get(key)
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                summary['automatic'][key] = value
        summary['automatic']['cost_known'] = decision.get('cost_usd') is not None
        summary['automatic']['fallback_used'] = decision.get('fallback_used') is True
        summary['automatic']['disagrees_with_default'] = decision.get('disagrees_with_default') is True
        summary['automatic']['legal_choice_ids'] = [str(v)[:64] for v in
            (decision.get('legal_choice_ids') or [])[:32]]
    return summary

def _wide(fn):
    """Run with a decimal context wide enough for NUMERIC(30,12) arithmetic: the
    default 28 digits rejects, or rounds, amounts the column accepts."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with localcontext() as context:
            context.prec = 40
            return fn(*args, **kwargs)
    return wrapper


# NUMERIC(30,12) holds amounts below 10**18.
_LEDGER_AMOUNT_LIMIT = Decimal(10) ** 18


@_wide
def _admission_values(row: dict[str, Any]) -> tuple[str | None, Decimal | None, Decimal | None]:
    """Provenance written with the ledger row: scope and hold together or
    neither; the exact charge only alongside them."""
    scope = row.get("admission_scope")
    try:
        hold = _budget_cost(row.get("admission_hold_usd"))
    except Exception:  # noqa: BLE001 — provenance must not drop the usage row
        hold = None
    if (not isinstance(scope, str) or not scope or len(scope) > 128 or hold is None
            or hold >= _LEDGER_AMOUNT_LIMIT):
        return None, None, None
    try:
        charge = _budget_cost(row.get("admission_charge_usd"))
    except Exception:  # noqa: BLE001 — optional metadata must not drop the row
        charge = None
    return scope, hold, charge if charge is None or charge < _LEDGER_AMOUNT_LIMIT else None


def insert_call(row: dict[str, Any]) -> None:
    """Record one call into the ledger from a usage-history-shaped row. Fail-soft:
    never raises into the request path. Best-effort telemetry."""
    try:
        provider = row.get("provider")
        family = row.get("model_family")
        served = row.get("served_model_id")
        sha = row.get("key_sha256")
        summary = routing_summary(row.get("decision_trace"))
        if summary and row.get("no_candidates") is True:
            summary["no_candidates"] = True
        values = (
            int(row.get("ts") or time.time()),
            row.get("usage_event_id"), row.get("session"),
            sha if isinstance(sha, str) else None,
            row.get("caller"), _route_key(provider, family, served),
            provider, family, served, row.get("requested_model"),
            int(row["status"]) if str(row.get("status") or "").isdigit() else None,
            row.get("error_type"),
            float(row["latency_ms"]) if row.get("latency_ms") is not None else None,
            row.get("tokens_in"), row.get("tokens_out"), row.get("tokens_total"),
            row.get("tokens_cached"),
            float(row["cost_usd"]) if row.get("cost_usd") is not None else None,
            # which route actually served the call (marketplace peer or provider),
            # stamped by the engine on `chosen` — the per-route identity #4 derives
            # route stats from. Raw here; combining into a route key is a later step.
            row.get("served_by"),
            row.get("cost_basis"),   # how cost_usd was determined (reported/computed/…)
            json.dumps(summary),
            row.get("input_usd_per_million"), row.get("output_usd_per_million"),
            row.get("winning_inference_cost_usd"), row.get("winning_inference_cost_basis"),
            json.dumps(row["usage_cost_details"]) if row.get("usage_cost_details") else None,
            *_admission_values(row),
            *(row.get(field) for field in EXACT_COST_FIELDS),
        )
        with _get_pool().connection() as conn:   # one transaction, auto commit/rollback
            conn.execute(
                "INSERT INTO calls (ts, usage_event_id, session_id, consumer_sha,"
                " caller, route_key, provider_id, model_family, served_model_id,"
                " requested_model, status, error_type, latency_ms, tokens_in,"
                " tokens_out, tokens_total, tokens_cached, cost_usd, served_by,"
                " cost_basis, routing_summary, input_usd_per_million, output_usd_per_million,"
                " winning_inference_cost_usd, winning_inference_cost_basis, usage_cost_details,"
                " admission_scope, admission_hold_usd, admission_charge_usd,"
                " cost_usd_exact, winning_inference_cost_usd_exact, decision_cost_usd_exact)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s)", values)
            caller = row.get("caller")
            cost = row.get("cost_usd")
            if caller and isinstance(cost, (int, float)) and float(cost) > 0:
                conn.execute(
                    "INSERT INTO consumer_budget_usage(consumer,spent_usd,updated_at)"
                    " VALUES (%s,%s,%s)"
                    " ON CONFLICT(consumer) DO UPDATE SET"
                    " spent_usd=consumer_budget_usage.spent_usd+EXCLUDED.spent_usd,"
                    " updated_at=EXCLUDED.updated_at",
                    [str(caller), float(cost), int(time.time())])
        _maybe_prune()
    except Exception as exc:  # noqa: BLE001 — the ledger must never break a request
        _log.warning("host_store insert_call failed: %s", exc)


def _maybe_prune() -> None:
    global _inserts_since_prune
    with _prune_lock:
        _inserts_since_prune += 1
        if _inserts_since_prune < _PRUNE_EVERY:
            return
        _inserts_since_prune = 0
    _prune()


def _release_lost_holds(tenant_id: int | None = None, subject: str | None = None) -> bool:
    """Give back the refundable holds that expired unsettled, of one shared scope or of all."""
    try:
        with _get_pool().connection(timeout=2.0) as conn:
            conn.execute("SELECT set_config('statement_timeout', '2000', true)")
            ids = conn.execute(
                "SELECT id FROM subject_budget_reservations"
                " WHERE released AND refundable AND tracked_scope AND amount_usd > 0"
                " AND expires_at <= EXTRACT(EPOCH FROM statement_timestamp())"
                " AND (%s::text IS NULL OR (tenant_id=%s AND subject=%s))"
                " ORDER BY expires_at LIMIT 200", (subject, tenant_id, subject)).fetchall()
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store lost hold lookup failed: %s", exc)
        return False
    released = [settle_subject_budget(scope_id.removesuffix(":scope"), 0, lost=True)[0] for (scope_id,) in ids]
    return any(released)


def _prune() -> None:
    _release_lost_holds()
    try:
        now = time.time()
        # calls.ts is in SECONDS; route_observations.ts is in MILLISECONDS.
        with _get_pool().connection() as conn:
            conn.execute("DELETE FROM calls WHERE ts < %s",
                         (int(now) - _RETENTION_DAYS * 86400,))
            conn.execute("DELETE FROM route_observations WHERE ts < %s",
                         (int(now * 1000) - _RETENTION_DAYS * 86400 * 1000,))
            conn.execute("DELETE FROM seller_calls WHERE ts < %s",
                         (int(now) - _RETENTION_DAYS * 86400,))
            conn.execute("DELETE FROM seller_bills WHERE billed_at < %s",
                         (int(now * 1000) - _RETENTION_DAYS * 86400 * 1000,))
            conn.execute("DELETE FROM login_history WHERE ts < %s",
                         (int(now) - _RETENTION_DAYS * 86400,))
            conn.execute("DELETE FROM ingress_refusals WHERE hour_ts < %s",
                         (_hourly_retention_floor(int(now)),))
            conn.execute("DELETE FROM route_outcome_hours WHERE hour_ts < %s",
                         (_hourly_retention_floor(int(now)),))
            for table in ("provider_tenant_daily_spend", "provider_daily_spend"):
                conn.execute(f"DELETE FROM {table} WHERE utc_day <"
                             " (statement_timestamp() AT TIME ZONE 'UTC')::date - 1")
            # Swept and precharged reservations allow reconciliation through
            # one day after expiry. Pruning a precharge leaves its spend intact.
            # A refundable hold is given back first.
            conn.execute("DELETE FROM subject_budget_reservations"
                         " WHERE released AND expires_at < %s AND NOT (refundable AND amount_usd > 0)",
                         (now - 86400,))
            # Only months are kept for reporting; a day or a week ends well before this.
            conn.execute("DELETE FROM subject_budget_usage WHERE length(period) > 7 AND updated_at < %s",
                         (int(now) - 35 * 86400,))
            conn.execute("DELETE FROM request_allowance_periods WHERE period_end <= %s",
                         (int(now),))
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store prune failed: %s", exc)


# A bounded background queue + single worker keeps every write OFF the request's
# latency path; the payload is snapshotted so a later caller mutation can't change
# what gets written, and the queue is capped so a slow DB cannot grow an unbounded
# backlog — best-effort telemetry, so a dropped row is acceptable. The queue holds
# thunks so it serves both the call ledger and the per-attempt route observations.
_write_q: "queue.Queue" = queue.Queue(maxsize=_WRITE_QUEUE_MAX)
# Isolate both rollup backlogs from each other and from ledger writes.
_refusal_q: "queue.Queue" = queue.Queue(maxsize=1000)
_route_outcome_q: "queue.Queue" = queue.Queue(maxsize=1000)
# A single wakeup per batch. Only the empty -> nonempty transition enqueues.
_provider_outcome_q: queue.Queue = queue.Queue(maxsize=1)
_provider_outcome_lock = threading.Lock()
_provider_outcomes: dict[tuple[str, str], tuple[int, bool]] = {}
_PROVIDER_OUTCOME_LIMIT = 1024
_PROVIDER_FLUSH_SECONDS = 1.0
# Call timestamps of ledger rows queued OR being written by this process's
# writer (ts -> count). The ledger is incomplete at the oldest of them, which
# bounds ledger_watermark(); a job leaves only after its write returned.
_pending_ts: dict[int, int] = {}
_pending_lock = threading.Lock()


def _pending_add(ts: "int | None") -> None:
    if ts is not None:
        with _pending_lock:
            _pending_ts[ts] = _pending_ts.get(ts, 0) + 1


def _pending_done(ts: "int | None") -> None:
    if ts is not None:
        with _pending_lock:
            left = _pending_ts.get(ts, 0) - 1
            if left > 0:
                _pending_ts[ts] = left
            else:
                _pending_ts.pop(ts, None)


def _writer_loop(jobs: queue.Queue) -> None:
    while True:
        job, ts = jobs.get()
        try:
            job()
        except Exception as exc:  # noqa: BLE001 — a bad row must not kill the writer
            _log.warning("host_store background write failed: %s", exc)
        finally:
            _pending_done(ts)
            jobs.task_done()


threading.Thread(target=_writer_loop, args=(_write_q,), name="host-store-writer", daemon=True).start()
threading.Thread(target=_writer_loop, args=(_refusal_q,), name="host-store-refusals", daemon=True).start()
threading.Thread(target=_writer_loop, args=(_provider_outcome_q,), name="host-store-provider-outcomes", daemon=True).start()
threading.Thread(target=_writer_loop, args=(_route_outcome_q,), name="host-store-route-outcomes", daemon=True).start()


# Tests set HOST_STORE_SYNC_WRITES=1 so every write runs INLINE (no background
# thread): the daemon writer otherwise interleaves its commits with the
# truncate/read of the next test on the shared DB at non-deterministic times,
# flaking isolation. Async buys nothing when the test asserts on the row right
# after writing it. Production leaves it unset and keeps the off-latency-path queue.
_SYNC_WRITES = bool(os.getenv("HOST_STORE_SYNC_WRITES"))


def _enqueue(job, ts: "int | None" = None, *, jobs: queue.Queue = _write_q) -> None:
    if _SYNC_WRITES:
        try:
            job()
        except Exception as exc:  # noqa: BLE001 — mirror the writer loop's tolerance
            _log.warning("host_store sync write failed: %s", exc)
        return
    _pending_add(ts)
    try:
        jobs.put_nowait((job, ts))
    except queue.Full:
        _pending_done(ts)
        _log.warning("host_store: write queue full (%d); dropping row", jobs.maxsize)
    except Exception as exc:  # noqa: BLE001 — never break a request
        _pending_done(ts)
        _log.warning("host_store enqueue failed: %s", exc)


def insert_call_async(row: dict[str, Any]) -> None:
    """Record a call WITHOUT blocking the caller — enqueue a SNAPSHOT for the
    background writer. Drops the row (best-effort) if the queue is full."""
    snap = dict(row)
    # Stamp ts NOW (insert_call would default it at write time) so the pending
    # watermark bound and the stored row agree on the call time.
    snap["ts"] = int(snap.get("ts") or time.time())
    _enqueue(lambda: insert_call(snap), snap["ts"])


def _hourly_retention_floor(now: int) -> int:
    return now // HOUR_SECONDS * HOUR_SECONDS - _RETENTION_DAYS * 86400


def _insert_ingress_refusal(tenant_id: int, subject: str, reason: str, ts: int) -> None:
    hour_ts = ts // REFUSAL_BUCKET_SECONDS * REFUSAL_BUCKET_SECONDS
    if hour_ts < _hourly_retention_floor(int(time.time())):
        return
    with _get_pool().connection() as conn:
        conn.execute(
            "INSERT INTO ingress_refusals (tenant_id, hour_ts, subject, reason, count, first_ts, last_ts)"
            " VALUES (%s, %s, %s, %s, 1, %s, %s)"
            " ON CONFLICT (tenant_id, hour_ts, subject, reason) DO UPDATE SET"
            " count = ingress_refusals.count + 1,"
            " first_ts = LEAST(ingress_refusals.first_ts, EXCLUDED.first_ts),"
            " last_ts = GREATEST(ingress_refusals.last_ts, EXCLUDED.last_ts)",
            (tenant_id, hour_ts, subject, reason, ts, ts))
    _maybe_prune()


def insert_ingress_refusal_async(tenant_id: int, subject: str | None, reason: str, ts: int) -> None:
    _enqueue(lambda: _insert_ingress_refusal(tenant_id, subject or "", reason, ts),
             jobs=_refusal_q)


def ingress_refusals(tenant_id: int, since_ts: int, until_ts: int) -> list[dict[str, Any]]:
    since_ts = max(since_ts, _hourly_retention_floor(int(time.time())))
    with _get_pool().connection() as conn:
        _set_dashboard_statement_timeout(conn)
        rows = conn.execute(
            "SELECT subject, reason, SUM(count), MIN(first_ts), MAX(last_ts)"
            " FROM ingress_refusals WHERE tenant_id = %s AND hour_ts >= %s AND hour_ts < %s"
            " GROUP BY subject, reason ORDER BY subject, reason",
            (tenant_id, since_ts, until_ts)).fetchall()
    return [{"subject": subject or None, "reason": reason, "count": int(count),
             "first_ts": first_ts, "last_ts": last_ts}
            for subject, reason, count, first_ts, last_ts in rows]


def _latency_sample(ms: float | None) -> list[int]:
    bins = [0] * (len(ROUTE_LATENCY_BOUNDS_MS) + 1)
    if type(ms) in (int, float) and 0 <= ms < math.inf:
        bins[bisect_left(ROUTE_LATENCY_BOUNDS_MS, ms)] = 1
    return bins


def _insert_route_outcome(tenant_id: int, environment_id: int, route: str, hour_ts: int,
                          outcome: str, fallback: bool, first_token_ms: float | None,
                          full_answer_ms: float | None) -> None:
    if hour_ts < _hourly_retention_floor(int(time.time())):
        return
    with _get_pool().connection() as conn:
        conn.execute("""
            INSERT INTO route_outcome_hours AS h
                (tenant_id, environment_id, route, hour_ts, calls, successes, upstream_errors,
                 timeouts, fallbacks, first_token_ms, full_answer_ms)
            VALUES (%s, %s, %s, %s, 1, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, environment_id, route, hour_ts) DO UPDATE SET
                calls = h.calls + 1,
                successes = h.successes + EXCLUDED.successes,
                upstream_errors = h.upstream_errors + EXCLUDED.upstream_errors,
                timeouts = h.timeouts + EXCLUDED.timeouts,
                fallbacks = h.fallbacks + EXCLUDED.fallbacks,
                first_token_ms = ARRAY(
                    SELECT a + b FROM unnest(h.first_token_ms, EXCLUDED.first_token_ms)
                    WITH ORDINALITY AS bins(a, b, n) ORDER BY n),
                full_answer_ms = ARRAY(
                    SELECT a + b FROM unnest(h.full_answer_ms, EXCLUDED.full_answer_ms)
                    WITH ORDINALITY AS bins(a, b, n) ORDER BY n)
            """, (tenant_id, environment_id, route, hour_ts, int(outcome == "success"),
                  int(outcome == "upstream_error"), int(outcome == "timeout"), int(fallback),
                  _latency_sample(first_token_ms), _latency_sample(full_answer_ms)))
    _maybe_prune()


def insert_route_outcome_async(tenant_id: int, environment_id: int, route: str, ts: int,
                               outcome: str, fallback: bool, first_token_ms: float | None,
                               full_answer_ms: float | None) -> None:
    hour_ts = ts // HOUR_SECONDS * HOUR_SECONDS
    _enqueue(lambda: _insert_route_outcome(tenant_id, environment_id, route, hour_ts,
                                           outcome, fallback, first_token_ms, full_answer_ms),
             jobs=_route_outcome_q)


def route_outcomes(tenant_id: int, environment_id: int, route: str,
                   since_ts: int, until_ts: int) -> list[dict[str, Any]]:
    since_ts = max(since_ts, _hourly_retention_floor(int(time.time())))
    with _get_pool().connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        _set_dashboard_statement_timeout(conn)
        return cur.execute("""
            SELECT hour_ts, calls, successes, upstream_errors, timeouts, fallbacks,
                   first_token_ms, full_answer_ms
            FROM route_outcome_hours
            WHERE tenant_id = %s AND environment_id = %s AND route = %s
              AND hour_ts >= %s AND hour_ts < %s
            ORDER BY hour_ts
            """, (tenant_id, environment_id, route, since_ts, until_ts)).fetchall()


def _watermark_lag_s() -> float:
    raw = os.getenv("LEDGER_WATERMARK_LAG_S", "120")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 120.0


def ledger_watermark(now: "float | None" = None) -> int:
    """Epoch second up to which (exclusive) this ledger is complete.

    `now - LEDGER_WATERMARK_LAG_S` covers other replicas' writer queues and
    in-flight commits, which this process cannot see; it is further capped by
    the oldest call still queued or being written by THIS process's writer
    (a backlog longer than the lag would otherwise be settled as complete)."""
    mark = int(float(time.time() if now is None else now) - _watermark_lag_s())
    with _pending_lock:
        oldest = min(_pending_ts) if _pending_ts else None
    return mark if oldest is None else min(mark, oldest)


def observe_route_call_async(row: dict[str, Any]) -> None:
    """Record one per-ATTEMPT route observation (provider/family/served_by + ok +
    latency) off the latency path. The raw from which route_stats() derives
    reliability/latency on the fly — replaces the in-process EMA folds."""
    snap = dict(row)
    _enqueue(lambda: _insert_route_observation(snap))


def recent_calls(limit: int = 100, caller: "str | None" = None, *, project_id=None, environment_id=None, strict=False) -> list[dict[str, Any]]:
    """The most recent calls, newest first (operator view / verification).
    Optionally scoped to one caller (control-plane activity feed)."""
    try:
        where, params = ("", []) if caller is None else (" WHERE caller = %s", [caller])
        if project_id is not None or environment_id is not None:
            where, params = _usage_where(caller=caller, project_id=project_id, environment_id=environment_id)
        with _get_pool().connection() as conn:
            if strict:
                _set_dashboard_statement_timeout(conn)
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(f"SELECT * FROM calls{where} ORDER BY id DESC LIMIT %s",
                            params + [int(limit)])
                return cur.fetchall()
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store recent_calls failed: %s", exc)
        if strict:
            raise
        return []


def count() -> int:
    try:
        with _get_pool().connection() as conn:
            return int(conn.execute("SELECT count(*) FROM calls").fetchone()[0])
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store count failed: %s", exc)
        return 0


# ---- settings_overrides (durable operator state) -------------------------------

def _decode_overrides(rows):
    out = {}
    for key, raw in rows:
        try:
            # Preserve the original decimal text of legacy JSON numbers.
            exact = ".runway_" in key or key.startswith("funding.")
            out[key] = json.loads(raw, parse_float=str) if exact else json.loads(raw)
        except (TypeError, ValueError):
            continue
    return out


def get_overrides() -> dict[str, Any]:
    """All operator knob overrides, key -> decoded value. Empty (defaults win) on
    any error."""
    try:
        with _get_pool().connection() as conn:
            cur = conn.execute("SELECT key, value FROM settings_overrides")
            return _decode_overrides(cur.fetchall())
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store get_overrides failed: %s", exc)
        return {}


def set_overrides(overrides: dict[str, Any]) -> bool:
    """Replace the FULL override set. Returns True on success, False on a
    persistence failure (so the caller can report it, not pretend it saved)."""
    try:
        now = int(time.time())
        rows = [(k, json.dumps(v), now) for k, v in (overrides or {}).items()]
        with _get_pool().connection() as conn:   # atomic: commit/rollback per block
            conn.execute("DELETE FROM settings_overrides")
            if rows:
                conn.cursor().executemany(
                    "INSERT INTO settings_overrides(key, value, updated_at)"
                    " VALUES (%s,%s,%s)", rows)
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store set_overrides failed: %s", exc)
        return False


# ---- provider relays ---------------------------------------------------------

def get_provider_relays(provider_ids: list[str]) -> dict[str, str]:
    if not provider_ids:
        return {}
    with _get_pool().connection() as conn:
        return dict(conn.execute(
            "SELECT provider_id, base_url FROM provider_relays WHERE provider_id = ANY(%s)",
            (provider_ids,),
        ).fetchall())


def set_provider_relay(provider_id: str, base_url: str | None) -> None:
    with _get_pool().connection() as conn:
        if base_url is None:
            conn.execute("DELETE FROM provider_relays WHERE provider_id = %s", (provider_id,))
        else:
            conn.execute(
                "INSERT INTO provider_relays(provider_id, base_url) VALUES (%s, %s)"
                " ON CONFLICT (provider_id) DO UPDATE SET base_url = EXCLUDED.base_url",
                (provider_id, base_url),
            )


# ---- provider telemetry -----------------------------------------------------

def observe_provider_outcome_async(provider_id: str, origin: str, exhausted: bool) -> None:
    # Keep the latest success even when this replica never saw a failure.
    # It may clear a failure on a different replica after traffic goes idle.
    key = (provider_id, origin)
    observed = time.time_ns()
    with _provider_outcome_lock:
        first = not _provider_outcomes
        previous = _provider_outcomes.get(key)
        if previous is None and len(_provider_outcomes) >= _PROVIDER_OUTCOME_LIMIT:
            return
        if previous is None or observed > previous[0]:
            _provider_outcomes[key] = (observed, exhausted)
    if first:
        _enqueue(_flush_provider_outcomes, jobs=_provider_outcome_q)


def _flush_provider_outcomes() -> None:
    global _provider_outcomes
    if not _SYNC_WRITES:
        time.sleep(_PROVIDER_FLUSH_SECONDS)
    with _provider_outcome_lock:
        batch, _provider_outcomes = _provider_outcomes, {}
    _write_provider_outcomes(batch)


def _write_provider_outcomes(batch) -> None:
    # Take row locks in the same order on every replica. A delayed batch
    # cannot resurrect an already cleared signal.
    with _get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO provider_funding (provider_id, origin, outcome_ns, exhausted)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (provider_id, origin) DO UPDATE SET
                       outcome_ns = EXCLUDED.outcome_ns, exhausted = EXCLUDED.exhausted
                   WHERE provider_funding.outcome_ns < EXCLUDED.outcome_ns""",
                [(*key, *batch[key]) for key in sorted(batch)])


def observe_balance_async(provider_id: str, reading: dict) -> None:
    # Only the operator source registry publishes here. Never persist detail
    # (headers, wallet addresses) or refresh the age of a synthetic zero.
    if reading.get("value") is None or (reading.get("detail") or {}).get("unproven"):
        return
    kind, fetched = reading["kind"], reading["fetched_at"]
    value = Decimal(str(reading["value"]))
    if not fetched or not value.is_finite():
        return

    def write():
        with _get_pool().connection() as conn:
            conn.execute(
                """INSERT INTO provider_funding (provider_id, origin, balance_kind, balance, fetched_at)
                   VALUES (%s, 'managed', %s, %s, %s)
                   ON CONFLICT (provider_id, origin) DO UPDATE SET
                       balance_kind = EXCLUDED.balance_kind, balance = EXCLUDED.balance,
                       fetched_at = EXCLUDED.fetched_at
                   WHERE provider_funding.fetched_at IS NULL
                      OR provider_funding.fetched_at < EXCLUDED.fetched_at""",
                (provider_id, kind, value, fetched))

    _enqueue(write)


def funding_config() -> tuple[dict, dict]:
    """Bound settings and overlay reads on the metrics endpoint."""
    with _get_pool().connection(timeout=0.5) as conn:
        conn.execute("SET LOCAL statement_timeout = 500")
        overrides = conn.execute("SELECT key, value FROM settings_overrides"
                                 " WHERE key LIKE 'funding.%' OR key LIKE '%.runway_%'").fetchall()
        overlay = conn.execute("SELECT provider_id, entry FROM provider_overlays").fetchall()
    return _decode_overrides(overrides), {k: json.loads(v) for k, v in overlay}


def operator_spend_today(provider_ids) -> dict[str, Decimal] | None:
    """Exact managed components only. A combined total can include a tenant leg."""
    try:
        with _get_pool().connection(timeout=0.5) as conn:
            conn.execute("SET LOCAL statement_timeout = 1000")
            return dict(conn.execute("""
                SELECT leg.pid, SUM(leg.amount)
                FROM calls
                CROSS JOIN LATERAL (VALUES
                    (provider_id, usage_cost_details->>'credential_origin',
                     CASE WHEN usage_cost_details->>'decision_provider' IS NULL
                          THEN COALESCE(winning_inference_cost_usd_exact, cost_usd_exact)
                          ELSE winning_inference_cost_usd_exact END),
                    (usage_cost_details->>'decision_provider',
                     usage_cost_details->>'decision_credential_origin', decision_cost_usd_exact)
                ) AS leg(pid, origin, amount)
                WHERE ts >= extract(epoch FROM date_trunc('day', now(), 'UTC'))::bigint
                  AND ts < extract(epoch FROM date_trunc('day', now(), 'UTC'))::bigint + 86400
                  AND leg.origin = 'managed' AND leg.pid = ANY(%s) AND leg.amount IS NOT NULL
                GROUP BY leg.pid
            """, (list(provider_ids),)).fetchall())
    except Exception as exc:
        _log.warning("operator spend unavailable: %s", exc)
        return None


def provider_funding(*, managed_only: bool = False) -> list[dict]:
    with _get_pool().connection(timeout=0.5) as conn:
        conn.execute("SET LOCAL statement_timeout = 500")
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT provider_id, origin, balance_kind, balance, fetched_at,
                          CASE WHEN exhausted THEN outcome_ns / 1e9::float8 ELSE 0 END AS exhausted_at
                   FROM provider_funding WHERE (%s OR origin = 'managed')
                   ORDER BY provider_id, origin""", (not managed_only,)).fetchall()


# ---- provider facts ----------------------------------------------------------

def get_provider_fact(provider_id: str, name: str) -> dict[str, Any] | None:
    with _get_pool().connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT provider_id, name, value, observed_at_ms, detail
                   FROM provider_facts WHERE name = %s AND provider_id = %s""",
                (name, provider_id),
            ).fetchone()


def upsert_provider_fact(provider_id: str, name: str, value: bool,
                         observed_at_ms: int, detail: Any = None) -> bool:
    """An older observation cannot replace a newer one."""
    with _get_pool().connection() as conn:
        return conn.execute(
            """INSERT INTO provider_facts (name, provider_id, value, observed_at_ms, detail)
               VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (name, provider_id) DO UPDATE SET
                   value = EXCLUDED.value,
                   observed_at_ms = EXCLUDED.observed_at_ms,
                   detail = EXCLUDED.detail
               WHERE provider_facts.observed_at_ms <= EXCLUDED.observed_at_ms""",
            (name, provider_id, value, observed_at_ms, Json(detail)),
        ).rowcount == 1


def load_provider_facts(limit: int) -> list[tuple[str, str, int]]:
    """Load ranking observations in one bounded query."""
    with _get_pool().connection() as conn:
        return conn.execute(
            """SELECT name, provider_id, observed_at_ms FROM provider_facts
               WHERE value ORDER BY name, provider_id LIMIT %s""",
            (limit,),
        ).fetchall()


# ---- provider_overlays (durable operator state) --------------------------------

def get_provider_overlays() -> dict[str, Any]:
    """The operator-added provider overlay as {'providers': {pid: entry}}."""
    try:
        with _get_pool().connection() as conn:
            cur = conn.execute("SELECT provider_id, entry FROM provider_overlays")
            providers: dict[str, Any] = {}
            for pid, entry in cur.fetchall():
                try:
                    providers[pid] = json.loads(entry)
                except (TypeError, ValueError):
                    continue
            return {"providers": providers}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store get_provider_overlays failed: %s", exc)
        return {"providers": {}}


def set_provider_overlays(providers: dict[str, Any]) -> bool:
    """Replace the FULL overlay set. Returns True on success, False on failure."""
    try:
        now = int(time.time())
        rows = [(pid, json.dumps(entry), int((entry or {}).get("added_at") or now))
                for pid, entry in (providers or {}).items()]
        with _get_pool().connection() as conn:
            conn.execute("DELETE FROM provider_overlays")
            if rows:
                conn.cursor().executemany(
                    "INSERT INTO provider_overlays(provider_id, entry, added_at)"
                    " VALUES (%s,%s,%s)", rows)
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store set_provider_overlays failed: %s", exc)
        return False


# ---- consumer_keys (durable operator state, credentials) -----------------------

def get_consumer_keys() -> "tuple[dict[str, Any], bool]":
    """(records, ok). `ok` is False on a store error OR any UNREADABLE row — a
    corrupt credentials row must fail CLOSED (the caller treats not-ok as "do not
    trust"), never silently drop a consumer back to default metadata. An empty
    table is ok=True."""
    try:
        with _get_pool().connection() as conn:
            cur = conn.execute("SELECT consumer, record FROM consumer_keys")
            out: dict[str, Any] = {}
            for consumer, rec in cur.fetchall():
                try:
                    out[consumer] = json.loads(rec)
                except (TypeError, ValueError):
                    _log.warning("host_store: undecodable consumer_keys row %r;"
                                 " failing closed", consumer)
                    return {}, False
            return out, True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store get_consumer_keys failed: %s", exc)
        return {}, False


def get_consumer_key(consumer: str) -> "tuple[Any | None, bool]":
    """Read one consumer's admission metadata without scanning every key row."""
    try:
        with _get_pool().connection() as conn:
            row = conn.execute(
                "SELECT record FROM consumer_keys WHERE consumer=%s",
                (consumer,)).fetchone()
        if row is None:
            return None, True
        try:
            value = json.loads(row[0])
        except (TypeError, ValueError):
            _log.warning("host_store: undecodable consumer_keys row %r;"
                         " failing closed", consumer)
            return None, False
        # Shape validation belongs to the caller's fail-closed normalizer. A
        # syntactically valid but malformed value means "inactive", whereas an
        # undecodable row means the authority itself is unavailable/corrupt.
        return value, True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store get_consumer_key failed: %s", exc)
        return None, False


def set_consumer_keys(records: dict[str, Any],
                      key_digests: "dict[str, str] | None" = None,
                      delete_key_digests: "list[tuple[str, str]] | None" = None
                      ) -> bool:
    """Replace the FULL set of consumer records. Returns True on success, False on
    a persistence failure — a swallowed failure here would let a key revocation be
    reported as saved while still working after restart.

    ``key_digests`` contains new/updated exact hashes; ``delete_key_digests``
    contains targeted ``(consumer, digest_prefix)`` revocations.  Both are
    optional so metadata-only edits keep the existing API.  All changes land in
    the SAME transaction, without replacing hashes a concurrent replica may
    have learned."""
    try:
        now = int(time.time())
        rows = [(consumer, json.dumps(rec), now)
                for consumer, rec in (records or {}).items()]
        digest_rows = _valid_consumer_digest_rows(key_digests or {}, now)
        digest_deletions = _valid_consumer_digest_deletions(
            delete_key_digests or [])
        with _get_pool().connection() as conn:
            conn.execute("DELETE FROM consumer_keys")
            if rows:
                conn.cursor().executemany(
                    "INSERT INTO consumer_keys(consumer, record, updated_at)"
                    " VALUES (%s,%s,%s)", rows)
            if digest_rows:
                conn.cursor().executemany(
                    "INSERT INTO consumer_key_digests"
                    " (digest,consumer,created_at,updated_at)"
                    " VALUES (%s,%s,%s,%s)"
                    " ON CONFLICT(digest) DO UPDATE SET"
                    " consumer=EXCLUDED.consumer, updated_at=EXCLUDED.updated_at",
                    digest_rows)
            if digest_deletions:
                conn.cursor().executemany(
                    "DELETE FROM consumer_key_digests"
                    " WHERE consumer=%s AND digest LIKE %s",
                    [(consumer, prefix + "%")
                     for consumer, prefix in digest_deletions])
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store set_consumer_keys failed: %s", exc)
        return False


def _valid_consumer_digest_rows(mapping: dict[str, str], now: int) -> list[tuple]:
    """Validate an exact digest map before it crosses the SQL boundary.

    Invalid entries are rejected as a unit: silently dropping one key from a
    batch would hand an operator credentials that only fail after distribution.
    """
    rows: list[tuple] = []
    for digest, consumer in mapping.items():
        digest = str(digest or "").strip().lower()
        consumer = str(consumer or "").strip()
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("consumer key digest must be 64 lowercase hex characters")
        if not consumer or len(consumer) > 80:
            raise ValueError("consumer key owner must be 1-80 characters")
        rows.append((digest, consumer, now, now))
    return rows


def _valid_consumer_digest_deletions(
        deletions: list[tuple[str, str]]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for consumer, prefix in deletions:
        consumer = str(consumer or "").strip()
        prefix = str(prefix or "").strip().lower()
        if not consumer or len(consumer) > 80:
            raise ValueError("consumer key owner must be 1-80 characters")
        if not re.fullmatch(r"[a-f0-9]{8,64}", prefix):
            raise ValueError("consumer key digest prefix must be 8-64 lowercase hex characters")
        rows.append((consumer, prefix))
    return rows


def upsert_consumer_key_digests(mapping: dict[str, str]) -> bool:
    """Backfill exact hashes from static/PVC env maps into the shared resolver.

    This is deliberately UPSERT-only.  A stateless replica may know only the
    IaC-provisioned subset, so treating its local map as a full replacement
    would delete dashboard-created keys owned by another replica.
    """
    try:
        now = int(time.time())
        rows = _valid_consumer_digest_rows(mapping or {}, now)
        if not rows:
            return True
        with _get_pool().connection() as conn:
            conn.cursor().executemany(
                "INSERT INTO consumer_key_digests"
                " (digest,consumer,created_at,updated_at)"
                " VALUES (%s,%s,%s,%s)"
                " ON CONFLICT(digest) DO UPDATE SET"
                " consumer=EXCLUDED.consumer, updated_at=EXCLUDED.updated_at",
                rows)
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store upsert_consumer_key_digests failed: %s", exc)
        return False


def consumer_for_digest(digest: str) -> "tuple[str | None, bool]":
    """Resolve one exact SHA-256 digest to its consumer.

    ``ok=False`` distinguishes an unavailable authority from a definitive miss;
    ingress fails the former with 503 and the latter with 401.
    """
    digest = str(digest or "").strip().lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        return None, True
    try:
        with _get_pool().connection() as conn:
            row = conn.execute(
                "SELECT consumer FROM consumer_key_digests WHERE digest=%s",
                (digest,)).fetchone()
        return (str(row[0]), True) if row else (None, True)
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store consumer_for_digest failed: %s", exc)
        return None, False


_PROVIDER_SPEND_DAY = "(transaction_timestamp() AT TIME ZONE 'UTC')::date"


class TenantSpendDenied(Exception):
    """The tenant's own daily limit on an upstream account is used up."""


def reserve_provider_spend(provider_id: str, limit: Decimal, amount: Decimal,
                           tenant_id: int | None = None, tenant_limit: Decimal | None = None) -> date | None:
    """Atomically charge the maximum attempt cost before upstream dispatch.

    With a tenant, charge its daily limit too: both charges or none.
    """
    with _get_pool().connection(timeout=0.3) as conn:
        conn.execute("SET LOCAL statement_timeout = '500ms'")
        if tenant_id is not None:
            # Every writer locks the tenant's row before the account's.
            charged = conn.execute(f"""
                INSERT INTO provider_tenant_daily_spend AS spend (provider_id, tenant_id, utc_day, committed_usd)
                SELECT %(provider)s, %(tenant)s, {_PROVIDER_SPEND_DAY}, %(amount)s
                WHERE %(amount)s <= %(limit)s
                ON CONFLICT (provider_id, tenant_id) DO UPDATE
                SET utc_day = EXCLUDED.utc_day,
                    committed_usd = EXCLUDED.committed_usd
                        + CASE WHEN spend.utc_day = EXCLUDED.utc_day THEN spend.committed_usd ELSE 0 END
                WHERE spend.utc_day < EXCLUDED.utc_day
                   OR (spend.utc_day = EXCLUDED.utc_day
                       AND spend.committed_usd + EXCLUDED.committed_usd <= %(limit)s)
                RETURNING utc_day
            """, {"provider": provider_id, "tenant": tenant_id, "amount": amount, "limit": tenant_limit}).fetchone()
            if charged is None:
                raise TenantSpendDenied
        conn.execute(f"""
            INSERT INTO provider_daily_spend (utc_day, provider_id)
            VALUES ({_PROVIDER_SPEND_DAY}, %s)
            ON CONFLICT (provider_id) DO UPDATE
            SET utc_day = EXCLUDED.utc_day, committed_usd = 0, override_usd = NULL
            WHERE provider_daily_spend.utc_day < EXCLUDED.utc_day
        """, (provider_id,))
        row = conn.execute(f"""
            UPDATE provider_daily_spend
            SET committed_usd = committed_usd + %s
            WHERE utc_day = {_PROVIDER_SPEND_DAY} AND provider_id = %s
              AND committed_usd + %s <= COALESCE(override_usd, %s)
            RETURNING utc_day
        """, (amount, provider_id, amount, limit)).fetchone()
        if row is None:
            conn.rollback()
    return row[0] if row else None


def settle_provider_spend_async(provider_id: str, day: date, adjustment: Decimal,
                                tenant_id: int | None = None) -> None:
    """Adjust the original day's charge once. Dropped refunds keep the charge."""
    def settle():
        with _get_pool().connection(timeout=0.3) as conn:
            conn.execute("SET LOCAL statement_timeout = '500ms'")
            if tenant_id is not None:
                conn.execute("""
                    UPDATE provider_tenant_daily_spend SET committed_usd = committed_usd + %s
                    WHERE utc_day = %s AND provider_id = %s AND tenant_id = %s
                """, (adjustment, day, provider_id, tenant_id))
            conn.execute("""
                UPDATE provider_daily_spend SET committed_usd = committed_usd + %s
                WHERE utc_day = %s AND provider_id = %s
            """, (adjustment, day, provider_id))
    if adjustment:
        _enqueue(settle)


def provider_spend_state(provider_id: str, limit: Decimal, amount: Decimal,
                         override: tuple[Decimal | None] | None = None) -> dict:
    """Read today's ceiling, or set/clear today's override and return its state."""
    with _get_pool().connection(timeout=0.3) as conn:
        conn.execute("SET LOCAL statement_timeout = '500ms'")
        if override is not None:
            conn.execute(f"""
                INSERT INTO provider_daily_spend (utc_day, provider_id, override_usd)
                VALUES ({_PROVIDER_SPEND_DAY}, %s, %s)
                ON CONFLICT (provider_id) DO UPDATE SET
                    utc_day = EXCLUDED.utc_day,
                    committed_usd = CASE WHEN provider_daily_spend.utc_day = EXCLUDED.utc_day
                        THEN provider_daily_spend.committed_usd ELSE 0 END,
                    override_usd = EXCLUDED.override_usd
                WHERE provider_daily_spend.utc_day <= EXCLUDED.utc_day
            """, (provider_id, override[0]))
        day, committed, overridden = conn.execute(f"""
            SELECT today.utc_day, COALESCE(spend.committed_usd, 0), spend.override_usd
            FROM (SELECT {_PROVIDER_SPEND_DAY} AS utc_day) today
            LEFT JOIN provider_daily_spend spend
              ON spend.utc_day = today.utc_day AND spend.provider_id = %s
        """, (provider_id,)).fetchone()
    ceiling = limit if overridden is None else overridden
    return {
        "provider_id": provider_id, "utc_day": day.isoformat(),
        "resets_at": f"{day + timedelta(days=1)}T00:00:00Z",
        "daily_usd": str(limit), "max_attempt_usd": str(amount),
        "ceiling_usd": str(ceiling), "committed_usd": str(committed),
        "override_usd": str(overridden) if overridden is not None else None,
        "can_admit": committed + amount <= ceiling,
    }


def reserve_connection_check(tenant_id: int, interval: int) -> bool:
    """Claim one check for this tenant across replicas using the database clock."""
    with _get_pool().connection(timeout=0.3) as conn:
        conn.execute("SET LOCAL statement_timeout = '500ms'")
        # Bound cleanup work even after a quiet period or a burst of new tenants.
        conn.execute("""DELETE FROM connection_check_limits WHERE tenant_id IN (
            SELECT tenant_id FROM connection_check_limits
             WHERE next_check < statement_timestamp() - interval '1 hour'
             ORDER BY next_check LIMIT 32 FOR UPDATE SKIP LOCKED
        )""")
        row = conn.execute("""
            INSERT INTO connection_check_limits(tenant_id, next_check)
            VALUES (%s, statement_timestamp() + make_interval(secs => %s))
            ON CONFLICT (tenant_id) DO UPDATE SET next_check = EXCLUDED.next_check
            WHERE connection_check_limits.next_check <= statement_timestamp()
            RETURNING tenant_id
        """, (tenant_id, interval)).fetchone()
    return row is not None


def consume_rate_token(consumer: str, rate_per_min: int, burst: int, *,
                       now: "float | None" = None) -> "tuple[bool, bool, float]":
    """Atomically consume one token from a global per-consumer token bucket.

    Returns ``(allowed, store_ok, retry_after_s)``.  The row is locked for one
    short transaction, so replicas cannot independently admit the same quota.
    ``rate_per_min`` is the refill rate and ``burst`` the bucket capacity — the
    semantics operators expect, unlike the former ``max(rate, burst)`` deque.
    """
    try:
        rate = max(1, int(rate_per_min))
        capacity = max(1, int(burst))
        stamp = float(time.time() if now is None else now)
        refill_per_s = rate / 60.0
        with _get_pool().connection() as conn:
            # Establish the row before locking it. Concurrent first requests
            # serialize on the unique key via ON CONFLICT, then FOR UPDATE.
            conn.execute(
                "INSERT INTO consumer_rate_buckets(consumer,tokens,updated_at)"
                " VALUES (%s,%s,%s) ON CONFLICT(consumer) DO NOTHING",
                (consumer, float(capacity), stamp))
            row = conn.execute(
                "SELECT tokens,updated_at FROM consumer_rate_buckets"
                " WHERE consumer=%s FOR UPDATE", (consumer,)).fetchone()
            tokens = min(float(capacity), float(row[0]) +
                         max(0.0, stamp - float(row[1])) * refill_per_s)
            allowed = tokens >= 1.0
            if allowed:
                tokens -= 1.0
            conn.execute(
                "UPDATE consumer_rate_buckets SET tokens=%s,updated_at=%s"
                " WHERE consumer=%s", (tokens, stamp, consumer))
        retry_after = 0.0 if allowed else max(0.01, (1.0 - tokens) / refill_per_s)
        return allowed, True, retry_after
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store consume_rate_token failed: %s", exc)
        return False, False, 0.0


def _peer_lease_args(peer_id: str, lease_id: str, ttl_s: float = 120.0) \
        -> tuple[str, str, float]:
    peer = str(peer_id or "").strip().lower()
    lease = str(lease_id or "").strip().lower()
    ttl = max(5.0, min(3600.0, float(ttl_s)))
    if not peer or len(peer) > 200:
        raise ValueError("peer_id must be 1-200 characters")
    if not re.fullmatch(r"[a-f0-9]{32}", lease):
        raise ValueError("lease_id must be 32 lowercase hex characters")
    return peer, lease, ttl


def try_acquire_peer_lease(peer_id: str, lease_id: str, cap: int, *,
                           ttl_s: float = 120.0) -> "tuple[bool, bool]":
    """Atomically claim one global concurrency slot for a marketplace peer.

    Returns ``(acquired, store_ok)``. The transaction-scoped advisory lock is
    keyed by peer, so replicas cannot both observe the last free slot. Expired
    leases are removed before counting; live calls renew in the background.
    """
    try:
        peer, lease, ttl = _peer_lease_args(peer_id, lease_id, ttl_s)
        capacity = max(1, min(1000, int(cap)))
        with _get_pool().connection() as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (peer,))
            conn.execute(
                "DELETE FROM peer_concurrency_leases"
                " WHERE peer_id=%s"
                " AND expires_at <= EXTRACT(EPOCH FROM clock_timestamp())",
                (peer,))
            used = int(conn.execute(
                "SELECT COUNT(*) FROM peer_concurrency_leases"
                " WHERE peer_id=%s", (peer,)).fetchone()[0])
            if used >= capacity:
                return False, True
            conn.execute(
                "INSERT INTO peer_concurrency_leases"
                " (lease_id,peer_id,expires_at) VALUES"
                " (%s,%s,EXTRACT(EPOCH FROM clock_timestamp()) + %s)",
                (lease, peer, ttl))
        return True, True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store try_acquire_peer_lease failed: %s", exc)
        return False, False


def renew_peer_lease(peer_id: str, lease_id: str, *,
                     ttl_s: float = 120.0) -> bool:
    """Extend one live lease. False means it expired/disappeared or DB failed."""
    try:
        peer, lease, ttl = _peer_lease_args(peer_id, lease_id, ttl_s)
        with _get_pool().connection() as conn:
            row = conn.execute(
                "UPDATE peer_concurrency_leases"
                " SET expires_at=EXTRACT(EPOCH FROM clock_timestamp()) + %s"
                " WHERE peer_id=%s AND lease_id=%s RETURNING lease_id",
                (ttl, peer, lease)).fetchone()
        return row is not None
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store renew_peer_lease failed: %s", exc)
        return False


def release_peer_lease(peer_id: str, lease_id: str) -> bool:
    """Release a global peer slot; expiry remains the crash-safe fallback."""
    try:
        peer, lease, _ttl = _peer_lease_args(peer_id, lease_id)
        with _get_pool().connection() as conn:
            conn.execute(
                "DELETE FROM peer_concurrency_leases"
                " WHERE peer_id=%s AND lease_id=%s", (peer, lease))
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store release_peer_lease failed: %s", exc)
        return False


# ---- route_observations (per-attempt raw; reliability/latency derived on the fly)

def _insert_route_observation(row: dict[str, Any]) -> None:
    """Append one per-attempt route observation. Fail-soft; best-effort telemetry."""
    match = None
    if sample := row.get("model_sample"):
        try:
            match = seller_verification.check(row["model_family"], *sample)
        except Exception as exc:
            _log.warning("Seller verification failed (%s)", type(exc).__name__)
    try:
        with _get_pool().connection() as conn:
            conn.execute(
                "INSERT INTO route_observations"
                " (ts, provider_id, model_family, served_by, ok, latency_ms,"
                " error_kind, http_status, tools_requested, tool_calls_emitted, model_match)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (int(row.get("ts") or time.time() * 1000),
                 row.get("provider_id"), row.get("model_family"), row.get("served_by"),
                 bool(row.get("ok")),
                 float(row["latency_ms"]) if row.get("latency_ms") is not None else None,
                 row.get("error_kind"),
                 int(row["http_status"]) if row.get("http_status") is not None else None,
                 bool(row.get("tools_requested")), bool(row.get("tool_calls_emitted")), match))
    except Exception as exc:  # noqa: BLE001 — the fold must never break a request
        _log.warning("host_store route observation insert failed: %s", exc)


def route_stats(window_ms: int = 900_000) -> dict[str, dict[str, Any]]:
    """Per-route reliability + latency, DERIVED on the fly from route_observations
    over the last `window_ms` — one aggregate query, not per-candidate. Returns
    {route_key: {success_rate, latency_ms, count}} where route_key =
    provider|family|served_by (host-internal, matches route_reliability.route_key).
    Latency averages successful calls only (an error's latency is noise). Fail-soft
    -> {} so the offer is left unstamped and the algebra falls back to its default."""
    try:
        cutoff = int(time.time() * 1000) - max(0, window_ms)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                "SELECT provider_id, model_family, served_by,"
                " avg(CASE WHEN ok THEN 1.0 ELSE 0.0 END) AS success_rate,"
                " avg(latency_ms) FILTER (WHERE ok AND latency_ms IS NOT NULL) AS latency_ms,"
                " count(*) AS n"
                " FROM route_observations WHERE ts >= %s"
                " GROUP BY provider_id, model_family, served_by", (cutoff,))
            out: dict[str, dict[str, Any]] = {}
            for prov, fam, sby, sr, lat, n in cur.fetchall():
                key = f"{prov}|{fam}|{sby}"
                out[key] = {
                    "success_rate": float(sr) if sr is not None else None,
                    "latency_ms": int(round(lat)) if lat is not None else None,
                    "count": int(n)}
            return out
    except Exception as exc:  # noqa: BLE001 — measurement read is best-effort
        _log.warning("host_store route_stats failed: %s", exc)
        return {}


# Failures in these classes describe the request rather than the route. They
# remain in route_stats() for backwards-compatible measured reliability, but do
# not put a marketplace seller into a durable cooldown.
_ROUTE_HEALTH_NEUTRAL_ERRORS = frozenset({
    "bad_request", "content_filter", "context_overflow", "payment_required",
})

# A failure in one service can prove the whole peer unhealthy only for transport,
# capacity and server faults. A model_unavailable/404 is deliberately absent: it
# quarantines that peer+family route without hiding the peer's other models.
_PEER_HEALTH_FAILURE_ERRORS = frozenset({
    "rate_limit", "timeout", "server_error", "network_error", "auth_error",
    "bad_response", "unknown",
})


def _fold_health_rows(rows: list[tuple], provider_id: str, *, peer: bool) -> dict:
    """Fold newest-first observation rows into consecutive attributable failures,
    and count all successes and attributable failures.

    The SQL caps each identity to a bounded recent sample. A success ends the
    current failure streak; client/request faults are ignored. Old observations
    have no error_kind, so they remain route evidence (the safe migration
    direction) but are not promoted to peer-wide blame.
    """
    out: dict[str, dict[str, Any]] = {}
    for family, served_by, ts, ok, error_kind, http_status, model_match in rows:
        key = served_by if peer else f"{provider_id}|{family}|{served_by}"
        state = out.setdefault(key, {
            "consecutive_failures": 0,
            "last_failure_at": None,
            "last_success_at": None,
            "latest_error_kind": None,
            "latest_http_status": None,
            "sample_count": 0,
            "successes": 0,
            "failures": 0,
            "_ended": False,
        })
        state["sample_count"] += 1
        if not peer and model_match is not None:
            field = "model_matches" if model_match else "model_mismatches"
            state[field] = state.get(field, 0) + 1
        kind = str(error_kind) if error_kind else None
        attributable = (
            kind in _PEER_HEALTH_FAILURE_ERRORS if peer
            else kind not in _ROUTE_HEALTH_NEUTRAL_ERRORS
        )
        if ok:
            state["successes"] += 1
        elif attributable:
            state["failures"] += 1
        if state["_ended"] or not (ok or attributable):
            continue
        if ok:
            state["last_success_at"] = int(ts)
            state["_ended"] = True
            continue
        state["consecutive_failures"] += 1
        if state["last_failure_at"] is None:
            state["last_failure_at"] = int(ts)
            state["latest_error_kind"] = kind
            state["latest_http_status"] = (
                int(http_status) if http_status is not None else None)
    for key in list(out):
        state = out[key]
        state.pop("_ended", None)
        # A group containing only neutral failures carries no health evidence.
        if not state["consecutive_failures"] and state["last_success_at"] is None:
            out.pop(key)
    return out


def marketplace_route_health(provider_id: str, window_ms: int = 86_400_000,
                             sample_limit: int = 64) -> dict[str, dict]:
    """Bounded durable health for one marketplace provider.

    Returns ``{"routes": {provider|family|peer: state}, "peers": {peer: state}}``.
    Route state drives service-specific cooldowns; peer state is restricted to
    failures that can safely be attributed across services. Both are derived
    from the shared Postgres ledger, so replicas and restarts agree.
    """
    try:
        cutoff = int(time.time() * 1000) - max(0, window_ms)
        limit = max(1, min(int(sample_limit), 512))

        def read(partition: str, order_prefix: str) -> list[tuple]:
            with _get_pool().connection() as conn:
                cur = conn.execute(
                    "SELECT model_family,served_by,ts,ok,error_kind,http_status,model_match"
                    " FROM (SELECT id,model_family,served_by,ts,ok,error_kind,http_status,model_match,"
                    f" row_number() OVER (PARTITION BY {partition} ORDER BY ts DESC,id DESC) AS rn"
                    " FROM route_observations WHERE provider_id=%s AND ts >= %s) recent"
                    " WHERE rn <= %s"
                    f" ORDER BY {order_prefix},ts DESC,id DESC",
                    (provider_id, cutoff, limit))
                return list(cur.fetchall())

        route_rows = read("model_family,served_by", "served_by,model_family")
        # Attempts that never reached a seller are recorded against the provider itself.
        peer_rows = [row for row in read("served_by", "served_by") if row[1] != provider_id]
        return {
            "routes": _fold_health_rows(route_rows, provider_id, peer=False),
            "peers": _fold_health_rows(peer_rows, provider_id, peer=True),
        }
    except Exception as exc:  # noqa: BLE001 — admission degrades to legacy behavior
        _log.warning("host_store marketplace_route_health failed: %s", exc)
        return {"routes": {}, "peers": {}}


def provider_attempt_counts(provider_id: str, window_ms: int = 3_600_000) -> dict[str, int]:
    """{ok, failed, total} attempts for one provider over the last `window_ms`,
    across every family and peer. The wallet keeper's "is this provider fully
    wedged?" evidence: `ok == 0` with a non-zero `total` means every routed call
    failed, which is what distinguishes a stuck escrow from an idle provider (a
    quiet provider has total == 0 and must NOT trigger a reclaim).

    Fail-soft in the SAFE direction: a store error reports ok=-1, which the keeper
    reads as "cannot prove wedged" and declines to force-close channels."""
    try:
        cutoff = int(time.time() * 1000) - max(0, window_ms)
        with _get_pool().connection() as conn:
            row = conn.execute(
                "SELECT coalesce(sum(CASE WHEN ok THEN 1 ELSE 0 END),0), count(*)"
                " FROM route_observations WHERE provider_id=%s AND ts >= %s",
                (provider_id, cutoff)).fetchone()
        ok, total = int(row[0] or 0), int(row[1] or 0)
        return {"ok": ok, "failed": total - ok, "total": total}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store provider_attempt_counts failed: %s", exc)
        return {"ok": -1, "failed": -1, "total": -1}


def provider_recent_ok(provider_id: str, limit: int = 10) -> list[bool]:
    """The last `limit` per-attempt ok flags for a provider, NEWEST FIRST — the
    wedge detector's raw. Fail-soft -> [] (no evidence, no warning)."""
    try:
        with _get_pool().connection() as conn:
            cur = conn.execute(
                "SELECT ok FROM route_observations WHERE provider_id=%s"
                " ORDER BY ts DESC, id DESC LIMIT %s",
                (provider_id, max(1, min(int(limit), 1000))))
            return [bool(r[0]) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store provider_recent_ok failed: %s", exc)
        return []


def tool_incapable_routes(window_ms: int = 1_800_000, min_samples: int = 20) -> "set[str]":
    """Routes that have proven they ignore tools — derived (#4c) from
    route_observations: >= min_samples tools-requests within the last window_ms and
    ZERO tool_calls emitted. The window IS the re-test horizon (a route ages out if
    it stops being tool-tested); ANY tool_call in the window clears it. Capable is
    the default (a route not in this set), so offers_sync drops supports_tools only
    for the proven-incapable. Fail-soft -> empty set (everyone stays capable)."""
    try:
        cutoff = int(time.time() * 1000) - max(0, window_ms)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                "SELECT provider_id, model_family, served_by FROM route_observations"
                " WHERE ts >= %s AND tools_requested"
                " GROUP BY provider_id, model_family, served_by"
                " HAVING count(*) >= %s AND"
                " coalesce(sum(CASE WHEN tool_calls_emitted THEN 1 ELSE 0 END), 0) = 0",
                (cutoff, min_samples))
            return {f"{p}|{f}|{s}" for p, f, s in cur.fetchall()}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store tool_incapable_routes failed: %s", exc)
        return set()


# ---- per-session views, derived on the fly from `calls` (#4b) -------------------
# `calls` is per-request and carries session_id / status / provider_id /
# model_family / served_by / tokens / cost / caller — everything the in-process
# cache-affinity + session-meter folds held, now derived (fleet-consistent).

_SESSION_TOTALS_ZERO = {"calls": 0, "tokens_in": 0, "tokens_out": 0,
                        "tokens_cached": 0, "cost_usd": 0.0}


def _session_where(session: str, owner: "str | None") -> "tuple[str, list]":
    """A session id is client-chosen, so two callers can collide on one: with an
    owner (the ingress-authenticated caller) every read sees only that caller's
    calls. Bounded to the retention horizon (older rows are pruned anyway)."""
    where = " WHERE session_id = %s AND ts >= %s"
    params: list = [session, int(time.time()) - _retention_days() * 86_400]
    if owner is not None:
        where += " AND caller = %s"
        params.append(owner)
    return where, params


def hot_route(session: "str | None", owner: "str | None" = None) -> "str | None":
    """The route (provider|family|served_by) that most recently served this
    session SUCCESSFULLY — its prompt-cache prefix is hot there. None when unknown.
    Matches route_reliability.route_key; resolved per request into the cache_hot
    field. Fail-soft."""
    if not session:
        return None
    try:
        where, params = _session_where(session, owner)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            row = conn.execute(
                "SELECT provider_id, model_family, served_by FROM calls" + where +
                " AND status < 400 AND served_by IS NOT NULL"
                " ORDER BY ts DESC, id DESC LIMIT 1", params).fetchone()
            return f"{row[0]}|{row[1]}|{row[2]}" if row else None
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store hot_route failed: %s", exc)
        return None


def session_totals(session: "str | None", owner: "str | None" = None) -> dict[str, Any]:
    """The session's running totals (calls, tokens_in/out/cached, cost_usd) summed
    over its committed `calls`. The caller adds the in-flight call on top. Fail-soft
    -> zeros."""
    if not session:
        return dict(_SESSION_TOTALS_ZERO)
    try:
        where, params = _session_where(session, owner)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            r = conn.execute(
                "SELECT count(*), coalesce(sum(tokens_in),0), coalesce(sum(tokens_out),0),"
                " coalesce(sum(tokens_cached),0), coalesce(sum(cost_usd),0)"
                " FROM calls" + where, params).fetchone()
            return {"calls": int(r[0]), "tokens_in": int(r[1]), "tokens_out": int(r[2]),
                    "tokens_cached": int(r[3]), "cost_usd": round(float(r[4]), 6)}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store session_totals failed: %s", exc)
        return dict(_SESSION_TOTALS_ZERO)


def session_warm(session: "str | None", owner: "str | None" = None) -> list[dict[str, Any]]:
    """The session's warm routes for DISPLAY: per family, the most recent route
    that served it successfully ({family, provider, served_by}). Fail-soft -> []."""
    if not session:
        return []
    try:
        where, params = _session_where(session, owner)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            cur = conn.execute(
                "SELECT DISTINCT ON (model_family) model_family, provider_id, served_by"
                " FROM calls" + where + " AND status < 400"
                " AND model_family IS NOT NULL"
                " ORDER BY model_family, ts DESC, id DESC LIMIT 64", params)
            return [{"family": f, "provider": p, "served_by": s or p}
                    for f, p, s in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store session_warm failed: %s", exc)
        return []


def session_owner(session: "str | None") -> "str | None":
    """The consumer that owns the session = the caller of its EARLIEST call
    (first-writer-wins, for cross-consumer isolation). None when unknown."""
    if not session:
        return None
    try:
        where, params = _session_where(session, None)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            row = conn.execute(
                "SELECT caller FROM calls" + where +
                " ORDER BY ts ASC, id ASC LIMIT 1", params).fetchone()
            return row[0] if row else None
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store session_owner failed: %s", exc)
        return None


def all_session_totals() -> dict[str, dict[str, Any]]:
    """Every session's totals (operator /x/sessions view), derived from calls."""
    try:
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            cur = conn.execute(
                "SELECT session_id, count(*), coalesce(sum(tokens_in),0),"
                " coalesce(sum(tokens_out),0), coalesce(sum(tokens_cached),0),"
                " coalesce(sum(cost_usd),0) FROM calls"
                " WHERE session_id IS NOT NULL AND ts >= %s GROUP BY session_id"
                " ORDER BY max(ts) DESC LIMIT 5000",
                [int(time.time()) - _retention_days() * 86_400])
            return {s: {"calls": int(c), "tokens_in": int(ti), "tokens_out": int(to),
                        "tokens_cached": int(tc), "cost_usd": round(float(cu), 6)}
                    for s, c, ti, to, tc, cu in cur.fetchall()}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store all_session_totals failed: %s", exc)
        return {}


def cost_by_route(window_s: int = 86_400) -> list[dict[str, Any]]:
    """Per (provider, family) ledger aggregate over the last `window_s` seconds —
    the RAW from which measured effective cost is DERIVED by query (#41), for the
    dashboard's cost-accuracy panel. Fail-soft -> []."""
    try:
        floor = int(time.time()) - max(0, window_s)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                "SELECT provider_id, model_family, count(*),"
                " coalesce(sum(tokens_in),0), coalesce(sum(tokens_out),0),"
                " coalesce(sum(tokens_cached),0), coalesce(sum(cost_usd),0),"
                " coalesce(sum((cost_basis = 'reported')::int),0)"
                " FROM calls WHERE ts >= %s AND cost_usd IS NOT NULL"
                " AND provider_id IS NOT NULL AND model_family IS NOT NULL"
                " GROUP BY provider_id, model_family", (floor,))
            return [{"provider": p, "family": f, "calls": int(c),
                     "tokens_in": int(ti), "tokens_out": int(to),
                     "tokens_cached": int(tc), "cost_usd": round(float(cu), 6),
                     "n_reported": int(nr)}
                    for p, f, c, ti, to, tc, cu, nr in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001 — panel is best-effort
        _log.warning("host_store cost_by_route failed: %s", exc)
        return []


# ---- usage rows + dashboard logins, from the store (#5) -------------------------

# Existing provenance also covers legacy rows and startup cost backfills.
# A composite total can include router-calculated costs even when the winning
# inference reported its own amount.
_COST_SOURCE_SQL = (
    "CASE WHEN cost_usd IS NULL THEN 'none'"
    " WHEN cost_basis = 'reported' AND provider_id IS DISTINCT FROM 'flow'"
    " AND NOT (COALESCE(routing_summary, '{}'::jsonb) ? 'automatic') THEN 'reported'"
    " ELSE 'estimated' END AS cost_source"
)

_USAGE_COLS = ("ts", "caller", "provider_id", "model_family", "served_model_id",
               "served_by", "status", "error_type", "tokens_in", "tokens_out",
               "tokens_total", "tokens_cached", "cost_usd", "requested_model",
               "consumer_sha", "usage_event_id", "cost_source")
_USAGE_SELECT = ", ".join(_USAGE_COLS[:-1] + (_COST_SOURCE_SQL,))


def _usage_where(since_ts: "int | None" = None, caller: "str | None" = None,
                 caller_is_null: bool = False, consumer_sha: "str | None" = None,
                 provider: "str | None" = None,
                 model_family: "str | None" = None, project_id=None, environment_id=None,
                 until_ts: "int | None" = None) -> "tuple[str, list[Any]]":
    """The shared WHERE for every calls-derived usage read. "all" (since_ts=None)
    is still bounded to the retention horizon so the read is ALWAYS time-bounded
    (never a bare table scan): rows older than retention are pruned anyway, so the
    floor only drops not-yet-pruned slack. A caller-supplied since_ts narrows
    further (it can't widen past what we retain). The optional filters mirror the
    dashboard's Python row filters EXACTLY (raw-column equality; `caller_is_null`
    covers the key-filter-without-known-consumer case, where the old Python
    compared `row.get("caller") == None`)."""
    floor = int(time.time()) - _RETENTION_DAYS * 86400
    if since_ts is not None:
        floor = max(int(since_ts), floor)
    clauses, params = ["ts >= %s"], [floor]
    if until_ts is not None:   # half-open window [since_ts, until_ts)
        clauses.append("ts < %s"); params.append(int(until_ts))
    if caller is not None:
        clauses.append("caller = %s"); params.append(caller)
    elif caller_is_null:
        clauses.append("caller IS NULL")
    if consumer_sha is not None:
        clauses.append("consumer_sha = %s"); params.append(consumer_sha)
    if provider is not None:
        clauses.append("provider_id = %s"); params.append(provider)
    if model_family is not None:
        clauses.append("model_family = %s"); params.append(model_family)
    if project_id is not None or environment_id is not None:
        if not caller or any(type(v) is not int or v <= 0 for v in (project_id, environment_id)):
            raise ValueError("A caller and complete positive project/environment scope are required")
        clauses.extend(["routing_summary->>'project_id' = %s", "routing_summary->>'environment_id' = %s"])
        params.extend([str(project_id), str(environment_id)])
    return " WHERE " + " AND ".join(clauses), params


def _map_usage_row(r: tuple) -> dict[str, Any]:
    """Map a `calls` row to the usage-history row keys the aggregation expects."""
    d = dict(zip(_USAGE_COLS, r))
    return {
        "event": "request", "ts": d["ts"], "caller": d["caller"],
        "provider": d["provider_id"], "model_family": d["model_family"],
        "served_model_id": d["served_model_id"], "served_by": d["served_by"],
        "status": d["status"], "error_type": d["error_type"],
        "tokens_in": d["tokens_in"], "tokens_out": d["tokens_out"],
        "tokens_total": d["tokens_total"], "tokens_cached": d["tokens_cached"],
        "cost_usd": d["cost_usd"], "cost_source": d["cost_source"],
        "requested_model": d["requested_model"],
        "key_sha256": d["consumer_sha"],
        "key_sha256_prefix": (d["consumer_sha"] or "")[:12] or None,
        "usage_event_id": d.get("usage_event_id")}


def usage_rows(since_ts: "int | None" = None,
               caller: "str | None" = None) -> list[dict[str, Any]]:
    """Calls in the legacy usage-history ROW SHAPE (#5: replaces usage-history.jsonl),
    so the dashboard timeframe aggregation consumes them unchanged. Optionally
    filtered by ts >= since_ts and/or caller. ts in SECONDS. Fail-soft -> []."""
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                f"SELECT {_USAGE_SELECT} FROM calls{where} ORDER BY ts",
                params)
            return [_map_usage_row(r) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_rows failed: %s", exc)
        return []


def usage_rows_page(since_ts: "int | None" = None, caller: "str | None" = None,
                    caller_is_null: bool = False, consumer_sha: "str | None" = None,
                    provider: "str | None" = None, model_family: "str | None" = None,
                    limit: int = 200) -> list[dict[str, Any]]:
    """The newest `limit` usage rows in the window (dashboard Activity), newest
    first — a LIMIT'd query instead of loading the whole window to slice it.
    Tie order (ts DESC, id ASC) matches the old stable reverse sort over an
    ascending read. Fail-soft -> []."""
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller,
                                     caller_is_null=caller_is_null,
                                     consumer_sha=consumer_sha, provider=provider,
                                     model_family=model_family)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            cur = conn.execute(
                f"SELECT {_USAGE_SELECT} FROM calls{where}"
                " ORDER BY ts DESC, id ASC LIMIT %s", params + [int(limit)])
            return [_map_usage_row(r) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_rows_page failed: %s", exc)
        return []


# ---- dashboard analytics (SQL aggregation over `calls`) ------------------------
#
# The dashboard stats used to load EVERY retained row and aggregate in Python —
# O(all rows) per page load. These push the aggregation into Postgres (one
# GROUPING SETS scan over idx_calls_ts) while replicating the Python semantics of
# auth_proxy._aggregate_usage_rows / _period_totals EXACTLY:
#   * error        = COALESCE(status,0) >= 400
#   * bucket keys  = NULL or '' -> 'unknown' (caller/provider/family/route/served)
#   * by_status    = COALESCE(status,0) as text
#   * tokens_total = row tokens_total unless NULL/0, else tokens_in + tokens_out
#   * cost         = GREATEST(cost_usd, 0) when stamped, else NOT counted (NULL);
#                    `priced` counts stamped rows so callers can preserve the
#                    "cost_usd key present only if any row was priced" behavior
#   * day bucket   = UTC calendar date of ts (Python used fromtimestamp(tz=utc))
#   * rejects are never persisted to `calls`, so they don't appear here.

_AGG_INNER = (
    "SELECT id, ts, status, tokens_in, tokens_out, tokens_total, tokens_cached, cost_usd,"
    " requested_model, model_family, provider_id,"
    " COALESCE(NULLIF(caller,''),'unknown') AS caller_k,"
    " COALESCE(NULLIF(provider_id,''),'unknown') AS provider_k,"
    # Error/aux rows carry no served model_family (it comes from the upstream
    # x_router, absent on failure) — fall back to the model the caller ASKED
    # for so failures attribute to a real model instead of piling into a single
    # opaque "unknown" bucket. Served family stays the primary key for 2xx rows.
    " COALESCE(NULLIF(model_family,''),NULLIF(requested_model,''),'unknown') AS family_k,"
    " COALESCE(NULLIF(requested_model,''),'unknown') AS route_k,"
    " COALESCE(NULLIF(served_model_id,''),'unknown') AS served_k,"
    " COALESCE(NULLIF(substr(consumer_sha,1,12),''),'unknown') AS prefix_k,"
    " COALESCE(status,0)::text AS status_k,"
    " to_char(to_timestamp(ts) AT TIME ZONE 'UTC','YYYY-MM-DD') AS day_k"
    " FROM calls"
)

_AGG_MEASURES = (
    " count(*) AS requests,"
    " count(*) FILTER (WHERE COALESCE(status,0) >= 400) AS errors,"
    " COALESCE(sum(COALESCE(tokens_in,0)),0) AS tokens_in,"
    " COALESCE(sum(COALESCE(tokens_out,0)),0) AS tokens_out,"
    " COALESCE(sum(CASE WHEN COALESCE(tokens_total,0) <> 0 THEN tokens_total"
    " ELSE COALESCE(tokens_in,0)+COALESCE(tokens_out,0) END),0) AS tokens_total,"
    " COALESCE(sum(COALESCE(tokens_cached,0)),0) AS tokens_cached,"
    " round(COALESCE(sum(GREATEST(cost_usd,0)),0)::numeric,6)::float8 AS cost_usd,"
    " count(cost_usd) AS priced,"
    " max(ts) AS last_seen"
)


def _agg_counter(row: tuple) -> dict[str, Any]:
    requests, errors, tin, tout, ttotal, cached, cost, priced, last_seen = row
    requests, tin, ttotal, cached = int(requests), int(tin), int(ttotal), int(cached)
    cost = float(cost)
    return {"requests": requests, "errors": int(errors),
            "tokens_in": int(tin), "tokens_out": int(tout),
            "tokens_total": ttotal, "tokens_cached": cached, "cost_usd": cost,
            "cost_per_mtok": round(cost * 1_000_000 / ttotal, 4) if ttotal else None,
            "cost_per_request": round(cost / requests, 6) if requests else None,
            "cache_hit_rate": round(cached / tin, 4) if tin else None,
            "priced": int(priced),
            "last_seen": int(last_seen) if last_seen is not None else None}


def _empty_usage_aggregate() -> dict[str, Any]:
    return {"totals": {"requests": 0, "errors": 0, "tokens_in": 0, "tokens_out": 0,
                       "tokens_total": 0, "tokens_cached": 0, "cost_usd": 0.0,
                       "cost_per_mtok": None, "cost_per_request": None,
                       "cache_hit_rate": None, "priced": 0,
                       "last_seen": None},
            "by_caller": {}, "by_provider": {}, "by_model_family": {},
            "by_route": {}, "by_served_model": {}, "by_status": {}, "by_day": {}}


def usage_aggregate(since_ts: "int | None" = None, caller: "str | None" = None,
                    caller_is_null: bool = False, consumer_sha: "str | None" = None,
                    provider: "str | None" = None,
                    model_family: "str | None" = None, *, project_id=None, environment_id=None,
                    until_ts: "int | None" = None, strict=False) -> dict[str, Any]:
    """Every dashboard stats aggregate in ONE window scan: overall totals plus
    the by_caller / by_provider / by_model_family / by_route / by_served_model /
    by_status / by_day breakdowns, as raw counters (see _agg_counter). Fail-soft
    -> the empty shape (same as aggregating zero rows)."""
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller,
                                     caller_is_null=caller_is_null,
                                     consumer_sha=consumer_sha, provider=provider,
                                     model_family=model_family, project_id=project_id, environment_id=environment_id,
                                     until_ts=until_ts)
        sql = ("SELECT grouping(caller_k, provider_k, family_k, route_k,"
               " served_k, status_k, day_k) AS gset,"
               " caller_k, provider_k, family_k, route_k, served_k, status_k,"
               " day_k," + _AGG_MEASURES +
               f" FROM ({_AGG_INNER}{where}) c"
               " GROUP BY GROUPING SETS ((), (caller_k), (provider_k),"
               " (family_k), (route_k), (served_k), (status_k), (day_k))")
        # grouping() bitmask -> which single-column set the row belongs to
        # (leftmost argument is the most significant bit; () = all bits set).
        sets = {63: ("by_caller", 1), 95: ("by_provider", 2),
                111: ("by_model_family", 3), 119: ("by_route", 4),
                123: ("by_served_model", 5), 126: ("by_day", 7)}
        out = _empty_usage_aggregate()
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            for row in conn.execute(sql, params):
                gset = int(row[0])
                counter = _agg_counter(row[8:])
                if gset == 127:                      # () — overall totals
                    out["totals"] = counter
                elif gset == 125:                    # (status_k) — counts only
                    out["by_status"][str(row[6])] = counter["requests"]
                else:
                    bucket, idx = sets[gset]
                    out[bucket][str(row[idx])] = counter
        return out
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_aggregate failed: %s", exc)
        if strict:
            raise
        return _empty_usage_aggregate()


def usage_totals(since_ts: "int | None" = None,
                 caller: "str | None" = None, *, project_id=None, environment_id=None,
                 until_ts: "int | None" = None, strict=False) -> dict[str, Any]:
    """One-row window totals over `calls`, including cached tokens (which the
    dashboard aggregate doesn't sum) — the control-plane metering read.
    Fail-soft -> zeros (same keys)."""
    zeros = {"requests": 0, "errors": 0, "tokens_in": 0, "tokens_out": 0,
             "tokens_cached": 0, "tokens_total": 0, "cost_usd": 0.0, "priced": 0}
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller, project_id=project_id,
                                     environment_id=environment_id, until_ts=until_ts)
        sql = (
            "SELECT count(*),"
            " count(*) FILTER (WHERE COALESCE(status,0) >= 400),"
            " COALESCE(sum(COALESCE(tokens_in,0)),0),"
            " COALESCE(sum(COALESCE(tokens_out,0)),0),"
            " COALESCE(sum(COALESCE(tokens_cached,0)),0),"
            " COALESCE(sum(CASE WHEN COALESCE(tokens_total,0) <> 0 THEN tokens_total"
            " ELSE COALESCE(tokens_in,0)+COALESCE(tokens_out,0) END),0),"
            " round(COALESCE(sum(GREATEST(cost_usd,0)),0)::numeric,6)::float8,"
            " count(cost_usd)"
            f" FROM calls{where}")
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            row = conn.execute(sql, params).fetchone()
        requests, errors, tin, tout, tcached, ttotal, cost, priced = row
        return {"requests": int(requests), "errors": int(errors),
                "tokens_in": int(tin), "tokens_out": int(tout),
                "tokens_cached": int(tcached), "tokens_total": int(ttotal),
                "cost_usd": float(cost), "priced": int(priced)}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_totals failed: %s", exc)
        if strict:
            raise
        return zeros


# The metering group keys. `key` is the FULL key digest (the control plane maps
# it to its key/labels); `route` prefers the published route recorded in the
# routing summary over the raw requested model.
_USAGE_GROUPS = {
    "key": "COALESCE(NULLIF(consumer_sha,''),'unknown')",
    "model": "COALESCE(NULLIF(model_family,''),NULLIF(requested_model,''),'unknown')",
    "route": "COALESCE(NULLIF(routing_summary->>'route',''),NULLIF(requested_model,''),'unknown')",
    "day": "to_char(to_timestamp(ts) AT TIME ZONE 'UTC','YYYY-MM-DD')",
    "hour": "to_char(to_timestamp(ts) AT TIME ZONE 'UTC','YYYY-MM-DD\"T\"HH24:00:00\"Z\"')",
}
_TOKENS_TOTAL_SQL = ("CASE WHEN COALESCE(tokens_total,0) <> 0 THEN tokens_total"
                     " ELSE COALESCE(tokens_in,0)+COALESCE(tokens_out,0) END")


def usage_groups(group_by: str, since_ts: "int | None" = None, caller: "str | None" = None, *,
                 until_ts: "int | None" = None, project_id=None, environment_id=None) -> list[dict[str, Any]]:
    """Window usage per `group_by` (key|model|route|day|hour), ordered by key.
    The scope filter is part of the WHERE, so it applies before aggregation.
    Key groups include `last_call_ts`, the latest retained call in the window.
    Raises on a store error (metering reads must not answer a false zero)."""
    expr = _USAGE_GROUPS[group_by]
    last_call = "max(ts)" if group_by == "key" else "NULL"
    where, params = _usage_where(since_ts=since_ts, caller=caller, project_id=project_id,
                                 environment_id=environment_id, until_ts=until_ts)
    sql = (f"SELECT {expr} AS k, count(*),"
           " count(*) FILTER (WHERE COALESCE(status,0) >= 400),"
           " COALESCE(sum(COALESCE(tokens_in,0)),0), COALESCE(sum(COALESCE(tokens_out,0)),0),"
           f" COALESCE(sum(COALESCE(tokens_cached,0)),0), COALESCE(sum({_TOKENS_TOTAL_SQL}),0),"
           " round(COALESCE(sum(GREATEST(cost_usd,0)),0)::numeric,6)::float8"
           f", {last_call} FROM calls{where} GROUP BY 1 ORDER BY 1")
    with _get_pool().connection() as conn:
        _set_dashboard_statement_timeout(conn)
        rows = conn.execute(sql, params).fetchall()
    return [{"key": k, "runs": int(n), "errors": int(e), "tokens_in": int(ti),
             "tokens_out": int(to), "tokens_cached": int(tc), "tokens_total": int(tt),
             "cost_usd": float(c), **({"last_call_ts": ts} if ts is not None else {})}
            for k, n, e, ti, to, tc, tt, c, ts in rows]


EXACT_COST_FIELDS = ("cost_usd_exact", "winning_inference_cost_usd_exact", "decision_cost_usd_exact")
ENDPOINT_COST_FIELDS = ("admission_cost_usd", "cost_difference_usd")
USAGE_COST_DETAIL_FIELDS = ("credential_origin", "connection_ref", "decision_provider", "decision_cost_usd",
                            "decision_cost_basis", "decision_credential_origin",
                            "openrouter_reference_usd", "openrouter_reference_usd_exact")


_EXPORT_COLS = ("id", "ts", "key_sha256", "subject", "route", "model_family", "provider",
                "status", "tokens_in", "tokens_out", "tokens_cached", "tokens_total",
                "cost_usd", "cost_basis", "cost_source",
                "winning_inference_cost_usd", "winning_inference_cost_basis",
                "served_model_id", "latency_ms", *EXACT_COST_FIELDS)
_EXPORT_ADMISSION_SQL = "admission_scope, admission_hold_usd::text, admission_charge_usd::text"


def usage_export(caller: str, after_id: int = 0, limit: int = 1000, *, project_id=None,
                 environment_id=None, now: "float | None" = None) -> dict[str, Any]:
    """One page of raw ledger rows in id order, for reconciliation.

    Only rows inserted at least LEDGER_WATERMARK_LAG_S ago are returned: ids are
    allocated at INSERT but become visible at COMMIT, so on a multi-writer
    deployment a lower id can appear after a higher one; holding back fresh rows
    keeps the cursor from skipping it. `watermark_ts` is additionally capped by
    the oldest call NOT yet delivered (held back or beyond this page), so
    every call with ts < watermark_ts is in a page at or before next_after_id.
    Raises on a store error."""
    stamp = float(time.time() if now is None else now)
    where, params = _usage_where(caller=caller, project_id=project_id,
                                 environment_id=environment_id)
    after_id, limit = max(0, int(after_id)), max(1, int(limit))
    sql = ("SELECT id, ts, consumer_sha, routing_summary->>'subject',"
           " COALESCE(NULLIF(routing_summary->>'route',''),requested_model),"
           " model_family, provider_id, status, tokens_in, tokens_out, tokens_cached,"
           f" {_TOKENS_TOTAL_SQL}, cost_usd, cost_basis, {_COST_SOURCE_SQL},"
           " winning_inference_cost_usd, winning_inference_cost_basis,"
           " served_model_id, latency_ms, cost_usd_exact::text,"
           " winning_inference_cost_usd_exact::text, decision_cost_usd_exact::text,"
           f" {_EXPORT_ADMISSION_SQL}, usage_cost_details FROM calls{where}"
           " AND id > %s AND COALESCE(recorded_at,0) <= %s ORDER BY id LIMIT %s")
    with _get_pool().connection() as conn:
        _set_dashboard_statement_timeout(conn)
        rows = conn.execute(sql, params + [after_id, stamp - _watermark_lag_s(), limit]).fetchall()
        next_after_id = int(rows[-1][0]) if rows else after_id
        oldest = conn.execute(f"SELECT min(ts) FROM calls{where} AND id > %s",
                              params + [next_after_id]).fetchone()[0]
    watermark = ledger_watermark(stamp)
    if oldest is not None:
        watermark = min(watermark, int(oldest))
    return {"rows": [
                {**dict(zip(_EXPORT_COLS, row)),
                 **({"admission_scope": row[-4], "admission_hold_usd": row[-3],
                     **({"admission_charge_usd": row[-2]} if row[-2] is not None else {})}
                    if row[-4] is not None else {}),
                 **{field: (row[-1] or {}).get(field) for field in USAGE_COST_DETAIL_FIELDS},
                 **{field: row[-1][field] for field in ENDPOINT_COST_FIELDS if field in (row[-1] or {})},
                 **({"settlement": row[-1]["settlement"]} if "settlement" in (row[-1] or {}) else {})}
                for row in rows
            ],
            "next_after_id": next_after_id, "watermark_ts": watermark}


# ---- tenant request allowances -------------------------------------------------


class InvalidRequestAllowance(ValueError):
    """The resolved allowance does not describe an active period."""


_REQUEST_ALLOWANCE_RESERVATION_TTL_S = 3600


def reserve_request_allowance(tenant_id: int, allowance: object) -> tuple[str | None, int]:
    """Reserve a slot, or return no reservation and the period end if full."""
    if not isinstance(allowance, dict):
        raise InvalidRequestAllowance()
    start, end, count = (allowance.get(key) for key in
                         ("period_start", "period_end", "request_count"))
    now = int(time.time())
    if (any(type(value) is not int or not 0 <= value < 2**63
            for value in (tenant_id, start, end, count))
            or tenant_id == 0 or not start <= now < end):
        raise InvalidRequestAllowance()
    if count == 0:
        return None, end

    with _get_pool().connection(timeout=2.0) as conn:
        conn.execute("SET LOCAL statement_timeout = 2000")
        # Serialize expiry, admission and settlement by locking the period
        # first. Other tenants and periods use independent rows.
        period = conn.execute("""
            INSERT INTO request_allowance_periods (tenant_id, period_start, period_end)
            VALUES (%s, %s, %s)
            ON CONFLICT (tenant_id, period_start) DO UPDATE
                SET period_end = EXCLUDED.period_end
                WHERE request_allowance_periods.period_end = EXCLUDED.period_end
            RETURNING used
        """, (tenant_id, start, end)).fetchone()
        now = int(time.time())
        if period is None or now >= end:
            raise InvalidRequestAllowance()
        expired = conn.execute("""
            DELETE FROM request_allowance_reservations
            WHERE tenant_id = %s AND period_start = %s AND expires_at <= %s
        """, (tenant_id, start, now)).rowcount
        used = period[0] - expired
        reservation_id = uuid.uuid4().hex if used < count else None
        if expired or reservation_id is not None:
            conn.execute("""
                UPDATE request_allowance_periods SET used = %s
                WHERE tenant_id = %s AND period_start = %s
            """, (used + int(reservation_id is not None), tenant_id, start))
        if reservation_id is not None:
            conn.execute("""
                INSERT INTO request_allowance_reservations
                    (id, tenant_id, period_start, expires_at)
                VALUES (%s, %s, %s, %s)
            """, (reservation_id, tenant_id, start, now + _REQUEST_ALLOWANCE_RESERVATION_TTL_S))
    return reservation_id, end


def _settle_request_allowance(reservation_id: str, success: bool) -> None:
    with _get_pool().connection(timeout=2.0) as conn:
        conn.execute("SET LOCAL statement_timeout = 2000")
        period = conn.execute("""
            SELECT p.tenant_id, p.period_start FROM request_allowance_periods p
            JOIN request_allowance_reservations r USING (tenant_id, period_start)
            WHERE r.id = %s FOR UPDATE OF p
        """, (reservation_id,)).fetchone()
        if period is None:
            return
        deleted = conn.execute("DELETE FROM request_allowance_reservations WHERE id = %s",
                               (reservation_id,)).rowcount
        if deleted and not success:
            conn.execute("""
                UPDATE request_allowance_periods SET used = used - 1
                WHERE tenant_id = %s AND period_start = %s
            """, period)


def settle_request_allowance_async(reservation_id: str, success: bool) -> None:
    _enqueue(lambda: _settle_request_allowance(reservation_id, success))


# ---- per-subject budgets (control-plane key limits) -----------------------------


_BUDGET_UNIT = Decimal("0.000000000001")
# Whether the reservation `r` holds against the total `u`. The hold of an older replica names a month only.
_HOLDS = ("r.tenant_id=u.tenant_id AND r.subject=u.subject AND (u.period IN (r.period, left(r.period, 7))"
          " OR length(r.period)=10 AND u.period=to_char(to_date(r.period,'YYYY-MM-DD'),'IYYY-\"W\"IW'))")


def budget_totals(period: str) -> dict[str, str]:
    """The totals that a call of this UTC day (YYYY-MM-DD) counts in, by kind of
    period. A month (YYYY-MM) counts in its own total only."""
    totals = {"monthly": period[:7]}
    if len(period) > 7:
        year, week, _ = date.fromisoformat(period).isocalendar()
        totals |= {"weekly": f"{year}-W{week:02d}", "daily": period}
    return totals


@_wide
def _budget_cost(value: float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0:
        return None
    return cost.quantize(_BUDGET_UNIT, rounding=ROUND_CEILING)


def _capped_budgets(subject, limit, scope_caps, reservation_id):
    """The (subject, limit, reservation ID) list admission checks, widest first."""
    budgets = [(wide, cap, f"{reservation_id}:{wide[0]}") for wide, cap in scope_caps]
    if limit is not None:
        budgets.append((subject, limit, reservation_id))
    return budgets


def reserve_subject_budget(tenant_id: int, subject: str, period: str, limit_usd: float | None,
                           amount_usd: float, reservation_id: str, ttl_s: float = 900.0, *,
                           now: float | None = None, scope_caps: Sequence[tuple[str, Decimal]] = (),
                           limit_periods: Mapping[str, str] | None = None
                           ) -> tuple[str | None, bool, float, float]:
    """Admission against a key or group limit and the caps above it.

    `scope_caps` lists (subject, limit) for the organization, project and
    environment, in that order. `limit_periods` maps a subject to "daily" or
    "weekly"; the other limits are monthly. Returns the exhausted subject (or None), the
    store status, and the spent and reserved amounts of the last subject checked."""
    rejected, ok, spent, reserved, _ = _reserve_budgets(
        tenant_id, _capped_budgets(subject, limit_usd, scope_caps, reservation_id), period,
        amount_usd, ttl_s, precharge=False, now=now, limit_periods=limit_periods)
    return rejected, ok, float(spent), float(reserved)


def reserve_scoped_budget(tenant_id: int, subject: str, period: str | None, key_limit: Decimal | None,
                          scope: str, scope_limit: Decimal | None, ceiling: Decimal,
                          reservation_id: str, ttl_s: float, *,
                          flat: bool = False, strict: bool = False, refundable: bool = False,
                          fallback: Decimal | None = None, own_keys: bool = False,
                          scope_caps: Sequence[tuple[str, Decimal]] = (),
                          limit_periods: Mapping[str, str] | None = None
                          ) -> tuple[str | None, bool, Decimal, Decimal]:
    """Precharge the shared scope and every limit in `reserve_subject_budget`,
    using PostgreSQL UTC time when period is omitted.

    With `flat`, `scope_limit` is ignored and the scope is bounded only by its
    durable allowance, which must be set: the reservation is
    min(ceiling, allowance - committed), read under the scope lock, and is
    refused when nothing remains. It ignores the allowance's expiry unless
    `strict` is also set.

    With `strict`, a scope with no account row, no allowance, or an expired
    allowance (PostgreSQL clock) is refused instead of admitted uncapped.

    With fallback, try the smaller fixed hold under the same locks if the
    ceiling does not fit. Never authorize a fraction of the fixed charge.

    A `refundable` hold is given back if the call is still unsettled when it expires.

    With `own_keys`, a refusal by the shared scope itself still holds the key, group and
    organization, project and environment limits (not the scope), in the same transaction,
    for a call served with own credentials: it returns the scope's refusal as before, and
    a refusal by any of those limits instead.

    Returns the refusal (or None), the store status, the scope's committed
    spend, and the amount held for the call."""
    if fallback is not None and not 0 < fallback <= ceiling:
        raise ValueError("invalid fallback hold")
    budgets = [*_capped_budgets(subject, key_limit, scope_caps, reservation_id),
               (f"s:{scope}", None if flat else scope_limit, f"{reservation_id}:scope")]

    def admit():
        return _reserve_budgets(
            tenant_id, budgets, period, ceiling, ttl_s, precharge=True, flat=flat, strict=strict,
            refundable=refundable, fallback=fallback, own_keys=own_keys, limit_periods=limit_periods)
    rejected, ok, spent, _, held = admit()
    if rejected is not None and refundable and _release_lost_holds(tenant_id, f"s:{scope}"):
        if own_keys and rejected in (SHARED_ALLOWANCE_EXHAUSTED, f"s:{scope}"):
            settle_subject_budget(reservation_id, 0)   # drop the limits' holds, to take them again
        rejected, ok, spent, _, held = admit()
    return rejected, ok, spent, held


SHARED_ALLOWANCE_EXHAUSTED = "shared_allowance"


def _lock_shared_budget(conn, tenant_id, subject):
    # A hash collision can only serialize unrelated scopes.
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 86))",
                 (f"{tenant_id}:{subject}",))


_SHARED_BUDGET_FIELDS = (
    "revision", "allowance_usd", "correction_usd", "precharged_usd",
    "replaced_usd", "settled_usd", "committed_usd", "expires_at",
)
_SHARED_COMMITTED = "precharged_usd - replaced_usd + settled_usd + correction_usd"
_SHARED_BUDGET_SELECT = f"""
    SELECT revision, allowance_usd, correction_usd, precharged_usd,
           replaced_usd, settled_usd, {_SHARED_COMMITTED}, allowance_expires_at
    FROM shared_budget_accounts WHERE tenant_id=%s AND subject=%s
"""


def shared_budget_account(tenant_id, scope, *, change=None):
    """Read exact totals, or atomically replace settings at the expected revision."""
    key = (tenant_id, f"s:{scope}")
    with _get_pool().connection(timeout=2.0) as conn:
        conn.execute("SET LOCAL statement_timeout = 2000")
        if change is not None:
            revision, allowance, correction, expires_at = change
            _lock_shared_budget(conn, *key)
            if revision == 0:
                conn.execute(
                    "INSERT INTO shared_budget_accounts (tenant_id, subject)"
                    " VALUES (%s,%s) ON CONFLICT DO NOTHING", key)
            updated = conn.execute(
                "UPDATE shared_budget_accounts SET revision=revision+1,"
                " allowance_usd=%s, correction_usd=%s, allowance_expires_at=%s"
                " WHERE tenant_id=%s AND subject=%s AND revision=%s",
                (allowance, correction, expires_at) + key + (revision,)).rowcount
            if not updated:
                return None
        row = conn.execute(_SHARED_BUDGET_SELECT, key).fetchone()
    if row is None:
        row = (0, None, Decimal(0), Decimal(0), Decimal(0), Decimal(0), Decimal(0), None)
    return {field: format(value, "f") if isinstance(value, Decimal) else value
            for field, value in zip(_SHARED_BUDGET_FIELDS, row)}


@_wide
def _reserve_budgets(tenant_id, budgets, period, amount_usd, ttl_s, *, precharge, now=None,
                     flat=False, strict=False, refundable=False, fallback=None, own_keys=False,
                     limit_periods=None):
    try:
        stamp = float(time.time() if now is None else now)
        amount = _budget_cost(amount_usd) or Decimal(0)
        scope_refusal = None
        with _get_pool().connection(timeout=2.0) as conn:
            conn.execute("SELECT set_config('statement_timeout', '2000', true)")
            if precharge:
                scope_subject = budgets[-1][0]
                _lock_shared_budget(conn, tenant_id, scope_subject)
                account = conn.execute(
                    f"SELECT allowance_usd, {_SHARED_COMMITTED},"
                    f" allowance_usd = 0 OR ({_SHARED_COMMITTED}) + %s > allowance_usd,"
                    " allowance_expires_at IS NOT NULL"
                    " AND allowance_expires_at <= EXTRACT(EPOCH FROM statement_timestamp())"
                    " FROM shared_budget_accounts WHERE tenant_id=%s AND subject=%s",
                    (amount, tenant_id, scope_subject)).fetchone()
                over_limit = bool(account and account[2])
                if (fallback is not None and over_limit and account[0]
                        and account[1] + fallback <= account[0]):
                    amount = fallback
                    over_limit = False
                if flat:
                    # Fail closed until an allowance is set; zero refuses even when
                    # a negative correction makes committed spend negative.
                    exhausted = (account is None or account[0] is None or account[0] <= 0
                                 or account[0] <= account[1] or (strict and account[3]))
                    if not exhausted:
                        amount = min(amount, account[0] - account[1])
                elif strict:
                    # Fail closed: a missing row, a NULL allowance and an expired
                    # one are all refused. The clock is the database's, so no
                    # replica can keep admitting on a stale allowance.
                    exhausted = (account is None or account[0] is None or bool(account[3])
                                 or over_limit)
                else:
                    exhausted = over_limit
                if exhausted:
                    scope_refusal = (SHARED_ALLOWANCE_EXHAUSTED, True,
                                     account[1] if account else Decimal(0), Decimal(0), Decimal(0))
                if period is None:
                    period, stamp = conn.execute(
                        "SELECT to_char(statement_timestamp() AT TIME ZONE 'UTC', 'YYYY-MM-DD'),"
                        " EXTRACT(EPOCH FROM statement_timestamp())::float8").fetchone()
                # The reservation lifetime is shorter than any UTC month.
                if scope_refusal is None and (account is None or account[0] is None):
                    pending = conn.execute(
                        "SELECT 1 FROM subject_budget_reservations"
                        " WHERE tenant_id=%s AND subject=%s"
                        " AND left(period, 7)=to_char(to_date(%s,'YYYY-MM') - interval '1 month','YYYY-MM')"
                        " AND precharged AND expires_at > %s LIMIT 1",
                        (tenant_id, scope_subject, period[:7], stamp)).fetchone()
                    if pending:
                        scope_refusal = (scope_subject, True, Decimal(0), Decimal(0), Decimal(0))
                if scope_refusal is not None:
                    # A caller may serve a shared-scope refusal with tenant credentials, but never
                    # past an organization, project or environment cap. With `own_keys` it never
                    # passes the key's or group's limit either, and those holds are taken here.
                    budgets = [budget for budget in budgets
                               if budget[0][0] in ("opegk" if own_keys else "ope")]
            if scope_refusal is not None and not budgets:
                return scope_refusal
            subjects = [subject for subject, _, _ in budgets]
            totals = budget_totals(period)
            counted = {subject: totals[(limit_periods or {}).get(subject, "monthly")] for subject in subjects}
            booked = _book_usage(conn, tenant_id, period, dict.fromkeys(subjects, Decimal(0)), stamp)
            # A new statement, so that it sees what the previous lock holder wrote.
            holds = dict.fromkeys(booked, Decimal(0)) | {(subject, total): held for subject, total, held in conn.execute(
                "WITH swept AS (UPDATE subject_budget_reservations SET released=TRUE"
                " WHERE tenant_id=%s AND subject=ANY(%s) AND NOT released AND expires_at <= %s)"
                " SELECT u.subject, u.period, sum(r.amount_usd) FROM subject_budget_usage u"
                f" JOIN subject_budget_reservations r ON {_HOLDS} AND NOT r.released AND r.expires_at > %s"
                " WHERE u.tenant_id=%s AND u.subject=ANY(%s) AND u.period=ANY(%s) GROUP BY u.subject, u.period",
                (tenant_id, subjects, stamp, stamp, tenant_id, subjects, list(totals.values()))).fetchall()}
            spent = {subject: booked[subject, counted[subject]] for subject in subjects}
            reserved = {subject: holds[subject, counted[subject]] for subject in subjects}

            def exhausted_budget():
                return next((subject for subject, limit, _ in budgets if limit is not None and (
                    not limit or spent[subject] + reserved[subject] + amount > Decimal(str(limit)))), None)
            rejected = exhausted_budget()
            if own_keys and precharge and scope_refusal is None and rejected == scope_subject:
                # Only the scope's own monthly limit refuses: own keys still pass the others.
                scope_refusal = (scope_subject, True, spent[scope_subject], reserved[scope_subject], Decimal(0))
                budgets = [budget for budget in budgets if budget[0] != scope_subject]
                subjects = [subject for subject, _, _ in budgets]
                if not budgets:
                    return scope_refusal
                rejected = exhausted_budget()
            if rejected is not None and fallback is not None:
                amount = fallback
                rejected = exhausted_budget()
            if rejected is not None:
                return rejected, True, spent[rejected], reserved[rejected], Decimal(0)
            if scope_refusal is not None and not (own_keys and budgets):
                return scope_refusal
            # Held without the shared scope when it refused and own keys serve the call.
            precharge = precharge and scope_refusal is None

            held_keys = [(subject, total) for subject in subjects for total in totals.values()]
            held_subjects, held_totals = zip(*held_keys)
            if precharge:
                conn.execute(
                    "INSERT INTO shared_budget_accounts (tenant_id, subject, precharged_usd)"
                    " VALUES (%s,%s,%s) ON CONFLICT (tenant_id, subject) DO UPDATE"
                    " SET precharged_usd=shared_budget_accounts.precharged_usd+EXCLUDED.precharged_usd",
                    (tenant_id, scope_subject, amount))
            conn.execute(
                "WITH inserted AS (INSERT INTO subject_budget_reservations"
                "  (id,tenant_id,subject,period,amount_usd,expires_at,released,precharged,refundable,tracked_scope)"
                "  SELECT id, %s, subject, %s, %s, %s, %s, %s, %s, %s AND subject LIKE 's:%%'"
                "  FROM unnest(%s::text[], %s::text[]) AS h(id, subject))"
                " UPDATE subject_budget_usage u SET reserved_usd=held.reserved, spent_usd=u.spent_usd+%s"
                " FROM unnest(%s::text[], %s::text[], %s::numeric[]) AS held(subject, period, reserved)"
                " WHERE u.tenant_id=%s AND u.subject=held.subject AND u.period=held.period",
                (tenant_id, period, amount, stamp + ttl_s, precharge, precharge, refundable and precharge, precharge,
                 [reservation_id for _, _, reservation_id in budgets], subjects, amount if precharge else 0,
                 list(held_subjects), list(held_totals), [holds[key] + (0 if precharge else amount) for key in held_keys],
                 tenant_id))
        if scope_refusal is not None:
            return scope_refusal
        last = subjects[-1]
        return None, True, spent[last], reserved[last] + (0 if precharge else amount), amount
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store budget admission failed: %s", exc)
        return None, False, Decimal(0), Decimal(0), Decimal(0)


def _book_usage(conn, tenant_id, period, spend, stamp):
    """Add spend by subject to every total of the period, and return the new ones
    by (subject, total). Locks every row until the transaction ends, those of the
    most shared subject (the organization) last."""
    rows = [(subject, total, spend[subject]) for subject in sorted(spend, key=lambda s: "gkepos".index(s[0]))
            for total in budget_totals(period).values()]
    subjects, totals, amounts = map(list, zip(*rows))
    return {(subject, total): spent for subject, total, spent in conn.execute(
        "INSERT INTO subject_budget_usage AS u (tenant_id,subject,period,spent_usd,updated_at)"
        " SELECT %s, l.subject, l.period, l.spend, %s"
        " FROM unnest(%s::text[], %s::text[], %s::numeric[]) WITH ORDINALITY AS l(subject, period, spend, n)"
        " ORDER BY l.n ON CONFLICT (tenant_id, subject, period) DO UPDATE"
        " SET spent_usd=u.spent_usd+EXCLUDED.spent_usd, updated_at=EXCLUDED.updated_at"
        " RETURNING subject, period, spent_usd",
        (tenant_id, int(stamp), subjects, totals, amounts)).fetchall()}


@_wide
def settle_subject_budget(reservation_id: str, cost_usd: float | Decimal | None,
                          levels: tuple[int, str, Sequence[str]] | None = None, *,
                          scope_cost_usd: float | Decimal | None = None, lost: bool = False
                          ) -> tuple[bool, bool]:
    """Reconcile actual spend once, atomically across all reserved subjects.

    Unknown cost keeps the precharge on scoped calls. A failed settlement, or
    an expired reservation pruned after a grace day, also keeps the precharge,
    unless the reservation is refundable.
    Legacy reservations continue to release on expiry.

    `levels` is (tenant, UTC day, subjects) of everything the call spends from.
    Subjects without a reservation book the same cost, on the day of the
    reservation, so a limit set later counts its whole period.

    `scope_cost_usd` is what the shared scope pays, when that is not `cost_usd`.

    With `lost`, the reservation stays and holds nothing, so a late settlement
    still books its cost.
    """
    try:
        cost = _budget_cost(cost_usd)
        scope_cost = cost if scope_cost_usd is None else _budget_cost(scope_cost_usd)
        ids = [f"{reservation_id}{suffix}" for suffix in ("", ":o", ":p", ":e", ":scope")]
        with _get_pool().connection(timeout=2.0) as conn:
            conn.execute("SELECT set_config('statement_timeout', '2000', true)")

            def reserved():
                return conn.execute(
                    "SELECT tenant_id,subject,period,amount_usd,precharged,tracked_scope"
                    " FROM subject_budget_reservations WHERE id = ANY(%s)", (ids,)).fetchall()
            rows = reserved()
            scopes = [(tenant, subject) for tenant, subject, *_, tracked in rows if tracked]
            for scope in scopes:
                _lock_shared_budget(conn, *scope)
            if scopes:
                # The hold may have been settled or given back before the lock.
                rows = reserved()
            if not rows:
                return False, True
            # One admission wrote these rows, so only the subject and tracking differ.
            tenant_id, _, period, held, precharged, _ = rows[0]
            precharge = held if precharged else Decimal(0)
            charge = cost if cost is not None else precharge
            scope_charge = scope_cost if scope_cost is not None else precharge
            spend = {subject: (scope_charge if subject.startswith("s:") else charge) - precharge
                     for _, subject, *_ in rows}
            if levels is not None and charge:
                spend = dict.fromkeys(levels[2], charge) | spend
            if scope_cost is not None:
                for scope in scopes:
                    conn.execute(
                        "UPDATE shared_budget_accounts SET replaced_usd=replaced_usd+%s,"
                        " settled_usd=settled_usd+%s WHERE tenant_id=%s AND subject=%s",
                        (held, scope_cost, *scope))
            _book_usage(conn, tenant_id, period, spend, time.time())
            close = ("UPDATE subject_budget_reservations SET amount_usd=0" if lost
                     else "DELETE FROM subject_budget_reservations")
            settled = conn.execute(
                f"WITH gone AS ({close} WHERE id = ANY(%s) RETURNING subject)"
                " UPDATE subject_budget_usage u SET reserved_usd="
                "  (SELECT COALESCE(sum(r.amount_usd),0) FROM subject_budget_reservations r"
                f"   WHERE {_HOLDS} AND NOT r.released AND r.id <> ALL(%s))"
                " FROM gone WHERE u.tenant_id=%s AND u.subject=gone.subject AND u.period=ANY(%s)",
                (ids, ids, tenant_id, list(budget_totals(period).values()))).rowcount
            if not settled:
                # Another settlement of this call won the locks.
                conn.rollback()
                return False, True
        if precharged and 0 < held < scope_charge:
            _log.warning("shared scope actual cost exceeded the amount held for the call")
        return True, True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store settle_subject_budget failed: %s", exc)
        return False, False


@_wide
def book_unreserved_spend(call_id: str, cost_usd: float | Decimal | None,
                          levels: tuple[int, str, Sequence[str]]) -> tuple[bool, bool]:
    """Book once the spend of a call that reserved nothing (see settle_subject_budget)."""
    try:
        cost = _budget_cost(cost_usd)
        if not cost:
            return False, True
        tenant_id, period, subjects = levels
        stamp = time.time()
        with _get_pool().connection(timeout=2.0) as conn:
            conn.execute("SELECT set_config('statement_timeout', '2000', true)")
            # A released row holds nothing; it marks the call as booked until pruned.
            booked = conn.execute(
                "INSERT INTO subject_budget_reservations"
                "(id,tenant_id,subject,period,amount_usd,expires_at,released)"
                " VALUES (%s,%s,%s,%s,0,%s,TRUE) ON CONFLICT DO NOTHING",
                (f"{call_id}:booked", tenant_id, subjects[-1], period, stamp)).rowcount
            if not booked:
                return False, True
            _book_usage(conn, tenant_id, period, dict.fromkeys(subjects, cost), stamp)
        return True, True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store book_unreserved_spend failed: %s", exc)
        return False, False


def subject_budgets(tenant_id: int, period: str, subjects: list[str], *,
                    now: "float | None" = None) -> list[dict[str, Any]]:
    """Spent and live-reserved USD per requested subject for one tenant and a
    UTC day (YYYY-MM-DD), ISO week (YYYY-Www) or month (YYYY-MM)
    (zeros for a subject with no activity). Reserved excludes expired holders
    even before a sweep. Raises on a store error."""
    stamp = float(time.time() if now is None else now)
    subjects = list(dict.fromkeys(str(s) for s in subjects))
    with _get_pool().connection() as conn:
        _set_dashboard_statement_timeout(conn)
        spent = dict(conn.execute(
            "SELECT subject, spent_usd FROM subject_budget_usage"
            " WHERE tenant_id=%s AND period=%s AND subject = ANY(%s)",
            (int(tenant_id), str(period), subjects)).fetchall())
        reserved = dict(conn.execute(
            "SELECT u.subject, sum(r.amount_usd) FROM subject_budget_usage u"
            f" JOIN subject_budget_reservations r ON {_HOLDS} AND NOT r.released AND r.expires_at > %s"
            " WHERE u.tenant_id=%s AND u.period=%s AND u.subject = ANY(%s) GROUP BY u.subject",
            (stamp, int(tenant_id), str(period), subjects)).fetchall())
    return [{"subject": s, "spent_usd": round(float(spent.get(s) or 0.0), 6),
             "reserved_usd": round(float(reserved.get(s) or 0.0), 6)} for s in subjects]


def policy_backtest_groups(since_ts: "int | None" = None,
                           caller: "str | None" = None,
                           limit: int = 50) -> dict[str, Any]:
    """Top model-family groups for the Σ_pol backtester.

    The policy debugger's /x/rank surface ranks candidates by `model_family`.
    `calls.route_key` is provider|family|served and `requested_model` is the
    caller-facing alias/profile, so grouping here uses model_family: it maps 1:1
    to the `requirements.model_family` rank constraint.
    """
    try:
        limit = max(1, min(int(limit), 50))
    except (TypeError, ValueError):
        limit = 50
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller)
        sql = (
            "WITH base AS ("
            " -- Intentionally includes failed/error calls; unlike route_stats, this reflects actual traffic cost.\n"
            " SELECT COALESCE(NULLIF(model_family,''),'unknown') AS family_k,"
            " COALESCE(NULLIF(provider_id,''),'unknown') AS provider_k,"
            " tokens_in, tokens_out, cost_usd, latency_ms"
            f" FROM calls{where}"
            "), families AS ("
            " SELECT family_k, count(*) AS requests,"
            " COALESCE(sum(COALESCE(tokens_in,0)),0) AS tokens_in,"
            " COALESCE(sum(COALESCE(tokens_out,0)),0) AS tokens_out,"
            " round(COALESCE(sum(GREATEST(cost_usd,0)),0)::numeric,6)::float8 AS cost_usd,"
            " avg(latency_ms) AS latency_ms_avg"
            " FROM base GROUP BY family_k"
            "), ranked_families AS ("
            " SELECT family_k, requests, tokens_in, tokens_out, cost_usd,"
            " latency_ms_avg, count(*) OVER() AS groups_total,"
            " COALESCE(sum(requests) OVER(),0) AS requests_total,"
            " row_number() OVER (ORDER BY requests DESC, family_k ASC) AS rn"
            " FROM families"
            "), shown AS ("
            " SELECT * FROM ranked_families WHERE rn <= %s"
            "), providers AS ("
            " SELECT b.family_k, b.provider_k, count(*) AS requests,"
            " round(COALESCE(sum(GREATEST(b.cost_usd,0)),0)::numeric,6)::float8 AS cost_usd,"
            " avg(b.latency_ms) AS latency_ms_avg"
            " FROM base b JOIN shown s ON s.family_k = b.family_k"
            " GROUP BY b.family_k, b.provider_k"
            ")"
            " SELECT s.family_k, s.requests, s.tokens_in, s.tokens_out,"
            " s.cost_usd, s.latency_ms_avg, s.groups_total, s.requests_total,"
            " p.provider_k, p.requests, p.cost_usd, p.latency_ms_avg"
            " FROM shown s LEFT JOIN providers p ON p.family_k = s.family_k"
            " ORDER BY s.requests DESC, s.family_k ASC,"
            " p.requests DESC NULLS LAST, p.provider_k ASC"
        )
        groups: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        groups_total = 0
        requests_total = 0
        with _get_pool().connection() as conn:
            for row in conn.execute(sql, params + [limit]):
                family, requests, tin, tout, cost, lat, gtotal, rtotal, \
                    provider, prequests, pcost, plat = row
                groups_total = int(gtotal or 0)
                requests_total = int(rtotal or 0)
                family = str(family)
                if family not in groups:
                    groups[family] = {
                        "route": family,
                        "requests": int(requests or 0),
                        "tokens_in": int(tin or 0),
                        "tokens_out": int(tout or 0),
                        "actual_cost_usd": round(float(cost or 0.0), 6),
                        "actual_avg_ms": float(lat) if lat is not None else None,
                        "providers": {},
                        "provider_latency_ms": {},
                    }
                    order.append(family)
                if provider is not None:
                    pkey = str(provider)
                    groups[family]["providers"][pkey] = {
                        "requests": int(prequests or 0),
                        "cost_usd": round(float(pcost or 0.0), 6),
                    }
                    groups[family]["provider_latency_ms"][pkey] = (
                        float(plat) if plat is not None else None
                    )
        shown = [groups[name] for name in order]
        requests_covered = sum(int(g["requests"]) for g in shown)
        return {
            "groups_total": groups_total,
            "groups_shown": len(shown),
            "requests_total": requests_total,
            "requests_covered": requests_covered,
            "groups_truncated": max(0, groups_total - len(shown)),
            "requests_truncated": max(0, requests_total - requests_covered),
            "groups": shown,
        }
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store policy_backtest_groups failed: %s", exc)
        return {
            "groups_total": 0, "groups_shown": 0,
            "requests_total": 0, "requests_covered": 0,
            "groups_truncated": 0, "requests_truncated": 0,
            "groups": [],
        }


_ANALYTICS_LOCK_KEY = 0x616E616C_79746963
_ANALYTICS_STATE_NAME = "hourly-v2-cache"
SCOPED_USAGE_MAX_DAYS = 30
_SCOPED_USAGE_GROUP_LIMIT = 500


def scoped_usage_floor(now: int) -> int:
    retention_start = now - min(_RETENTION_DAYS, SCOPED_USAGE_MAX_DAYS) * 86400
    return (retention_start + 3599) // 3600 * 3600


def _rollup_scoped_usage(conn, start: int, end: int, now: int) -> None:
    floor = scoped_usage_floor(now)
    conn.execute("DELETE FROM scoped_usage_hours WHERE bucket_start < %s", [floor])
    conn.execute("DELETE FROM scoped_usage_coverage WHERE bucket_start < %s", [floor])
    start = max(start, floor)
    end = min(end, now // 3600 * 3600)
    if end <= start:
        return
    conn.execute("DELETE FROM scoped_usage_hours WHERE bucket_start >= %s AND bucket_start < %s",
                 [start, end])
    conn.execute(
        """
        INSERT INTO scoped_usage_hours
        SELECT caller, routing_summary->>'project_id', routing_summary->>'environment_id',
               (ts/3600)*3600, kind, label, count(*),
               count(*) FILTER (WHERE status >= 400 OR routing_summary @> '{"no_candidates":true}'),
               sum(GREATEST(cost_usd, 0))
        FROM calls
        CROSS JOIN LATERAL (
            VALUES ('provider', COALESCE(NULLIF(provider_id,''), 'unknown')),
                   ('route', CASE WHEN routing_summary @> '{"no_candidates":true}'
                                  THEN routing_summary->>'route' END)
        ) AS groups(kind, label)
        WHERE ts >= %s AND ts < %s AND caller <> '' AND label IS NOT NULL
          AND routing_summary->>'project_id' IS NOT NULL
          AND routing_summary->>'environment_id' IS NOT NULL
        GROUP BY 1,2,3,4,5,6
        """, [start, end])
    conn.execute(
        "INSERT INTO scoped_usage_coverage SELECT generate_series(%s::bigint, %s::bigint, 3600), %s"
        " ON CONFLICT(bucket_start) DO UPDATE SET updated_at=EXCLUDED.updated_at",
        [start, end - 3600, now])


def scoped_usage_report(caller: str, project_id: int, environment_id: int,
                        since_ts: int, until_ts: int) -> dict[str, Any]:
    with _get_pool().connection() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        _set_dashboard_statement_timeout(conn)
        covered, updated_at = conn.execute(
            "SELECT count(*), min(updated_at) FROM scoped_usage_coverage"
            " WHERE bucket_start >= %s AND bucket_start < %s", [since_ts, until_ts]).fetchone()
        rows = conn.execute(
            """
            WITH grouped AS (
                SELECT kind, label, sum(requests) AS requests, sum(errors) AS errors,
                       sum(cost_usd) AS cost_usd
                FROM scoped_usage_hours
                WHERE caller = %s AND project_id = %s AND environment_id = %s
                  AND bucket_start >= %s AND bucket_start < %s
                GROUP BY GROUPING SETS ((kind, label), (kind))
            )
            SELECT kind, label, requests, errors, round(cost_usd::numeric, 6)::float8
            FROM (
                (SELECT * FROM grouped WHERE kind = 'provider'
                 ORDER BY label NULLS FIRST LIMIT %s)
                UNION ALL
                (SELECT * FROM grouped WHERE kind = 'route' AND label IS NOT NULL
                 ORDER BY label LIMIT %s)
            ) AS limited
            ORDER BY kind, label NULLS FIRST
            """, [caller, str(project_id), str(environment_id), since_ts, until_ts,
                  _SCOPED_USAGE_GROUP_LIMIT + 2, _SCOPED_USAGE_GROUP_LIMIT + 1]).fetchall()
    totals = {"requests": 0, "errors": 0, "cost_usd": 0.0}
    providers, routes = [], []
    for kind, label, requests, errors, cost in rows:
        if kind == "route":
            routes.append({"route": label, "no_candidates": int(requests)})
        else:
            measures = {"requests": int(requests), "errors": int(errors), "cost_usd": cost}
            if label is None:
                totals = measures
            else:
                providers.append({"provider_id": label, **measures})
    return {
        **totals,
        "by_provider": providers[:_SCOPED_USAGE_GROUP_LIMIT],
        "no_candidates_by_route": routes[:_SCOPED_USAGE_GROUP_LIMIT],
        "providers_truncated": len(providers) > _SCOPED_USAGE_GROUP_LIMIT,
        "routes_truncated": len(routes) > _SCOPED_USAGE_GROUP_LIMIT,
        "covered_hours": covered,
        "oldest_refresh_ts": updated_at,
    }


def rollup_analytics(start_ts: int, end_ts: int) -> dict[str, Any]:
    """Idempotently replace hourly aggregates for [start_ts, end_ts)."""
    start = (int(start_ts) // 3600) * 3600
    end = ((int(end_ts) + 3599) // 3600) * 3600
    if end <= start:
        raise ValueError("analytics rollup end must be after start")
    with _get_pool().connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", [_ANALYTICS_LOCK_KEY])
        conn.execute("SELECT set_config('statement_timeout', %s, true)",
                     [os.getenv("ANALYTICS_ROLLUP_TIMEOUT_MS", "120000")])
        conn.execute("DELETE FROM analytics_hourly WHERE bucket_start >= %s AND bucket_start < %s",
                     [start, end])
        cur = conn.execute(
            "INSERT INTO analytics_hourly("
            " bucket_start,caller,key_prefix,provider_id,model_family,requested_model,served_model_id,status,"
            " requests,errors,tokens_in,tokens_out,tokens_total,tokens_cached,cost_usd,priced,last_seen)"
            " SELECT (ts/3600)*3600,"
            " COALESCE(NULLIF(caller,''),'unknown'),"
            " COALESCE(NULLIF(substr(consumer_sha,1,12),''),'unknown'),"
            " COALESCE(NULLIF(provider_id,''),'unknown'),"
            " COALESCE(NULLIF(model_family,''),NULLIF(requested_model,''),'unknown'),"
            " COALESCE(NULLIF(requested_model,''),'unknown'),"
            " COALESCE(NULLIF(served_model_id,''),'unknown'), COALESCE(status,0),"
            " count(*), count(*) FILTER(WHERE COALESCE(status,0)>=400),"
            " COALESCE(sum(COALESCE(tokens_in,0)),0),"
            " COALESCE(sum(COALESCE(tokens_out,0)),0),"
            " COALESCE(sum(CASE WHEN COALESCE(tokens_total,0)<>0 THEN tokens_total"
            " ELSE COALESCE(tokens_in,0)+COALESCE(tokens_out,0) END),0),"
            " COALESCE(sum(COALESCE(tokens_cached,0)),0),"
            " COALESCE(sum(GREATEST(cost_usd,0)),0)::float8, count(cost_usd), max(ts)"
            " FROM calls WHERE ts >= %s AND ts < %s"
            " GROUP BY 1,2,3,4,5,6,7,8",
            [start, end])
        rows = cur.rowcount
        now = int(time.time())
        _rollup_scoped_usage(conn, start, end, now)
        conn.execute(
            "INSERT INTO analytics_rollup_state(name,covered_from,covered_until,updated_at)"
            " VALUES(%s,%s,%s,%s) ON CONFLICT(name) DO UPDATE SET"
            " covered_from=LEAST(analytics_rollup_state.covered_from,EXCLUDED.covered_from),"
            " covered_until=GREATEST(analytics_rollup_state.covered_until,EXCLUDED.covered_until),"
            " updated_at=EXCLUDED.updated_at", [_ANALYTICS_STATE_NAME, start, end, now])
    return {"start": start, "end": end, "rows": int(rows or 0), "updated_at": now}


def analytics_rollup_state() -> dict[str, Any]:
    try:
        with _get_pool().connection() as conn:
            row = conn.execute(
                "SELECT covered_from,covered_until,updated_at FROM analytics_rollup_state"
                " WHERE name=%s", [_ANALYTICS_STATE_NAME]).fetchone()
        return {"covered_from": row[0], "covered_until": row[1],
                "updated_at": row[2]} if row else {}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store analytics_rollup_state failed: %s", exc)
        return {}


def analytics_aggregate(since_ts: int, caller: str | None = None,
                        provider: str | None = None,
                        model_family: str | None = None,
                        consumer_sha: str | None = None) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Dashboard-shaped counters from hourly rollups, never from raw calls."""
    out = _empty_usage_aggregate()
    try:
        clauses = ["bucket_start >= %s"]
        params: list[Any] = [(int(since_ts) // 3600) * 3600]
        for column, value in (("caller", caller), ("provider_id", provider),
                              ("model_family", model_family)):
            if value:
                clauses.append(f"{column} = %s")
                params.append(value)
        if consumer_sha:
            clauses.append("key_prefix = %s")
            params.append(str(consumer_sha)[:12])
        where = " WHERE " + " AND ".join(clauses)
        measures = (" COALESCE(sum(requests),0), COALESCE(sum(errors),0),"
                    " COALESCE(sum(tokens_in),0), COALESCE(sum(tokens_out),0),"
                    " COALESCE(sum(tokens_total),0), COALESCE(sum(tokens_cached),0),"
                    " round(COALESCE(sum(cost_usd),0)::numeric,6)::float8,"
                    " COALESCE(sum(priced),0), max(last_seen)")
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            total = conn.execute("SELECT" + measures + " FROM analytics_hourly" + where,
                                 params).fetchone()
            out["totals"] = _agg_counter(total)
            for bucket, column in (("by_caller", "caller"), ("by_provider", "provider_id"),
                                   ("by_model_family", "model_family"),
                                   ("by_route", "requested_model"),
                                   ("by_served_model", "served_model_id")):
                for row in conn.execute("SELECT " + column + "," + measures +
                                        " FROM analytics_hourly" + where + " GROUP BY " + column,
                                        params):
                    out[bucket][str(row[0])] = _agg_counter(row[1:])
            for status, count in conn.execute(
                    "SELECT status,sum(requests) FROM analytics_hourly" + where +
                    " GROUP BY status", params):
                out["by_status"][str(status)] = int(count)
            for day, *counter in conn.execute(
                    "SELECT to_char(to_timestamp(bucket_start) AT TIME ZONE 'UTC','YYYY-MM-DD')," +
                    measures + " FROM analytics_hourly" + where + " GROUP BY 1", params):
                out["by_day"][str(day)] = _agg_counter(tuple(counter))
            state_row = conn.execute(
                "SELECT covered_from,covered_until,updated_at FROM analytics_rollup_state"
                " WHERE name=%s", [_ANALYTICS_STATE_NAME]).fetchone()
        state = {"covered_from": state_row[0], "covered_until": state_row[1],
                 "updated_at": state_row[2]} if state_row else {}
        return out, state, True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store analytics_aggregate failed: %s", exc)
        return out, {}, False


def consumer_spend_usd(caller: str) -> tuple[float, bool]:
    """Authoritative persisted spend for budget admission. Fail closed."""
    try:
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            row = conn.execute(
                "SELECT spent_usd FROM consumer_budget_usage WHERE consumer = %s",
                [caller]).fetchone()
            return round(float(row[0] if row else 0.0), 6), True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store consumer_spend_usd failed: %s", exc)
        return 0.0, False


def usage_count(since_ts: "int | None" = None) -> int:
    """Row count in the window (the dashboard's history_events_all). Fail-soft -> 0."""
    try:
        where, params = _usage_where(since_ts=since_ts)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            return int(conn.execute(
                f"SELECT count(*) FROM calls{where}", params).fetchone()[0])
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_count failed: %s", exc)
        return 0


def usage_provider_stats(since_ts: "int | None" = None) -> dict[str, dict[str, Any]]:
    """Per-provider usage counters + the latest event's fields in the window (the
    provider-credentials panel): {provider: counter + last_ts/last_status/
    last_route/last_model_family}. Tie order for "latest" (ts DESC, id DESC)
    matches the old ascending fold's `ts >= best` (last writer wins).
    Fail-soft -> {}."""
    try:
        where, params = _usage_where(since_ts=since_ts)
        out: dict[str, dict[str, Any]] = {}
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            cur = conn.execute(
                "SELECT provider_k," + _AGG_MEASURES +
                f" FROM ({_AGG_INNER}{where}) c GROUP BY provider_k", params)
            for row in cur.fetchall():
                out[str(row[0])] = _agg_counter(row[1:])
            cur = conn.execute(
                "SELECT DISTINCT ON (provider_k) provider_k, ts, status,"
                " requested_model, model_family"
                f" FROM ({_AGG_INNER}{where}) c"
                " ORDER BY provider_k, ts DESC, id DESC", params)
            for provider_k, ts, status, route, family in cur.fetchall():
                item = out.setdefault(str(provider_k), _agg_counter((0,) * 8 + (None,)))
                item.update({"last_ts": ts, "last_status": status,
                             "last_route": route, "last_model_family": family})
        return out
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_provider_stats failed: %s", exc)
        return {}


def usage_connections(since_ts: "int | None" = None,
                      caller: "str | None" = None) -> list[dict[str, Any]]:
    """Per (caller, key prefix) usage rollup in the window (the Connections
    panel): requests/errors/first_seen/last_seen plus the latest event's
    status/route/provider. Fail-soft -> []."""
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller)
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            cur = conn.execute(
                "SELECT caller_k, prefix_k, count(*),"
                " count(*) FILTER (WHERE COALESCE(status,0) >= 400),"
                " min(ts), max(ts)"
                f" FROM ({_AGG_INNER}{where}) c GROUP BY caller_k, prefix_k",
                params)
            for caller_k, prefix_k, requests, errors, first_seen, last_seen in cur.fetchall():
                grouped[(str(caller_k), str(prefix_k))] = {
                    "caller": str(caller_k), "prefix": str(prefix_k),
                    "requests": int(requests), "errors": int(errors),
                    "first_seen": int(first_seen), "last_seen": int(last_seen),
                    "last_status": None, "last_route": None, "last_provider": None}
            cur = conn.execute(
                "SELECT DISTINCT ON (caller_k, prefix_k) caller_k, prefix_k,"
                " status, requested_model, provider_id"
                f" FROM ({_AGG_INNER}{where}) c"
                " ORDER BY caller_k, prefix_k, ts DESC, id DESC", params)
            for caller_k, prefix_k, status, route, prov in cur.fetchall():
                item = grouped.get((str(caller_k), str(prefix_k)))
                if item is not None:
                    item.update({"last_status": status, "last_route": route,
                                 "last_provider": prov})
        return list(grouped.values())
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_connections failed: %s", exc)
        return []


def usage_event_ids_present(ids: list[str],
                            since_ts: "int | None" = None) -> "set[str]":
    """Which of these usage_event_ids have already landed in `calls` — lets the
    dashboard fold in ONLY the not-yet-persisted runtime events instead of
    deduping the whole window in Python. `since_ts` (the oldest candidate's ts)
    keeps the probe on idx_calls_ts. Fail-soft -> set() (worst case a just-landed
    event is counted from the runtime feed too, exactly the pre-SQL behavior for
    id-less rows)."""
    if not ids:
        return set()
    try:
        where, params = _usage_where(since_ts=since_ts)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                f"SELECT usage_event_id FROM calls{where}"
                " AND usage_event_id = ANY(%s)", params + [list(ids)])
            return {str(r[0]) for r in cur.fetchall()}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store usage_event_ids_present failed: %s", exc)
        return set()


def backfill_call_costs(prices: "dict[tuple[str, str], dict[str, float]]",
                        batch_size: int = 1000) -> int:
    """One-time (idempotent) cost stamping: price every `calls` row with
    cost_usd IS NULL from the list-price table, exactly as the read-time
    fallback (auth_proxy._cost_for_event) did on every dashboard load — after
    this, SUM(cost_usd) is authoritative and the read path never re-prices.
    Rows with no price entry stay NULL (they summed as 0 before and still do).
    cost_basis follows the existing convention: 'computed' = derived from the
    list price (only set where it was NULL). Batched keyset loop; safe to run
    at every startup. Returns the number of rows stamped."""
    stamped = 0
    last_id = 0
    try:
        while True:
            with _get_pool().connection() as conn:
                rows = conn.execute(
                    "SELECT id, provider_id, model_family, tokens_in, tokens_out"
                    " FROM calls WHERE cost_usd IS NULL AND id > %s"
                    " AND NOT (COALESCE(routing_summary, '{}'::jsonb) ? 'automatic')"
                    " AND cost_basis IS DISTINCT FROM 'unknown_total'"
                    # A control plane already debited these at the cost they settled at.
                    " AND NOT (COALESCE(usage_cost_details, '{}'::jsonb) ? 'ledger_settled')"
                    " ORDER BY id LIMIT %s", (last_id, int(batch_size))).fetchall()
                if not rows:
                    return stamped
                updates = []
                for id_, prov, fam, tin, tout in rows:
                    price = prices.get((str(fam or ""), str(prov or "")))
                    if not price:
                        continue
                    cost = round((int(tin or 0) / 1_000_000.0) * price["input"]
                                 + (int(tout or 0) / 1_000_000.0) * price["output"], 6)
                    updates.append((max(0.0, cost), id_))
                if updates:
                    conn.cursor().executemany(
                        "UPDATE calls SET cost_usd = %s,"
                        " cost_basis = COALESCE(cost_basis, 'computed')"
                        " WHERE id = %s AND cost_usd IS NULL", updates)
                stamped += len(updates)
                last_id = rows[-1][0]
    except Exception as exc:  # noqa: BLE001 — telemetry backfill must never break startup
        _log.warning("host_store backfill_call_costs failed: %s", exc)
        return stamped


def insert_login(row: dict[str, Any]) -> None:
    """Append one dashboard login audit record. Fail-soft (audit, never blocks)."""
    try:
        with _get_pool().connection() as conn:
            conn.execute("INSERT INTO login_history (ts, record) VALUES (%s,%s)",
                         (int(row.get("ts") or time.time()), json.dumps(row)))
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store insert_login failed: %s", exc)


def recent_logins(limit: int = 100) -> list[dict[str, Any]]:
    """The most recent dashboard login records, newest first. Fail-soft -> []."""
    try:
        with _get_pool().connection() as conn:
            cur = conn.execute(
                "SELECT record FROM login_history ORDER BY ts DESC, id DESC LIMIT %s",
                (int(limit),))
            out = []
            for (rec,) in cur.fetchall():
                try:
                    out.append(json.loads(rec))
                except (TypeError, ValueError):
                    continue
            return out
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store recent_logins failed: %s", exc)
        return []


# ---- peer_offers (antseed marketplace book; written by the sidecar) ------------

# Columns surfaced to the reader, in the row shape sources/antseed expects. The
# window/housekeeping columns (observed_at/first_seen/fetched_at) stay internal.
_PEER_OFFER_FIELDS = ("peer_id", "service", "price_in", "price_out",
                      "price_cached_in", "max_concurrency", "reputation",
                      "last_seen", "last_reached_at", "protocols", "seller_stake_ants",
                      "seller_stake_observed_at")


VERDICT_MAX_AGE_MS = 24 * 3600 * 1000
VERDICT_MAX_ROWS = 20_000


def seller_verdicts(max_age_ms: int = VERDICT_MAX_AGE_MS) -> "dict[str, Any] | None":
    """The published verdicts the router may use: {"verdicts": {(peer, service):
    {verdict, valid_until_epoch, read_at}} (verdict SAME, DIFF or UNDETERMINED) of
    those read within `max_age_ms`, at most VERDICT_MAX_ROWS, "epoch": the latest
    chain epoch observed, or None}. None when the store could not be read, which is
    not the same as an empty read: the caller keeps what it has. Not for a request
    path: the source reads it in its refresh and keeps the result."""
    try:
        cutoff = int(time.time() * 1000) - max(0, max_age_ms)
        with _get_pool().connection() as conn:
            rows = conn.execute(
                "SELECT peer_id, service, verdict, valid_until_epoch, read_at FROM seller_verdicts"
                " WHERE verdict <> 'NONE' AND read_at >= %s LIMIT %s", (cutoff, VERDICT_MAX_ROWS)).fetchall()
            epoch = conn.execute("SELECT epoch FROM seller_verdict_epoch").fetchone()
        return {"verdicts": {(peer, service): {"verdict": verdict, "valid_until_epoch": valid_until,
                                               "read_at": read_at}
                             for peer, service, verdict, valid_until, read_at in rows},
                "epoch": epoch[0] if epoch else None}
    except Exception as exc:  # noqa: BLE001 — verdicts are best-effort
        _log.warning("host_store seller_verdicts failed: %s", exc)
        return None


def seller_verdict_reads() -> dict[str, int]:
    """{peer: ms} when each seller was last read from the chain, for the dashboard only."""
    try:
        with _get_pool().connection() as conn:
            return dict(conn.execute("SELECT peer_id, read_at FROM seller_verdict_reads LIMIT %s",
                                     (VERDICT_MAX_ROWS,)).fetchall())
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store seller_verdict_reads failed: %s", exc)
        return {}


def peer_offers(window_ms: int = 900_000) -> list[dict[str, Any]]:
    """The antseed market book: one raw row per (peer, service) observed within
    the last `window_ms` of OUR browsing (the sliding window, as a read-time
    filter on observed_at). Fail-soft: returns [] on any store error, so a flaky
    DB degrades to "no antseed candidates" exactly as a missing dump did."""
    try:
        cutoff = int(time.time() * 1000) - max(0, window_ms)
        cols = ", ".join(_PEER_OFFER_FIELDS)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                f"SELECT {cols} FROM peer_offers WHERE observed_at >= %s", (cutoff,))
            return [dict(zip(_PEER_OFFER_FIELDS, r)) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001 — market read is best-effort
        _log.warning("host_store peer_offers failed: %s", exc)
        return []


# ---- buyer_status (antseed buyer escrow/pin/wallet; written by the sidecar) ----

# `fetched_at` (epoch MS, the sidecar's write stamp) is surfaced deliberately:
# every funding gate downstream — the offer tourniquet, the envelope's `credits`
# clause and the wallet keeper — decides from this row, and a row with no
# readable age cannot be distinguished from a current one. A dead sidecar plus a
# drained escrow is exactly the state where a stale row reads "funded" and every
# gate fails OPEN together. Consumers bound the age themselves (the keeper fails
# closed on it; see sources/antseed.STALE_AFTER_S for the shared bound).
_BUYER_STATUS_FIELDS = ("pid", "pinned_peer_id", "deposits_available",
                        "deposits_reserved", "wallet_address", "connection_state",
                        "fetched_at")


def buyer_status(pid: str) -> "dict[str, Any] | None":
    """The antseed buyer's latest status row (session pin + escrow + wallet) for
    `pid`, or None when absent / on a store error (degraded: no pin, no balance),
    exactly as a missing status file was. Fail-soft.

    Carries `fetched_at` (epoch MS) so callers can bound its age — the row is
    written every 60s by the sidecar, and a row that stopped being written is not
    evidence of anything."""
    try:
        cols = ", ".join(_BUYER_STATUS_FIELDS)
        with _get_pool().connection() as conn:
            cur = conn.execute(
                f"SELECT {cols} FROM buyer_status WHERE pid = %s", (pid,))
            row = cur.fetchone()
            return dict(zip(_BUYER_STATUS_FIELDS, row)) if row else None
    except Exception as exc:  # noqa: BLE001 — status read is best-effort
        _log.warning("host_store buyer_status failed: %s", exc)
        return None


# ---- seller_bills / seller_calls (what antseed sellers charge; see seller_bills.py) ----

def seller_bill(peer_id: str, request_id: str) -> tuple[int | None, bool]:
    """The seller's bill for a call in micro-USDC, and whether one is worth waiting
    for: not when the seller's last 5 calls have none, also because of a sidecar
    that does not record them. Bills for calls under 10 s old may be on their way."""
    with _get_pool().connection(timeout=0.3) as conn:
        conn.execute("SET LOCAL statement_timeout = '300ms'")
        return conn.execute(
            "SELECT (SELECT amount_micro_usdc FROM seller_bills WHERE peer_id = %(peer)s AND request_id = %(id)s),"
            " count(*) < 5 OR count(b.request_id) > 0"
            " FROM (SELECT peer_id, request_id FROM seller_calls"
            "       WHERE peer_id = %(peer)s AND ts < %(before)s ORDER BY ts DESC, request_id LIMIT 5) c"
            " LEFT JOIN seller_bills b USING (peer_id, request_id)",
            {"peer": peer_id, "id": request_id, "before": int(time.time()) - 10}).fetchone()


def record_seller_call_async(peer_id: str, request_id: str, advertised_usd: Decimal) -> None:
    ts = int(time.time())

    def record():
        with _get_pool().connection() as conn:
            conn.execute("INSERT INTO seller_calls (peer_id, request_id, advertised_usd, ts)"
                         " VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                         (peer_id, request_id, advertised_usd, ts))
    _enqueue(record)


# The buyer signs up to this much per channel before it knows what it pays for.
_SELLER_ADVANCE_MICRO_USDC = 300_000
_SELLER_HISTORY_MAX_AGE_MS = 3 * 86400 * 1000

_SELLER_PRICE_RATIOS_SQL = """
WITH calls AS (
    SELECT c.peer_id,
           sum(c.advertised_usd) AS advertised,
           sum(LEAST(GREATEST(b.amount_micro_usdc / 1e6, c.advertised_usd), c.advertised_usd * %(tolerance)s)) AS billed,
           sum(c.advertised_usd) FILTER (WHERE b.request_id IS NOT NULL) AS advertised_of_billed,
           sum(b.amount_micro_usdc) >= %(min_billed)s AS enough_bills
      FROM seller_calls c LEFT JOIN seller_bills b USING (peer_id, request_id)
     WHERE c.ts >= %(since_s)s AND c.advertised_usd > 0
     GROUP BY c.peer_id
), other_bills AS (
    SELECT b.peer_id, sum(LEAST(b.amount_micro_usdc, %(advance)s)) / 1e6 AS usd
      FROM seller_bills b LEFT JOIN seller_calls c USING (peer_id, request_id)
     WHERE b.billed_at >= %(since_s)s * 1000::bigint AND c.request_id IS NULL
     GROUP BY b.peer_id
), channels AS (
    SELECT peer_id, max(signed_micro_usdc) FILTER (WHERE utc_day >= %(since)s) - CASE
               WHEN min(opened_at) >= GREATEST(%(since_s)s, (SELECT min(ts) FROM seller_calls)) * 1000::bigint THEN 0
               ELSE COALESCE(max(signed_micro_usdc) FILTER (WHERE utc_day < %(since)s), min(signed_micro_usdc))
           END AS signed
      FROM seller_channels GROUP BY peer_id, channel_id
), signed AS (
    SELECT peer_id, sum(GREATEST(signed - %(advance)s, 0)) / 1e6 AS usd FROM channels GROUP BY peer_id
), known AS (
    SELECT peer_id, billed, advertised_of_billed, enough_bills, signed.usd AS signed,
           advertised + COALESCE(other_bills.usd, 0) AS explained
      FROM calls LEFT JOIN signed USING (peer_id) LEFT JOIN other_bills USING (peer_id)
), own AS (
    SELECT peer_id, GREATEST(
               CASE WHEN enough_bills THEN billed / advertised_of_billed END,
               CASE WHEN signed > explained THEN LEAST(signed / explained, %(tolerance)s) END) AS ratio
      FROM known
)
SELECT peer_id, COALESCE(own.ratio, history.ratio)
  FROM own FULL JOIN (SELECT peer_id, ratio FROM seller_history WHERE updated_at >= %(history_since)s) history
       USING (peer_id)
 WHERE COALESCE(own.ratio, history.ratio) IS NOT NULL
"""


def seller_price_ratios(tolerance: Decimal, window_days: int = 7,
                        min_billed_micro_usdc: int = 10_000) -> "dict[str, float] | None":
    """{peer_id: charged / advertised}, or None on a store error. The higher of 2
    measurements over the window:
    - its bills, each bounded like seller_bills.charge so that low bills cannot hide
      high ones. Rounding to 1 micro-USDC distorts small bills, so they need a minimum
    - the total signed over to it, when that exceeds the advertised price of its calls
      plus its other bills, for failed calls and the like, by more than the advance:
      it also covers money that no bill names
    Without either, what the seller charged other buyers (seller_history)."""
    now = time.time()
    since = datetime.fromtimestamp(now, timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0) - timedelta(days=window_days)
    try:
        with _get_pool().connection(timeout=0.3) as conn:
            conn.execute("SET LOCAL statement_timeout = '500ms'")
            return {peer: float(ratio) for peer, ratio in conn.execute(_SELLER_PRICE_RATIOS_SQL, {
                "tolerance": tolerance, "min_billed": min_billed_micro_usdc,
                "advance": _SELLER_ADVANCE_MICRO_USDC,
                "since": since.date(), "since_s": int(since.timestamp()),
                "history_since": int(now * 1000) - _SELLER_HISTORY_MAX_AGE_MS}).fetchall()}
    except Exception as exc:  # noqa: BLE001 — measurement read is best-effort
        _log.warning("host_store seller_price_ratios failed: %s", exc)
        return None


# Signed totals lag spend by a sidecar poll, so one advance of headroom is not enough.
_CHANNEL_MIN_HEADROOM_MICRO_USDC = 2 * _SELLER_ADVANCE_MICRO_USDC

# Headroom is the channel's own reserve less what is signed. A row without its owner,
# reserve or deadline (written by an older sidecar) is not trusted.
_FUNDED_CHANNEL_PEERS_SQL = """
SELECT buyer_pid, peer_id, reserve_micro_usdc - signed_micro_usdc, deadline_at FROM (
    SELECT DISTINCT ON (buyer_pid, peer_id) buyer_pid, peer_id, signed_micro_usdc, reserve_micro_usdc,
           status, updated_at, polled_at, deadline_at FROM (
        SELECT DISTINCT ON (channel_id) channel_id, buyer_pid, peer_id, signed_micro_usdc,
               reserve_micro_usdc, status, updated_at, opened_at, polled_at, deadline_at
          FROM seller_channels WHERE buyer_pid = ANY(%(pids)s::text[])
         ORDER BY channel_id, updated_at DESC, utc_day DESC
    ) latest
     ORDER BY buyer_pid, peer_id, opened_at DESC NULLS LAST, updated_at DESC
) newest
 WHERE status = 'active' AND updated_at >= %(since)s AND polled_at >= %(polled_since)s
   AND deadline_at > %(now)s AND reserve_micro_usdc > 0
   AND reserve_micro_usdc - signed_micro_usdc >= %(headroom)s
"""


def funded_channels(idle_ms: int, polled_ms: int,
                    buyer_pids: "list[str]") -> "dict[str, dict[str, tuple[int, int]]] | None":
    """{buyer_pid: {peer_id: (micro-USDC left, deadline in epoch ms)}} for the sellers
    whose newest payment channel of that buyer proxy, the one it pays through, is
    active, has not passed its deadline, changed within `idle_ms`, was written by the
    sidecar within `polled_ms` and still covers two request advances of its reserve.
    One query for all the proxies; None on a store error. Each channel counts by its
    newest row."""
    now_ms = int(time.time() * 1000)
    out: "dict[str, dict[str, tuple[int, int]]]" = {pid: {} for pid in buyer_pids}
    try:
        with _get_pool().connection(timeout=0.3) as conn:
            conn.execute("SET LOCAL statement_timeout = '500ms'")
            for pid, peer, left, deadline in conn.execute(_FUNDED_CHANNEL_PEERS_SQL, {
                    "pids": list(buyer_pids), "headroom": _CHANNEL_MIN_HEADROOM_MICRO_USDC, "now": now_ms,
                    "since": now_ms - idle_ms, "polled_since": now_ms - polled_ms}).fetchall():
                out[pid][peer] = (int(left), int(deadline))
        return out
    except Exception as exc:  # noqa: BLE001 — a failed read offers no channel
        _log.warning("host_store funded_channels failed: %s", exc)
        return None


# ---- wallet_ops (the wallet keeper's audit trail + rate-cap ledger; DURABLE) ---
# Unlike the ledger these writes are NOT best-effort: the keeper moves real USDC,
# so a write failure must STOP it (`wallet_op_begin` returning None means "do not
# fire"). Reads are fail-soft in the SAFE direction — a read failure looks like
# "already spent / already halted", never like "free to spend".

# Outcomes that count as money having left the wallet for cap + cooldown purposes.
# `pending` and `unknown` count too: a keeper that died mid-deposit — or one whose
# HTTP call to the sidecar timed out, reset, or came back 502 from a killed CLI —
# must ASSUME the transaction landed rather than re-fire on top of it. The one
# outcome that is NOT here is `failed`, and it is reserved for responses that PROVE
# no transaction could have reached Base mainnet: nothing was sent at all (no
# control URL, a 400 from the amount validator), or the sidecar ran the buyer CLI
# and classified its failure as provably pre-RPC (antseed/broadcast.js — a process
# that never spawned, a module graph that would not load). Anything the sidecar
# cannot place before the first RPC call is `unknown`, which notably includes
# every failure once the CLI's on-chain step has started.
# See wallet_keeper._control_post and antseed/broadcast.js.
WALLET_OP_SPENT_OUTCOMES = ("pending", "fired", "effective", "ineffective", "unknown")
# Outcomes of a deposit whose effect on `deposits_available` has been measured.
WALLET_OP_SETTLED_OUTCOMES = ("effective", "ineffective")
# Outcomes that will never change again — the row is closed out. `pending`/`fired`
# are still in flight and `halted` is not an op at all (see wallet_halt).
WALLET_OP_TERMINAL_OUTCOMES = ("effective", "ineffective", "ok", "failed", "unknown")
# Terminal outcomes that mean the op did NOT demonstrably work. The money-pump
# breaker scores `ineffective` (measured); the error breaker scores the other two
# (unmeasurable), which is why they are counted separately by the keeper.
WALLET_OP_ERROR_OUTCOMES = ("failed", "unknown")

_WALLET_OP_FIELDS = ("id", "ts", "pid", "op", "amount_usdc", "reason",
                     "pre_available", "post_available", "pre_reserved",
                     "post_reserved", "outcome", "detail", "updated_at",
                     "amount_micro_usdc", "pre_available_micro_usdc", "pre_reserved_micro_usdc")


def wallet_op_begin(pid: str, op: str, amount_usdc: "Decimal | None" = None,
                    reason: "str | None" = None,
                    pre_available: "float | None" = None,
                    pre_reserved: "float | None" = None) -> "int | None":
    """Record the INTENT to run a wallet op and return its row id. Call this
    BEFORE firing the transaction. Returns None when the row could NOT be
    persisted — the caller must then abort: an unlogged on-chain spend is worse
    than a missed top-up (no audit trail, no cap accounting, no reconciliation).

    `pre_reserved` is recorded alongside `pre_available` so the effect check can
    net out the escrow ratchet (a deposit that lands and is immediately reserved
    by an opening channel raised the escrow, just not the spendable half)."""
    try:
        now = int(time.time())
        with _get_pool().connection() as conn:
            row = conn.execute(
                "INSERT INTO wallet_ops (ts, pid, op, amount_usdc, reason,"
                " pre_available, pre_reserved, outcome, updated_at,"
                " amount_micro_usdc, pre_available_micro_usdc, pre_reserved_micro_usdc)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,'pending',%s,%s,%s,%s) RETURNING id",
                (now, pid, op,
                 float(amount_usdc) if amount_usdc is not None else None,
                 reason,
                 float(pre_available) if pre_available is not None else None,
                 float(pre_reserved) if pre_reserved is not None else None,
                 now, *(micro_usdc(v) if v is not None else None
                        for v in (amount_usdc, pre_available, pre_reserved)))).fetchone()
            return int(row[0]) if row else None
    except Exception as exc:  # noqa: BLE001 — surfaced to the caller as "do not fire"
        _log.warning("host_store wallet_op_begin failed: %s", exc)
        return None


def wallet_op_finish(op_id: int, outcome: str,
                     post_available: "float | None" = None,
                     detail: "str | None" = None,
                     post_reserved: "float | None" = None) -> bool:
    """Close out an intent row with its observed outcome. False on a persistence
    failure so the caller can log it; the row then stays `pending` and startup
    reconciliation treats it conservatively (as spent)."""
    try:
        with _get_pool().connection() as conn:
            conn.execute(
                "UPDATE wallet_ops SET outcome=%s, post_available=%s,"
                " post_reserved=%s, detail=%s, updated_at=%s WHERE id=%s",
                (outcome,
                 float(post_available) if post_available is not None else None,
                 float(post_reserved) if post_reserved is not None else None,
                 str(detail)[:2000] if detail is not None else None,
                 int(time.time()), int(op_id)))
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_op_finish failed: %s", exc)
        return False


def wallet_ops_recent(pid: "str | None" = None, limit: int = 50) -> list[dict[str, Any]]:
    """The newest wallet ops (audit feed for the dashboard). Fail-soft -> []."""
    try:
        cols = ", ".join(_WALLET_OP_FIELDS)
        with _get_pool().connection() as conn:
            if pid is None:
                cur = conn.execute(
                    f"SELECT {cols} FROM wallet_ops ORDER BY id DESC LIMIT %s",
                    (max(1, min(int(limit), 1000)),))
            else:
                cur = conn.execute(
                    f"SELECT {cols} FROM wallet_ops WHERE pid=%s"
                    " ORDER BY id DESC LIMIT %s",
                    (pid, max(1, min(int(limit), 1000))))
            return [dict(zip(_WALLET_OP_FIELDS, r)) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_ops_recent failed: %s", exc)
        return []


def wallet_ops_open(pid: str, op: "str | None" = None) -> list[dict[str, Any]]:
    """Ops still awaiting an outcome (`pending`, or `fired` awaiting the effect
    check). The startup reconciliation and the money-pump breaker both read this.
    Fail-soft -> []."""
    try:
        cols = ", ".join(_WALLET_OP_FIELDS)
        sql = (f"SELECT {cols} FROM wallet_ops WHERE pid=%s"
               " AND outcome IN ('pending','fired')")
        params: list[Any] = [pid]
        if op is not None:
            sql += " AND op=%s"
            params.append(op)
        with _get_pool().connection() as conn:
            cur = conn.execute(sql + " ORDER BY id", params)
            return [dict(zip(_WALLET_OP_FIELDS, r)) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_ops_open failed: %s", exc)
        return []


def wallet_op_spend_since(pid: str, op: str, since_ts: int) -> dict[str, Any]:
    """{spent_micro_usdc, spent_usdc, last_ts, count} over the ops of this kind since `since_ts`
    that COUNT as spent — the daily-cap and cooldown ledger. Fail-soft in the SAFE
    direction: a store error reports the cap as fully consumed and the cooldown as
    just started, so a broken read can never authorize a spend."""
    now = int(time.time())
    try:
        placeholders = ",".join(["%s"] * len(WALLET_OP_SPENT_OUTCOMES))
        with _get_pool().connection() as conn:
            row = conn.execute(
                # Legacy rows predate the integer column. Convert each to the
                # nearest micro (ties away from zero) before summing.
                "SELECT coalesce(sum(coalesce(amount_micro_usdc,"
                " round(amount_usdc::numeric * 1000000))),0), max(ts), count(*)"
                " FROM wallet_ops WHERE pid=%s AND op=%s AND ts >= %s"
                f" AND outcome IN ({placeholders})",
                (pid, op, int(since_ts), *WALLET_OP_SPENT_OUTCOMES)).fetchone()
        return {"spent_micro_usdc": int(row[0]), "spent_usdc": usdc(int(row[0])),
                "last_ts": int(row[1]) if row[1] is not None else None,
                "count": int(row[2] or 0)}
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_op_spend_since failed: %s", exc)
        return {"spent_micro_usdc": None, "spent_usdc": Decimal("Infinity"), "last_ts": now, "count": -1,
                "unreadable": True}


def wallet_ops_settled(pid: str, op: str, limit: int = 2) -> list[dict[str, Any]]:
    """The newest ops of this kind whose EFFECT has been measured, newest first —
    the money-pump breaker's input. Fail-soft -> []."""
    try:
        cols = ", ".join(_WALLET_OP_FIELDS)
        placeholders = ",".join(["%s"] * len(WALLET_OP_SETTLED_OUTCOMES))
        with _get_pool().connection() as conn:
            cur = conn.execute(
                f"SELECT {cols} FROM wallet_ops WHERE pid=%s AND op=%s"
                f" AND outcome IN ({placeholders}) ORDER BY id DESC LIMIT %s",
                (pid, op, *WALLET_OP_SETTLED_OUTCOMES, max(1, min(int(limit), 100))))
            return [dict(zip(_WALLET_OP_FIELDS, r)) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_ops_settled failed: %s", exc)
        return []


def wallet_ops_terminal(pid: str, op: str, limit: int = 5) -> list[dict[str, Any]]:
    """The newest CLOSED-OUT ops of this kind, newest first — the input to the
    keeper's consecutive-error breaker.

    Wider than `wallet_ops_settled`: it includes the outcomes whose effect could
    never be measured (`failed`, `unknown`). Those are exactly the ones that used
    to escape every guardrail — a deposit that errors is invisible to the
    money-pump breaker, so a permanently failing top-up re-fired every cycle
    forever. Fail-soft -> [], which the keeper reads as "no strikes on record"
    and pairs with the fail-closed cap/cooldown readers above."""
    try:
        cols = ", ".join(_WALLET_OP_FIELDS)
        placeholders = ",".join(["%s"] * len(WALLET_OP_TERMINAL_OUTCOMES))
        with _get_pool().connection() as conn:
            cur = conn.execute(
                f"SELECT {cols} FROM wallet_ops WHERE pid=%s AND op=%s"
                f" AND outcome IN ({placeholders}) ORDER BY id DESC LIMIT %s",
                (pid, op, *WALLET_OP_TERMINAL_OUTCOMES,
                 max(1, min(int(limit), 100))))
            return [dict(zip(_WALLET_OP_FIELDS, r)) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_ops_terminal failed: %s", exc)
        return []


def wallet_ops_last_ts(pid: str, ops: "tuple[str, ...]") -> "int | None":
    """When any of these op kinds last FIRED, or None if none ever has — the
    reclaim cooldown's ledger (so a pod restart cannot reset it).

    Separate from `wallet_op_spend_since`, which filters to the outcomes that
    count as USDC leaving the WALLET. A reclaim moves money between the escrow
    and its channels, settles as `ok`, and is therefore invisible to that filter
    — it needs "did this fire at all", not "did this spend".

    Fail-soft in the SAFE direction: a store error reports NOW, i.e. the cooldown
    has only just started, so a broken read can never authorize a transaction."""
    now = int(time.time())
    try:
        placeholders = ",".join(["%s"] * len(ops))
        with _get_pool().connection() as conn:
            row = conn.execute(
                f"SELECT max(ts) FROM wallet_ops WHERE pid=%s AND op IN ({placeholders})"
                " AND outcome <> 'halted'", (pid, *ops)).fetchone()
        return int(row[0]) if row and row[0] is not None else None
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_ops_last_ts failed: %s", exc)
        return now


def wallet_halt(pid: str, kind: str, reason: str) -> bool:
    """Persist a HARD halt for one class of keeper action (e.g. `topup`). Durable
    and deliberately sticky: only an operator clears it (`wallet_clear_halt`).

    Returns True only when the halt is PERSISTED. The de-duplication is done in
    the same statement rather than by calling `wallet_halted` first: that reader
    fails soft to True, so a store outage used to make this function report a
    halt it had not written — the keeper logged "HARD HALT" and the next process
    to read a working store found nothing there."""
    try:
        now = int(time.time())
        with _get_pool().connection() as conn:
            conn.execute(
                "INSERT INTO wallet_ops (ts, pid, op, reason, outcome, updated_at)"
                " SELECT %s,%s,%s,%s,'halted',%s WHERE NOT EXISTS ("
                "  SELECT 1 FROM wallet_ops WHERE pid=%s AND op=%s"
                "  AND outcome='halted')",
                (now, pid, f"halt:{kind}", str(reason)[:2000], now,
                 pid, f"halt:{kind}"))
        return True
    except Exception as exc:  # noqa: BLE001 — the caller must not claim a halt it
        # could not write; an unpersisted halt evaporates on the next restart.
        _log.error("host_store wallet_halt FAILED to persist for %s/%s: %s",
                   pid, kind, exc)
        return False


def wallet_halted(pid: str, kind: str) -> bool:
    """Is this class of keeper action hard-halted? Fail-soft to TRUE — an
    unreadable store must stop the keeper, never silently un-halt it."""
    try:
        with _get_pool().connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM wallet_ops WHERE pid=%s AND op=%s"
                " AND outcome='halted' LIMIT 1", (pid, f"halt:{kind}")).fetchone()
        return row is not None
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_halted failed (treating as halted): %s", exc)
        return True


def wallet_clear_halt(pid: str, kind: str) -> bool:
    """Operator reset of a hard halt (also the test hook). Not called by the
    keeper — a breaker that re-arms itself is not a breaker."""
    try:
        with _get_pool().connection() as conn:
            conn.execute("DELETE FROM wallet_ops WHERE pid=%s AND op=%s"
                         " AND outcome='halted'", (pid, f"halt:{kind}"))
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store wallet_clear_halt failed: %s", exc)
        return False


# ---- provider_prices (direct-provider list prices; written by sources/official_pricing) ----

_PROVIDER_PRICE_FIELDS = ("provider_id", "model_family", "price_in",
                         "price_out", "price_cached_in")


def get_provider_prices(provider_id: "str | None" = None) -> list[dict[str, Any]]:
    """Last-known direct-provider list prices, one row per (provider, family).
    Fail-soft: [] on any store error, so a source coasts on nothing exactly as an
    empty scrape would. Pass provider_id to scope to one provider."""
    try:
        cols = ", ".join(_PROVIDER_PRICE_FIELDS)
        with _get_pool().connection() as conn:
            if provider_id is None:
                cur = conn.execute(f"SELECT {cols} FROM provider_prices")
            else:
                cur = conn.execute(
                    f"SELECT {cols} FROM provider_prices WHERE provider_id = %s",
                    (provider_id,))
            return [dict(zip(_PROVIDER_PRICE_FIELDS, r)) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001 — price read is best-effort
        _log.warning("host_store get_provider_prices failed: %s", exc)
        return []


def set_provider_prices(rows: list[dict[str, Any]]) -> bool:
    """Upsert direct-provider prices (one row per (provider_id, model_family)).
    Upsert, NOT replace: providers share the table, each writes only its own rows.
    Returns False on a persistence failure so the source can log it."""
    try:
        now = int(time.time())
        values = [(r["provider_id"], r["model_family"], r.get("price_in"),
                   r.get("price_out"), r.get("price_cached_in"), now)
                  for r in (rows or [])]
        if not values:
            return True
        with _get_pool().connection() as conn:
            conn.cursor().executemany(
                "INSERT INTO provider_prices(provider_id, model_family, price_in,"
                " price_out, price_cached_in, updated_at) VALUES (%s,%s,%s,%s,%s,%s)"
                " ON CONFLICT (provider_id, model_family) DO UPDATE SET"
                " price_in=EXCLUDED.price_in, price_out=EXCLUDED.price_out,"
                " price_cached_in=EXCLUDED.price_cached_in,"
                " updated_at=EXCLUDED.updated_at", values)
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store set_provider_prices failed: %s", exc)
        return False


def reset() -> None:
    """Test hook: close + forget the pool (recreated against DATABASE_URL next
    use). For per-test isolation against a shared DB, truncate the tables."""
    global _pool, _inserts_since_prune
    # Drain pending async writes first: closing the pool while the background
    # writer holds a connection races and flakes test isolation.
    _write_q.join()
    _refusal_q.join()
    _route_outcome_q.join()
    _provider_outcome_q.join()
    with _pool_lock:
        if _pool is not None:
            _pool.close()
        _pool = None
    with _prune_lock:
        _inserts_since_prune = 0


def truncate_all_for_tests() -> None:
    """Test helper: wipe every table for isolation against a shared Postgres."""
    _refusal_q.join()
    _route_outcome_q.join()
    _provider_outcome_q.join()
    with _get_pool().connection() as conn:
        conn.execute("TRUNCATE calls, ingress_refusals, route_outcome_hours, settings_overrides, provider_overlays,"
                     " provider_facts, provider_funding, provider_relays,"
                     " consumer_keys, consumer_key_digests, consumer_rate_buckets, connection_check_limits,"
                     " provider_daily_spend, provider_tenant_daily_spend,"
                     " peer_concurrency_leases,"
                     " consumer_budget_usage, analytics_hourly, analytics_rollup_state,"
                     " scoped_usage_hours, scoped_usage_coverage, peer_offers, seller_verdicts, seller_verdict_reads, seller_verdict_epoch, buyer_status, seller_bills, seller_channels, seller_calls, seller_history, route_observations,"
                     " login_history, provider_prices, wallet_ops,"
                     " subject_budget_usage, subject_budget_reservations, shared_budget_accounts,"
                     " request_allowance_periods, request_allowance_reservations")


def key_usage_rows(consumer_sha: str, since_ts: "int | None" = None,
                   caller: "str | None" = None, limit: int = 20_000) -> list[dict[str, Any]]:
    """One key's usage rows for the consumer-facing /v1/usage: filtered by
    consumer_sha IN SQL (idx_calls_consumer), newest `limit` in the window, under
    the dashboard statement timeout — never the caller's whole 30-day history
    loaded and filtered in Python. Fail-soft -> []."""
    try:
        where, params = _usage_where(since_ts=since_ts, caller=caller, consumer_sha=consumer_sha)
        with _get_pool().connection() as conn:
            _set_dashboard_statement_timeout(conn)
            cur = conn.execute(
                f"SELECT {_USAGE_SELECT} FROM calls{where}"
                " ORDER BY ts DESC, id ASC LIMIT %s", params + [max(1, int(limit))])
            return [_map_usage_row(r) for r in cur.fetchall()]
    except Exception as exc:  # noqa: BLE001
        _log.warning("host_store key_usage_rows failed: %s", exc)
        return []
