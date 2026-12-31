"""
AntSeed source: offers, prices and wallet balances for the AntSeed buyer
proxies.

Both the marketplace book (`peer_offers`) and the buyer status (`buyer_status`:
session pin + escrow + wallet) are read from the host store, which the antseed
sidecar writes — the book from `antseed network browse --services --json`, the
status from `antseed buyer status --json`. The source no longer touches the
filesystem; the buyer daemon's control API stays a unix socket inside the
antseed containers (only the proxy ports are shared with the router's netns).
"""
from __future__ import annotations

from decimal import Decimal
from amounts import decimal_amount, usdc

import asyncio
import logging
import os
import re
import time
from typing import Any

import host_store
import route_reliability as _route_reliability
import settings
from seller_bills import COST_TOLERANCE
from seller_score import model_trust, select as _select_sellers, verified as _verified
from sources import Balance, Price

_log = logging.getLogger("unhardcoded.sources.antseed")

STALE_AFTER_S = 900

# Wedge detector: this many consecutive FAILED attempts, while offers were
# actually being ranked, reads as "the provider is offering routes it cannot
# serve" — the exact 24h/5,432-attempts/zero-successes shape the funding gate
# exists to prevent. Surfaced as `wallet_health` on the source stats.
WEDGE_CONSECUTIVE_FAILURES = 10

# Marketplace admission remembers failures longer than the algebra's 15-minute
# reliability window. Otherwise a peer with zero successes becomes optimistically
# healthy again every quarter hour and is retried forever. Cooldowns are bounded
# and automatically half-open, so a recovered seller always gets another probe.
ROUTE_HEALTH_WINDOW_MS = 24 * 60 * 60 * 1000
ROUTE_COOLDOWN_BASE_MS = 15 * 60 * 1000
ROUTE_COOLDOWN_MAX_MS = 60 * 60 * 1000
MODEL_UNAVAILABLE_COOLDOWN_BASE_MS = 30 * 60 * 1000
MODEL_UNAVAILABLE_COOLDOWN_MAX_MS = 6 * 60 * 60 * 1000
PEER_COOLDOWN_BASE_MS = 5 * 60 * 1000
PEER_RATE_LIMIT_COOLDOWN_BASE_MS = 60 * 1000
PEER_COOLDOWN_MAX_MS = 60 * 60 * 1000
REACHABILITY_FRESH_MS = STALE_AFTER_S * 1000
# An open channel idle this long may have been closed by its seller unseen.
CHANNEL_IDLE_MAX_MS = 24 * 60 * 60 * 1000

# (buyer proxy, seller) of channel-funded offers whose call failed for payment -> the
# headroom the offer was admitted with. Each stays out until a channel read of that
# proxy shows more headroom.
_drained: dict[tuple[str, str], int] = {}


def channel_drained(pid: str, peer_id: str, headroom_micro_usdc: int) -> None:
    """A call through buyer proxy `pid` on this seller's channel, admitted with this
    headroom, failed for payment: the signed total the router read lags spend, so
    the channel is spent whatever the read says."""
    _drained[(pid, peer_id)] = headroom_micro_usdc


def undrained(pid: str, peers: "dict[str, tuple[int, int]]") -> "dict[str, tuple[int, int]]":
    """`peers` ({peer_id: (micro-USDC left, deadline ms)}, a channel read of buyer
    proxy `pid`) without the drained sellers, readmitting those whose headroom grew
    since, and without the channels past their deadline, so that a cached read
    cannot outlive one."""
    now_ms = int(time.time() * 1000)
    for peer, (left, _deadline) in peers.items():
        if (pid, peer) in _drained and left > _drained[(pid, peer)]:
            del _drained[(pid, peer)]
    return {peer: v for peer, v in peers.items()
            if (pid, peer) not in _drained and v[1] > now_ms}


def read_funded_channels(pids: "list[str]", store: Any = host_store
                         ) -> "dict[str, dict[str, tuple[int, int]]] | None":
    """{pid: {peer_id: (micro-USDC left, deadline ms)}} for the sellers whose open
    channel of each buyer proxy can still pay a call, drained ones included, or None
    on a store error. Rows the sidecar has not written within STALE_AFTER_S are not
    trusted: the channel's own updated_at does not move while it is idle."""
    read = getattr(store, "funded_channels", None)
    return {pid: {} for pid in pids} if read is None else read(
        CHANNEL_IDLE_MAX_MS, STALE_AFTER_S * 1000, list(pids))


def _cooldown_until(state: "dict | None", *, peer: bool = False) -> int:
    """End of the exponential cooldown for one route/peer health state."""
    if not state:
        return 0
    failures = int(state.get("consecutive_failures") or 0)
    failed_at = state.get("last_failure_at")
    if failures <= 0 or not isinstance(failed_at, (int, float)):
        return 0
    kind = state.get("latest_error_kind")
    if peer:
        base = (PEER_RATE_LIMIT_COOLDOWN_BASE_MS
                if kind == "rate_limit" else PEER_COOLDOWN_BASE_MS)
        maximum = PEER_COOLDOWN_MAX_MS
    elif kind == "model_unavailable":
        base = MODEL_UNAVAILABLE_COOLDOWN_BASE_MS
        maximum = MODEL_UNAVAILABLE_COOLDOWN_MAX_MS
    else:
        base = ROUTE_COOLDOWN_BASE_MS
        maximum = ROUTE_COOLDOWN_MAX_MS
    # Bound the exponent before shifting: a hostile/noisy peer may have millions
    # of failures, but no integer that large should enter admission arithmetic.
    multiplier = 1 << min(max(failures - 1, 0), 10)
    return int(failed_at) + min(maximum, base * multiplier)


def _base_of_family(family: str) -> str:
    """The family a `<base>@<variant>` family belongs to (a plain family is its
    own base). Only a KNOWN serving-mode variant joins its base: a peer-chosen
    raw name that merely contains `@` stays a group of its own, which also keeps
    every group at most one route per known variant."""
    head, sep, tail = family.partition("@")
    return head if sep and tail in _VARIANT_NAMES else family


def _shared_family_health(route_health: dict, provider_id: str, family: str,
                          peer: str) -> "dict | None":
    """One seller's health for `family`, counting its failures under the other
    variants of the same base family (`glm-5.1`, `glm-5.1@fast`, ...), so that
    renaming a service does not shed a record.

    Looks up the base and each known variant directly in `route_health`: a fixed
    number of dict reads per offer, whatever else the provider's history holds.

    The LONGEST cooldown among this route's own streak and the siblings' wins; a
    newer but shorter streak never shortens an active one. A seller that has
    succeeded on this route is proven here: a sibling's `model_unavailable` says
    only that the sibling is not served, and any other sibling failure counts
    only if newer than that success. Only routes the seller advertises are
    looked up, so a variant it does not serve is never penalized."""
    own = route_health.get(_route_reliability.route_key(provider_id, family, peer))
    own_success = (own or {}).get("last_success_at")
    proven = isinstance(own_success, (int, float))
    best = None
    base = _base_of_family(family)
    for fam in (base, *(f"{base}@{v}" for v in sorted(_VARIANT_NAMES))):
        state = own if fam == family else route_health.get(
            _route_reliability.route_key(provider_id, fam, peer))
        failed_at = (state or {}).get("last_failure_at")
        if not state or int(state.get("consecutive_failures") or 0) <= 0 \
                or not isinstance(failed_at, (int, float)):
            continue
        if fam != family and proven and (
                failed_at <= own_success
                or state.get("latest_error_kind") == "model_unavailable"):
            continue
        rank = (_cooldown_until(state), failed_at)
        if best is None or rank > best[0]:
            best = (rank, state)
    if best is None or best[1] is own:
        return own
    return {**(own or {}),
            **{k: best[1].get(k) for k in ("consecutive_failures", "last_failure_at",
                                           "latest_error_kind", "latest_http_status")}}


def _route_health_tier(state: "dict | None") -> int:
    """0 proven healthy, 1 unexplored, 2 failed-but-half-open."""
    if not state:
        return 1
    if int(state.get("consecutive_failures") or 0) > 0:
        return 2
    return 0 if state.get("last_success_at") is not None else 1


def _reachability_tier(last_reached_at: Any, now_ms: int) -> int:
    """0 recently connected, 1 never tried/invalid, 2 known stale."""
    if not isinstance(last_reached_at, (int, float)) or isinstance(last_reached_at, bool):
        return 1
    age = now_ms - int(last_reached_at)
    # A clock far in the future is not proof of reachability. Small negative ages
    # are ordinary pod skew and count as fresh.
    if age < -120_000:
        return 1
    return 0 if age <= REACHABILITY_FRESH_MS else 2

# How many unbound wire names snapshot_stats() ranks. The point of the list is a
# curation QUEUE an operator works top-down, not an inventory.
UNBOUND_TOP_N = 20

# Leading vendor token -> the ONE vendor it names. `claude`/`anthropic` and
# `gemini`/`google` are the same vendor spelled two ways, so an `anthropic-`
# prefixed wire name still reaches a `claude-` prefixed curated family — while a
# peer that names a DIFFERENT vendor than the family's own can never reach it.
# Only brand tokens belong here: a token that is also the head of a real model
# name (`gemma`, `mistral`) would leave a residue like `large` that is far too
# generic to be a safe route target.
_VENDOR_PREFIXES: dict[str, str] = {
    "anthropic": "anthropic", "claude": "anthropic",
    "google": "google", "gemini": "google",
    "openai": "openai",
    "meta": "meta", "meta-llama": "meta",
    "qwen": "qwen",
    "x-ai": "x-ai", "xai": "x-ai",
    "deepseek": "deepseek",
    "moonshot": "moonshot", "moonshotai": "moonshot",
    "z-ai": "z-ai",
    "minimax": "minimax",
    "mistralai": "mistral",
}
# longest first, so `meta-llama-…` is not read as `meta-` + `llama-…`
_VENDOR_TOKENS = tuple(sorted(_VENDOR_PREFIXES, key=len, reverse=True))
# The canonical vendor ids the table resolves to. A catalog `vendor = "…"`
# annotation may be written either as a wire token (`mistralai`, `xai`) or as the
# canonical id it maps to (`mistral`, `x-ai`) — both name the same vendor.
_VENDOR_IDS = frozenset(_VENDOR_PREFIXES.values())

# A residue whose FIRST segment is a bare version token names no model: `v4-pro`
# (from `deepseek-v4-pro`), `v3-2`, `m2-7` (`minimax-m2.7`), `3-1-pro-preview`
# (`gemini-3.1-pro-preview`). `v4-pro` is the residue from the original
# production incident — every vendor ships a "v4 pro", so the bare form is a
# coin flip between them, not a name. Matching the leading segment (optional
# one-or-two letter prefix, then digits only) refuses all of those while leaving
# every residue that leads with a real name word — `opus-4-8`, `sonnet-4-6`,
# `haiku-4-5`, `fable-5` — reachable.
#
# It is deliberately blunt: a future `openai-o3-mini` would be refused too, since
# `o3` is structurally indistinguishable from `v4`. Refusing costs a raw-name
# offer the operator can re-bind with one `service_aliases` entry; admitting
# costs a silently wrong model. The `service_aliases` bridge is the sanctioned
# escape hatch, exactly as for the letter/digit boundary `canon_service` leaves
# alone.
_VERSIONISH_HEAD = re.compile(r"^[a-z]{0,2}[0-9]+$")

# Serving-MODE markers: the same weights behind a different serving switch. Each
# gets its OWN family (`glm-5.1:web` -> `glm-5.1@web`) and is never folded into the
# base — folding would silently land an existing `family_eq("glm-5.1")` policy on
# the web-search product. Checked once, longest-first where they overlap
# (`-non-thinking` before `-thinking`).
#
# NEVER listed here, deliberately: `-uncensored` and `-it` are different WEIGHTS,
# not a serving mode (and prod policies name `gemma-4-31b-it` *with* the suffix),
# and a bare `-p` has no known meaning — a one-letter rule would eat real name
# segments. Those stay separate families; see the tests that pin them.
_VARIANT_SUFFIXES = (
    (":web", "web"), ("@web", "web"),
    ("-non-thinking", "non-thinking"),
    ("-thinking", "thinking"),
    ("-fast", "fast"),
)
_VARIANT_PREFIXES = (("e2ee-", "e2ee"),)

_VARIANT_NAMES = frozenset(
    [v for _, v in _VARIANT_SUFFIXES] + [v for _, v in _VARIANT_PREFIXES])


def canon_service(name: str) -> str:
    """Canonical key for a model name: lowercase, with every run of non-alphanumerics
    folded to a single `-`. The same shape as sources/bedrock.py's `_norm`, so
    `Anthropic/Claude-Opus-4.8`, `anthropic:claude_opus_4.8` and
    `anthropic-claude-opus-4-8` are one key.

    Separators are FOLDED, never REMOVED: `gpt55` and `gpt-5.5` canonicalize to
    `gpt55` and `gpt-5-5`, two different models, and stay that way. It also does
    NOT bridge a letter/digit boundary (`gemma4-31b` vs `gemma-4-31b`) — that is an
    operator `service_aliases` decision, not something to guess.

    Note what this no longer does: it does not strip vendor prefixes. Stripping on
    BOTH sides is what used to file `deepseek-v4-pro` under the vendor-free residue
    `v4-pro`, where a peer's `x-ai-v4-pro` matched it — silent cross-vendor routing.
    Vendor handling now lives in `_split_vendor` + the two-layer family index."""
    return re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")


def _squash(name: str) -> str:
    """Every separator REMOVED (`gemma4-31b` and `gemma-4-31b` -> `gemma431b`).
    Strictly an advisory key for the `near_miss` curation hint — never for binding,
    because it also collapses `gpt55` onto `gpt-5.5`, which is the merge
    `canon_service` exists to prevent."""
    return re.sub(r"[^a-z0-9]+", "", str(name or "").lower())


def _split_vendor(canon: str) -> tuple[str | None, str]:
    """(vendor, remainder) for a canonical name carrying a leading vendor token,
    else (None, canon) — the peer made no vendor claim we could contradict."""
    for token in _VENDOR_TOKENS:
        if canon.startswith(token + "-"):
            return _VENDOR_PREFIXES[token], canon[len(token) + 1:]
    return None, canon


def _split_variant(name: str) -> tuple[str, str | None]:
    """(base, variant) for a wire name carrying a serving-mode marker, else
    (name, None). Runs on the RAW lowercased name so `:web` is still visible —
    `canon_service` would have folded the colon into a dash.

    At most ONE marker is taken off, suffix first. A peer stacking two
    (`e2ee-glm-5.1:web`) therefore yields the base `e2ee-glm-5.1`, which is not a
    curated family, so `_bind` finds nothing and the offer stays exposed under its
    raw wire name. Stacked markers are simply NOT supported — safe (no wrong
    route) and, since no peer has been seen selling one, not worth a second pass
    that would have to decide what `@e2ee@web` even means."""
    s = (name or "").strip().lower()
    for suffix, variant in _VARIANT_SUFFIXES:
        if s.endswith(suffix) and len(s) > len(suffix):
            return s[: -len(suffix)], variant
    for prefix, variant in _VARIANT_PREFIXES:
        if s.startswith(prefix) and len(s) > len(prefix):
            return s[len(prefix):], variant
    return s, None

# Buyer hot-wallet on-chain reads. The marketplace spends from ESCROW
# (depositsAvailable); the raw wallet balance — USDC sitting in the wallet, plus
# ETH for gas — is what tells you whether you can deposit more or pay for a tx at
# all. The buyer CLI/status file expose neither, so we read them straight from
# Base. Native (Circle) USDC on Base mainnet, 6 decimals.
_BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
_DEFAULT_BASE_RPC = "https://mainnet.base.org"


def as_float(value: Any) -> "float | None":
    """The buyer reports its escrow as STRINGS; coerce one to a float, or None
    when it is absent/unparseable. None means UNKNOWN — never zero: a funding
    decision must be able to tell "no money" apart from "no reading"."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _wallet_rpc_url() -> str | None:
    """Base RPC for the wallet balance read. Defaults to a public endpoint;
    set ANTSEED_WALLET_RPC_URL to override, or to ""/off/none to disable the
    on-chain read entirely (then the dashboard shows escrow only)."""
    raw = os.getenv("ANTSEED_WALLET_RPC_URL")
    if raw is None or not raw.strip():
        return _DEFAULT_BASE_RPC  # unset / empty (copied template) -> default on
    raw = raw.strip()
    if raw.lower() in ("off", "none", "disabled"):
        return None
    return raw


async def _fetch_chain_balances(rpc_url: str, address: str) -> dict:
    """Best-effort on-chain read of the wallet's native ETH and USDC balances on
    Base, via a batched JSON-RPC call. Returns {} (never raises) on any failure —
    bad address, network error, RPC error — so a flaky RPC never wedges the poll."""
    if not address or not address.startswith("0x") or len(address) != 42:
        return {}
    addr = address.lower()
    # USDC balanceOf(addr): selector 0x70a08231 + the 32-byte left-padded address.
    call_data = "0x70a08231" + "0" * 24 + addr[2:]
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "eth_getBalance", "params": [addr, "latest"]},
        {"jsonrpc": "2.0", "id": 2, "method": "eth_call",
         "params": [{"to": _BASE_USDC, "data": call_data}, "latest"]},
    ]
    out: dict = {}
    try:
        import httpx
        async with httpx.AsyncClient(timeout=6.0) as c:
            resp = await c.post(rpc_url, json=batch)
            resp.raise_for_status()
            results = resp.json()
        by_id = {r.get("id"): r.get("result") for r in results
                 if isinstance(r, dict)} if isinstance(results, list) else {}
        eth_hex, usdc_hex = by_id.get(1), by_id.get(2)
        if isinstance(eth_hex, str) and eth_hex.startswith("0x"):
            out["wallet_eth"] = int(eth_hex, 16) / 1e18
        if isinstance(usdc_hex, str) and usdc_hex.startswith("0x") and usdc_hex != "0x":
            out["wallet_usdc"] = format(usdc(int(usdc_hex, 16)), "f")
    except Exception:  # noqa: BLE001 — on-chain read is best-effort
        return out
    return out


def _fresh_seller_stake(row: dict, now_ms: int) -> float | None:
    stake = row.get("seller_stake_ants")
    observed = row.get("seller_stake_observed_at")
    # Verified pool stake is denominated in ANTS (18 decimals on-chain).
    if (type(stake) in (int, float) and 0 <= stake <= 2**256 / 1e18
            and type(observed) is int and 0 <= now_ms - observed <= STALE_AFTER_S * 1000):
        return float(stake)
    return None


class AntSeedSource:
    name = "antseed"
    poll_interval_s = 300

    def __init__(self, catalog: dict, store=None, client=None):
        self._store = store if store is not None else host_store
        self._decision_client = client
        self._decision_rows = {}
        self._decision_names = set()
        self._models = catalog.get("models") or {}
        # provider_id -> its marketplace config (cap, aliases, endpoint)
        self._providers: dict[str, dict] = {
            pid: p for pid, p in (catalog.get("providers") or {}).items()
            if isinstance(p, dict) and p.get("discovery") == "marketplace"
            and str(p.get("discovery_id", "")).startswith("antseed")
        }
        self.provider_ids = list(self._providers)
        self._stats: dict[str, Any] = {"stale": False, "suppressed_no_funds": 0,
                                       "wallet_health": "unknown"}
        self._ratios: dict[str, float] = {}
        self._ratios_expire = 0.0
        self._funded: dict[str, dict[str, tuple[int, int]]] = {}
        self._funded_expire = 0.0
        self._stale_warned: set[str] = set()
        # optional live model-metadata oracle for UNCURATED names (bind_trait_source)
        self._trait_source: Any = None
        self._verdict_cache: dict = {}
        self._verdict_epoch: int | None = None
        self._verdicts_changed = False
        self.refresh_verdicts()

    def bind_trait_source(self, source: Any) -> None:
        """Hand this source a live model-metadata oracle: any source exposing
        `live_offers()` rows with `model_family` / `wire_model_id` /
        `capabilities.context` / `traits` — in practice sources/openrouter, whose
        live /models snapshot covers most of what AntSeed peers resell.

        AntSeed rows carry NO model metadata of their own, so without this an
        uncurated peer service has no `context` and the core rejects it for any
        `min_context` request (core/llm_policy/filter.lua). Wired at the
        composition root (providers.build_source_registry), never imported across
        sources — `sources/*` stay leaves."""
        self._trait_source = source
        self._trait_index_cache = None

    # ---- market parsing -------------------------------------------------

    def _load_market(self) -> list[dict]:
        """[{peer_id, service, price_in, price_out, price_cached_in,
        max_concurrency, reputation, last_seen, last_reached_at}] per peer-service row from the
        host store (written by the antseed sidecar within the sliding window), or
        [] when none are fresh (degraded: no antseed candidates). The fields are
        raw seller announcements: cap mirroring (price_cached_in), per-peer gating
        (max_concurrency), reputation admission and reachability ranking
        (last_seen/last_reached_at)
        are applied downstream in offers_sync / market_book."""
        rows = self._store.peer_offers(STALE_AFTER_S * 1000)
        self._stats["stale"] = not rows
        return rows

    VERDICT_MAX_AGE_MS = 24 * 3600 * 1000

    def refresh_verdicts(self) -> None:
        """Take the published verdicts from the store into memory. Blocking: call it
        from the refresh task or at start, never from ranking, which only reads
        what this left. A failed read keeps the earlier ones, which stop counting
        after 24 hours whatever happens here."""
        try:
            read = getattr(self._store, "seller_verdicts", None)
            data = read() if read else None
        except Exception as exc:  # noqa: BLE001 — verdicts are best-effort
            _log.warning("antseed verdict refresh failed: %s", exc)
            return
        if data is None:
            return          # unreadable is not empty: a live exclusion must not lapse
        self._verdict_cache = dict(list((data.get("verdicts") or {}).items())[:20_000])
        epoch = data.get("epoch")
        if isinstance(epoch, int) and epoch > (self._verdict_epoch or 0):
            self._verdict_epoch = epoch

    def take_verdicts_changed(self) -> bool:
        """Whether a pricing refresh finished since the last call. The caller then drops
        the discovery cache, which carries the offers, their eligibility and
        `model_verified`, so that no cached shortlist outlives the data it was built from."""
        changed, self._verdicts_changed = self._verdicts_changed, False
        return changed

    def _verdicts(self) -> dict:
        """{(peer, service): {verdict, valid_until_epoch, read_at}}: the cached
        verdicts that were read within 24 hours, checked here at every use."""
        now = int(time.time() * 1000)
        floor = now - self.VERDICT_MAX_AGE_MS
        epoch = self._verdict_epoch
        return {key: v for key, v in self._verdict_cache.items()
                if isinstance(v.get("read_at"), (int, float)) and floor <= v["read_at"] <= now + 5000
                # live only below its valid-until epoch, by the latest epoch observed
                and (epoch is None or not isinstance(v.get("valid_until_epoch"), int)
                     or epoch < v["valid_until_epoch"])}

    def _verdict_reads(self) -> dict:
        """{peer: ms} the sellers were last read, for the dashboard (not ranking)."""
        read = getattr(self._store, "seller_verdict_reads", None)
        return (read() if read else None) or {}

    def _diff_families(self, cfg: dict, verdicts: dict) -> set:
        """{(peer, family)} that a DIFF excludes: the family of every service name
        that carries one, so that a seller listing a model under two names is
        excluded for it whichever name was audited. Its other families stay."""
        out = set()
        for (peer, service), found in verdicts.items():
            if found.get("verdict") == "DIFF":
                bound = self._bind(cfg, service)
                out.add((peer, bound["family"] if bound else service))
        return out

    def _pinned_peer(self, provider_id: str) -> str | None:
        """An optional buyer-side *session* pin (buyer_status' pinned_peer_id).
        Browse mode leaves it null and the host pins per request instead (the
        offer carries peer_id -> x-antseed-pin-peer); when a session pin IS set,
        restrict offers to that peer's services to match what the proxy serves."""
        data = self._store.buyer_status(provider_id)
        return (data or {}).get("pinned_peer_id") or None

    async def _refresh_decisions(self):
        """Read protocol metadata from the buyer; never infer support from price rows.

        CLI >=0.1.161 exposes decision models and exact peer service IDs. Join
        those rows to the browse store for concurrency and reachability metadata.
        Snapshots expire and a failed refresh removes their routes.
        """
        import httpx
        from decision_protocol import decision_family
        for pid, cfg in self._providers.items():
            rows = []
            try:
                url = cfg.get('base_url', '').rstrip('/') + '/models?type=decisions'
                async def fetch(client):
                    token = os.getenv('ANTSEED_PROXY_TOKEN')   # sidecar public-proxy.js
                    response = await client.get(url, timeout=5, follow_redirects=False,
                                                headers={'Authorization': 'Bearer ' + token} if token else None)
                    response.raise_for_status()
                    return response.json()
                if self._decision_client is not None:
                    data = await fetch(self._decision_client)
                else:
                    async with httpx.AsyncClient(trust_env=False) as client:
                        data = await fetch(client)
                for model in data.get('data', []):
                    if model.get('type') != 'decision' or 'typesafe-systemone' not in model.get('supported_protocols', []):
                        continue
                    family = decision_family(model['id'])
                    self._decision_names.update([model['id'], *model.get('aliases', [])])
                    for peer in model.get('peers', []):
                        if peer.get('type') != 'decision' or 'typesafe-systemone' not in [peer.get('protocol'), *peer.get('protocols', [])]:
                            continue
                        service, peer_id = peer.get('serviceId'), peer.get('peerId')
                        if not isinstance(service, str) or not isinstance(peer_id, str):
                            continue
                        self._decision_names.add(service)
                        price_in, price_out = as_float(peer.get('inputUsdPerMillion')), as_float(peer.get('outputUsdPerMillion'))
                        if price_in is None or price_out is None or min(price_in, price_out) < 0:
                            continue
                        rows.append({'peer_id': peer_id, 'service': service,
                            'price_in': price_in, 'price_out': price_out,
                            'price_cached_in': as_float(peer.get('cachedInputUsdPerMillion')),
                            'reputation': as_float(peer.get('onChainReputationScore')),
                            'decision_family': family, 'decision_context': model.get('context_length'),
                            'protocol': 'decisions'})
            except Exception:
                _log.warning('AntSeed decision catalog unavailable for %s', pid)
            self._decision_rows[pid] = (time.monotonic(), rows)

    def _market_for_provider(self, provider_id):
        from decision_protocol import known_decision_model
        raw = self._load_market()
        index = {(r['peer_id'], r['service']): r for r in raw}
        fetched, decisions = self._decision_rows.get(provider_id, (0, []))
        if time.monotonic() - fetched > STALE_AFTER_S:
            decisions = []
        # No decision service may silently become chat after metadata expires.
        rows = [r for r in raw if r['service'] not in self._decision_names
                and not known_decision_model(r['service'])
                and 'typesafe-systemone' not in (r.get('protocols') or [])]
        for row in decisions:
            old = index.get((row['peer_id'], row['service']), {})
            rows.append({**old, **row})
        return rows

    def _family_vendor(self, fam: str, canon: str) -> str | None:
        """The vendor a curated family belongs to, or None when it is UNKNOWN.

        Two sources, strongest first: the operator's explicit `vendor = "…"`
        annotation on the catalog entry, then the vendor token the family's OWN
        name leads with (`claude-opus-4-8` -> anthropic). The annotation exists
        because most families are named WITHOUT their vendor (`glm-5.1`,
        `qwen3-coder`, `gemma-3-27b`), and an unknown vendor now refuses every
        vendor-claiming wire name (see `_match_curated`) — so the annotation is
        what re-opens the legitimate `<vendor>-<family>` spellings peers actually
        advertise (`z-ai-glm-5.1`), and ONLY those.

        The annotation is authoritative when present: it is the operator stating
        the fact, where the name token is an inference from spelling.

        An annotation naming a vendor this module cannot recognise is dead
        config — a peer can only ever claim one of `_VENDOR_PREFIXES`' tokens, so
        an unrecognised value can never match anything and the family stays
        vendor-unknown. That is a typo an operator must see, so it is LOUD (WARN
        + `_stats` `vendor_unknown`) rather than a silently ineffective line."""
        raw = (self._models.get(fam) or {}).get("vendor")
        if raw:
            key = canon_service(raw)
            vendor = _VENDOR_PREFIXES.get(key) or (key if key in _VENDOR_IDS else None)
            if vendor is None:
                self._unknown_vendors.add(f"{fam}={raw}")
                _log.warning(
                    "antseed: catalog family %r declares vendor %r, which is not a "
                    "vendor any peer can name — the annotation has NO effect and "
                    "the family refuses every vendor-prefixed wire name. Use one "
                    "of %s.", fam, raw, sorted(_VENDOR_IDS))
                return None
            return vendor
        vendor, _ = _split_vendor(canon)
        return vendor

    def _canon_models(self) -> tuple[dict[str, str], dict[str, tuple[str, str]],
                                     dict[str, str]]:
        """Lazy (exact, bare, vendors) family index over self._models, built once.

        `exact` files every curated family under its OWN canonical name
        (`claude-opus-4-8` -> `claude-opus-4-8`). Nothing is stripped here: a
        vendor-stripped INDEX is what created the cross-vendor mis-binds, because
        it exposed `v4-pro` / `fable-5` / `sonnet-4-6` as vendor-free keys any
        prefixed wire name could reach after its own prefix came off.

        `bare` files the vendor-carrying families a SECOND time under their
        vendor-stripped residue, together with that vendor
        (`claude-opus-4-8` -> ("claude-opus-4-8", "anthropic")). It is consulted
        only for a wire name that claims no vendor, or the same one — so a peer's
        bare `opus-4.8` still reaches `claude-opus-4-8`, while `meta-opus-4-8`
        never does. A residue that is a bare version number names no model and is
        skipped (`_VERSIONISH_HEAD`).

        `vendors` files every family whose vendor is KNOWN — annotated or read
        off its own name (`_family_vendor`). A family absent from it has an
        UNKNOWN vendor and, per `_match_curated`, refuses every wire name that
        claims one.

        A canonical form shared by TWO curated families is AMBIGUOUS and dropped
        from that layer — never risk routing to the wrong model; the offer falls
        through to its raw wire name. The drop is LOUD (WARN + `_stats`
        `ambiguous`): catalog growth silently unbinding a family that worked
        yesterday is exactly the failure this index exists to prevent."""
        cached = getattr(self, "_canon_models_cache", None)
        if cached is not None:
            return cached

        # key -> the families claiming it, collected per layer so an ambiguous
        # residue never costs a family its own unambiguous exact key.
        exact_claims: dict[str, set[str]] = {}
        bare_claims: dict[str, set[str]] = {}
        bare_vendor: dict[str, str] = {}
        vendors: dict[str, str] = {}
        self._unknown_vendors: set[str] = set()
        for fam in sorted(self._models):
            canon = canon_service(fam)
            exact_claims.setdefault(canon, set()).add(fam)
            fam_vendor = self._family_vendor(fam, canon)
            if fam_vendor is not None:
                vendors[fam] = fam_vendor
            vendor, residue = _split_vendor(canon)
            if vendor and residue and not _VERSIONISH_HEAD.match(residue.split("-")[0]):
                bare_claims.setdefault(residue, set()).add(fam)
                bare_vendor[residue] = vendor

        ambiguous: set[str] = set()

        def resolve(layer: str, claims: dict[str, set[str]]) -> dict[str, str]:
            out: dict[str, str] = {}
            for key, families in claims.items():
                if len(families) == 1:
                    out[key] = next(iter(families))
                    continue
                ambiguous.add(key)
                _log.warning(
                    "antseed: catalog families %s share the %s index key %r — "
                    "dropped, so peers advertising that name stay UNBOUND. Rename "
                    "one family or add a service_aliases entry.",
                    sorted(families), layer, key)
            return out

        exact = resolve("exact", exact_claims)
        bare = {key: (fam, bare_vendor[key])
                for key, fam in resolve("bare", bare_claims).items()}
        self._stats["ambiguous"] = sorted(ambiguous)
        self._stats["vendor_unknown"] = sorted(self._unknown_vendors)

        cached = self._canon_models_cache = (exact, bare, vendors)
        return cached

    def _match_curated(self, aliases: dict, name: str) -> str | None:
        """The curated family a wire name denotes, or None. Ordered strongest
        evidence first: the operator's alias, the exact catalog key, the canonical
        form, and only then a vendor-aware match."""
        alias = aliases.get(name)
        if alias is not None and alias in self._models:
            return alias
        if name in self._models:
            return name
        exact, bare, vendors = self._canon_models()
        canon = canon_service(name)
        family = exact.get(canon)
        if family is not None:
            return family
        vendor, residue = _split_vendor(canon)
        if vendor is None:
            # No vendor claimed -> the vendor-free residue index may answer:
            # `opus-4.8` reaches `claude-opus-4-8`, unambiguously by construction.
            hit = bare.get(canon)
            return hit[0] if hit is not None else None
        # A vendor WAS claimed, so the peer made an assertion that can be
        # CONTRADICTED — and the bind is allowed only when the catalog can
        # positively confirm it. The family's vendor must be KNOWN (its own name
        # carries the token, or the operator annotated it) and must AGREE.
        #
        # Unknown vendor + an explicit peer claim -> refuse, stay raw. The earlier
        # rule inverted the burden: it read a family whose own name carries no
        # vendor token as "makes no claim to contradict" and accepted the bind
        # unconditionally, which is how `x-ai-glm-5.1` reached z-ai's `glm-5.1`
        # and `deepseek-llama-3.3-70b` — the naming shape of a real distill with
        # DIFFERENT weights — reached meta's `llama-3.3-70b`. The catalog having
        # nothing to check against is not evidence the claim is true.
        #
        # The remainder may spell the family in full (`anthropic-` +
        # `claude-opus-4-8`, the double-prefix form), or name the residue of a
        # family belonging to the same vendor (`anthropic-sonnet-4-6`).
        family = exact.get(residue)
        if family is not None:
            return family if vendors.get(family) == vendor else None
        hit = bare.get(residue)
        if hit is not None and hit[1] == vendor:
            return hit[0]
        return None

    def _bind(self, provider_cfg: dict, service: str) -> dict | None:
        """Resolve a peer's wire model name to a routable family:
        {family, base_family, variant}, or None when nothing curated matches (the
        caller then exposes the service under its raw wire name).

        A serving-mode variant of a curated family gets its own `<base>@<variant>`
        family rather than being merged into the base. `family_eq` is an exact
        string compare (core/llm_policy/filter.lua), so this leaves every existing
        policy semantically untouched while unifying all spellings of a variant
        (`glm-5.1:web`, `glm-5.1@web`) into ONE reachable family, and it needs no
        core change on the SELECTION path — a family name is opaque there.

        `@` is NOT free text everywhere in the engine, though: the metrics seed
        keys its rows `"<family>@<provider>"` and splits on the FIRST `@`
        (core/llm_policy.lua seed_runtime_from_metrics), so a seed row for
        `glm-5.1@web` would be read as family `glm-5.1`, provider `web@…` and
        mis-seed the base family. Latent only because metrics.live.lua seeds no
        variant family — variants are discovered, never seeded. Do not seed one
        without changing that split (or the separator here)."""
        aliases = provider_cfg.get("service_aliases") or {}
        family = self._match_curated(aliases, service)
        if family is not None:
            return {"family": family, "base_family": family, "variant": None}
        base, variant = _split_variant(service)
        if variant is None:
            return None
        # Only a CURATED base earns an `@variant` family: that keeps every variant
        # anchored to a real family whose capabilities it can inherit, and leaves
        # uncurated names exposed under their raw wire name as before.
        family = self._match_curated(aliases, base)
        if family is None:
            return None
        return {"family": f"{family}@{variant}", "base_family": family,
                "variant": variant}

    def _family_for(self, provider_cfg: dict, service: str) -> str | None:
        """The policy-facing family for a wire name (see `_bind`), or None."""
        bound = self._bind(provider_cfg, service)
        return bound["family"] if bound is not None else None

    # ---- model metadata ---------------------------------------------------

    def _trait_index(self) -> dict[str, dict]:
        """{canonical model name -> {"capabilities", "traits"}} over the bound trait
        oracle's live catalog, keyed by BOTH the oracle's policy family and its
        wire id so either spelling a peer uses lands. Rebuilt only when the oracle
        publishes a new snapshot list (it replaces the list per refresh), so the
        join stays off the per-rank path. First entry wins: a later duplicate is
        the same model under another vendor scope."""
        if self._trait_source is None:
            return {}
        offers = self._trait_source.live_offers()
        cached = getattr(self, "_trait_index_cache", None)
        if cached is not None and cached[0] is offers:
            return cached[1]
        index: dict[str, dict] = {}
        for offer in offers:
            caps = dict(offer.get("capabilities") or {})
            meta = {"capabilities": caps, "traits": offer.get("traits") or {}}
            for name in (offer.get("model_family"), offer.get("wire_model_id")):
                key = canon_service(name) if name else ""
                if key and key not in index:
                    index[key] = meta
        self._trait_index_cache = (offers, index)
        return index

    def _model_meta(self, row: dict) -> dict:
        """{capabilities, quality_hint, traits} for one market row.

        A curated family hands over its capabilities and quality hint. An
        `@variant` of one inherits the CAPABILITIES but NOT the quality hint.

        The split follows what each number is. Context and tool/json support are
        architecture — no serving-mode switch shrinks a context window — and
        withholding them would drop the variant from every `min_context` request
        (core/llm_policy/filter.lua) for no gain. The quality hint is a claim
        about specific WEIGHTS, and "the marker means the same weights" is a
        premise this module asserts, not one it can check: `-fast` in marketplace
        practice routinely means quantized or distilled, and the marker set is
        applied to every family alike, so a peer can mint `llama-3.3-70b-thinking`
        for a family that has no thinking mode. Inheriting the hint lets any peer
        conjure a family that clears `min_quality` on a number it did not earn,
        by spelling a suffix.

        The asymmetry decides it: an un-inherited hint makes a variant invisible
        to quality-gated policies, which an operator fixes by curating
        `glm-5.1@web` as its own catalog entry with its own measured hint (a
        one-entry job, and the offer still serves every ungated request meanwhile);
        an inherited hint sends a quality-gated prompt to unverified weights
        silently, at request time, with nothing to notice it by.

        Learned per-route verdicts stay keyed by family
        (route_reliability.route_key = provider|family|peer); `offers_sync`
        reads a seller's open failures across every variant of the base family
        (`_shared_family_health`), so renaming a service does not shed a record.

        A curated family also takes the oracle's benchmark traits when its wire
        name is one the oracle lists. That join is by the wire name the peer
        serves, not by the base family, so a variant whose name the oracle does
        not list gets none: the argument above holds for traits as for the hint.

        A genuinely uncurated name gets what the live trait oracle can prove and
        nothing more: its context, the capability flags the oracle reports, and
        its traits. An absent context stays ABSENT: inventing one to clear a
        `min_context` gate would route a prompt to a model that silently truncates
        it."""
        base = row.get("base_family")
        model = self._models.get(base) if base else None
        oracle_meta = self._trait_index().get(canon_service(row["service"]))
        if model:
            live_traits = (oracle_meta["traits"] or None) if oracle_meta else None
            return {"capabilities": dict(model.get("capabilities") or {}),
                    "quality_hint": (None if row.get("variant")
                                     else model.get("static_quality_hint")),
                    "traits": live_traits}
        if oracle_meta is None:
            return {"capabilities": {}, "quality_hint": None, "traits": None}
        raw_caps = oracle_meta.get("capabilities") or {}
        caps = {}
        if raw_caps.get("context"):
            caps["context"] = int(raw_caps["context"])
        for flag in ("supports_tools", "supports_json_mode", "supports_vision", "supports_seed"):
            if raw_caps.get(flag):
                caps[flag] = True
        return {"capabilities": caps, "quality_hint": None,
                "traits": oracle_meta["traits"] or None}

    def _unbound_top(self, sellers: dict[str, set[str]]) -> list[dict]:
        """The unbound wire names ranked by DISTINCT sellers — "161 unbound" turned
        into a curation queue an operator works top-down. `near_miss` names the
        curated family the wire name would reach if someone added one alias: the
        family it matches once every separator is removed (`gemma4-31b` vs
        `gemma-4-31b`). Deliberately looser than the binding rule, which never
        removes separators — so it also flags `gpt55` against `gpt-5.5`. That is
        the point: a near miss is a question for an operator, never a route."""
        squashed = getattr(self, "_squashed_models_cache", None)
        if squashed is None:
            squashed = self._squashed_models_cache = {}
            for fam in sorted(self._models):
                squashed.setdefault(_squash(fam), fam)
        ranked = sorted(sellers.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        out = []
        for service, peers in ranked[:UNBOUND_TOP_N]:
            base, _variant = _split_variant(service)
            out.append({"service": service, "sellers": len(peers),
                        "near_miss": squashed.get(_squash(base))})
        return out

    def _reset_market_stats(self) -> None:
        """Zero the per-tick market counters, for a tick that returns before
        reading the market. `stale` becomes None — the flag says whether the last
        market READ found fresh rows, and a suppressed tick performs none, so
        neither True nor False is true of it. None is UNKNOWN here for the same
        reason it is in `as_float`: a reading that was not taken must not be
        reported as a reading of zero.

        `suppressed_no_funds`, `deposits_available`, `wallet_health` and
        `ambiguous` are deliberately NOT reset — they are the state of the buyer
        and the catalog, not of this tick's market read."""
        self._stats["stale"] = None
        self._stats["uncurated"] = 0
        self._stats["rejected_by_buyer"] = 0
        self._stats["rejected_by_reputation"] = 0
        self._stats["denied"] = 0
        self._stats["cooling_down"] = 0
        self._stats["half_open"] = 0
        self._stats["stale_reachability"] = 0
        self._stats["offers"] = 0
        self._stats["unbound_top"] = []

    def _price_ratios(self) -> dict[str, float]:
        """host_store.seller_price_ratios, read at most once a minute: this runs
        inside rank. A tenant's own buyer records no bills."""
        read = getattr(self._store, "seller_price_ratios", None)
        if read is None:
            return {}
        if time.monotonic() >= self._ratios_expire:
            ratios = read(COST_TOLERANCE)
            if ratios is not None:
                self._ratios = ratios
            self._ratios_expire = time.monotonic() + 60
        return self._ratios

    def offers_sync(self, provider_id: str, *, durable_health: dict | None = None) -> list[dict]:
        """One offer per advertised service for this buyer proxy — the WHOLE
        market, not just curated families. A service that maps to a curated family
        (directly, or as `<family>@<variant>`) carries that family's
        benchmark/capabilities; every other service is exposed under its raw wire
        name, carrying whatever the live trait oracle can prove about it and never
        dropped. Sync: called from the core's discover hook inside rank."""
        cfg = self._providers.get(provider_id)
        if cfg is None:
            return []
        cap = cfg.get("market_price_cap") or {}
        cap_in = float(cap.get("input", float("inf")))
        cap_out = float(cap.get("output", float("inf")))
        # ONE buyer_status read serves both the session pin and the funds gate.
        status = self._store.buyer_status(provider_id) or {}
        pinned = status.get("pinned_peer_id") or None
        available = as_float(status.get("deposits_available"))
        self._stats["deposits_available"] = available
        # FUNDS TOURNIQUET. Opening a payment channel RESERVES ~1 USDC of escrow,
        # so once deposits_available drops below one reserve EVERY routed call
        # 402s `insufficient_deposits` — prod burned 5,432 attempts in 24h for
        # zero successes that way. Offering routes that provably cannot pay is
        # worse than offering none: the caller's request is spent on a certain
        # failure and the peer's reliability score is poisoned. Suppress instead.
        #
        # FAILS OPEN, deliberately: `available is None` means the status row is
        # absent or unreadable (cold start, DB blip, sidecar lag) — a READ error,
        # not evidence of an empty escrow — so the provider stays offered. The
        # host envelope's `credits` clause is the belt to this braces and fails
        # CLOSED on the same signal; the asymmetry is the point (see
        # config.live.lua policy_envelope + sources.seed_credits).
        #
        # Calls on an already open channel are paid from its reserve, so sellers
        # with a funded open channel stay offered; only those needing a new one go.
        funded = None
        if available is not None and available < float(
                settings.get("antseed.min_available_usdc")):
            self._stats["suppressed_no_funds"] = \
                int(self._stats.get("suppressed_no_funds") or 0) + 1
            funded = self._funded_channel_peers(provider_id)
        # The CURRENT-STATE twin of `suppressed_no_funds`, which
        # only ever grows, so reading it as a flag meant every later
        # diagnosis inherited it: a sidecar that died hours after one
        # suppressed tick still reported "suppressed" — a FUNDS problem —
        # when the truth was stale or idle. See _refresh_wallet_health.
        self._stats["suppressed"] = funded is not None
        self._stats["funded_channel_sellers"] = 0
        if funded is not None and not funded:
            # This tick read no market, so every per-tick market number must go
            # with it. Leaving last tick's `uncurated`/`unbound_top` standing
            # beside `offers = 0` made the curation queue underreport silently —
            # an operator reads a stale queue as "nothing left to curate", and a
            # suppressed provider is exactly when the numbers stop being refreshed.
            self._reset_market_stats()
            return []
        verdicts = self._verdicts()
        diff_families = self._diff_families(cfg, verdicts)
        excluded_by_verdict = 0
        rep_min = float(settings.get("antseed.reputation_min"))
        allowlist = set(settings.get("antseed.peer_allowlist") or [])
        denylist = set(settings.get("antseed.peer_denylist") or [])
        uncurated = 0
        rejected_by_buyer = 0
        rejected_by_reputation = 0
        denied = 0
        cooling_down = 0
        half_open = 0
        stale_reachability = 0
        now_ms = int(time.time() * 1000)
        if durable_health is None:
            durable_health = self._store.marketplace_route_health(
                provider_id, window_ms=ROUTE_HEALTH_WINDOW_MS)
        route_health = durable_health.get("routes") or {}
        peer_health = durable_health.get("peers") or {}
        ratios = self._price_ratios()
        # unbound wire name -> the distinct peers selling it (the curation queue)
        unbound: dict[str, set[str]] = {}
        # family -> rows, one per advertising peer
        by_family: dict[str, list[dict]] = {}
        for row in self._market_for_provider(provider_id):
            if pinned and row["peer_id"] != pinned:
                continue
            if funded is not None and row["peer_id"] not in funded:
                continue
            # Operator allow/deny by peer id. Deny wins; a non-empty allowlist
            # restricts to its members. Empty/empty (default) = no change.
            if row["peer_id"] in denylist or (allowlist and row["peer_id"] not in allowlist):
                denied += 1
                continue
            if rep_min > 0 and row.get("reputation") is not None \
                    and row["reputation"] < rep_min:
                # Operator-set floor on the peer's on-chain reputation. A peer
                # that reports NO reputation is kept (cold-start safe); only a
                # known-and-below-floor score is dropped. reputation_min = 0
                # (default) is off → no behaviour change.
                rejected_by_reputation += 1
                continue
            if row["price_in"] < 0 or row["price_out"] < 0:
                # A negative advertised price is bogus (a buggy/hostile peer or a
                # sentinel) — it would win every cost-led policy and bill negative.
                # Free ($0) services stay routable.
                continue
            if row["price_in"] > cap_in or row["price_out"] > cap_out:
                continue
            ci = row.get("price_cached_in")
            if ci is not None and ci > row["price_in"]:
                # The buyer's @antseed/router-local treats an offer whose
                # cached-input price exceeds its input price as malformed
                # (_isValidOffer requires cachedInput <= input) and refuses to
                # route to it — the proxy then answers 502 "…is outside your
                # buyer routing policy". Advertising it anyway pins a candidate
                # the buyer rejects, wasting a route (and, for a single-seller
                # family, killing it). Drop it to mirror the buyer's admission.
                rejected_by_buyer += 1
                continue
            bound = ({'family': row['decision_family'], 'base_family': None, 'variant': None}
                     if row.get('protocol') == 'decisions' else self._bind(cfg, row["service"]))
            if bound is None:
                # expose every advertised service, not only curated ones.
                bound = {"family": row["service"], "base_family": None,
                         "variant": None}
                uncurated += 1
                unbound.setdefault(row["service"], set()).add(row["peer_id"])
            family = bound["family"]
            if (row["peer_id"], family) in diff_families:
                # published as not serving this model: no traffic, whatever it charges
                excluded_by_verdict += 1
                continue
            rhealth = _shared_family_health(
                route_health, provider_id, family, row["peer_id"])
            phealth = peer_health.get(row["peer_id"])
            route_until = _cooldown_until(rhealth)
            peer_until = _cooldown_until(phealth, peer=True)
            if now_ms < route_until or now_ms < peer_until:
                cooling_down += 1
                continue
            health_tier = max(_route_health_tier(rhealth),
                              _route_health_tier(phealth))
            if health_tier == 2:
                half_open += 1
            reachability_tier = _reachability_tier(
                row.get("last_reached_at"), now_ms)
            if reachability_tier == 2:
                stale_reachability += 1
            by_family.setdefault(family, []).append({
                **row, **bound,
                # Compare sellers by what they really charge, not by what they advertise.
                "_price_ratio": ratios.get(row["peer_id"], 1.0),
                "_health_tier": health_tier,
                "_route_health": rhealth,
                "_verdict": (verdicts.get((row["peer_id"], row["service"])) or {}).get("verdict"),
                "_verdict_read_at": (verdicts.get((row["peer_id"], row["service"])) or {}).get("read_at"),
                "_peer_health": phealth,
                "_reachability_tier": reachability_tier,
            })
        stats = self._store.route_stats()
        top_n = settings.get("antseed.offers_top_n")
        kept_rows: list[dict] = []
        for family, rows in by_family.items():
            for row in rows:
                route = stats.get(_route_reliability.route_key(provider_id, family, row["peer_id"])) or {}
                row["_latency_ms"] = route.get("latency_ms")
            kept_rows += _select_sellers(rows, top_n)
        self._stats["uncurated"] = uncurated
        self._stats["rejected_by_buyer"] = rejected_by_buyer
        self._stats["rejected_by_reputation"] = rejected_by_reputation
        self._stats["denied"] = denied
        self._stats["excluded_by_verdict"] = excluded_by_verdict
        self._stats["cooling_down"] = cooling_down
        self._stats["half_open"] = half_open
        self._stats["stale_reachability"] = stale_reachability
        self._stats["offers"] = len(kept_rows)
        if funded is not None:
            # Sellers still offered while suppressed: their open channels pay.
            self._stats["funded_channel_sellers"] = len({row["peer_id"] for row in kept_rows})
        # WHICH names are unbound, ranked — a count alone can't be curated against.
        self._stats["unbound_top"] = self._unbound_top(unbound)
        # #4a/#4c: reliability + latency + learned tool-incapability are derived on
        # the fly from route_observations (one query each per offers_sync, not per
        # candidate), keyed by route identity.
        incapable = self._store.tool_incapable_routes()
        offers = []
        for row in kept_rows:
            family = row["family"]
            # Curated family, curated BASE of an `@variant`, or — for a genuinely
            # uncurated name — whatever the live trait oracle can prove. Never a
            # guess: an unknown context stays unset (see _model_meta).
            meta = self._model_meta(row)
            rkey = _route_reliability.route_key(provider_id, family, row["peer_id"])
            rstat = stats.get(rkey) or {}
            # AntSeed rows carry no capability data, so supports_tools defaults to
            # true (else meets_req filters the whole peer market out of any tools
            # request). The default-true HOLE — a peer that accepts `tools` but
            # never function-calls returns a SILENT tools-less answer (no error,
            # no retry) — is closed by the LEARNED per-route signal: a route
            # observed to ignore tools (host_store.tool_incapable_routes) is dropped
            # from supports_tools, so meets_req filters it for tool requests while it
            # still serves non-tool requests. The learned-incapable verdict overrides
            # even a curated claim (the peer is the ground truth); everything else
            # (json_mode, curated caps) is unchanged.
            caps = {"supports_json_mode": True, **meta["capabilities"]}
            if rkey not in incapable:
                caps.setdefault("supports_tools", True)
            else:
                caps.pop("supports_tools", None)
            if row.get('protocol') == 'decisions':
                context = row.get('decision_context')
                caps = {'context': context} if type(context) is int and context > 0 else {}
                meta['traits'] = {'out_decisions': True}
            offers.append({
                "model_family": family,
                "protocol": row.get('protocol', 'chat'),
                # the curated family this offer resolved to — `model_family`
                # itself for a plain match, the base for a `<base>@<variant>`, and
                # None when nothing curated matched. Stamped so a policy can opt
                # into variants later without re-deriving the mapping.
                "base_family": row.get("base_family"),
                "quality_hint": meta["quality_hint"],
                # live model traits for an uncurated family, read pointwise by the
                # algebra's mfield fallback (config.live.lua). None when nothing
                # authoritative was found — never a placeholder.
                "traits": meta["traits"],
                "wire_model_id": row["service"],
                "seller_endpoint": cfg.get("base_url"),
                "price_in_usd_per_mtok": row["price_in"] * row["_price_ratio"],
                "price_out_usd_per_mtok": row["price_out"] * row["_price_ratio"],
                # as advertised, the basis of the seller's bill
                "seller_prices": {"in": row["price_in"], "out": row["price_out"],
                                  "cached_in": row.get("price_cached_in")},
                "est_tok_s": None,
                "capabilities": caps,
                # the browse-mode buyer disables auto-selection; the host pins
                # this exact peer per request (x-antseed-pin-peer) at call time.
                "peer_id": row["peer_id"],
                # seller in-flight cap, gated host-side per peer to avoid 429s.
                "max_concurrency": row.get("max_concurrency"),
                # peer's on-chain reputation (0-100), stamped on the offer and
                # read pointwise by the algebra as `field reputation_score`
                # (config.live.lua). None when unreported -> field default.
                "reputation_score": row.get("reputation"),
                # a live published SAME for this name that our own check does not
                # override; read by the algebra as `field model_verified`
                "model_verified": _verified(row),
                # the discovery cache keeps the offer for a while: the field stops
                # counting at the end of the verdict's 24 hours, whatever the cache holds
                "model_verified_until_ms": (row["_verdict_read_at"] + self.VERDICT_MAX_AGE_MS
                                            if _verified(row) else None),
                "seller_stake_ants": _fresh_seller_stake(row, now_ms),
                # host-measured reliability for THIS route, stamped like price and
                # read pointwise by the algebra (offer.success_rate, llm-router
                # #14). None until observed -> algebra default/engine fallback.
                "success_rate": rstat.get("success_rate"),
                # host-measured latency for THIS route, stamped like success_rate
                # and read pointwise by the algebra (offer.latency_ms). None until
                # observed -> field default (optimistically routable, learns down
                # on its first slow call). Lets a policy route by speed.
                "latency_ms": rstat.get("latency_ms"),
            })
            if funded is not None:
                # admits it through the host envelope's funding clause below its floor
                offers[-1]["channel_funded"] = True
                offers[-1]["channel_headroom_micro_usdc"], deadline_ms = funded[row["peer_id"]]
                # the core drops the offer at ranking once the channel's deadline
                # passes, however long the discovery cache keeps it
                offers[-1]["expires_at_ms"] = deadline_ms
        return offers

    def _funded_channel_peers(self, pid: str) -> "dict[str, tuple[int, int]]":
        """{peer_id: (micro-USDC left, deadline ms)} for sellers whose open channel
        of buyer proxy `pid` can still pay a call. One bounded read for every proxy
        at most every 15 s, as this runs inside rank; a store error offers none.
        Channels past their deadline drop out of the cached read."""
        if time.monotonic() >= self._funded_expire:
            self._funded = read_funded_channels(self.provider_ids, self._store) or {}
            self._funded_expire = time.monotonic() + 15
        return undrained(pid, self._funded.get(pid, {}))

    def snapshot_stats(self) -> dict:
        # Build the family index if no poll has yet, so the ambiguity audit (a
        # family silently unbound by a catalog name collision) is always reported,
        # not only once the market has been read.
        self._canon_models()
        return dict(self._stats)

    def _refresh_wallet_health(self) -> str:
        """Classify the buyer's serving health from the last few per-attempt
        observations, and warn once per transition when the provider is WEDGED:
        offers were ranked (the router did hand out antseed routes) yet the last
        WEDGE_CONSECUTIVE_FAILURES attempts all failed. That is the signature of
        the 402 loop the funds tourniquet suppresses — if it shows up anyway the
        cause is something the balance gate cannot see (a dead proxy, a wedged
        peer, a stale pin), so it deserves an operator-visible flag rather than a
        silent zero-success day.

        Runs off the request path (from `balances()`, once per refresh tick), not
        inside offers_sync — the rank hot path takes no extra query for it."""
        if not self._stats.get("offers"):
            # Nothing was offered (suppressed, stale market, or genuinely idle):
            # failures cannot be blamed on us handing out unpayable routes.
            # Reads the CURRENT-state flag, not `suppressed_no_funds`: that
            # counter is monotonic, so once it had ticked even once every later
            # tick reported "suppressed" — attributing a dead sidecar or an idle
            # hour to a funds problem the escrow may not have.
            health = "suppressed" if self._stats.get("suppressed") else "idle"
        else:
            # Per PROVIDER id, not `self.name`. They coincide for the default
            # single-proxy catalog, which is the only reason this ever worked:
            # `route_observations` is keyed by provider id, so a second buyer
            # proxy (`antseed_cheap`) wrote rows this lookup could never see.
            recent: list[bool] = []
            health = None
            for pid in self.provider_ids:
                rows = self._store.provider_recent_ok(
                    pid, limit=WEDGE_CONSECUTIVE_FAILURES)
                if len(rows) >= WEDGE_CONSECUTIVE_FAILURES and not any(rows):
                    health = "wedged"      # any wedged proxy wedges the source
                    break
                recent.extend(rows)
            if health is None:
                health = "ok" if recent else "unknown"
        if health == "wedged" and self._stats.get("wallet_health") != "wedged":
            _log.warning(
                "antseed wedged: last %d routed attempts all failed while offers "
                "were ranked (deposits_available=%s) — check escrow, the buyer "
                "proxy and the session pin",
                WEDGE_CONSECUTIVE_FAILURES, self._stats.get("deposits_available"))
        self._stats["wallet_health"] = health
        return health

    # ---- full-market book (dashboard only) --------------------------------

    BOOK_TOP_N = 3

    def market_book(self) -> dict:
        """Read-only full-market view for the dashboard: per curated family,
        the BOOK_TOP_N cheapest peer rows plus every pinned-peer row (the
        pinned peer is what the router can actually call, so it's always
        shown even when it isn't among the cheapest). Never feeds ranking."""
        pinned: dict[str, list[str]] = {}
        for pid in self.provider_ids:
            peer = self._pinned_peer(pid)
            if peer:
                pinned.setdefault(peer, []).append(pid)

        verdicts, reads = self._verdicts(), self._verdict_reads()
        by_family: dict[str, list[dict]] = {}
        for row in self._load_market():
            family = None
            for cfg in self._providers.values():
                family = self._family_for(cfg, row["service"])
                if family:
                    break
            # uncurated services are shown under their raw wire name, not hidden
            if family is None:
                family = row["service"]
            by_family.setdefault(family, []).append(row)

        # a DIFF excludes the seller for the family of any name it carries
        # (the same exclusions as offers_sync: also for a name no longer advertised)
        excluded = set().union(*(self._diff_families(cfg, verdicts) for cfg in self._providers.values()))
        rows_out: list[dict] = []
        families: dict[str, dict] = {}
        for family, rows in by_family.items():
            rows.sort(key=lambda r: (r["price_in"], r["price_out"]))
            keep, seen = [], set()
            for r in rows:
                key = (r["peer_id"], r["service"])
                if key in seen:
                    continue
                if len(keep) >= self.BOOK_TOP_N and r["peer_id"] not in pinned:
                    continue
                seen.add(key)
                keep.append(r)
            families[family] = {"sellers_total": len({
                (r["peer_id"], r["service"]) for r in rows})}
            for r in keep:
                tradable_via = []
                for pid in pinned.get(r["peer_id"], []):
                    cap = self._providers[pid].get("market_price_cap") or {}
                    if (r["price_in"] <= float(cap.get("input", float("inf")))
                            and r["price_out"] <= float(cap.get("output", float("inf")))):
                        tradable_via.append(pid)
                rows_out.append({
                    "model_family": family,
                    "seller": r["peer_id"],
                    "wire_model_id": r["service"],
                    "price_in": r["price_in"],
                    "price_out": r["price_out"],
                    "last_seen": r.get("last_seen"),
                    "last_reached_at": r.get("last_reached_at"),
                    "pinned_by": pinned.get(r["peer_id"], []),
                    "tradable_via": tradable_via,
                    # what the auditors published, also for an offer it excludes
                    "published_verdict": {
                        "verdict": (verdicts.get((r["peer_id"], r["service"])) or {}).get("verdict"),
                        "excluded": (r["peer_id"], family) in excluded,
                        "valid_until_epoch": (verdicts.get((r["peer_id"], r["service"])) or {}).get(
                            "valid_until_epoch"),
                        # when the verdict shown was read; without one, the seller's last read
                        "read_at": (verdicts.get((r["peer_id"], r["service"])) or {}).get("read_at")
                                   or reads.get(r["peer_id"]),
                    },
                })
        from decision_protocol import known_decision_model
        rows_out = [r for r in rows_out if not known_decision_model(r['wire_model_id'])
                    and r['wire_model_id'] not in self._decision_names]
        for pid in self.provider_ids:
            health = self._store.marketplace_route_health(pid, window_ms=ROUTE_HEALTH_WINDOW_MS)
            routes = health.get("routes") or {}
            for row in rows_out:
                if row.get("category") == "decision":
                    continue
                route = routes.get(_route_reliability.route_key(pid, row["model_family"], row["seller"])) or {}
                published = row["published_verdict"]
                trust = 0 if published["excluded"] else model_trust(route, published["verdict"])
                if trust == 0 and pid in row["tradable_via"]:
                    row["tradable_via"].remove(pid)
                row.setdefault("model_verification", {})[pid] = {
                    "trust": trust,
                    "matches": route.get("model_matches", 0),
                    "mismatches": route.get("model_mismatches", 0),
                }
            for offer in self.offers_sync(pid, durable_health=health):
                if offer.get('protocol') != 'decisions':
                    continue
                family = offer['model_family']
                rows_out.append({'model_family': family, 'category': 'decision',
                    'seller': offer['peer_id'], 'wire_model_id': offer['wire_model_id'],
                    'price_in': offer['price_in_usd_per_mtok'], 'price_out': offer['price_out_usd_per_mtok'],
                    'pinned_by': [], 'tradable_via': [pid]})
                families[family] = {'category': 'decision', 'meta': {'out_decisions': True},
                    'sellers_total': sum(r['model_family'] == family for r in rows_out)}
        return {"rows": rows_out, "families": families,
                "fetched_at": int(time.time())}

    # ---- ProviderSource capabilities -------------------------------------

    async def pricing(self) -> list[Price]:
        await self._refresh_decisions()
        await asyncio.to_thread(self.refresh_verdicts)
        prices: list[Price] = []
        for pid in self.provider_ids:
            for o in self.offers_sync(pid):
                prices.append({
                    "provider_id": pid,
                    "served_model_id": o["wire_model_id"],
                    "model_family": o["model_family"],
                    "price_in_usd_per_mtok": o["price_in_usd_per_mtok"],
                    "price_out_usd_per_mtok": o["price_out_usd_per_mtok"],
                })
        # A request may have cached a shortlist that differs from the one just built, so
        # comparing refreshes cannot tell what the cache holds: drop it every time.
        self._verdicts_changed = True
        return prices

    # `fetched_at` is the SIDECAR's clock, so a little future is ordinary
    # container skew. More than this must NOT be clamped to "age 0": the
    # freshness test is `age <= bound`, so that would make the row fresh forever
    # — exactly the never-expiring signal the bound exists to remove.
    CLOCK_SKEW_ALLOWANCE_S = 120

    @classmethod
    def _status_age_s(cls, status: "dict | None") -> "float | None":
        """Seconds since the sidecar wrote this buyer_status row, or None when it
        carries no USABLE stamp (`fetched_at` is epoch MILLISECONDS)."""
        raw = (status or {}).get("fetched_at")
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return None
        age = time.time() - float(raw) / 1000.0
        if age < -cls.CLOCK_SKEW_ALLOWANCE_S:
            return None
        return max(0.0, age)

    @classmethod
    def _status_is_fresh(cls, status: "dict | None") -> bool:
        """The sidecar rewrites buyer_status every 60s. STALE_AFTER_S of silence
        means it has stopped, and a row nobody is updating is not a balance — the
        escrow it reports keeps being spent against by traffic nobody is
        recording. Same bound the market book already applies to peer_offers."""
        age = cls._status_age_s(status)
        return age is not None and age <= STALE_AFTER_S

    def credits_seed(self) -> dict[str, float]:
        """{provider_id -> last-known spendable escrow}, straight from the durable
        buyer_status row — no network, no refresh tick.

        Published into the engine's `__credits|<pid>` slot at STARTUP, before the
        app serves traffic. The host envelope gates antseed on `credits >= 1.0`
        and the engine's `credits` field defaults to 0, so that clause fails
        CLOSED: a fresh pod that has not yet completed a balances refresh would
        reject every antseed candidate until the first tick (up to 300s). Seeding
        from the last known status closes that hole without weakening the gate.

        A STALE row is skipped rather than seeded. This function exists to defeat
        the envelope's fail-closed cold start, so an unbounded-age row here is
        the one place a dead sidecar could re-open the gate on a pod that has
        observed nothing at all — leaving the gate closed is the safe direction,
        and the first healthy refresh tick opens it a few minutes later."""
        out: dict[str, float] = {}
        for pid in self.provider_ids:
            status = self._store.buyer_status(pid)
            if not self._status_is_fresh(status):
                if status:
                    _log.warning("antseed: not seeding credits for %s — its "
                                 "buyer_status is stale (>%ds); the funding gate "
                                 "stays closed until a fresh status arrives",
                                 pid, STALE_AFTER_S)
                continue
            available = as_float((status or {}).get("deposits_available"))
            if available is not None:
                out[pid] = available
        return out

    async def balances(self) -> dict[str, Balance]:
        """Per-proxy escrow, and — via `sources.push_credits` — the value the host
        envelope's `credits >= 1.0` clause gates on.

        A missing or STALE status publishes 0, it does not skip. Skipping looks
        harmless and is not: `push_credits` only ever overwrites, so a pid left
        out keeps whatever was last published in `__credits|<pid>` FOREVER. A
        dead sidecar plus an escrow drained by settlements is a realistic pair,
        and it left the engine holding the last healthy number with no TTL —
        belt and braces both failing open together, which is how the 402 storm
        this whole path exists to prevent comes back. `credits` means "money we
        can PROVE is spendable", and a row nobody is writing proves nothing."""
        # Off the request path and after this tick's pricing()/offers_sync, so the
        # offer counts it reads are current.
        self._refresh_wallet_health()
        out = self.credits()
        rpc = _wallet_rpc_url()
        for bal in out.values():
            addr = bal["detail"].get("wallet")
            if rpc and addr:
                bal["detail"].update(await _fetch_chain_balances(rpc, addr))
        return out

    def credits(self) -> dict[str, Balance]:
        """Per-proxy escrow from buyer_status, by the rules of `balances()`, without
        its on-chain wallet read and wallet health: only what the host envelope's
        funding clause gates on. Store reads only, so it is cheap to run often."""
        out: dict[str, Balance] = {}
        for pid in self.provider_ids:
            data = self._store.buyer_status(pid)
            fresh = self._status_is_fresh(data)
            available = None
            if fresh:
                available = decimal_amount((data or {}).get("deposits_available"))
            stale = bool(data) and not fresh
            if stale and pid not in self._stale_warned:
                # once per stale spell: this runs on every credits tick
                _log.warning("antseed: %s buyer_status is stale (>%ds) — "
                             "publishing 0 credits so the funding gate closes; "
                             "is the sidecar alive?", pid, STALE_AFTER_S)
            if stale:
                self._stale_warned.add(pid)
            else:
                self._stale_warned.discard(pid)
            if available is None:
                out[pid] = {
                    "kind": "deposits_usdc",
                    "value": Decimal(0),
                    # `unproven` distinguishes this from a genuinely empty escrow
                    # for anything reading the detail (the dashboard, /x/market).
                    "detail": {"unproven": True,
                               "reason": "stale buyer_status" if data else
                                         "no buyer_status row",
                               "status_age_s": self._status_age_s(data)},
                    "fetched_at": int(time.time()),
                }
                continue
            detail = {"reserved": data.get("deposits_reserved"),
                      "wallet": data.get("wallet_address"),
                      "connection": data.get("connection_state")}
            out[pid] = {
                "kind": "deposits_usdc",
                "value": available,
                "detail": detail,
                "fetched_at": int(data["fetched_at"] / 1000),
            }
        return out
