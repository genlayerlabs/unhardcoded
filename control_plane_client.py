"""Client for an external control plane ("bring your own control plane").

An operator can front this router with a separate control plane that owns
consumer keys and per-tenant provider credentials (any service speaking the
small HTTP contract below). The feature is OFF unless both CONTROL_PLANE_URL
and CONTROL_PLANE_INTERNAL_SECRET are set; nothing in this module assumes any
particular control-plane implementation.

Contract (all requests carry the shared secret in `x-internal-secret`):
  GET {CONTROL_PLANE_URL}/internal/keys/resolve?sha256=<64hex>
      -> {"active": bool, "consumer": str, "tenant_id": int,
          "rate_per_min": int|null, "burst": int|null,
          "rate_limit_guidance"?: str, "rate_limit_help_url"?: str}
      Optional guidance (up to 512 characters) and help URL (absolute HTTP(S),
      up to 2048 characters) become `error.guidance` and `error.help_url` on
      caller_rate_limit responses. Supply only caller-facing content.
  GET {CONTROL_PLANE_URL}/internal/tenants/<id>/provider-env
      -> {"env": {ENV_NAME: secret, ...}}
  GET {CONTROL_PLANE_URL}/internal/tenants/<t>[/projects/<p>/environments/<e>]/routes/<slug>
      -> the published route, optionally with the key's limits:
         "key": {"id", "subject": "g:<n>"|"k:<n>", "labels"},
         "limits": {"monthly_budget_usd", "rate_per_min", "burst"}

The module is a leaf (no imports from auth_proxy/shim) shared by the ingress
(key resolution) and the router (per-tenant provider env). Secrets are never
logged — events carry env NAMES and tenant ids only.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

from env_coerce import env_int

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

log = logging.getLogger("llm-router-control-plane")

CONTROL_PLANE_URL = os.getenv("CONTROL_PLANE_URL", "").rstrip("/")
CONTROL_PLANE_INTERNAL_SECRET = os.getenv("CONTROL_PLANE_INTERNAL_SECRET", "")
ALLOW_INSECURE_HTTP = os.getenv("CP_ALLOW_INSECURE_HTTP", "0").lower() in {"1", "true", "yes"}
TRUSTED_PROXY_COUNT = max(0, env_int("TRUSTED_PROXY_COUNT", 0))
_ALLOWED_IPS_MAX = 256  # Cloud allows 50; this only bounds what a cached entry can hold
RESOLVE_TTL_S = float(os.getenv("CP_RESOLVE_TTL_S", "60"))
NEGATIVE_TTL_S = float(os.getenv("CP_NEGATIVE_TTL_S", "15"))
RESOLVE_STALE_GRACE_S = float(os.getenv("CP_RESOLVE_STALE_GRACE_S", "300"))
TENANT_ENV_TTL_S = float(os.getenv("CP_TENANT_ENV_TTL_S", "120"))
TENANT_ENV_STALE_GRACE_S = float(os.getenv("CP_TENANT_ENV_STALE_GRACE_S", "600"))
ENV_ALLOWLIST = {
    name.strip()
    for name in os.getenv(
        "CP_ENV_ALLOWLIST",
        "OPENAI_API_KEY,OPENROUTER_API_KEY,ANTHROPIC_API_KEY,GEMINI_API_KEY",
    ).split(",")
    if name.strip()
}

CONNECTION_REF_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
# Set only by the ingress, from the published limits.
MAX_OUTPUT_HEADER = "x-unhardcoded-max-output-tokens"
MAX_OUTPUT_RE = re.compile(r"[1-9][0-9]{0,18}")
# Ingress -> router: serve the call with the scope's own credentials only, because
# the shared scope has nothing left to pay a managed provider with.
OWN_KEYS_ONLY_HEADER = "x-unhardcoded-own-keys-only"
# A route older routers do not have, so that they refuse the call instead of ignoring
# the restriction and dispatching a managed provider: the ingress asks for own
# credentials only by prefixing the path with this.
OWN_KEYS_PREFIX = "/_internal/own-keys-only"
# Router -> ingress: the scope has no own credential that can serve this call.
OWN_KEYS_UNAVAILABLE_HEADER = "x-unhardcoded-own-keys-unavailable"
# Router -> ingress: "tenant" when the scope has no managed provider, so a call
# without final metadata is still known to have used tenant credentials.
CREDENTIAL_ORIGIN_HEADER = "x-unhardcoded-credential-origin"
# Router -> ingress: the tenant connection of the attempt that started streaming.
CONNECTION_REF_HEADER = "x-unhardcoded-connection-ref"
# Router -> ingress: "in,out" USD per Mtok of the attempt that started streaming.
STREAM_PRICE_HEADER = "x-unhardcoded-stream-price"

_RESOLVE_CACHE_MAX = 4096
_TIMEOUT = httpx.Timeout(3.0, connect=1.5)


def enabled() -> bool:
    return bool(CONTROL_PLANE_URL and CONTROL_PLANE_INTERNAL_SECRET)


def internal_secret_ok(headers: Mapping[str, str]) -> bool:
    """Validate an inbound `x-internal-secret` header. False when the shared
    secret is unconfigured — callers must treat that as 'feature hidden'."""
    if not CONTROL_PLANE_INTERNAL_SECRET:
        return False
    return secret_equal(headers.get("x-internal-secret") or "", CONTROL_PLANE_INTERNAL_SECRET)


def secret_equal(presented: str, expected: str) -> bool:
    """Constant-time compare over UTF-8 bytes: hmac.compare_digest raises
    TypeError on non-ASCII str, which would turn a junk header into a 500."""
    return hmac.compare_digest(str(presented).encode(), str(expected).encode())


@dataclass
class ResolvedKey:
    active: bool
    consumer: str | None
    tenant_id: int | None
    rate_per_min: int | None
    burst: int | None
    fetched_at: float  # time.monotonic()
    scope_version: int = 1
    project_id: int | None = None
    environment_id: int | None = None
    rate_limit_guidance: str | None = None
    rate_limit_help_url: str | None = None
    # Networks the key may be used from; empty means no restriction. Parsed once
    # per resolve and checked against each request's own address.
    allowed_ips: tuple[IPNetwork, ...] = ()


_resolve_cache: dict[str, ResolvedKey] = {}  # sha256 hex -> entry (positive AND negative)
_resolve_inflight: dict[str, asyncio.Future] = {}
_tenant_env_cache: dict[int, tuple[dict[str, str], float]] = {}
_TENANT_ENV: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "cp_tenant_env", default=None
)
_client: httpx.AsyncClient | None = None
_collision_logged: set[str] = set()


def trusted_transport_ok(url: str) -> bool:
    """Bridge secrets require TLS; local HTTP requires explicit operator opt-in."""
    try:
        parsed = urlsplit(url)
        return bool(parsed.hostname and not parsed.username and not parsed.password
                    and not parsed.query and not parsed.fragment
                    and (parsed.scheme == "https" or (parsed.scheme == "http" and ALLOW_INSECURE_HTTP)))
    except ValueError:
        return False


def _get_client() -> httpx.AsyncClient:
    global _client
    if not trusted_transport_ok(CONTROL_PLANE_URL):
        raise httpx.UnsupportedProtocol("Control-plane bridge requires HTTPS")
    if _client is None:
        _client = httpx.AsyncClient(timeout=_TIMEOUT)
    return _client


def sha256_hex(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _entry_ttl(entry: ResolvedKey) -> float:
    return RESOLVE_TTL_S if entry.active else NEGATIVE_TTL_S


def _evict_if_full() -> None:
    if len(_resolve_cache) < _RESOLVE_CACHE_MAX:
        return
    now = time.monotonic()
    expired = [k for k, e in _resolve_cache.items() if now - e.fetched_at > _entry_ttl(e)]
    for k in expired:
        _resolve_cache.pop(k, None)
    if len(_resolve_cache) >= _RESOLVE_CACHE_MAX:
        _resolve_cache.clear()


def _optional_public_text(value: Any, max_length: int) -> str | None:
    if not isinstance(value, str) or len(value) > max_length:
        return None
    value = value.strip()
    return value if value and value.isprintable() else None


def _rate_limit_help_url(value: Any) -> str | None:
    url = _optional_public_text(value, 2048)
    if url is None or any(char.isspace() or char == "\\" for char in url):
        return None
    try:
        parsed = urlsplit(url)
        if (parsed.scheme in ("http", "https") and parsed.hostname
                and parsed.username is None and parsed.password is None):
            return url
    except ValueError:
        pass
    return None


def _normalize_network(network: IPNetwork) -> IPNetwork:
    """An IPv4-mapped IPv6 range (::ffff:a.b.c.d/96+) becomes the IPv4 range."""
    if isinstance(network, ipaddress.IPv6Network) and network.prefixlen >= 96 \
            and network.network_address.ipv4_mapped is not None:
        return ipaddress.IPv4Network(
            (network.network_address.ipv4_mapped, network.prefixlen - 96))
    return network


def parse_allowed_ips(value: Any) -> tuple[IPNetwork, ...] | None:
    """A key's address list: networks, () for no restriction, None when the list
    is malformed, JSON null included (the caller must then refuse the key, never
    leave it open). Only an absent field is "no list": the caller defaults it to []."""
    if not isinstance(value, list) or len(value) > _ALLOWED_IPS_MAX:
        return None
    out: list[IPNetwork] = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip() or len(entry) > 64:
            return None
        try:
            out.append(_normalize_network(ipaddress.ip_network(entry.strip(), strict=False)))
        except ValueError:
            return None
    return tuple(out)


# An address as a proxy writes it: v4, v4:port, v6, [v6], [v6]:port, each IPv6 with
# an optional %zone. The whole text must match, so nothing after the address is ignored.
_ADDRESS_FORM = re.compile(
    r"(?:(?P<v4>\d{1,3}(?:\.\d{1,3}){3})(?::(?P<port4>\d{1,5}))?"
    r"|(?P<bare6>[0-9A-Fa-f:.]+(?:%[A-Za-z0-9_.-]+)?)"
    r"|\[(?P<v6>[0-9A-Fa-f:.]+(?:%[A-Za-z0-9_.-]+)?)\](?::(?P<port6>\d{1,5}))?)")


def normalize_address(value: Any) -> IPAddress | None:
    """A textual address as an ip_address, IPv4-mapped IPv6 as IPv4; None if it is not one."""
    if not isinstance(value, str):
        return None
    match = _ADDRESS_FORM.fullmatch(value.strip())
    if match is None:
        return None
    text = match["v4"] or match["v6"] or match["bare6"]
    port = match["port4"] or match["port6"]
    if port is not None and int(port) > 65535:
        return None
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def client_address(headers: Any, peer: str | None, trusted_proxies: int) -> IPAddress | None:
    """The caller's address. With no trusted proxy it is the peer's. Otherwise it
    is the Nth entry from the right of X-Forwarded-For, which the nearest trusted
    proxy appended: the leftmost entries are the caller's to forge. Fewer entries
    than trusted proxies, or an entry that is no address, leave it unknown."""
    if trusted_proxies <= 0:
        return normalize_address(peer)
    values = headers.getlist("x-forwarded-for") if hasattr(headers, "getlist") \
        else [headers.get("x-forwarded-for") or ""]
    entries = [part for value in values for part in str(value).split(",")]
    if len(entries) < trusted_proxies:
        return None
    return normalize_address(entries[-trusted_proxies])


def address_allowed(allowed: tuple[IPNetwork, ...], address: IPAddress | None) -> bool:
    if not allowed:
        return True
    if address is None:
        return False
    return any(address.version == network.version and address in network for network in allowed)


def _parse_resolved(data: Any) -> ResolvedKey:
    if not isinstance(data, dict):
        data = {}

    def _opt_int(value: Any) -> int | None:
        try:
            out = int(value)
        except (TypeError, ValueError):
            return None
        return out if out > 0 else None

    consumer = str(data.get("consumer") or "").strip() or None
    active = bool(data.get("active")) and consumer is not None and _opt_int(data.get("tenant_id")) is not None
    version = data.get("scope_version", 1)
    project_id, environment_id = data.get("project_id"), data.get("environment_id")
    if type(version) is not int or version not in (1, 2):
        active = False
    elif version == 2:
        if any(type(value) is not int or value <= 0 for value in (project_id, environment_id)):
            active = False
    elif project_id is not None or environment_id is not None:
        active = False  # Never downgrade a partial scoped identity to tenant-wide.
    allowed_ips = parse_allowed_ips(data.get("allowed_ips", []))
    if allowed_ips is None:
        active = False  # A malformed list is never read as "unrestricted".
    return ResolvedKey(
        active=active,
        consumer=consumer if active else None,
        tenant_id=_opt_int(data.get("tenant_id")) if active else None,
        rate_per_min=_opt_int(data.get("rate_per_min")) if active else None,
        burst=_opt_int(data.get("burst")) if active else None,
        fetched_at=time.monotonic(),
        scope_version=version if active else 1,
        project_id=project_id if active and version == 2 else None,
        environment_id=environment_id if active and version == 2 else None,
        rate_limit_guidance=_optional_public_text(data.get("rate_limit_guidance"), 512) if active else None,
        rate_limit_help_url=_rate_limit_help_url(data.get("rate_limit_help_url")) if active else None,
        allowed_ips=allowed_ips if active and allowed_ips else (),
    )


async def _fetch_resolve(digest: str) -> ResolvedKey | None:
    """One HTTP resolve. Returns the parsed entry (positive or negative) on a
    definitive control-plane answer, None on transport error / 5xx."""
    try:
        resp = await _get_client().get(
            f"{CONTROL_PLANE_URL}/internal/keys/resolve",
            params={"sha256": digest, "scope_version": "2", "automatic_version": "1",
                    "allowed_ips_version": "1"},
            headers={"x-internal-secret": CONTROL_PLANE_INTERNAL_SECRET},
        )
    except httpx.HTTPError as exc:
        log.warning(json.dumps({"event": "cp_resolve_error", "error": type(exc).__name__}))
        return None
    if resp.status_code >= 500:
        log.warning(json.dumps({"event": "cp_resolve_error", "status": resp.status_code}))
        return None
    if resp.status_code != 200:
        # 403 (secret mismatch) etc. — a definitive "no": cache as negative so a
        # misconfigured secret can't turn into a per-request CP hammer.
        log.warning(json.dumps({"event": "cp_resolve_rejected", "status": resp.status_code}))
        return _parse_resolved({})
    try:
        return _parse_resolved(resp.json())
    except ValueError:
        return _parse_resolved({})


async def resolve_key(digest: str) -> ResolvedKey | None:
    """Resolve a key digest against the control plane, with caching.

    Returns None when the feature is off or the CP is unreachable with no
    usable cache (the caller should 401). A stale positive entry is served for
    up to RESOLVE_STALE_GRACE_S past its TTL, but ONLY when the CP is
    unreachable — a definitive answer always replaces the cache. Negative
    entries never get grace.
    """
    if not enabled():
        return None
    now = time.monotonic()
    cached = _resolve_cache.get(digest)
    if cached is not None and now - cached.fetched_at <= _entry_ttl(cached):
        return cached

    pending = _resolve_inflight.get(digest)
    if pending is not None:
        return await asyncio.shield(pending)

    future: asyncio.Future = asyncio.get_running_loop().create_future()
    _resolve_inflight[digest] = future
    try:
        fresh = await _fetch_resolve(digest)
        if fresh is not None:
            _evict_if_full()
            _resolve_cache[digest] = fresh
            result: ResolvedKey | None = fresh
        elif (
            cached is not None
            and cached.active
            and now - cached.fetched_at <= RESOLVE_TTL_S + RESOLVE_STALE_GRACE_S
        ):
            log.warning(json.dumps({"event": "cp_resolve_stale_grace", "consumer": cached.consumer}))
            result = cached
        else:
            _resolve_cache.pop(digest, None)
            result = None
        future.set_result(result)
        return result
    except BaseException as exc:
        future.set_exception(exc)
        raise
    finally:
        _resolve_inflight.pop(digest, None)


async def tenant_env(tenant_id: int) -> dict[str, str]:
    """Cached BYO provider env for a tenant, filtered through ENV_ALLOWLIST.
    A missing map is an empty tenant credential set, never platform credentials."""
    if not enabled():
        return {}
    now = time.monotonic()
    cached = _tenant_env_cache.get(tenant_id)
    if cached is not None and now - cached[1] <= TENANT_ENV_TTL_S:
        return cached[0]
    try:
        resp = await _get_client().get(
            f"{CONTROL_PLANE_URL}/internal/tenants/{int(tenant_id)}/provider-env",
            headers={"x-internal-secret": CONTROL_PLANE_INTERNAL_SECRET},
        )
        resp.raise_for_status()
        raw = resp.json().get("env")
        if not isinstance(raw, dict):
            raise ValueError("invalid credential map")
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        if cached is not None and now - cached[1] <= TENANT_ENV_TTL_S + TENANT_ENV_STALE_GRACE_S:
            log.warning(json.dumps({"event": "tenant_env_stale_grace", "tenant_id": tenant_id}))
            return cached[0]
        log.warning(json.dumps({
            "event": "tenant_env_fallback", "tenant_id": tenant_id, "error": type(exc).__name__,
        }))
        return {}
    env = {
        str(k): str(v)
        for k, v in (raw or {}).items()
        if str(k) in ENV_ALLOWLIST and isinstance(v, str) and v
    }
    _tenant_env_cache[tenant_id] = (env, now)
    return env


def _connection_refs(value) -> dict[str, str]:
    """Only labels usage, so a malformed entry is dropped instead of refusing the credentials."""
    return {slot: ref for slot, ref in (value.items() if isinstance(value, dict) else ())
            if isinstance(ref, str) and CONNECTION_REF_RE.fullmatch(ref)}


async def tenant_connections(
    tenant_id: int, allowed_env: set[str], *, project_id=None, environment_id=None, require_fresh=False,
) -> tuple[dict, dict, tuple[str, ...], dict[str, str]]:
    """Fresh credential scope with tenant credentials or explicit operator grants.
    The loaded catalog, not a second hardcoded list, declares credential names.
    An unavailable control plane grants nothing; no stale authorization."""
    if not enabled():
        if require_fresh or project_id is not None or environment_id is not None:
            raise RouteUnavailable("Scoped credentials unavailable.")
        return {}, {}, (), {}
    scoped = project_id is not None or environment_id is not None
    if scoped and any(type(value) is not int or value <= 0 for value in (project_id, environment_id)):
        raise RouteUnavailable("Invalid credential scope.")
    path = (f"/internal/tenants/{tenant_id}/projects/{project_id}/environments/{environment_id}/provider-env"
            if scoped else f"/internal/tenants/{int(tenant_id)}/provider-env")
    try:
        response = await _get_client().get(
            f"{CONTROL_PLANE_URL}{path}",
            headers={"x-internal-secret": CONTROL_PLANE_INTERNAL_SECRET})
        if response.status_code == 403 and (scoped or require_fresh):
            raise CredentialsWithheld("Scoped credentials withheld.")
        response.raise_for_status()
        data = response.json()
        if scoped:
            _validate_scope(data, tenant_id, project_id, environment_id)
        raw, connections = data.get('env'), data.get('connections', {})
        if not isinstance(raw, dict) or not isinstance(connections, dict):
            raise ValueError('invalid connection scope')
        managed = ()
        if scoped:
            grants = data.get('managed_providers', [])
            if (not isinstance(grants, list) or len(grants) > 128
                    or any(not isinstance(pid, str) or not pid for pid in grants)
                    or len(set(grants)) != len(grants)):
                raise ValueError('invalid managed provider authorization')
            managed = tuple(grants)
        return ({k: v for k, v in raw.items() if k in allowed_env and isinstance(v, str) and v},
                {p: connections[p] for p in ('bedrock', 'antseed', 'openai_compatible', 'chatgpt')
                 if isinstance(connections.get(p), dict)}, managed,
                _connection_refs(data.get('connection_refs')))
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        if scoped or require_fresh:
            raise RouteUnavailable("Scoped credentials unavailable.") from exc
        return {}, {}, (), {}


async def probe_connection(tenant_id: int, provider_id: str, connection_ref: str, *,
                           auth_env: str | None, structured: str | None) -> tuple[dict, dict]:
    """Fetch one saved connection for an explicit probe without caching or fallback."""
    if not enabled():
        raise RouteUnavailable("Saved connection unavailable.")
    identity = {"provider_id": provider_id, "connection_ref": connection_ref}
    try:
        response = await _get_client().post(
            f"{CONTROL_PLANE_URL}/internal/tenants/{int(tenant_id)}/provider-connections/probe-credentials",
            json=identity, headers={"x-internal-secret": CONTROL_PLANE_INTERNAL_SECRET},
        )
        response.raise_for_status()
        data = response.json()
        if (not isinstance(data, dict) or type(data.get("tenant_id")) is not int
                or data["tenant_id"] != tenant_id
                or any(data.get(k) != v for k, v in identity.items())):
            raise ValueError("Mismatched saved connection")
        raw, connections = data.get("env"), data.get("connections", {})
        if not isinstance(raw, dict) or not isinstance(connections, dict):
            raise ValueError("Invalid saved connection credentials")
        if structured is not None:
            credential = connections.get(structured)
            return {}, {structured: credential} if isinstance(credential, dict) else {}
        token = raw.get(auth_env)
        return {auth_env: token} if auth_env and isinstance(token, str) and token else {}, {}
    except (httpx.HTTPError, ValueError) as exc:
        raise RouteUnavailable("Saved connection unavailable.") from exc


def activate_tenant_env(env: dict[str, str] | None) -> contextvars.Token:
    return _TENANT_ENV.set(env)


def reset_tenant_env(token: contextvars.Token) -> None:
    _TENANT_ENV.reset(token)


def env_get(name: str) -> str | None:
    """Tenant credentials are a closed set. Only operator calls use process env."""
    override = _TENANT_ENV.get()
    if override is not None:
        return override.get(name)
    return os.environ.get(name)


class RouteUnavailable(RuntimeError):
    pass


_ROUTE_SLUG_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,79}")


class RouteNotAllowed(RouteUnavailable):
    """The route is live, but the calling key may not use it.

    The control plane says so with a 403 whose body has `reason:
    "route_not_allowed"` and, when the key is bound, `allowed_route` (the slug
    of the one route it may call). Subclasses RouteUnavailable so an ingress
    that does not know the difference still refuses the call."""

    def __init__(self, allowed_route: str | None = None):
        self.allowed_route = allowed_route
        super().__init__(f"This key can call only route:{allowed_route}." if allowed_route
                         else "This key may not use this route.")


class RouteRequestInvalid(RouteUnavailable):
    """The caller must change `model`: retrying the same request cannot succeed."""

    def __init__(self, status: int, code: str, message: str):
        self.status, self.code = status, code
        super().__init__(message)


def _invalid_route_request(response, name: str) -> RouteRequestInvalid | None:
    if getattr(response, "status_code", None) != 404:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    reason = data.get("reason") if isinstance(data, dict) else None
    if reason == "no_default_route":
        return RouteRequestInvalid(400, "model_required", (
            'Set "model" to a published route, for example "model": "route:production". It is required because '
            "this key has no default route. GET /v1/models lists the routes this key can call."))
    if reason == "route_alias_unavailable" and name != "__key_default__":
        return RouteRequestInvalid(404, "route_not_found", (
            f"The key group of this key replaces route:{name} with another route, which is not published or is "
            "paused. Publish or resume that route, or change the route aliases of the key group."))
    if reason != "route_not_found":
        return None
    if name != "__key_default__" and data.get("bound") is not True:
        return RouteRequestInvalid(404, "route_not_found", (
            f"route:{name} is not published in this key's environment, or it is paused. "
            'Set "model" to one of the routes listed by GET /v1/models, or publish this one.'))
    route = data.get("route")
    known = f", route:{route}," if isinstance(route, str) and _ROUTE_SLUG_RE.fullmatch(route) else ""
    subject = "The only route this key can call" if data.get("bound") is True else "This key's default route"
    return RouteRequestInvalid(404, "route_not_found", (
        f"{subject}{known} is not published or is paused. "
        "Publish or resume it, or use another key."))


def _route_not_allowed(response) -> RouteNotAllowed | None:
    if getattr(response, "status_code", None) != 403:
        return None
    try:
        data = response.json()
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("reason") != "route_not_allowed":
        return None
    allowed = data.get("allowed_route")
    return RouteNotAllowed(allowed if isinstance(allowed, str) and _ROUTE_SLUG_RE.fullmatch(allowed) else None)


class CredentialsWithheld(RouteUnavailable):
    """The control plane explicitly refused the credential request."""


def _validate_scope(data, tenant_id, project_id, environment_id):
    expected = {"scope_version": 2, "tenant_id": tenant_id,
                "project_id": project_id, "environment_id": environment_id}
    if not isinstance(data, dict) or any(type(data.get(k)) is not int or data[k] != v for k, v in expected.items()):
        raise ValueError("Mismatched project/environment scope")


_SUBJECT_RE = re.compile(r"[gk]:[1-9][0-9]{0,17}")
SCOPE_LEVELS = ("organization", "project", "environment")   # widest first
_BUDGET_RE = re.compile(r"[0-9]{1,12}(\.[0-9]{1,12})?")
_SHARED_ALLOWANCE_KEYS = {"scope", "guidance", "help_url", "hold_usd", "require_allowance", "settle_ledger_cost",
                          "max_output_tokens"}
_LABELS_MAX, _LABEL_KEY_MAX, _LABEL_VALUE_MAX = 32, 64, 256


def _budget_amount(value: Any) -> Decimal:
    if type(value) not in (str, int, float):
        raise ValueError("invalid monetary amount")
    text = str(value)
    if type(value) is float and value == value and abs(value) < 10**12:
        text = format(Decimal(text), "f")
    if not _BUDGET_RE.fullmatch(text):
        raise ValueError("invalid monetary amount")
    return Decimal(text)


def _parse_shared_budget(value: Any) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("invalid shared budget")
    scope = value.get("scope")
    if not isinstance(scope, str) or not CONNECTION_REF_RE.fullmatch(scope):
        raise ValueError("invalid budget scope")
    ceiling = _budget_amount(value.get("max_call_cost_usd"))
    if not ceiling:
        raise ValueError("invalid call cost ceiling")
    fallback = {}
    if "tenant_fallback_usd" in value:
        fixed = _budget_amount(value["tenant_fallback_usd"])
        if not 0 < fixed <= ceiling:
            raise ValueError("invalid tenant fallback amount")
        fallback["tenant_fallback_usd"] = fixed
    strict = value.get("require_allowance", False)
    if type(strict) is not bool:
        raise ValueError("invalid require_allowance")
    return {
        "scope": scope,
        **fallback,
        "require_allowance": strict,
        "monthly_budget_usd": _budget_amount(value.get("monthly_budget_usd")),
        "max_call_cost_usd": ceiling,
        "guidance": _optional_public_text(value.get("guidance"), 512),
        "help_url": _rate_limit_help_url(value.get("help_url")),
    }


def _parse_shared_allowance(value: Any) -> dict | None:
    """An operator-supplied durable allowance scope: no per-call ceiling and no
    monthly limit, only the allowance set through the internal budgets API."""
    if value is None:
        return None
    if not isinstance(value, dict) or not value.keys() <= _SHARED_ALLOWANCE_KEYS:
        raise ValueError("invalid shared allowance")
    scope = value.get("scope")
    if not isinstance(scope, str) or not CONNECTION_REF_RE.fullmatch(scope):
        raise ValueError("invalid allowance scope")
    parsed = {
        "scope": scope,
        "guidance": _optional_public_text(value.get("guidance"), 512),
        "help_url": _rate_limit_help_url(value.get("help_url")),
    }
    if "hold_usd" in value:
        parsed["hold_usd"] = _budget_amount(value["hold_usd"])
        if not parsed["hold_usd"]:
            raise ValueError("invalid allowance hold")
    for flag in ("require_allowance", "settle_ledger_cost"):
        if flag in value:
            if type(value[flag]) is not bool:
                raise ValueError(f"invalid {flag}")
            parsed[flag] = value[flag]
    if "max_output_tokens" in value:
        cap = value["max_output_tokens"]
        if type(cap) is not int or not MAX_OUTPUT_RE.fullmatch(str(cap)):
            raise ValueError("invalid output token cap")
        parsed["max_output_tokens"] = cap
    return parsed


def _positive_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError("invalid limit")
    return value


def _parse_scope_budgets(value: Any, scoped: bool) -> dict[str, Decimal]:
    """Monthly caps by level above the key. A null level has no cap."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not value.keys() <= set(SCOPE_LEVELS):
        raise ValueError("invalid scope budgets")
    caps = {level: _budget_amount(cap) for level, cap in value.items() if cap is not None}
    if caps and not scoped:
        raise ValueError("scope budgets without a scope")
    return caps


def _parse_key_limits(data: dict, scoped: bool) -> tuple[dict | None, dict | None]:
    """Strict parse of the route's optional `key` identity and `limits`.

    Both absent (older control plane) -> (None, None): no key limits. Anything
    present but malformed raises ValueError so the route is UNAVAILABLE — a
    limit silently dropped would let a capped key spend without a cap."""
    key, limits = data.get("key"), data.get("limits")
    if key is None and limits is None:
        return None, None
    if not isinstance(key, dict):
        raise ValueError("limits without a key identity")
    key_id, subject, labels = key.get("id"), key.get("subject"), key.get("labels")
    if type(key_id) is not int or key_id <= 0:
        raise ValueError("invalid key id")
    if not isinstance(subject, str) or not _SUBJECT_RE.fullmatch(subject):
        raise ValueError("invalid key subject")
    labels = {} if labels is None else labels
    if (not isinstance(labels, dict) or len(labels) > _LABELS_MAX
            or any(not isinstance(k, str) or not isinstance(v, str) or not k
                   or len(k) > _LABEL_KEY_MAX or len(v) > _LABEL_VALUE_MAX
                   for k, v in labels.items())):
        raise ValueError("invalid key labels")
    limits = {} if limits is None else limits
    if not isinstance(limits, dict):
        raise ValueError("invalid key limits")
    budget = limits.get("monthly_budget_usd")
    if budget is not None:
        budget = _budget_amount(budget)
    rate, burst = _positive_int_or_none(limits.get("rate_per_min")), _positive_int_or_none(limits.get("burst"))
    normalized = {"monthly_budget_usd": budget, "rate_per_min": rate, "burst": burst}
    scope_budgets = _parse_scope_budgets(limits.get("scope_budgets"), scoped)
    if scope_budgets:
        normalized["scope_budgets"] = scope_budgets
    shared = _parse_shared_budget(limits.get("shared_budget"))
    if shared is not None:
        normalized["shared_budget"] = shared
    allowance = _parse_shared_allowance(limits.get("shared_allowance"))
    if allowance is not None:
        if shared is not None:
            raise ValueError("a route takes one shared scope")
        normalized["shared_allowance"] = allowance
    return {"id": key_id, "subject": subject, "labels": dict(labels)}, normalized



_ROUTE_MODALITIES = ("text", "image")


def _parse_route_modalities(raw, names: list[str]) -> dict[str, list[str]]:
    """Validate the per-route modalities of one discovery page (at most one
    entry per listed route, so bounded by the page size)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not set(raw) <= set(names):
        raise ValueError("Invalid route modalities")
    parsed = {}
    for name, modalities in raw.items():
        if (not isinstance(modalities, list)
                or "text" not in modalities
                or len(modalities) > len(_ROUTE_MODALITIES)
                or any(not isinstance(m, str) for m in modalities)
                or len(set(modalities)) != len(modalities)
                or not set(modalities) <= set(_ROUTE_MODALITIES)):
            raise ValueError("Invalid route modalities")
        parsed[name] = [m for m in _ROUTE_MODALITIES if m in modalities]
    return parsed


async def discover_routes(tenant_id: int, project_id: int, environment_id: int,
                          key_digest: str, after: str | None
                          ) -> tuple[list[str], str | None, str | None, dict[str, list[str]]]:
    """Fetch one uncached page of explicitly callable route names for a scoped key.

    The fourth item maps a route name to its input modalities (`["text"]` or
    `["text", "image"]`): the union over the candidates the route's policy
    currently ranks. A route the page does not mention accepts text only."""
    path = f"/internal/tenants/{tenant_id}/projects/{project_id}/environments/{environment_id}/routes"
    params = {"key_sha256": key_digest}
    if after:
        params["after"] = after
    try:
        response = await _get_client().get(
            f"{CONTROL_PLANE_URL}{path}", params=params,
            headers={"x-internal-secret": CONTROL_PLANE_INTERNAL_SECRET},
        )
        response.raise_for_status()
        data = response.json()
        _validate_scope(data, tenant_id, project_id, environment_id)
        names = data.get("routes")
        default = data.get("default_route")
        cursor = data.get("next_after")
        if (not isinstance(names, list) or len(names) > 100
                or any(not isinstance(s, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", s) for s in names)
                or (default is not None and not isinstance(default, str))
                or (cursor is not None and (not names or cursor != names[-1] or cursor == after))):
            raise ValueError("Invalid route discovery page")
        return names, default, cursor, _parse_route_modalities(data.get("input_modalities"), names)
    except (httpx.HTTPError, ValueError) as exc:
        raise RouteUnavailable("The route list is temporarily unavailable.") from exc


async def resolve_route(tenant_id: int, name: str, *, project_id=None, environment_id=None, key_digest=None) -> dict:
    """Resolve the published revision on every call, so publish/pause is immediate.

    The response may carry the calling key's identity and limits (`key`:
    {id, subject, labels}; `limits`: {monthly_budget_usd, rate_per_min, burst,
    scope_budgets}); they are returned normalized (budget as Decimal, absent ->
    None) and enforced by the ingress. `scope_budgets=1` and
    `shared_allowance_settings=1` tell the control plane that this router enforces
    them. Because this lookup is uncached and keyed by the digest, a revoked
    scoped key is refused on its very next request."""
    try:
        scoped = project_id is not None or environment_id is not None
        if scoped:
            if (any(type(value) is not int or value <= 0 for value in (project_id, environment_id))
                    or not isinstance(key_digest, str) or len(key_digest) != 64):
                raise ValueError("Invalid route scope")
            path = f"/internal/tenants/{tenant_id}/projects/{project_id}/environments/{environment_id}/routes/{name}"
        else:
            path = f"/internal/tenants/{tenant_id}/routes/{name}"
        response = await _get_client().get(
            f"{CONTROL_PLANE_URL}{path}",
            params={"key_sha256": key_digest, "automatic_version": "1", "scope_budgets": "1",
                    "shared_allowance_settings": "1"} if scoped else None,
            headers={"x-internal-secret": CONTROL_PLANE_INTERNAL_SECRET},
        )
        refused = _route_not_allowed(response)
        if refused is not None:
            raise refused
        invalid = _invalid_route_request(response, name)
        if invalid is not None:
            raise invalid
        response.raise_for_status()
        data = response.json()
        if scoped:
            _validate_scope(data, tenant_id, project_id, environment_id)
        if (not isinstance(data.get("policy_ir"), list)
                or not isinstance(data.get("policy_id"), str) or len(data["policy_id"]) != 64
                or not isinstance(data.get("revision"), int) or data["revision"] <= 0
                or not isinstance(data.get("execution", {}), dict)):
            raise ValueError("invalid route contract")
        data["key"], data["limits"] = _parse_key_limits(data, scoped)
        return data
    except (RouteNotAllowed, RouteRequestInvalid):
        raise
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        raise RouteUnavailable("The route could not be looked up. Try again later.") from exc


def log_collision_once(consumer: str) -> None:
    if consumer in _collision_logged:
        return
    _collision_logged.add(consumer)
    log.warning(json.dumps({"event": "cp_caller_collision", "caller": consumer}))


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def reset_for_tests() -> None:
    global _client
    _resolve_cache.clear()
    _resolve_inflight.clear()
    _tenant_env_cache.clear()
    _collision_logged.clear()
    _client = None
