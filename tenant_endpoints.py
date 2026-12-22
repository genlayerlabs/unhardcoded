"""Named tenant chat endpoints. Only derived offers and denials survive a request."""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
import math
import time

import httpx

import byo_http

GROUP = "openai_compatible"
MAX_SNAPSHOTS = 128
MAX_ENDPOINTS = 8
MAX_MODELS = 512
TTL = 300
RETRY = 30


class ListingLimitError(ValueError):
    """Only locally defined, credential-free messages may reach callers."""


class ReferenceUnavailable(RuntimeError):
    """The public reference failed independently of the endpoint credential."""


def group_error(env, endpoints):
    if not isinstance(endpoints, dict):
        return "Expected a map of named OpenAI-compatible endpoints."
    if len(endpoints) > MAX_ENDPOINTS:
        return f"Configure at most {MAX_ENDPOINTS} OpenAI-compatible endpoints per scope."
    try:
        tenant = int(env.get("SAAS_TENANT_SCOPE", "").partition(":")[0])
    except ValueError:
        tenant = 0
    if tenant <= 0:
        return "A positive numeric tenant ID is required for named endpoints."


def provider_id(tenant_id, name):
    identity = json.dumps([int(tenant_id), name], separators=(",", ":"))
    return "byo_" + hashlib.sha256(identity.encode()).hexdigest()[:32]


def configure(catalog, env, connections):
    endpoints = connections.get(GROUP)
    if not endpoints or group_error(env, endpoints):
        return set()
    providers = catalog["providers"]
    tenant = env["SAAS_TENANT_SCOPE"].split(":")[0]
    allowed = set()
    for name, config in endpoints.items():
        if not (isinstance(name, str) and name.strip() and name.isprintable()
                and len(name) <= 100 and isinstance(config, dict)):
            continue
        pid = provider_id(tenant, name)
        token, base = config.get("token"), config.get("base_url")
        if (pid in providers or not isinstance(token, str) or not token.strip()
                or not isinstance(base, str) or len(base) > 2048):
            continue
        source = config.get("pricing", "together")
        if not isinstance(source, str) or (source != "openrouter" and source not in PRICE_SOURCES):
            continue
        if source == "openrouter" and not valid_multiplier(config.get("multiplier", 1)):
            continue
        try:
            url = httpx.URL(base)
        except httpx.InvalidURL:
            continue
        if url.scheme != "https" or not url.host or url.userinfo or "?" in base or "#" in base:
            continue
        label = config.get("label")
        if not (isinstance(label, str) and label.strip() and label.isprintable() and len(label) <= 100):
            label = name
        key = pid.upper() + "_TOKEN"
        env[key] = token
        providers[pid] = dict(discovery="marketplace", discovery_id=pid, tier="marketplace",
                              api_kind=GROUP, base_url=str(url).rstrip("/"), auth_env=key,
                              endpoint_name=name, endpoint_label=label,
                              market_price_cap=dict(input=1000, output=1000))
        allowed.add(pid)
    return allowed


@dataclass
class Snapshot:
    offers: list = field(default_factory=list)
    denied: set = field(default_factory=set)
    pricing: tuple = ()
    refresh: float = 0
    refresh_error: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def permits(self, model):
        # Close a saturated snapshot instead of forgetting earlier denials.
        return len(self.denied) < MAX_MODELS and model not in self.denied


_cache = OrderedDict()


def snapshot(env, pid, config):
    digest = hashlib.sha256(config["token"].encode()).digest()
    key = env["SAAS_TENANT_SCOPE"], pid, config["base_url"].rstrip("/"), digest
    if key not in _cache:
        _cache[key] = Snapshot()
        if len(_cache) > MAX_SNAPSHOTS:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    return _cache[key]


def deny(state, model):
    if model and len(state.denied) < MAX_MODELS:
        state.denied.add(model)


async def listing(provider, env, path):
    headers = {"Authorization": "Bearer " + env[provider["auth_env"]]}
    async with byo_http.buyer_client() as client:
        async with client.stream("GET", provider["base_url"] + path, headers=headers) as response:
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                body.extend(chunk)
                if len(body) > 4 * 1024 * 1024:
                    raise ListingLimitError("The endpoint model listing exceeds the 4 MiB limit.")
    data = json.loads(body)
    # Together returns a top-level array. OpenAI wraps its rows in data.
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("Invalid model listing")
    if len(rows) > MAX_MODELS:
        raise ListingLimitError(f"The endpoint model listing exceeds the {MAX_MODELS}-row limit.")
    return rows


async def models(provider, env):
    rows = await listing(provider, env, "/models")
    if rows and not any(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows):
        raise ValueError("Malformed model listing")
    return [r for r in rows if isinstance(r, dict) and r.get("type") in (None, "chat")
            and isinstance(r.get("id"), str) and 0 < len(r["id"]) <= 256
            and env[provider["auth_env"]] not in r["id"]
            and r["id"].isprintable() and "|" not in r["id"] and r["id"].split("/")[-1].strip()]


def valid_multiplier(value):
    try:
        return not isinstance(value, bool) and 0 < float(value) < math.inf
    except (ValueError, TypeError, OverflowError):
        return False


def rates(a, b, scale=1):
    if isinstance(a, bool) or isinstance(b, bool):
        return None
    try:
        pair = float(a) * float(scale), float(b) * float(scale)
        if all(math.isfinite(v) and 0 <= v <= 1000 for v in pair):
            return pair
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def together(row):
    pricing = row.get("pricing")
    if isinstance(pricing, dict):
        return rates(pricing.get("input"), pricing.get("output"))


def deepinfra(row):
    meta = row.get("metadata")
    if isinstance(meta, dict) and isinstance(meta.get("tags"), list) and "chat" in meta["tags"]:
        pricing, discount = meta.get("pricing"), meta.get("discount")
        # Listed rates exclude the promotional discount that billing applies.
        off = discount if type(discount) in (int, float) and 0 <= discount < 1 else 0
        if isinstance(pricing, dict):
            return rates(pricing.get("input_tokens"), pricing.get("output_tokens"), 1 - off)


def per_token(value):
    """USD per token to USD per million tokens, without binary rounding noise."""
    if type(value) in (int, float):
        return Decimal(repr(value)) * 1000000


def litellm(row):
    """A LiteLLM proxy lists prices per token in the `model_info` of `/model/info`.
    A model without both prices configured has none."""
    info = row.get("model_info")
    if isinstance(info, dict) and info.get("mode") in (None, "chat"):
        return rates(per_token(info.get("input_cost_per_token")), per_token(info.get("output_cost_per_token")))


def litellm_infos(rows):
    """`model_info` by alias. One alias may front several deployments: it is priced
    only when they all agree."""
    infos = {}
    for row in rows:
        name, info = row.get("model_name"), row.get("model_info")
        if not (isinstance(name, str) and isinstance(info, dict)):
            continue
        kept = {k: info.get(k) for k in ("mode", "input_cost_per_token", "output_cost_per_token", "max_input_tokens")}
        infos[name] = kept if infos.get(name, kept) == kept else {}
    return infos


PRICE_SOURCES = {"together": together, "deepinfra": deepinfra, "litellm": litellm}


def normalize(model):
    return model.rsplit("/", 1)[-1].strip().casefold().replace("_", "-")


async def reference_prices(catalog):
    from tenant_providers import _openrouter_catalog
    markets, prices = await _openrouter_catalog(catalog)
    index = {}
    for offer in [*prices, *markets.get("openrouter_market", [])]:
        family = offer.get("model_family")
        if not family or offer.get("protocol", "chat") != "chat":
            continue
        key = normalize(family)
        entry = family, offer.get("price_in_usd_per_mtok"), offer.get("price_out_usd_per_mtok")
        # Never choose arbitrarily between ambiguous normalized families.
        index[key] = entry if index.get(key, entry) == entry else None
    return index


def revoked(exc):
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403)


async def both(first, second):
    """Await both requests. A 401/403 ends the wait at once, whatever the other is
    doing: the unfinished request is cancelled and awaited. Otherwise the first
    failure is raised after both have finished."""
    tasks = [asyncio.ensure_future(first), asyncio.ensure_future(second)]
    try:
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled() and revoked(task.exception()):
                    raise task.exception()
        for task in tasks:
            if task.exception():
                raise task.exception()
        return [task.result() for task in tasks]
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def discover(provider, env, config, catalog, previous):
    source = config.get("pricing", "together")
    if source == "litellm":
        rows, info = await both(models(provider, env), listing(provider, env, "/model/info"))
        infos = litellm_infos([r for r in info if isinstance(r, dict)])
        rows = [{**r, "model_info": infos.get(r["id"]),
                 "context_length": (infos.get(r["id"]) or {}).get("max_input_tokens")} for r in rows]
    else:
        rows = await models(provider, env)
    reference = {}
    if source == "openrouter":
        try:
            reference = await reference_prices(catalog)
        except Exception as exc:
            # A reference 401/403 is not a revocation of the endpoint key.
            raise ReferenceUnavailable("OpenRouter reference prices are unavailable. Try again shortly.") from exc
    old = {} if source == "openrouter" else {o["wire_model_id"]: o for o in previous}
    offers = []
    for row in rows:
        mid = row["id"]
        family = normalize(mid)
        if source == "openrouter":
            match = reference.get(family)
            if not match:
                continue
            family, pin, pout = match
            pair = rates(pin, pout, config.get("multiplier", 1))
        else:
            pair = PRICE_SOURCES[source](row)
        if len(family) > 200:  # provider|family must fit the 240-character route target
            continue
        if pair is None:
            # A LiteLLM proxy lists its own prices: an alias that lost its price is dropped.
            if mid in old and source != "litellm":
                offers.append(old[mid])
            continue
        context, meta = row.get("context_length"), row.get("metadata")
        if context is None and isinstance(meta, dict):
            context = meta.get("context_length")
        caps = {"context": context if type(context) is int and 0 < context <= 10**8 else 4096}
        offers.append(dict(model_family=family, wire_model_id=mid, protocol="chat",
                           seller_endpoint=provider["base_url"], capabilities=caps,
                           price_in_usd_per_mtok=pair[0], price_out_usd_per_mtok=pair[1]))
    return offers


async def prepare(host, catalog, pid, provider):
    config = host._tenant_connections[GROUP][provider["endpoint_name"]]
    state = snapshot(host._env, pid, config)
    host._endpoint_snapshots[pid] = state
    async with state.lock:
        source = config.get("pricing", "together")
        pricing = source, float(config.get("multiplier", 1)) if source == "openrouter" else 1
        if pricing != state.pricing:
            state.pricing, state.offers, state.refresh = pricing, [], 0
        if time.monotonic() >= state.refresh:
            state.refresh_error = None
            try:
                state.offers = await asyncio.wait_for(
                    discover(provider, host._env, config, catalog, state.offers), 15)
                state.refresh = time.monotonic() + TTL
            except Exception as exc:
                if isinstance(exc, (ListingLimitError, ReferenceUnavailable)):
                    state.refresh_error = str(exc)
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403):
                    state.offers = []
                state.refresh = time.monotonic() + RETRY
        host._tenant_offers[pid] = [o for o in state.offers if state.permits(o["wire_model_id"])]
        host.invalidate_discovery(pid)
        if state.refresh_error:
            host._connection_errors[pid] = state.refresh_error
        elif not host._tenant_offers[pid]:
            host._connection_errors[pid] = "No eligible priced models. Check this endpoint and its key."
