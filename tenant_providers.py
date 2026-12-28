"""BYO configuration and request-local views over the existing provider sources.

Never read operator buyer state or AWS entitlements for a tenant connection.
Bounded cache contains only derived discovery data, partitioned by tenant and
credential digest. Rotation/revocation changes the key immediately.
"""
import asyncio
from collections import OrderedDict
import hashlib
import json
import logging
import math
import time

import chatgpt_plan
import tenant_endpoints


_cache = OrderedDict()


def configure(catalog, env, connections):
    allowed = tenant_endpoints.configure(catalog, env, connections) | chatgpt_plan.configure(catalog, env, connections)
    aws = connections.get('bedrock') or {}
    if aws.get('access_key_id') and aws.get('secret_access_key') and aws.get('region'):
        env.update(AWS_ACCESS_KEY_ID=aws['access_key_id'], AWS_SECRET_ACCESS_KEY=aws['secret_access_key'],
                   AWS_SESSION_TOKEN=aws.get('session_token', ''), BEDROCK_REGION=aws['region'])
        for pid, p in catalog.get('providers', {}).items():
            if p.get('api_kind') == 'bedrock':
                allowed.add(pid)
                # Both native and market names discover THIS account's profiles.
                p.update(discovery='marketplace', discovery_id=pid, aws_region=aws['region'])
    buyer = connections.get('antseed') or {}
    if buyer.get('gateway_url') and buyer.get('token') and 'antseed' in catalog.get('providers', {}):
        allowed.add('antseed')
        env.update(ANTSEED_BYO_URL=buyer['gateway_url'], ANTSEED_BYO_TOKEN=buyer['token'])
        p = catalog['providers']['antseed']
        p.update(base_url=buyer['gateway_url'].rstrip('/') + '/v1',
                 auth={'kind': 'bearer', 'env': 'ANTSEED_BYO_TOKEN'})
    return allowed


class BuyerSnapshot:
    """Read-only source store; no global wallet, pin or account-health fallback."""
    def __init__(self, data):
        self.data = data

    def peer_offers(self, window_ms):
        cutoff = time.time() * 1000 - window_ms
        return [r for r in self.data.get('peer_offers', [])
                if isinstance(r, dict) and isinstance(r.get('observed_at'), (int, float))
                and cutoff <= r['observed_at'] <= time.time() * 1000 + 5000]

    def buyer_status(self, pid):
        return self.data.get('buyer_status') if pid == 'antseed' else None

    def seller_verdicts(self, max_age_ms=24 * 3600 * 1000):
        """The verdicts the gateway sent, with their read times; the source checks
        their age again at every use."""
        now = time.time() * 1000
        rows = self.data.get('seller_verdicts')
        out = {}
        for r in (rows if isinstance(rows, list) else [])[:20_000]:
            if (isinstance(r, dict) and isinstance(r.get('peer_id'), str) and isinstance(r.get('service'), str)
                    and r.get('verdict') in ('SAME', 'DIFF', 'UNDETERMINED')
                    and isinstance(r.get('read_at'), (int, float))
                    and now - max_age_ms <= r['read_at'] <= now + 5000):
                out[(r['peer_id'], r['service'])] = {k: r.get(k) for k in ('verdict', 'valid_until_epoch', 'read_at')}
        epoch = self.data.get('seller_verdict_epoch')
        return {'verdicts': out, 'epoch': epoch if isinstance(epoch, int) and not isinstance(epoch, bool) else None}

    def seller_verdict_reads(self):
        reads = self.data.get('seller_verdict_reads')
        return {k: v for k, v in (reads.items() if isinstance(reads, dict) else [])
                if isinstance(k, str) and isinstance(v, (int, float))}

    def marketplace_route_health(self, *args, **kwargs):
        return {}

    def route_stats(self):
        return {}

    def tool_incapable_routes(self):
        return set()

    def provider_recent_ok(self, *args, **kwargs):
        return []


async def buyer_snapshot(url, token):
    from byo_http import buyer_client
    async with buyer_client() as client:
        async with client.stream('GET', url.rstrip('/') + '/snapshot',
                                 headers={'Authorization': 'Bearer ' + token}) as response:
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > 4 * 1024 * 1024:
                    raise ValueError('Buyer snapshot too large')
            data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get('peer_offers'), list):
        raise ValueError('Invalid buyer snapshot')
    return BuyerSnapshot(data)


async def _buyer(host):
    from sources.antseed import AntSeedSource, STALE_AFTER_S
    store = await buyer_snapshot(host._env['ANTSEED_BYO_URL'], host._env['ANTSEED_BYO_TOKEN'])
    status = store.buyer_status('antseed') or {}
    stamp = float(status.get('fetched_at') or 0)
    credits = float(status.get('deposits_available') or 0)
    if not math.isfinite(credits) or not 0 <= time.time() * 1000 - stamp <= STALE_AFTER_S * 1000:
        credits = 0
    source = AntSeedSource(host.catalog(), store=store)
    offers = await asyncio.to_thread(source.offers_sync, 'antseed') if credits > 0 else []
    return {'antseed': offers}, max(0, credits)


async def _aws(host):
    from sources.bedrock import BedrockSource
    source = BedrockSource(host.catalog(), env_get=host._env.get)
    try:
        await source.pricing()
        return {pid: source.offers_sync(pid) for pid in source.provider_ids}, None
    finally:
        if source._client is not None:
            await source._client.aclose()


# OpenRouter's /models listing is public and identical for every tenant: one
# shared snapshot, refreshed on demand by at most one request at a time. Its
# offers serve tenants with their own OpenRouter key, and managed calls while the
# operator source is not refreshed. They carry no operator latency/health, and
# calls still authenticate with the tenant's or the operator's key.
# Without an operator OpenRouter source, it also publishes the reference prices.
OPENROUTER_CATALOG_TTL_S = 600
OPENROUTER_CATALOG_STALE_S = 3600
OPENROUTER_CATALOG_RETRY_S = 60  # after a failed refresh, do not call OpenRouter again for this long
_openrouter_public = {'at': 0.0, 'value': None, 'failed_at': None}
_openrouter_lock = None
_openrouter_warm = None  # background refresh started for reference prices


async def _openrouter_catalog(catalog):
    global _openrouter_lock
    loop = asyncio.get_running_loop()
    if _openrouter_lock is None or _openrouter_lock[0] is not loop:
        _openrouter_lock = (loop, asyncio.Lock())
    async with _openrouter_lock[1]:
        now = time.monotonic()
        age = now - _openrouter_public['at']
        stale = _openrouter_public['value'] is not None and age < OPENROUTER_CATALOG_STALE_S
        if _openrouter_public['value'] is not None and age < OPENROUTER_CATALOG_TTL_S:
            return _openrouter_public['value']
        failed_at = _openrouter_public['failed_at']
        if failed_at is not None and now - failed_at < OPENROUTER_CATALOG_RETRY_S:
            # Serialized callers must not each wait for another upstream timeout.
            if stale:
                return _openrouter_public['value']
            raise RuntimeError('OpenRouter catalog recently unavailable')
        from sources.openrouter import OpenRouterSource
        # No endpoint details: references cannot drop models OpenRouter cannot currently serve.
        source = OpenRouterSource(catalog, env_get=lambda _key: None, route_stats=lambda: {},
                                  endpoint_details=False, reference_origin='public')
        try:
            prices = await source.pricing()
            # `:batch` slugs are OpenRouter batch-processing endpoints at a discount: not
            # for interactive calls, yet a cost-led policy would always pick them.
            value = ({pid: [o for o in source.offers_sync(pid) if not o['wire_model_id'].endswith(':batch')]
                      for pid in source.provider_ids if pid != 'openrouter'}, prices)
        except Exception:
            _openrouter_public['failed_at'] = time.monotonic()
            if stale:
                return _openrouter_public['value']  # public data: a short outage keeps the last list
            raise
        finally:
            if source._client is not None:
                await source._client.aclose()
        _openrouter_public.update(at=time.monotonic(), value=value, failed_at=None)
        return value


def _warm_openrouter_reference(catalog):
    """Refresh the public listing in the background so calls of tenants without an
    OpenRouter connection still get reference prices. The request never waits."""
    global _openrouter_warm
    from sources.openrouter import reference_origin
    if reference_origin() == 'operator':
        return
    now = time.monotonic()
    if _openrouter_public['value'] is not None and now - _openrouter_public['at'] < OPENROUTER_CATALOG_TTL_S:
        return
    failed_at = _openrouter_public['failed_at']
    if failed_at is not None and now - failed_at < OPENROUTER_CATALOG_RETRY_S:
        return
    if _openrouter_warm is not None and not _openrouter_warm.done():
        return
    # Bounded like a BYO caller: a stalled fetch must not hold the shared lock.
    _openrouter_warm = asyncio.create_task(asyncio.wait_for(_openrouter_catalog(catalog), timeout=35))
    _openrouter_warm.add_done_callback(_warm_failed)


def _warm_failed(task):
    if not task.cancelled() and task.exception() is not None:
        logging.getLogger(__name__).warning('OpenRouter reference prices not refreshed: %r', task.exception())


async def _openrouter(host):
    from sources import push_prices
    market = [pid for pid, p in host.catalog()['providers'].items()
              if p.get('discovery_id') == 'openrouter_market']
    host._tenant_offers.update({pid: [] for pid in market})
    try:
        offers, prices = await asyncio.wait_for(_openrouter_catalog(host.catalog()), timeout=35)
        host._tenant_offers.update({pid: offers.get(pid, []) for pid in market})
        # Curated families keep the static `openrouter` provider; this only fills
        # their current prices, in this request-local engine.
        push_prices(host, host.catalog(), prices)
    except Exception:
        host._connection_errors['openrouter'] = 'Could not load the OpenRouter model list. Try again shortly.'


async def prepare(host):
    configs = getattr(host, '_tenant_connections', {})
    host._connection_errors = {}
    _warm_openrouter_reference(host.catalog())

    async def one(name, load, ids):
        # Default to no offers before any network I/O: never fall back to the
        # operator source after timeout, malformed data or revoked credentials.
        host._tenant_offers.update({pid: [] for pid in ids})
        digest = hashlib.sha256(json.dumps(configs[name], sort_keys=True).encode()).hexdigest()
        key = (host._tenant_id, getattr(host, '_environment_id', None), name, digest)
        cached = _cache.get(key)
        try:
            if cached and time.monotonic() - cached[0] < (15 if name == 'antseed' else 300):
                offers, credits = cached[1]
            else:
                offers, credits = await asyncio.wait_for(load(host), timeout=35)
                _cache[key] = (time.monotonic(), (offers, credits))
                _cache.move_to_end(key)
                while len(_cache) > 128:
                    _cache.popitem(last=False)
            host._tenant_offers.update(offers)
            if credits is not None:
                host.update_metrics('__credits', 'antseed', {'free_credits_remaining_usd': credits})
        except Exception:
            # Never render exceptions containing a connection URL or credentials.
            host._connection_errors[name] = 'Could not discover models. Check your connection, permissions and funding.'

    tasks = []
    endpoints = configs.get(tenant_endpoints.GROUP)
    if endpoints and (error := tenant_endpoints.group_error(host._env, endpoints)):
        host._connection_errors[tenant_endpoints.GROUP] = error
    elif endpoints:
        catalog = host.catalog()
        for pid in host._endpoint_snapshots:
            tasks.append(tenant_endpoints.prepare(host, catalog, pid, catalog["providers"][pid]))
    if configs.get('bedrock') and host._env.get('AWS_ACCESS_KEY_ID'):
        ids = [pid for pid, p in host.catalog()['providers'].items() if p.get('api_kind') == 'bedrock']
        tasks.append(one('bedrock', _aws, ids))
    if chatgpt_plan.PROVIDER in (host._tenant_allowed or ()):
        tasks.append(one(chatgpt_plan.PROVIDER, chatgpt_plan.prepare, [chatgpt_plan.PROVIDER]))
    if configs.get('antseed') and host._env.get('ANTSEED_BYO_URL'):
        tasks.append(one('antseed', _buyer, ['antseed']))
    from sources.openrouter import reference_origin
    # Managed calls use the operator source's offers, unless its refreshers are off.
    if ('openrouter_market' in (host._tenant_allowed or ())
            and ('OPENROUTER_API_KEY' in getattr(host, '_tenant_byo_auth', ()) or reference_origin() != 'operator')):
        tasks.append(_openrouter(host))
    await asyncio.gather(*tasks)
