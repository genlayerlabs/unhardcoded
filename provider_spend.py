"""Configuration and cost handling for shared upstream spend admission."""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation, ROUND_CEILING

SCALE = Decimal("0.000000000001")
MAX_USD = Decimal("1000000000")
TenantLimits = tuple[Decimal | None, dict[int, Decimal]]  # default and overrides by tenant ID
SpendConfig = tuple[dict[str, tuple[Decimal, Decimal]], dict[str, str], dict[str, TenantLimits]]


def tenant_id(raw: str) -> int:
    """Parse a tenant ID that is a JSON object key."""
    if not re.fullmatch(r"[1-9][0-9]{0,17}", raw, re.ASCII):
        raise ValueError("Expected a tenant ID")
    return int(raw)


def usd(value, *, reported=False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("Expected a USD amount")
    try:
        amount = Decimal(str(value))
        if not amount.is_finite() or not 0 <= amount <= MAX_USD:
            raise ValueError("USD amount out of range")
        rounded = amount.quantize(SCALE, rounding=ROUND_CEILING)
        if not reported and rounded != amount:
            raise ValueError("USD amount has more than 12 decimal places")
    except InvalidOperation as exc:
        raise ValueError("Invalid USD amount") from exc
    return rounded


def load(raw: str) -> SpendConfig:
    """Return limits by upstream account, the mapping from catalog IDs, and tenant limits by account."""
    try:
        data = json.loads(raw, parse_float=Decimal)
        if not isinstance(data, dict):
            raise ValueError
        limits = {}
        identities = {}
        tenant_limits = {}
        for identity, entry in data.items():
            if (not identity or len(identity) > 128 or not isinstance(entry, dict)
                    or set(entry) - {"daily_usd", "max_attempt_usd", "provider_ids", "tenant_daily_usd", "tenants"}):
                raise ValueError
            limit = usd(entry.get("daily_usd"))
            reserve = usd(entry.get("max_attempt_usd"))
            providers = entry.get("provider_ids", [identity])
            tenants = entry.get("tenants", {})
            if not reserve or not isinstance(providers, list) or not providers or not isinstance(tenants, dict):
                raise ValueError
            for provider_id in providers:
                if (not isinstance(provider_id, str) or not provider_id or len(provider_id) > 128
                        or provider_id in identities):
                    raise ValueError
                identities[provider_id] = identity
            limits[identity] = (limit, reserve)
            tenant_limits[identity] = (usd(entry["tenant_daily_usd"]) if "tenant_daily_usd" in entry else None,
                                       {tenant_id(tenant): usd(value) for tenant, value in tenants.items()})
        return limits, identities, tenant_limits
    except ValueError as exc:
        raise ValueError("Invalid ROUTER_PROVIDER_DAILY_SPEND configuration") from exc


MAX_PRICE_RATIO = 1000


def price_ratio(value) -> float | None:
    """A fallback price ratio from a route or the environment. None turns it off."""
    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise ValueError
        ratio = float(value)
    except (TypeError, ValueError):
        ratio = 0.0
    if not 1 <= ratio <= MAX_PRICE_RATIO:  # NaN fails both comparisons
        raise ValueError(f"The fallback price ratio must be a number from 1 to {MAX_PRICE_RATIO}.")
    return ratio


def actual_cost(result: dict) -> Decimal | None:
    if result.get("seller_unreached"):
        return Decimal(0)
    if result.get("ok"):
        try:
            return usd((result.get("response") or {}).get("cost_reported"), reported=True)
        except ValueError:
            pass
    return None


def accounts(providers: dict, identities: dict[str, str]) -> dict[str, list[str]]:
    """Group the operator catalog by spend identity, even without a ceiling."""
    groups = {}
    for pid, provider in sorted(providers.items()):
        # Uncapped marketplace aliases share the catalog source's credentials.
        source = provider.get("source")
        default = source if source in providers else pid
        groups.setdefault(identities.get(pid, default), []).append(pid)
    return groups
