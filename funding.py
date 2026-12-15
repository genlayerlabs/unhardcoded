"""Read-only operator funding view shared by runtime, Config and Prometheus."""

from decimal import Decimal, localcontext
import time
from typing import NamedTuple

import settings
from sources.antseed import STALE_AFTER_S
from sources.openrouter import OpenRouterSource


class Reader(NamedTuple):
    unit: str
    low_key: str
    empty_key: str | None
    stale_after: int


# Old thresholds remain the defaults for installations with saved overrides.
# Quota was expressed as consumed fraction, while the view shows remaining.
READERS = {
    "credits_usd": Reader(
        "usd",
        "openrouter.runway_credits_low_usd",
        "openrouter.runway_credits_empty_usd",
        3 * OpenRouterSource.poll_interval_s,
    ),
    "deposits_usdc": Reader(
        "usdc",
        "antseed.runway_deposits_low_usdc",
        "antseed.runway_deposits_empty_usdc",
        STALE_AFTER_S,
    ),
    "quota_window": Reader("fraction", "codex.runway_quota_low_fraction", None, 900),
}
PRIORITY = ("exhausted", "low", "stale", "ok", "muted")


def reader(pid, provider):
    if pid == "openrouter":
        return "credits_usd"
    if provider.get("api_kind") == "openai_codex":
        return "quota_window"
    if provider.get("discovery") == "marketplace" and str(
        provider.get("discovery_id", "")
    ).startswith("antseed"):
        return "deposits_usdc"


def remaining(kind, value):
    return 1 - value if kind == "quota_window" else value


def knobs(account, kind, overrides):
    prefix = f"funding.{account}."
    specs = {
        prefix + "level": {
            "provider": account,
            "type": "level",
            "default": "low" if kind else "exhausted",
            "min": None,
            "max": None,
            "label": "Funding alerts",
            "help": "Off mutes all alerts. Exhausted skips low warnings. Both active levels flag stale reads.",
        }
    }
    reader = READERS.get(kind)
    unit = reader.unit if reader else "usd"
    low = reader.low_key if reader else None
    default = Decimal(0)
    if low:
        default = remaining(
            kind, Decimal(settings.value_for(settings.SCHEMA[low], overrides.get(low)))
        )
    specs[prefix + "low_amount"] = {
        "provider": account,
        "type": "decimal",
        "default": str(default),
        "min": 0,
        "max": settings.SCHEMA[low]["max"] if low else 1000000,
        "label": f"Low remaining ({unit})",
        "help": "Warn below this amount."
        if kind
        else "Inactive until a balance reader is available.",
    }
    return specs


def alert(account, kind, amount, overrides, *, exhausted=False, stale=False):
    specs = knobs(account, kind, overrides)

    def configured(name):
        key = f"funding.{account}.{name}"
        return settings.value_for(specs[key], overrides.get(key))

    level = configured("level")
    if level == "off":
        return "muted"
    if exhausted:
        return "exhausted"
    if stale:
        return "stale"
    if amount is not None:
        empty = READERS[kind].empty_key
        floor = (
            Decimal(settings.value_for(settings.SCHEMA[empty], overrides.get(empty)))
            if empty
            else 0
        )
        if amount <= floor:
            return "exhausted"
        if level == "low" and amount < Decimal(configured("low_amount")):
            return "low"
    return "ok"


def account_readers(providers, groups):
    for account, ids in groups.items():
        kinds = (reader(pid, providers[pid]) for pid in ids)
        yield account, ids, next(filter(None, kinds), None)


def statuses(providers, groups, readings, overrides, spend=None):
    managed = {r["provider_id"]: r for r in readings if r["origin"] == "managed"}
    now = time.time()
    rows = []
    for account, ids, kind in account_readers(providers, groups):
        signals = [managed[pid] for pid in ids if pid in managed]
        since = min((r["exhausted_at"] for r in signals if r["exhausted_at"]), default=None)
        latest = max(
            (r for r in signals if r["balance_kind"] == kind and r["fetched_at"]),
            key=lambda r: r["fetched_at"],
            default=None,
        )
        fetched = latest["fetched_at"] if latest else None
        amount = remaining(kind, latest["balance"]) if latest else None
        stale = kind and (not fetched or now - fetched > READERS[kind].stale_after)
        with localcontext() as ctx:
            ctx.prec = 50
            today = sum(spend.get(pid, 0) for pid in ids) if spend is not None else None
        rows.append(
            {
                "account": account,
                "providers": ids,
                "unit": READERS[kind].unit if kind else "usd",
                "remaining": str(amount) if amount is not None else None,
                "spent_today_usd": str(today) if today is not None else None,
                "exhausted_since": since,
                "basis": "reported" if kind else "ledger",
                "fetched_at": fetched,
                "burn_per_day": None,
                "days_left": None,
                "alert_state": alert(
                    account, kind, amount, overrides, exhausted=since, stale=stale
                ),
            }
        )
    return sorted(rows, key=lambda row: (PRIORITY.index(row["alert_state"]), row["account"]))
