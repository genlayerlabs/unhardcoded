"""Exact amounts at the router's USD and USDC boundaries."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext

USD_STEP = Decimal("1e-12")
USDC_STEP = Decimal("1e-6")
CACHE_READ_FACTOR = Decimal("0.1")


def decimal_amount(value) -> Decimal | None:
    """Recover a published decimal, including from legacy numeric inputs."""
    if value is None:
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def usd_text(value: Decimal | None) -> str | None:
    """Round each final amount once, within the ledger's NUMERIC(30,12) range."""
    if value is None or not value.is_finite() or not 0 <= value < 10**18:
        return None
    with localcontext() as ctx:
        ctx.prec = 40
        rounded = value.quantize(USD_STEP, rounding=ROUND_HALF_EVEN)
        return format(rounded, "f") if rounded < 10**18 else None


def micro_usdc(value) -> int:
    amount = Decimal(str(value)).quantize(USDC_STEP, rounding=ROUND_HALF_EVEN)
    return int(amount * 1_000_000)


def usdc(micro: int) -> Decimal:
    return Decimal(micro).scaleb(-6)


def token_rates(chosen: dict, multiplier=1) -> tuple[Decimal | None, Decimal | None]:
    """Prefer raw rates. Older engines only provide scaled ranking prices."""
    raw = chosen.get("raw_price_in") is not None or chosen.get("raw_price_out") is not None
    divisor = Decimal(1) if raw else decimal_amount(multiplier)
    if divisor is None or divisor <= 0:
        divisor = Decimal(1)

    def rate(key):
        value = decimal_amount(chosen.get("raw_" + key) if raw else chosen.get(key))
        return value / divisor if value is not None else None

    with localcontext() as ctx:
        ctx.prec = 40
        return rate("price_in"), rate("price_out")


def token_cost(response: dict, rates) -> Decimal:
    pin, pout = rates
    cached = response.get("tokens_cached") or 0
    uncached = max(0, (response.get("tokens_in") or 0) - cached)
    with localcontext() as ctx:
        ctx.prec = 40
        cost = (
            (Decimal(uncached) + Decimal(cached) * CACHE_READ_FACTOR) * (pin or 0)
            + Decimal(response.get("tokens_out") or 0) * (pout or 0)
        ) / 1_000_000
    # Negative shadow prices must never turn into negative spend.
    return max(Decimal(0), cost)
