"""Live catalog error rules, with fake upstream transports."""

from pathlib import Path

import httpx
import pytest

from llm_router_host import LLMRouterHost
from provider_adapters.anthropic import make_anthropic_async_call_provider, stream_anthropic
from provider_adapters.google import make_google_async_call_provider, stream_google
from provider_adapters.openai_compatible import make_async_call_provider, stream_openai_compatible


@pytest.fixture(scope="module")
def router():
    root = Path(__file__).resolve().parents[1]
    host = LLMRouterHost(root / "core/router.lua", root / "config.live.lua")
    host.init()
    return host


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "pid,status,error,expected",
    [
        (
            "openai",
            429,
            {"code": "credit_balance_exhausted", "message": "limit"},
            "payment_required",
        ),
        ("openai", 429, {"code": "insufficient_quota", "message": "limit"}, "payment_required"),
        ("openai", 429, {"code": "organization_spend_limit_exceeded"}, "payment_required"),
        ("openai", 429, {"code": "project_spend_limit_exceeded"}, "payment_required"),
        ("openai", 429, {"code": "api_key_spend_limit_exceeded"}, "payment_required"),
        ("openai", 429, {"code": "slow_down", "message": "insufficient_quota"}, "rate_limit"),
        (
            "anthropic",
            400,
            {
                "type": "invalid_request_error",
                "message": "Your credit balance is too low to access the API.",
            },
            "payment_required",
        ),
        ("anthropic", 402, {"type": "billing_error"}, "payment_required"),
        ("anthropic", 429, {"type": "rate_limit_error"}, "rate_limit"),
        ("gemini", 402, {"code": 402}, "payment_required"),
        (
            "gemini",
            429,
            {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"},
            "rate_limit",
        ),
        ("openrouter", 402, {"code": 402}, "payment_required"),
        (
            "openrouter_market",
            402,
            {"code": 402, "metadata": {"reason": "in_flight_budget_exhausted"}},
            "rate_limit",
        ),
        ("openrouter", 429, {"code": 429}, "rate_limit"),
    ],
)
async def test_provider_errors(router, stream, pid, status, error, expected):
    def respond(request):
        return httpx.Response(status, json={"error": error})

    req = router._pin_route(
        {
            "provider_id": pid,
            "served_model_id": "model",
            "messages": [{"role": "user", "content": "test"}],
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        if stream:
            adapter = {"anthropic": stream_anthropic, "gemini": stream_google}.get(
                pid, stream_openai_compatible
            )
            result = await adapter(req, fail_on_delta, client=client, env_get=lambda _: "test")
        else:
            factory = {
                "anthropic": make_anthropic_async_call_provider,
                "gemini": make_google_async_call_provider,
            }.get(pid, make_async_call_provider)
            result = await factory(client=client, env_get=lambda _: "test")(req)
    assert result["error_kind"] == expected, result


@pytest.mark.asyncio
async def test_decisions_concurrency_pressure_is_not_exhaustion(router):
    from test_decision_routing import PAYLOAD

    def respond(request):
        return httpx.Response(
            402, json={"error": {"code": 402, "metadata": {"reason": "in_flight_budget_exhausted"}}}
        )

    req = router._pin_route(
        {
            "provider_id": "openrouter",
            "protocol": "decisions",
            "decision": PAYLOAD,
            "served_model_id": "typesafe/jev-1.13",
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await make_async_call_provider(client=client, env_get=lambda _: "test")(req)
    assert result["error_kind"] == "rate_limit"


async def fail_on_delta(delta):
    pytest.fail(f"unexpected content before error: {delta!r}")


@pytest.mark.asyncio
async def test_anthropic_stream_error_after_http_success(router):
    def respond(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='event: error\ndata: {"type":"error","error":{"type":"billing_error",'
            '"message":"Account unavailable"}}\n\n',
        )

    req = router._pin_route(
        {
            "provider_id": "anthropic",
            "served_model_id": "model",
            "messages": [{"role": "user", "content": "test"}],
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await stream_anthropic(req, fail_on_delta, client=client, env_get=lambda _: "test")
    assert result["http_status"] == 200
    assert result["error_kind"] == "payment_required"


def test_reported_funding_uses_latest_read_and_remaining_quota():
    from decimal import Decimal
    import time
    import funding
    import provider_spend

    providers = {
        "openrouter": {},
        "openrouter_market": {"source": "openrouter"},
        "quota": {"api_kind": "openai_codex"},
        "buyer": {"discovery": "marketplace", "discovery_id": "antseed"},
    }
    accounts = provider_spend.accounts(providers, {})
    now = int(time.time())

    def reading(pid, kind, value, age=0):
        return dict(
            provider_id=pid,
            origin="managed",
            balance_kind=kind,
            balance=Decimal(value),
            fetched_at=now - age,
            exhausted_at=0,
        )

    readings = [
        reading("openrouter", "credits_usd", "0", 7200),
        reading("openrouter_market", "credits_usd", "24.9999999999999999"),
        reading("buyer", "deposits_usdc", "0.01"),
        reading("quota", "quota_window", "0.85"),
    ]

    def rows(overrides):
        return funding.statuses(providers, accounts, readings, overrides)

    buyer, gateway, quota = rows({})
    assert buyer["unit"] == "usdc" and buyer["alert_state"] == "exhausted"
    assert gateway["providers"] == ["openrouter", "openrouter_market"]
    assert gateway["remaining"] == "24.9999999999999999"
    assert gateway["alert_state"] == "low" and gateway["fetched_at"] == now
    assert quota["unit"] == "fraction" and quota["remaining"] == "0.15"
    assert quota["basis"] == "reported" and quota["alert_state"] == "low"
    assert rows({"codex.runway_quota_low_fraction": "0.9"})[-1]["alert_state"] == "ok"
    readings[-1]["fetched_at"] -= 901
    assert rows({"funding.quota.level": "exhausted"})[-1]["alert_state"] == "stale"
    assert rows({"funding.quota.level": "off"})[-1]["alert_state"] == "muted"
