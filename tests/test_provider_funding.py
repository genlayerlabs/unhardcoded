"""Live catalog error rules, with fake upstream transports."""
from pathlib import Path

import httpx
import pytest

from llm_router_host import LLMRouterHost
from provider_adapters.anthropic import make_anthropic_async_call_provider
from provider_adapters.google import make_google_async_call_provider
from provider_adapters.openai_compatible import make_async_call_provider


@pytest.fixture(scope="module")
def router():
    root = Path(__file__).resolve().parents[1]
    host = LLMRouterHost(root / "core/router.lua", root / "config.live.lua")
    host.init()
    return host


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("pid,status,error,expected", [
    ("openai", 429, {"code": "credit_balance_exhausted", "message": "limit"}, "payment_required"),
    ("openai", 429, {"code": "insufficient_quota", "message": "limit"}, "payment_required"),
    ("openai", 429, {"code": "slow_down", "message": "insufficient_quota"}, "rate_limit"),
    ("anthropic", 400, {"type": "invalid_request_error",
                        "message": "Your credit balance is too low to access the API."}, "payment_required"),
    ("anthropic", 402, {"type": "billing_error"}, "payment_required"),
    ("anthropic", 429, {"type": "rate_limit_error"}, "rate_limit"),
    ("gemini", 402, {"code": 402}, "payment_required"),
    ("gemini", 429, {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}, "rate_limit"),
    ("openrouter", 402, {"code": 402}, "payment_required"),
    ("openrouter_market", 402, {"code": 402, "metadata": {
        "reason": "in_flight_budget_exhausted"}}, "rate_limit"),
    ("openrouter", 429, {"code": 429}, "rate_limit"),
])
async def test_provider_errors(router, stream, pid, status, error, expected):
    def respond(request):
        return httpx.Response(status, json={"error": error})

    req = router._pin_route({"provider_id": pid, "served_model_id": "model",
                             "messages": [{"role": "user", "content": "test"}]})
    if stream:
        req["first_token_timeout_ms"] = 5000
    factory = {"anthropic": make_anthropic_async_call_provider,
               "gemini": make_google_async_call_provider}.get(pid, make_async_call_provider)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await factory(client=client, env_get=lambda _: "test")(req)
    assert result["error_kind"] == expected, result


@pytest.mark.asyncio
async def test_decisions_concurrency_pressure_is_not_exhaustion(router):
    from test_decision_routing import PAYLOAD

    def respond(request):
        return httpx.Response(402, json={"error": {
            "code": 402, "metadata": {"reason": "in_flight_budget_exhausted"}}})

    req = router._pin_route({"provider_id": "openrouter", "protocol": "decisions",
                             "decision": PAYLOAD, "served_model_id": "typesafe/jev-1.13"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await make_async_call_provider(client=client, env_get=lambda _: "test")(req)
    assert result["error_kind"] == "rate_limit"
