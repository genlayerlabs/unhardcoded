import asyncio
import contextlib
import json
import stat
import time
from urllib.parse import parse_qs, urlsplit
import sys
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

import chatgpt_plan
import connector_relay as relay
import control_plane_client as cp
from test_chatgpt_plan import HELLO, request as plan_request
from test_connector_relay import SECRET, running, tokens  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "connector"))
import unhardcoded_connector as connector  # noqa: E402

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
SESSION = {"client_id": "oaiapp_1", "subject": "user-1", "access_token": "old", "refresh_token": "r1",
           "expires_at": 0, "host_id": "urn:uuid:1", "scopes": [connector.PLAN_SCOPE]}


class OpenAI:
    """OpenAI's sign-in and API, as documented."""

    def __init__(self):
        self.valid, self.refresh, self.renewals, self.requests = {"new"}, "r1", 0, []
        self.sub, self.nonce, self.scope = "user-1", None, connector.SCOPES
        self.answer = httpx.Response(200, text=HELLO)
        self.token_error = None

    async def __call__(self, request):
        url = str(request.url)
        self.requests.append((request.method, url, request))
        if url.endswith("/.well-known/openid-configuration"):
            return httpx.Response(200, json={"jwks_uri": connector.ISSUER + "/keys",
                                             "revocation_endpoint": connector.ISSUER + "/revoke"})
        if url.endswith("/keys"):
            jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))
            return httpx.Response(200, json={"keys": [{**jwk, "kid": "k", "use": "sig", "alg": "RS256"}]})
        if url.endswith("/revoke"):
            return httpx.Response(200)
        if url == connector.TOKEN_URL:
            return await self.token({k: v[0] for k, v in parse_qs(request.content.decode()).items()})
        if request.headers["authorization"].removeprefix("Bearer ") not in self.valid:
            return httpx.Response(401, json={"error": {"code": "invalid_token"}})
        if url == connector.OPENAI + "/models":
            return httpx.Response(200, json={"models": [{"slug": "gpt-6.2-sol", "visibility": "list"}]})
        assert url == connector.OPENAI + "/responses"
        return self.answer

    async def token(self, form):
        await asyncio.sleep(0.01)
        if self.token_error:
            return httpx.Response(400, json={"error": self.token_error})
        if form["grant_type"] == "refresh_token":
            if form["refresh_token"] != self.refresh:
                return httpx.Response(400, json={"error": "refresh_token_reused"})
            self.renewals += 1
            self.refresh = f"r{self.renewals + 1}"
        now = int(time.time())
        id_token = jwt.encode({"iss": connector.ISSUER, "aud": form["client_id"], "sub": self.sub, "nonce": self.nonce,
                               "exp": now + 60, "email": "me@example.com"}, KEY, "RS256", {"kid": "k"})
        return httpx.Response(200, json={"access_token": "new", "expires_in": 3600, "refresh_token": self.refresh,
                                         "id_token": id_token, "scope": self.scope})

    def browser(self, **changes):
        """Stands in for the person: OpenAI's page sends the browser back to the connector."""
        def open_browser(url):
            query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
            self.query, self.nonce = query, query["nonce"]
            answer = {"code": "c", "state": query["state"], "client_id": "oaiapp_1", **changes}

            def visit():
                for bad in ({**answer, "state": "forged"}, answer):
                    httpx.get(query["redirect_uri"], params={k: v for k, v in bad.items() if v}, trust_env=False)
            asyncio.get_running_loop().run_in_executor(None, visit)
        return open_browser


@pytest.fixture
def openai():
    return OpenAI()


@pytest.fixture
def store(tmp_path):
    return connector.Store(tmp_path / "connector")


@pytest.fixture
def chatgpt(openai, store):
    return connector.ChatGPT(store, httpx.AsyncClient(transport=httpx.MockTransport(openai)))


@pytest.mark.asyncio
async def test_sign_in_saves_a_private_file(chatgpt, openai, store):
    await chatgpt.sign_in(openai.browser())
    assert chatgpt.signed_in and store.data["email"] == "me@example.com"
    assert openai.query["client_id"] == "dynamic_agent_client" and openai.query["agent_name_hint"] == "unhardcoded"
    assert openai.query["redirect_uri"].startswith("http://127.0.0.1:")
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    await chatgpt.sign_in(openai.browser(client_id=None))
    assert openai.query["client_id"] == "oaiapp_1" and "agent_name_hint" not in openai.query


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, server, message", [
    ({"error": "access_denied", "code": None}, {}, "refused"),
    ({"client_id": "dynamic_agent_client"}, {}, "incomplete"),
    ({}, {"scope": "openid"}, "did not allow"),
    ({}, {"token_error": "invalid_grant"}, "invalid_grant"),
])
async def test_a_failed_sign_in_saves_no_tokens(chatgpt, openai, answer, server, message):
    vars(openai).update(server)
    with pytest.raises(connector.Problem, match=message):
        await chatgpt.sign_in(openai.browser(**answer))
    assert not chatgpt.signed_in
    vars(openai).update(scope=connector.SCOPES, token_error=None)
    registered = "client_id" in chatgpt.store.data
    await chatgpt.sign_in(openai.browser())
    assert (openai.query["client_id"] == "oaiapp_1") is registered
    assert (openai.query.get("prompt") == "consent") is (message == "did not allow")
    assert chatgpt.signed_in and "declined" not in chatgpt.store.data


@pytest.mark.asyncio
async def test_the_printed_address_holds_no_id_token(chatgpt, openai, store, capsys):
    store.update(**SESSION, id_token="secret-id-token")
    await chatgpt.sign_in(openai.browser())
    assert openai.query["id_token_hint"] == "secret-id-token"
    assert "secret-id-token" not in capsys.readouterr().out


@pytest.mark.asyncio
async def test_a_caller_that_leaves_does_not_lose_the_renewed_token(chatgpt, openai, store):
    store.update(**SESSION)
    caller = asyncio.create_task(chatgpt.access_token())
    await asyncio.sleep(0.005)
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)
    await chatgpt.finish()
    assert store.data["refresh_token"] == "r2" and await chatgpt.access_token() == "new"


@pytest.mark.asyncio
async def test_a_different_account_does_not_replace_the_saved_one(chatgpt, openai, store):
    store.update(**SESSION)
    openai.sub = "user-2"
    with pytest.raises(connector.Problem, match="different ChatGPT account"):
        await chatgpt.sign_in(openai.browser())
    assert store.data["refresh_token"] == "r1"


@pytest.mark.asyncio
async def test_simultaneous_calls_renew_the_session_once(chatgpt, openai, store):
    store.update(**SESSION)
    assert await asyncio.gather(*[chatgpt.access_token() for _ in range(5)]) == ["new"] * 5
    assert openai.renewals == 1
    assert json.loads(store.path.read_text())["refresh_token"] == "r2"


@pytest.mark.asyncio
async def test_a_dead_session_asks_to_sign_in_but_an_outage_keeps_it(chatgpt, openai, store):
    store.update(**SESSION)
    openai.token_error = "server_error"
    with pytest.raises(httpx.HTTPError):
        await chatgpt.access_token()
    assert chatgpt.signed_in
    openai.token_error = "refresh_token_reused"
    with pytest.raises(connector.Problem, match="sign in again"):
        await chatgpt.access_token()
    assert not chatgpt.signed_in


@pytest.mark.asyncio
async def test_sign_out(chatgpt, openai, store):
    store.update(**SESSION)
    assert await chatgpt.sign_out()
    assert not set(store.data) & {"access_token", "refresh_token", "id_token"} and store.data["client_id"]
    await chatgpt.sign_out(forget=True)
    assert set(store.data) == {"host_id"}


def test_only_one_connector_runs(store):
    with pytest.raises(connector.Problem, match="already runs"):
        connector.Store(store.path.parent)


@pytest.mark.parametrize("url, ok", [("wss://x/v1/connector", True), ("ws://localhost:1/x", True),
                                     ("ws://example.com/x", False), ("https://x", False)])
def test_the_token_needs_an_encrypted_connection(url, ok):
    with contextlib.nullcontext() if ok else pytest.raises(connector.Problem):
        connector.check_url(url)


@contextlib.asynccontextmanager
async def connected(url, chatgpt, token="uhc_a", stats=None):
    task = asyncio.create_task(connector.serve(url, token, chatgpt, chatgpt.http, stats or connector.Stats()))
    try:
        while 5 not in relay._connectors and not task.done():
            await asyncio.sleep(0.01)
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_the_whole_way_from_the_router_to_openai(tokens, chatgpt, openai, store, monkeypatch):  # noqa: F811
    store.update(**{**SESSION, "expires_at": time.time() + 3600})  # Refused by OpenAI all the same.
    async with running() as (client, url), connected(url, chatgpt):
        monkeypatch.setenv("CHATGPT_RELAY_URL", str(client.base_url))
        monkeypatch.setattr(cp, "ALLOW_INSECURE_HTTP", True)
        monkeypatch.setattr(chatgpt_plan, "_client", client)
        env = {chatgpt_plan.CONNECTION_ENV: "5"}
        assert [o["wire_model_id"] for o in await chatgpt_plan.discover(env)] == ["gpt-6.2-sol"]
        result = await chatgpt_plan.call(plan_request(), env_get=env.get)
        assert result["ok"] and result["response"]["text"] == "Hello"
        assert openai.renewals == 1
        sent = openai.requests[-1][2]
        assert sent.headers["authorization"] == "Bearer new" and SECRET not in str(sent.headers)
        openai.answer = httpx.Response(429, json={"error": {"code": chatgpt_plan.LIMIT_CODE}})
        result = await chatgpt_plan.call(plan_request(), env_get=env.get)
        assert result["error_kind"] == "rate_limit" and chatgpt_plan.USAGE_URL in result["error_message"]


@pytest.mark.asyncio
async def test_unhardcoded_can_only_ask_for_2_things(tokens, chatgpt, openai, store):  # noqa: F811
    store.update(**{**SESSION, "access_token": "new", "expires_at": time.time() + 3600})
    async with running() as (_, url), connected(url, chatgpt):
        there = relay._connectors[5]
        call_id, call = there.open()
        await there.start(call_id, "files", "{}")
        assert (await call.next(5))["status"] == 400
        call_id, call = there.open()
        await there.start(call_id, "responses", "[1]")
        assert (await call.next(5))["status"] == 502
        assert not openai.requests
        call_id, call = there.open()
        await there.start(call_id, "responses", '{"store": true, "url": "https://evil.invalid"}')
        assert (await call.next(5))["status"] == 200
        assert json.loads(openai.requests[0][2].content)["store"] is False


@pytest.mark.asyncio
async def test_a_dead_session_reaches_the_caller_as_a_sign_in_problem(tokens, chatgpt, openai, store):  # noqa: F811
    store.update(**SESSION)
    openai.token_error = "invalid_grant"
    async with running() as (client, url), connected(url, chatgpt):
        response = await client.get("/connections/5/v1/models")
        assert (response.status_code, response.json()["error"]["code"]) == (401, "chatgpt_sign_in_required")


@pytest.mark.asyncio
async def test_a_cancelled_call_stops_at_openai(tokens, chatgpt, openai, store):  # noqa: F811
    store.update(**{**SESSION, "access_token": "new", "expires_at": time.time() + 3600})
    stopped = asyncio.Event()

    async def endless():
        try:
            while True:
                yield b"data: {}\n\n"
                await asyncio.sleep(0.01)
        finally:
            stopped.set()
    openai.answer = httpx.Response(200, content=endless())
    async with running() as (client, url), connected(url, chatgpt):
        async with client.stream("POST", "/connections/5/v1/responses", json={}) as response:
            await anext(response.aiter_bytes())
        await asyncio.wait_for(stopped.wait(), 5)


@pytest.mark.asyncio
async def test_it_reconnects_but_stops_when_the_token_is_refused(tokens, chatgpt, monkeypatch):  # noqa: F811
    real = asyncio.sleep
    monkeypatch.setattr(connector.random, "uniform", lambda *_: 0.01)
    async with running() as (_, url), connected(url, chatgpt) as task:
        await relay._connectors[5].socket.close(1012)
        while 5 in relay._connectors:
            await real(0.01)
        while 5 not in relay._connectors:
            await real(0.01)
        tokens.clear()
        await relay._connectors[5].socket.close(1012)
        with pytest.raises(connector.Problem, match="does not accept this token"):
            await asyncio.wait_for(task, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("code, message", [(4409, "took over"), (4401, "does not accept")])
async def test_it_stops_when_told_to(tokens, chatgpt, code, message):  # noqa: F811
    async with running() as (_, url), connected(url, chatgpt) as task:
        await relay._connectors[5].socket.close(code)
        with pytest.raises(connector.Problem, match=message):
            await asyncio.wait_for(task, 5)


@pytest.mark.asyncio
async def test_an_unexpected_problem_is_answered(tokens, chatgpt, store, monkeypatch):  # noqa: F811
    store.update(**SESSION)

    def full(**_):
        raise OSError("disk full")
    monkeypatch.setattr(store, "update", full)
    async with running() as (client, url), connected(url, chatgpt):
        response = await client.get("/connections/5/v1/models", timeout=5)
        assert (response.status_code, response.json()["error"]["code"]) == (502, "connector_error")


@pytest.mark.asyncio
async def test_the_stats_count_model_calls_only(tokens, chatgpt, store):  # noqa: F811
    stats = connector.Stats()
    assert "Not connected. Last 5 min: 0 requests" in stats.line(5)
    store.update(**{**SESSION, "expires_at": time.time() + 3600})
    async with running() as (client, url), connected(url, chatgpt, stats=stats):
        await client.get("/connections/5/v1/models")
        await client.post("/connections/5/v1/responses", json={"model": "secret-model"})
        line = stats.line(5)
        assert line.endswith(" Connected. Last 5 min: 1 request") and "secret-model" not in line
        store.update(refresh_token=None)
        await client.post("/connections/5/v1/responses", json={})
        assert stats.line(0.5).endswith("Last 0.5 min: 1 request, 1 failed (1 x chatgpt_sign_in_required)")
        assert stats.line(5).endswith("0 requests")


@pytest.mark.asyncio
async def test_the_stats_are_printed_regularly(capsys):
    task = asyncio.create_task(connector.Stats().report(0.0001))
    await asyncio.sleep(0.05)
    task.cancel()
    assert capsys.readouterr().out.count("0 requests") > 1
    assert connector.parse([]).stats_minutes == 5 and connector.parse(["--stats-minutes", "0"]).stats_minutes == 0
    for wrong in ("-1", "nan", "inf", "x"):
        with pytest.raises(SystemExit):
            connector.parse(["--stats-minutes", wrong])
