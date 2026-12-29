import asyncio
import contextlib
import json

import httpx
import pytest
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import connector_relay as relay
import control_plane_client as cp

SECRET = "bridge-secret"
AUTH = {"Authorization": f"Bearer {SECRET}"}


@pytest.fixture
def tokens(monkeypatch):
    """What the control plane knows: digest -> connection ID, or an error to raise."""
    known = {cp.sha256_hex("uhc_a"): 5, cp.sha256_hex("uhc_b"): 6}

    async def authenticate(digest):
        answer = known.get(digest, relay.Refused())
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(relay, "authenticate", authenticate)
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.invalid")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", SECRET)
    relay._connectors.clear()
    return known


@contextlib.asynccontextmanager
async def running():
    server = uvicorn.Server(uvicorn.Config(relay.app, port=0, log_level="error", **relay.SERVER))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    address = "127.0.0.1:%d" % server.servers[0].sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient(base_url=f"http://{address}", headers=AUTH, timeout=10) as client:
            yield client, f"ws://{address}/v1/connector"
    finally:
        server.should_exit = True
        await task


def socket(url, token="uhc_a"):
    return connect(url, additional_headers={"Authorization": f"Bearer {token}"})


async def receive(ws):
    return json.loads(await asyncio.wait_for(ws.recv(), 5))


async def body_of(ws, call_id):
    pieces = []
    while not (frame := await receive(ws)).get("body_end"):
        assert frame["id"] == call_id
        pieces.append(frame["body"])
    return json.loads("".join(pieces))


async def request_of(ws):
    """The ID and body of the next POST."""
    frame = await receive(ws)
    assert frame["op"] == "responses"
    return frame["id"], await body_of(ws, frame["id"])


async def send(ws, **frame):
    await ws.send(json.dumps(frame))


@pytest.mark.asyncio
async def test_a_call_goes_down_the_socket_and_back(tokens):
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.post("/connections/5/v1/responses", json={"model": "m"}))
        assert await request_of(ws) == (1, {"model": "m"})
        await send(ws, id=1, status=200)
        await send(ws, id=1, data="data: é\n")
        await send(ws, id=1, data="\n")
        await send(ws, id=1, end=True)
        response = await call
        assert (response.status_code, response.text) == (200, "data: é\n\n")
        assert response.headers["content-type"].startswith("text/event-stream")
        assert (await client.get("/connections/5")).json() == {"online": True}


@pytest.mark.asyncio
async def test_simultaneous_calls_do_not_mix(tokens):
    async with running() as (client, url), socket(url) as ws:
        calls = {n: asyncio.create_task(client.post("/connections/5/v1/responses", json={"n": n})) for n in range(4)}
        ops, bodies = {}, {}
        while len(ops) < 4:
            frame = await receive(ws)
            if "body" in frame:
                bodies[frame["id"]] = json.loads(frame["body"])
            elif frame.get("body_end"):
                ops[bodies[frame["id"]]["n"]] = frame["id"]
        ids = ops
        for n in reversed(ids):
            await send(ws, id=ids[n], status=200)
        for n in ids:
            await send(ws, id=ids[n], data=str(n))
            await send(ws, id=ids[n], end=True)
        assert {n: (await call).text for n, call in calls.items()} == {n: str(n) for n in ids}


@pytest.mark.asyncio
async def test_an_error_of_openai_keeps_its_status_and_body(tokens):
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.get("/connections/5/v1/models"))
        assert await receive(ws) == {"id": 1, "op": "models"}
        await send(ws, id=1, status=429)
        await send(ws, id=1, data='{"error":{"code":"x"}}')
        await send(ws, id=1, end=True)
        assert ((await call).status_code, (await call).json()) == (429, {"error": {"code": "x"}})


@pytest.mark.asyncio
async def test_a_call_never_reaches_the_connector_of_somebody_else(tokens):
    async with running() as (client, url), socket(url, "uhc_b") as ws:
        response = await client.post("/connections/5/v1/responses", json={})
        assert (response.status_code, response.json()["error"]["code"]) == (503, "connector_offline")
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(ws.recv(), 0.1)


@pytest.mark.asyncio
async def test_the_router_side_needs_the_secret(tokens):
    async with running() as (client, url), socket(url):
        for headers in ({"Authorization": "Bearer wrong"}, {"Authorization": "Bearer uhc_a"}, {"Authorization": ""}):
            for method, path in (("GET", ""), ("GET", "/v1/models"), ("POST", "/v1/responses")):
                response = await client.request(method, "/connections/5" + path, headers=headers)
                assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("token, status", [("uhc_unknown", 401), ("uhp_a", 401), ("", 401)])
async def test_a_wrong_token_is_refused(tokens, token, status):
    async with running() as (_, url):
        with pytest.raises(InvalidStatus) as exc:
            await socket(url, token)
        assert exc.value.response.status_code == status


@pytest.mark.asyncio
async def test_a_control_plane_outage_is_not_a_refusal(tokens):
    tokens[cp.sha256_hex("uhc_a")] = httpx.ConnectError("down")
    async with running() as (_, url):
        with pytest.raises(InvalidStatus) as exc:
            await socket(url)
        assert exc.value.response.status_code == 503


@pytest.mark.asyncio
async def test_a_revoked_token_loses_its_socket_but_an_outage_does_not_cut_it(tokens, monkeypatch):
    monkeypatch.setattr(relay, "RECHECK_S", 0.05)
    async with running() as (client, url), socket(url) as ws:
        tokens[cp.sha256_hex("uhc_a")] = httpx.ConnectError("down")
        await asyncio.sleep(0.2)
        assert (await client.get("/connections/5")).json() == {"online": True}
        del tokens[cp.sha256_hex("uhc_a")]
        with pytest.raises(ConnectionClosed) as exc:
            await asyncio.wait_for(ws.recv(), 5)
        assert exc.value.rcvd.code == relay.CLOSE_UNAUTHORIZED
        assert (await client.get("/connections/5")).json() == {"online": False}


@pytest.mark.asyncio
async def test_a_second_connector_replaces_the_first(tokens):
    async with running() as (client, url), socket(url) as first:
        pending = asyncio.create_task(client.post("/connections/5/v1/responses", json={}))
        await request_of(first)
        async with socket(url) as second:
            with pytest.raises(ConnectionClosed) as exc:
                await asyncio.wait_for(first.recv(), 5)
            assert exc.value.rcvd.code == relay.CLOSE_REPLACED
            assert (await pending).json()["error"]["code"] == "connector_offline"
            call = asyncio.create_task(client.get("/connections/5/v1/models"))
            frame = await receive(second)
            await send(second, id=frame["id"], status=200)
            await send(second, id=frame["id"], end=True)
            assert (await call).status_code == 200


@pytest.mark.asyncio
async def test_a_connector_lost_before_the_answer_is_offline(tokens):
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.post("/connections/5/v1/responses", json={}))
        await request_of(ws)
        await ws.close()
        assert ((await call).status_code, (await call).json()["error"]["code"]) == (503, "connector_offline")


@pytest.mark.asyncio
@pytest.mark.parametrize("by_message", [True, False])
async def test_a_cut_answer_does_not_look_complete(tokens, by_message):
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.post("/connections/5/v1/responses", json={}))
        await request_of(ws)
        await send(ws, id=1, status=200)
        await send(ws, id=1, data="data: half")
        if by_message:
            await send(ws, id=1, error="openai went away")
        else:
            await ws.close()
        with pytest.raises(httpx.RemoteProtocolError):
            await call


@pytest.mark.asyncio
async def test_a_caller_that_leaves_cancels_the_call(tokens):
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.post("/connections/5/v1/responses", json={}))
        await request_of(ws)
        await send(ws, id=1, status=200)
        await send(ws, id=1, data="x")
        await asyncio.sleep(0.05)
        call.cancel()
        assert await receive(ws) == {"id": 1, "op": "cancel"}
        assert not relay._connectors[5].calls


@pytest.mark.asyncio
async def test_a_connector_that_never_answers_times_out(tokens, monkeypatch):
    monkeypatch.setattr(relay, "START_TIMEOUT_S", 0.05)
    async with running() as (client, url), socket(url) as ws:
        response = await client.get("/connections/5/v1/models")
        assert (response.status_code, response.json()["error"]["code"]) == (504, "connector_timeout")
        await receive(ws)
        assert await receive(ws) == {"id": 1, "op": "cancel"}


@pytest.mark.asyncio
async def test_a_slow_reader_cannot_fill_the_memory(tokens, monkeypatch):
    monkeypatch.setattr(relay, "MAX_QUEUED", 25)
    connector = relay.Connector(None)
    (_, slow), (_, other) = connector.open(), connector.open()
    for n in range(4):
        slow.put({"data": n}, 10)
    assert [await slow.next(1) for _ in range(3)] == [{"data": 0}, {"data": 1}, None]
    other.put({"data": "x"}, 20)
    assert await other.next(1) == {"data": "x"} and connector.queued == 0
    slow, connector.calls = relay.Call(connector), {9: slow}
    connector.calls[9] = slow
    slow.put({}, 20)
    await connector.close(9, finished=True)
    assert connector.queued == 0


@pytest.mark.asyncio
async def test_limits(tokens, monkeypatch):
    monkeypatch.setattr(relay, "MAX_CALLS", 1)
    monkeypatch.setattr(relay, "MAX_BODY", 20)
    async with running() as (client, url), socket(url) as ws:
        assert (await client.post("/connections/5/v1/responses", json={"a": "x" * 30})).status_code == 413
        for bad in (b"[]", b"{", b"\xff"):
            assert (await client.post("/connections/5/v1/responses", content=bad)).status_code == 400
        first = asyncio.create_task(client.get("/connections/5/v1/models"))
        await receive(ws)
        assert (await client.get("/connections/5/v1/models")).status_code == 429
        await send(ws, id=1, status="200")
        assert (await first).status_code == 502


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["{", "\"text\"", b"\x00", '{"id": [1]}'])
async def test_nonsense_from_a_connector_harms_nobody_else(tokens, message):
    async with running() as (client, url), socket(url, "uhc_b") as other, socket(url) as ws:
        await ws.send(message)
        await asyncio.sleep(0.1)
        call = asyncio.create_task(client.get("/connections/6/v1/models"))
        await receive(other)
        await send(other, id=1, status=200)
        await send(other, id=1, end=True)
        assert (await call).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, expected", [
    (httpx.Response(200, json={"connection_id": 5}), 5),
    (httpx.Response(404, json={}), relay.Refused),
    (httpx.Response(403, json={}), httpx.HTTPError),
    (httpx.Response(200, json={"connection_id": "5"}), httpx.HTTPError),
    (httpx.Response(200, text="<html>"), httpx.HTTPError),
])
async def test_the_control_plane_decides(monkeypatch, answer, expected):
    monkeypatch.setattr(cp, "CONTROL_PLANE_URL", "https://control.invalid")
    monkeypatch.setattr(cp, "CONTROL_PLANE_INTERNAL_SECRET", SECRET)

    def handle(request):
        assert request.headers["x-internal-secret"] == SECRET
        assert json.loads(request.content) == {"sha256": "d"}
        return answer
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(cp, "_get_client", lambda: client)
        if isinstance(expected, int):
            assert await relay.authenticate("d") == expected
        else:
            with pytest.raises(expected):
                await relay.authenticate("d")


@pytest.mark.asyncio
async def test_big_simultaneous_requests_over_a_slow_connection(tokens):
    async with running() as (client, url), socket(url) as ws:
        body = {"text": "é" * 1_500_000}
        calls = [asyncio.create_task(client.post("/connections/5/v1/responses", json=body)) for _ in range(4)]
        await asyncio.sleep(1)  # Let every sender wait for a reader.
        pieces = {}
        done = 0
        while done < 4:
            frame = await receive(ws)
            if "body" in frame:
                pieces.setdefault(frame["id"], []).append(frame["body"])
            elif frame.get("body_end"):
                assert json.loads("".join(pieces[frame["id"]])) == body
                await send(ws, id=frame["id"], status=200)
                await send(ws, id=frame["id"], end=True)
                done += 1
        assert [(await call).status_code for call in calls] == [200] * 4


@pytest.mark.asyncio
async def test_a_caller_that_leaves_before_the_answer_frees_its_place(tokens):
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.post("/connections/5/v1/responses", json={}))
        await request_of(ws)
        call.cancel()
        assert await receive(ws) == {"id": 1, "op": "cancel"}
        assert not relay._connectors[5].calls


@pytest.mark.asyncio
async def test_a_dead_connection_does_not_delay_its_replacement(tokens):
    async with running() as (client, url):
        dead = await socket(url)
        dead.transport.pause_reading()
        async with socket(url) as ws:
            call = asyncio.create_task(client.get("/connections/5/v1/models"))
            assert (await receive(ws))["op"] == "models"
            await send(ws, id=1, status=200)
            await send(ws, id=1, end=True)
            assert (await asyncio.wait_for(call, 3)).status_code == 200
        dead.transport.abort()


@pytest.mark.asyncio
async def test_a_connector_cannot_send_without_limit(tokens, monkeypatch):
    monkeypatch.setattr(relay, "MAX_ANSWER", 100)
    async with running() as (client, url), socket(url) as ws:
        call = asyncio.create_task(client.get("/connections/5/v1/models"))
        await receive(ws)
        await send(ws, id=1, status=200)
        await send(ws, id=1, data="x" * 101)
        with pytest.raises(httpx.RemoteProtocolError):
            await call
        assert await receive(ws) == {"id": 1, "op": "cancel"}
        with pytest.raises(ConnectionClosed):
            await ws.send("x" * (relay.MAX_FRAME + 1))
            await ws.recv()
