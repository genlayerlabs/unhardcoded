"""Carries ChatGPT plan calls to the connector on the user's own computer.

A connector (connector/unhardcoded_connector.py) keeps the OpenAI tokens and holds
1 WebSocket to this process. The router calls /connections/<id>/v1/... as if it were
OpenAI's API; the relay passes the request down that socket and streams the answer back.
Run exactly 1 replica: a socket lives in the process that accepted it.
Protocol: docs/CHATGPT-CONNECTOR.md.
"""
import argparse
import asyncio
import json
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

import control_plane_client as cp

log = logging.getLogger(__name__)
TOKEN_PREFIX = "uhc_"
RECHECK_S = 60
START_TIMEOUT_S = 120
IDLE_TIMEOUT_S = 180
MAX_BODY = 32 * 1024 * 1024
MAX_ANSWER = 32 * 1024 * 1024
MAX_FRAME = 1024 * 1024
MAX_CALLS = 16
MAX_QUEUED = 4 * 1024 * 1024  # characters that 1 connector may have waiting for slow readers
PIECE = 64 * 1024
CLOSE_UNAUTHORIZED, CLOSE_REPLACED = 4401, 4409
# The default WebSocket implementation fails when 2 tasks wait for the same slow connection.
# Without compression, a small message cannot grow into a big one.
SERVER = dict(ws="websockets-sansio", ws_max_size=MAX_FRAME, ws_per_message_deflate=False,
              ws_ping_interval=20, ws_ping_timeout=60)

_connectors = {}
_closing = set()


class Refused(Exception):
    """The control plane says that this token is not valid (any more)."""


async def authenticate(digest):
    """The connection ID of a token. Raises Refused, or httpx.HTTPError when there is no answer."""
    response = await cp._get_client().post(
        f"{cp.CONTROL_PLANE_URL}/internal/connectors/resolve", json={"sha256": digest},
        headers={"x-internal-secret": cp.CONTROL_PLANE_INTERNAL_SECRET})
    if response.status_code == 404:
        raise Refused
    response.raise_for_status()
    try:
        connection_id = response.json()["connection_id"]
    except (ValueError, KeyError, TypeError) as exc:
        raise httpx.DecodingError("invalid connector answer") from exc
    if type(connection_id) is not int or connection_id <= 0:
        raise httpx.DecodingError("invalid connector answer")
    return connection_id


class Call:
    def __init__(self, connector):
        self.connector = connector
        self.frames = asyncio.Queue()
        self.queued = 0
        self.lost = asyncio.Event()

    def put(self, frame, size):
        if self.lost.is_set():
            return
        if self.connector.queued + size > MAX_QUEUED:
            self.lost.set()
            return
        self.queued += size
        self.connector.queued += size
        self.frames.put_nowait((frame, size))

    def _take(self, item):
        frame, size = item
        self.queued -= size
        self.connector.queued -= size
        return frame

    def discard(self):
        self.lost.set()
        self.connector.queued -= self.queued
        self.queued = 0
        self.frames = asyncio.Queue()

    async def next(self, timeout):
        """The next frame, or None once the connector is gone or the reader fell too far behind."""
        if self.frames.empty() and not self.lost.is_set():
            waits = [asyncio.ensure_future(self.frames.get()), asyncio.ensure_future(self.lost.wait())]
            try:
                await asyncio.wait(waits, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if waits[0].done():
                    return self._take(waits[0].result())
            finally:
                for wait in waits:
                    wait.cancel()
            if not self.lost.is_set():
                raise TimeoutError
        return None if self.frames.empty() else self._take(self.frames.get_nowait())


class Connector:
    def __init__(self, socket):
        self.socket = socket
        self.calls = {}
        self.queued = 0
        self.last_id = 0
        self._sending = asyncio.Lock()

    def open(self):
        self.last_id += 1
        call = self.calls[self.last_id] = Call(self)
        return self.last_id, call

    async def start(self, call_id, op, body):
        await self.send({"id": call_id, "op": op})
        if body is not None:
            # In pieces, so that a slow connection still carries pings and other calls in between.
            for start in range(0, len(body), PIECE):
                await self.send({"id": call_id, "body": body[start:start + PIECE]})
            await self.send({"id": call_id, "body_end": True})

    async def close(self, call_id, finished):
        call = self.calls.pop(call_id, None)
        if call is None:
            return
        call.discard()
        if not finished:
            try:
                await self.send({"id": call_id, "op": "cancel"})
            except (RuntimeError, WebSocketDisconnect):
                pass  # The socket is gone, and the call with it.

    async def send(self, frame):
        text = json.dumps(frame, separators=(",", ":"))
        async with self._sending:
            await self.socket.send_text(text)

    async def read(self):
        while True:
            text = await self.socket.receive_text()
            frame = json.loads(text)
            call = self.calls.get(frame.get("id")) if isinstance(frame, dict) else None
            if call is not None:
                call.put(frame, len(text))
            await asyncio.sleep(0)  # A flood from 1 connector must not hold up the others.

    def drop(self):
        for call in self.calls.values():
            call.lost.set()


@asynccontextmanager
async def _lifespan(_app):
    if not cp.enabled():
        raise RuntimeError("CONTROL_PLANE_URL and CONTROL_PLANE_INTERNAL_SECRET are required")
    yield


app = FastAPI(lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.websocket("/v1/connector")
async def connector_socket(socket: WebSocket):
    scheme, _, token = socket.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.startswith(TOKEN_PREFIX) or len(token) > 200:
        return await _refuse(socket, 401)
    digest = cp.sha256_hex(token)
    try:
        connection_id = await authenticate(digest)
    except Refused:
        return await _refuse(socket, 401)
    except httpx.HTTPError as exc:
        log.warning("Cannot check a connector token: %r", exc)
        return await _refuse(socket, 503)
    await socket.accept()
    connector = Connector(socket)
    previous, _connectors[connection_id] = _connectors.get(connection_id), connector
    if previous is not None:
        previous.drop()
        # Not awaited: a dead connection answers the close only after a timeout.
        closing = asyncio.create_task(_close(previous.socket, CLOSE_REPLACED, "Another connector uses this token"))
        _closing.add(closing)
        closing.add_done_callback(_closing.discard)
    tasks = [asyncio.create_task(connector.read()), asyncio.create_task(_recheck(digest))]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        error = next(iter(done)).exception()
        if isinstance(error, Refused):
            await _close(socket, CLOSE_UNAUTHORIZED, "The token was revoked")
        elif not isinstance(error, WebSocketDisconnect):
            log.warning("Connector %s sent an invalid message: %r", connection_id, error)
            await _close(socket, 1003, "Invalid message")
    finally:
        for task in tasks:
            task.cancel()
        connector.drop()
        if _connectors.get(connection_id) is connector:
            del _connectors[connection_id]


async def _recheck(digest):
    while True:
        await asyncio.sleep(RECHECK_S)
        try:
            await authenticate(digest)
        except httpx.HTTPError as exc:
            # Calls need the control plane anyway, so an outage must not cut every connector.
            log.warning("Cannot recheck a connector token: %r", exc)


async def _refuse(socket, status):
    response = Response(status_code=status)
    del response.headers["content-length"]  # The WebSocket implementation adds its own.
    await socket.send_denial_response(response)


async def _close(socket, code, reason):
    try:
        await socket.close(code, reason)
    except (RuntimeError, WebSocketDisconnect):
        pass  # Already closed by the other side.


def _error(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status)


def _authorized(request):
    scheme, _, secret = request.headers.get("authorization", "").partition(" ")
    return scheme.lower() == "bearer" and cp.internal_secret_ok({"x-internal-secret": secret})


@app.get("/connections/{connection_id}")
async def status(connection_id: int, request: Request):
    if not _authorized(request):
        return _error(401, "unauthorized", "unauthorized")
    return {"online": connection_id in _connectors}


@app.get("/connections/{connection_id}/v1/models")
async def models(connection_id: int, request: Request):
    return await _relay(connection_id, request, "models")


@app.post("/connections/{connection_id}/v1/responses")
async def responses(connection_id: int, request: Request):
    return await _relay(connection_id, request, "responses")


async def _relay(connection_id, request, op):
    if not _authorized(request):
        return _error(401, "unauthorized", "unauthorized")
    body = None
    if op == "responses":
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > MAX_BODY:
                return _error(413, "request_too_large", "The request is too large for the ChatGPT connector.")
        try:
            if not isinstance(json.loads(raw), dict):
                raise ValueError
            body = raw.decode()
        except ValueError:
            return _error(400, "invalid_request", "Expected a JSON object.")
        del raw
    offline = _error(503, "connector_offline", "The ChatGPT connector is not running on the user's computer.")
    connector = _connectors.get(connection_id)
    if connector is None:
        return offline
    if len(connector.calls) >= MAX_CALLS:
        return _error(429, "connector_busy", "Too many calls at once for this ChatGPT connector.")
    call_id, call = connector.open()
    started = False

    async def first_frame():
        await connector.start(call_id, op, body)
        return await call.next(START_TIMEOUT_S)
    try:
        head = await _unless_left(request, first_frame())
        if head is None:
            return offline
        code = head.get("status")
        if type(code) is not int or not 200 <= code <= 599:
            return _error(502, "connector_error", "The ChatGPT connector could not reach OpenAI.")
        started = True
    except (RuntimeError, WebSocketDisconnect):
        return offline
    except TimeoutError:
        return _error(504, "connector_timeout", "The ChatGPT connector did not answer in time.")
    finally:
        if not started:
            await connector.close(call_id, finished=False)
    return Answer(connector, call_id, call, code,
                  "text/event-stream" if op == "responses" and code == 200 else "application/json")


async def _unless_left(request, work):
    """The result of `work`, or None once the caller has left: nobody pays for an answer that nobody reads."""
    async def left():
        while (await request.receive())["type"] != "http.disconnect":
            pass
    tasks = [asyncio.ensure_future(work), asyncio.ensure_future(left())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        return tasks[0].result() if tasks[0].done() else None
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class Answer(StreamingResponse):
    def __init__(self, connector, call_id, call, code, media_type):
        super().__init__(self._chunks(call), code, media_type=media_type)
        self.connector, self.call_id, self.finished = connector, call_id, False

    async def __call__(self, scope, receive, send):
        # Not in _chunks(): it never runs when the caller leaves before the body starts.
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.connector.close(self.call_id, self.finished)

    async def _chunks(self, call):
        total = 0
        while True:
            frame = await call.next(IDLE_TIMEOUT_S)
            if frame is None or frame.get("error"):
                # Breaks the HTTP body, so the router cannot take a cut answer for a whole one.
                raise RuntimeError("the ChatGPT connector stopped in the middle of an answer")
            if frame.get("end"):
                self.finished = True
                return
            data = frame.get("data")
            if isinstance(data, str):
                chunk = data.encode("utf-8", "replace")
                total += len(chunk)
                if total > MAX_ANSWER:
                    raise RuntimeError("the ChatGPT connector sent too much")
                yield chunk


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description="Relay between the router and ChatGPT connectors.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    uvicorn.run(app, **SERVER, **vars(parser.parse_args()))


if __name__ == "__main__":
    main()
