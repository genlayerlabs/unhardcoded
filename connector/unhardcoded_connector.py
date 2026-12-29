# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx==0.28.1", "websockets==17.4", "PyJWT[crypto]==2.15.1"]
# ///
"""Lets your own Unhardcoded routes use your own ChatGPT plan.

    uv run unhardcoded_connector.py

It signs you in to ChatGPT, keeps the OpenAI tokens on this computer only, and stays
connected to Unhardcoded. It can do 2 things for Unhardcoded: list your plan's models and
send a request to OpenAI's Responses API. https://github.com/genlayerlabs/unhardcoded
"""
import argparse
import asyncio
import base64
import codecs
import contextlib
import getpass
import hashlib
import json
import os
import random
import secrets
import sys
import time
import uuid
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

try:
    import fcntl
except ImportError:  # Windows
    import msvcrt

    def lock(file):
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
else:
    def lock(file):
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

DEFAULT_URL = "wss://api.unhardcoded.com/v1/connector"
OPENAI = "https://api.openai.com/v1"
ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
REGISTRATION_CLIENT = "dynamic_agent_client"
SIGN_IN_S = 600
REFRESH_MARGIN_S = 300
CHUNK = 64 * 1024
MAX_FRAME = 1024 * 1024
MAX_BODY = 64 * 1024 * 1024
DEAD_SESSION = {"invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
                "refresh_token_invalidated", "refresh_token_reused"}
CLOSE_UNAUTHORIZED, CLOSE_REPLACED = 4401, 4409
CONDITIONS = """You are connecting your own ChatGPT plan. OpenAI's terms apply:
  https://openai.com/policies/terms-of-use/
Use it only for your own personal apps. Do not share it, resell it or use it to serve other people.
OpenAI may limit or suspend your account."""


TOKEN_REFUSED = ("Unhardcoded does not accept this token. Create a new one on the Providers page, "
                 "then start the connector with --new-token.")
SESSION_ENDED = "The ChatGPT session ended. Restart the connector to sign in again."


class Problem(Exception):
    """Something that only the person can fix."""


class Store:
    """1 private JSON file, and a lock that keeps a second connector from racing for the same tokens."""

    def __init__(self, folder):
        self.path = Path(folder) / "credentials.json"
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = open(self.path.with_suffix(".lock"), "w")
        try:
            lock(self._lock)
        except OSError:
            raise Problem("Another connector already runs on this computer.") from None
        try:
            self.data = json.loads(self.path.read_text())
        except FileNotFoundError:
            self.data = {}
        except ValueError:
            raise Problem(f"{self.path} is damaged. Delete it and start again.") from None

    def update(self, **values):
        self.data = {k: v for k, v in {**self.data, **values}.items() if v is not None}
        temporary = self.path.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            json.dump(self.data, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(self.path)


def error_code(response):
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        error = None
    if isinstance(error, dict):
        error = error.get("code")
    return str(error or f"HTTP {response.status_code}")[:80]


def token_fields(response):
    try:
        body = response.json()
        fields = {"access_token": body["access_token"], "expires_at": time.time() + float(body["expires_in"])}
    except (ValueError, KeyError, TypeError):
        raise httpx.DecodingError("OpenAI returned an unexpected answer. Try again.") from None
    # A refresh may leave these out, meaning that they did not change.
    fields.update({k: body[k] for k in ("refresh_token", "id_token") if body.get(k)})
    if body.get("scope") is not None:
        fields["scopes"] = body["scope"].split()
    return fields


class ChatGPT:
    def __init__(self, store, http):
        self.store, self.http = store, http
        self._refreshing = None

    @property
    def signed_in(self):
        return bool(self.store.data.get("refresh_token"))

    async def sign_in(self, open_browser=webbrowser.open):
        saved = self.store.data
        if not saved.get("host_id"):
            self.store.update(host_id=uuid.uuid4().urn)
            saved = self.store.data
        state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
        server = _CallbackServer(state)
        try:
            redirect_uri = f"http://127.0.0.1:{server.server_port}/auth/callback"
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
            query = {
                "client_id": saved.get("client_id") or REGISTRATION_CLIENT, "ext_agent_host_id": saved["host_id"],
                "response_type": "code", "redirect_uri": redirect_uri, "scope": SCOPES, "resource": OPENAI,
                "state": state, "nonce": nonce, "code_challenge_method": "S256", "code_challenge": challenge}
            if not saved.get("client_id"):
                query["agent_name_hint"] = "unhardcoded"
            elif saved.get("email"):
                query["login_hint"] = saved["email"]
            if saved.get("declined"):
                query["prompt"] = "consent"
            # The printed address must not hold the ID token.
            print("Continue with ChatGPT in your browser. If it did not open, use this address:\n"
                  f"{AUTHORIZE_URL}?{urlencode(query)}\n")
            if saved.get("client_id") and saved.get("id_token"):
                query["id_token_hint"] = saved["id_token"]
            open_browser(f"{AUTHORIZE_URL}?{urlencode(query)}")
            answer = await asyncio.to_thread(server.wait, SIGN_IN_S)
        finally:
            server.stopped = True
            server.server_close()
        if answer.get("error"):
            raise Problem(f"OpenAI refused the sign-in: {answer['error'][:80]}")
        issued = answer.get("client_id") or saved.get("client_id")
        if not answer.get("code") or not issued or issued == REGISTRATION_CLIENT:
            raise Problem("OpenAI returned an incomplete answer. Try again.")
        if saved.get("client_id") and issued != saved["client_id"]:
            raise Problem("OpenAI answered for a different registration. Nothing was changed.")
        # OpenAI wants the registration reused, even when the rest of this sign-in fails.
        self.store.update(client_id=issued)
        response = await self._post(TOKEN_URL, {
            "grant_type": "authorization_code", "client_id": issued, "code": answer["code"],
            "code_verifier": verifier, "redirect_uri": redirect_uri, "resource": OPENAI})
        if response.status_code != 200:
            raise Problem(f"The sign-in failed: {error_code(response)}")
        tokens = token_fields(response)
        claims = await self._claims(tokens.get("id_token"), issued, nonce)
        if saved.get("subject") and claims["sub"] != saved["subject"]:
            raise Problem("This is a different ChatGPT account. Run `logout --forget` first to change accounts.")
        self.store.update(subject=claims["sub"], email=claims.get("email"), id_token=tokens["id_token"])
        if PLAN_SCOPE not in tokens.get("scopes", []):
            self.store.update(declined=True)
            raise Problem("You did not allow using your ChatGPT plan. Start again and allow it.")
        if not tokens.get("refresh_token"):
            raise Problem("OpenAI returned an unexpected answer. Try again.")
        self.store.update(declined=None, **tokens)

    async def access_token(self, rejected=None):
        """A valid token. `rejected` is one that OpenAI just refused, whatever its expiry says."""
        saved = self.store.data
        if not saved.get("refresh_token"):
            raise Problem(SESSION_ENDED)
        if self._refreshing is None:
            if saved["access_token"] != rejected and time.time() < saved["expires_at"] - REFRESH_MARGIN_S:
                return saved["access_token"]
            self._refreshing = asyncio.create_task(self._refresh())
            self._refreshing.add_done_callback(self._refreshed)
        # OpenAI rotates the refresh token on every use: all callers share 1 renewal,
        # and a caller that leaves must not stop it before the new token is saved.
        return await asyncio.shield(self._refreshing)

    def _refreshed(self, task):
        self._refreshing = None
        if not task.cancelled():
            task.exception()  # Every caller may have left.

    async def finish(self):
        """Let a running renewal save its token."""
        if self._refreshing is not None:
            await asyncio.wait([self._refreshing], timeout=30)

    async def _refresh(self):
        saved = self.store.data
        response = await self._post(TOKEN_URL, {
            "grant_type": "refresh_token", "client_id": saved["client_id"],
            "refresh_token": saved["refresh_token"], "resource": OPENAI})
        if response.status_code == 200:
            self.store.update(**token_fields(response))
            return self.store.data["access_token"]
        code = error_code(response)
        if code in DEAD_SESSION:
            self.store.update(access_token=None, refresh_token=None, expires_at=None)
            raise Problem(SESSION_ENDED)
        raise httpx.HTTPError(f"cannot renew the ChatGPT session: {code}")

    async def sign_out(self, forget=False):
        saved, revoked = self.store.data, True
        if saved.get("refresh_token"):
            for delay in (1, 2, 0):
                try:
                    endpoint = await self._endpoint("revocation_endpoint")
                    revoked = (await self._post(endpoint, {
                        "token": saved["refresh_token"], "token_type_hint": "refresh_token",
                        "client_id": saved["client_id"]})).status_code == 200
                except (httpx.HTTPError, ValueError, Problem):
                    revoked = False
                if revoked:
                    break
                await asyncio.sleep(delay)
        account = dict(client_id=None, subject=None, email=None, declined=None) if forget else {}
        self.store.update(access_token=None, refresh_token=None, id_token=None, expires_at=None, scopes=None, **account)
        return revoked

    async def _claims(self, token, client_id, nonce):
        keys = (await self.http.get(await self._endpoint("jwks_uri"))).raise_for_status().json()
        try:
            kid = jwt.get_unverified_header(token).get("kid")
            key = next(k for k in jwt.PyJWKSet.from_dict(keys).keys if k.key_id == kid)
            claims = jwt.decode(token, key.key, algorithms=["RS256"], audience=client_id, issuer=ISSUER, leeway=60,
                                options={"require": ["iss", "aud", "exp", "sub", "nonce"]})
        except (jwt.PyJWTError, StopIteration):
            raise Problem("OpenAI returned an invalid ID token. Nothing was saved.") from None
        if not secrets.compare_digest(str(claims["nonce"]), nonce):
            raise Problem("The ID token belongs to another sign-in. Nothing was saved.")
        return claims

    async def _endpoint(self, name):
        url = (await self.http.get(f"{ISSUER}/.well-known/openid-configuration")).raise_for_status().json().get(name)
        if not isinstance(url, str) or not url.startswith(f"{ISSUER}/"):
            raise Problem("OpenAI returned an unexpected configuration.")
        return url

    async def _post(self, url, form):
        return await self.http.post(url, data=form)


class _CallbackServer(HTTPServer):
    def __init__(self, state):
        super().__init__(("127.0.0.1", 0), _Callback)
        self.state, self.answer, self.stopped = state, None, False

    def wait(self, seconds):
        deadline = time.monotonic() + seconds
        self.timeout = 1  # Ctrl+C waits for this thread.
        while self.answer is None and not self.stopped:
            if time.monotonic() > deadline:
                raise Problem("The sign-in took too long. Start again.")
            self.handle_request()
        return self.answer


class _Callback(BaseHTTPRequestHandler):
    timeout = 10

    def do_GET(self):
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        ours = url.path == "/auth/callback" and secrets.compare_digest(
            query.get("state", "").encode(), self.server.state.encode())
        text = b"Done. Go back to the connector.\n" if ours else b"This is not the sign-in in progress.\n"
        self.send_response(200 if ours else 400)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)
        if ours:
            self.server.answer = query

    def log_message(self, *args):
        pass  # The address holds the sign-in code.


class Stats:
    def __init__(self):
        self.connected, self.requests, self.failures = False, 0, Counter()

    def line(self, minutes):
        """What happened since the last line."""
        text = f"{time.strftime('%H:%M')} {'Connected' if self.connected else 'Not connected'}. " \
               f"Last {minutes:g} min: {self.requests} request{'' if self.requests == 1 else 's'}"
        if self.failures:
            reasons = ", ".join(f"{count} x {reason}" for reason, count in self.failures.most_common())
            text += f", {self.failures.total()} failed ({reasons})"
        self.requests, self.failures = 0, Counter()
        return text

    async def report(self, minutes):
        while True:
            await asyncio.sleep(minutes * 60)
            print(self.line(minutes), flush=True)


class Bridge:
    """Runs the calls of 1 WebSocket."""

    def __init__(self, socket, chatgpt, http, stats):
        self.socket, self.chatgpt, self.http, self.stats = socket, chatgpt, http, stats
        self.calls, self.bodies = {}, {}

    async def run(self):
        try:
            async for message in self.socket:
                frame = json.loads(message)
                call_id, op = frame.get("id"), frame.get("op")
                if op == "cancel":
                    self.bodies.pop(call_id, None)
                    if call_id in self.calls:
                        self.calls[call_id].cancel()
                elif op == "responses":
                    self.bodies[call_id] = []
                elif op is not None:
                    self._start(call_id, op)
                elif call_id in self.bodies:
                    if frame.get("body_end"):
                        self._start(call_id, "responses", "".join(self.bodies.pop(call_id)))
                    else:
                        self.bodies[call_id].append(frame["body"])
                        if sum(len(piece) for pieces in self.bodies.values() for piece in pieces) > MAX_BODY:
                            raise ValueError("too much to send")
        finally:
            running = list(self.calls.values())
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)

    def _start(self, call_id, op, body=None):
        task = self.calls[call_id] = asyncio.create_task(self._call(call_id, op, body))
        task.add_done_callback(lambda _: self.calls.pop(call_id, None))

    async def _call(self, call_id, op, body):
        started = False
        self.stats.requests += op == "responses"
        try:
            # These 2 fixed requests are everything that Unhardcoded can ask for.
            if op == "models":
                method, path, body = "GET", "/models", None
            elif op == "responses":
                method, path, body = "POST", "/responses", {**json.loads(body), "store": False, "stream": True}
            else:
                return await self._answer(call_id, 400, "unsupported_operation", "Update the ChatGPT connector.")
            async with contextlib.AsyncExitStack() as stack:
                token = await self.chatgpt.access_token()
                response = await self._open(stack, method, path, body, token)
                if response.status_code == 401:
                    await response.aclose()
                    token = await self.chatgpt.access_token(rejected=token)
                    response = await self._open(stack, method, path, body, token)
                started = True
                if op == "responses" and response.status_code != 200:
                    self.stats.failures[f"HTTP {response.status_code}"] += 1
                await self._send(id=call_id, status=response.status_code)
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                # Not aiter_bytes(CHUNK): it holds text back until a chunk is full.
                async for chunk in response.aiter_bytes():
                    text = decoder.decode(chunk)
                    for start in range(0, len(text), CHUNK):
                        await self._send(id=call_id, data=text[start:start + CHUNK])
                if text := decoder.decode(b"", final=True):
                    await self._send(id=call_id, data=text)
                await self._send(id=call_id, end=True)
        except ConnectionClosed:
            pass
        except Problem as exc:
            print(exc, file=sys.stderr)
            await self._fail(call_id, op, started, 401, "chatgpt_sign_in_required", str(exc))
        except (httpx.HTTPError, httpx.StreamError) as exc:
            print(f"OpenAI cannot be reached: {exc or type(exc).__name__}", file=sys.stderr)
            await self._fail(call_id, op, started, 502, "openai_unreachable", "The ChatGPT connector cannot reach OpenAI.")
        except Exception as exc:  # The caller must not wait for an answer that never comes.
            print(f"Unexpected problem: {exc!r}", file=sys.stderr)
            await self._fail(call_id, op, started, 502, "connector_error", "The ChatGPT connector had a problem.")

    async def _open(self, stack, method, path, body, token):
        return await stack.enter_async_context(self.http.stream(
            method, OPENAI + path, json=body, headers={
                "Authorization": f"Bearer {token}", "User-Agent": "unhardcoded",
                **({"Accept": "text/event-stream"} if body is not None else {})}))

    async def _fail(self, call_id, op, started, status, code, message):
        if op == "responses":
            self.stats.failures[code] += 1
        with contextlib.suppress(ConnectionClosed):
            if started:
                await self._send(id=call_id, error=code)
            else:
                await self._answer(call_id, status, code, message)

    async def _answer(self, call_id, status, code, message):
        await self._send(id=call_id, status=status)
        await self._send(id=call_id, data=json.dumps({"error": {"code": code, "message": message}}))
        await self._send(id=call_id, end=True)

    async def _send(self, **frame):
        await self.socket.send(json.dumps(frame, separators=(",", ":")))


async def serve(url, token, chatgpt, http, stats):
    """Stay connected until the person has to act."""
    delay = 1
    while True:
        try:
            async with connect(url, additional_headers={"Authorization": f"Bearer {token}"}, max_size=MAX_FRAME,
                               compression=None, ping_interval=30, ping_timeout=60) as socket:
                print("Connected. Keep this running to use your ChatGPT plan in Unhardcoded.")
                started = time.monotonic()
                stats.connected = True
                try:
                    await Bridge(socket, chatgpt, http, stats).run()
                finally:
                    stats.connected = False
                    if time.monotonic() - started > 60:
                        delay = 1
            reason = "the connection was closed"
        except InvalidStatus as exc:
            if exc.response.status_code == 401:
                raise Problem(TOKEN_REFUSED) from None
            reason = f"HTTP {exc.response.status_code}"
        except ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd else None
            if code == CLOSE_UNAUTHORIZED:
                raise Problem(TOKEN_REFUSED) from None
            if code == CLOSE_REPLACED:
                raise Problem("Another connector with the same token took over.") from None
            reason = "the connection was lost"
        except (OSError, InvalidHandshake, ValueError, KeyError, TypeError, AttributeError) as exc:
            reason = type(exc).__name__
        wait = delay * random.uniform(0.5, 1)
        print(f"Not connected ({reason}). Trying again in {wait:.0f} s.", file=sys.stderr)
        await asyncio.sleep(wait)
        delay = min(delay * 2, 60)


def check_url(url):
    parts = urlsplit(url)
    if parts.scheme != "wss" and not (parts.scheme == "ws" and parts.hostname in ("localhost", "127.0.0.1")):
        raise Problem("The address must start with wss://")
    return url


def confirm():
    print(CONDITIONS)
    if input("Type yes to accept: ").strip().lower() != "yes":
        raise Problem("Not accepted, so nothing was connected.")


async def main(args):
    store = Store(args.folder)
    async with httpx.AsyncClient(timeout=httpx.Timeout(20, read=300), follow_redirects=False) as http:
        chatgpt = ChatGPT(store, http)
        if args.command == "logout":
            revoked = await chatgpt.sign_out(args.forget)
            store.update(connector_token=None)
            print("Signed out." if revoked else "The tokens were deleted here, but OpenAI did not confirm the end of "
                  "the session. Remove unhardcoded in your ChatGPT settings.")
            return
        url = check_url(args.url)
        token = os.environ.get("UNHARDCODED_CONNECTOR_TOKEN") or store.data.get("connector_token")
        if not token or args.new_token:
            token = getpass.getpass("Connector token from the Providers page: ").strip()
            if not token:
                raise Problem("No token was entered.")
            store.update(connector_token=token)
        if not chatgpt.signed_in:
            confirm()
            await chatgpt.sign_in()
            print(f"Signed in as {store.data.get('email', 'your ChatGPT account')}.")
        stats = Stats()
        reporting = asyncio.create_task(stats.report(args.stats_minutes)) if args.stats_minutes else None
        try:
            await serve(url, token, chatgpt, http, stats)
        finally:
            if reporting:
                reporting.cancel()
            await chatgpt.finish()


def minutes(text):
    value = float(text)
    if not 0 <= value < float("inf"):
        raise ValueError
    return value


def parse(argv=None):
    parser = argparse.ArgumentParser(description="Use your own ChatGPT plan in your own Unhardcoded routes.")
    parser.add_argument("command", nargs="?", choices=["run", "logout"], default="run")
    parser.add_argument("--url", default=DEFAULT_URL, help="Unhardcoded address (default: %(default)s)")
    parser.add_argument("--folder", default=Path.home() / ".config/unhardcoded-connector",
                        help="where the tokens are kept (default: %(default)s)")
    parser.add_argument("--new-token", action="store_true", help="ask for a new connector token")
    parser.add_argument("--stats-minutes", type=minutes, default=5, metavar="N",
                        help="print the number of requests every N minutes, 0 for never (default: %(default)s)")
    parser.add_argument("--forget", action="store_true", help="with logout: also forget which ChatGPT account it was")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        asyncio.run(main(parse()))
    except (Problem, httpx.HTTPError) as problem:
        sys.exit(str(problem) or type(problem).__name__)
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
