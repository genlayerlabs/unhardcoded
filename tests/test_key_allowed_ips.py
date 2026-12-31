"""A Cloud key limited to addresses: parsing, the caller's address, per-request enforcement."""
from __future__ import annotations

import ipaddress
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CALLER_KEYS_JSON", '{"internal":"default"}')
os.environ.setdefault("CALLER_KEYS_SHA256_JSON", "{}")

import auth_proxy  # noqa: E402
import control_plane_client as cpc  # noqa: E402
import host_store  # noqa: E402
from conftest import require_host_store  # noqa: E402
from test_auth_proxy_control_plane import _FakeCPClient, _FakeUpstream  # noqa: E402

IP = ipaddress.ip_address
KEY = {"active": True, "consumer": "acme", "tenant_id": 7}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    cpc.reset_for_tests()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_URL", "http://cp.test")
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "s3cret")
    yield
    cpc.reset_for_tests()


def _setup(monkeypatch, payload, proxies=1):
    require_host_store()
    cp = _FakeCPClient([payload])
    monkeypatch.setattr(cpc, "_client", cp)
    up = _FakeUpstream()
    monkeypatch.setattr(auth_proxy, "_client", up)
    monkeypatch.setattr(cpc, "TRUSTED_PROXY_COUNT", proxies)
    return cp, up


def _chat(client, xff, token="tok-ip", **kw):
    headers = {"Authorization": f"Bearer {token}"}
    if xff is not None:
        headers["X-Forwarded-For"] = xff
    return client.post("/v1/chat/completions", headers=headers,
                       json={"model": "route:production", "messages": [], **kw})


# ---- parsing -------------------------------------------------------------------

def test_absent_field_is_unrestricted():
    resolved = cpc._parse_resolved({**KEY})
    assert resolved.active and resolved.allowed_ips == ()


def test_empty_list_is_unrestricted():
    assert cpc.parse_allowed_ips([]) == ()
    resolved = cpc._parse_resolved({**KEY, "allowed_ips": []})
    assert resolved.active and resolved.allowed_ips == ()


def test_explicit_null_makes_the_key_inactive():
    assert cpc.parse_allowed_ips(None) is None
    resolved = cpc._parse_resolved({**KEY, "allowed_ips": None})
    assert not resolved.active and resolved.consumer is None


@pytest.mark.parametrize("value", ["10.0.0.1", {"a": 1}, [1], [""], ["nope"], ["10.0.0.0/33"],
                                   ["10.0.0.1", None], ["1.2.3.4"] * 257])
def test_malformed_list_makes_the_key_inactive(value):
    assert cpc.parse_allowed_ips(value) is None
    resolved = cpc._parse_resolved({**KEY, "allowed_ips": value})
    assert not resolved.active and resolved.consumer is None


def test_list_is_parsed_into_networks():
    resolved = cpc._parse_resolved({**KEY, "allowed_ips": ["203.0.113.5", "10.0.0.0/8", "2001:db8::/32"]})
    assert resolved.active and len(resolved.allowed_ips) == 3


# ---- address and matching ------------------------------------------------------

class _Headers(dict):
    def getlist(self, name):
        return self.get(name, [])


def _xff(*values):
    return _Headers({"x-forwarded-for": list(values)})


def test_no_trusted_proxy_uses_the_peer_and_ignores_the_header():
    assert cpc.client_address(_xff("9.9.9.9"), "198.51.100.7", 0) == IP("198.51.100.7")
    assert cpc.client_address(_xff(), "testclient", 0) is None


def test_address_is_the_nth_entry_from_the_right():
    assert cpc.client_address(_xff("6.6.6.6, 203.0.113.5, 10.0.0.9"), "10.0.0.1", 2) == IP("203.0.113.5")
    assert cpc.client_address(_xff("203.0.113.5"), "10.0.0.1", 1) == IP("203.0.113.5")
    # Repeated headers are one list, in order.
    assert cpc.client_address(_xff("6.6.6.6", "203.0.113.5, 10.0.0.9"), "x", 2) == IP("203.0.113.5")


def test_fewer_entries_than_trusted_proxies_is_unknown():
    assert cpc.client_address(_xff("203.0.113.5"), "10.0.0.1", 2) is None
    assert cpc.client_address(_xff(), "10.0.0.1", 1) is None
    assert cpc.client_address(_xff("not-an-address"), "10.0.0.1", 1) is None


def test_matching_ipv4_ipv6_and_mapped():
    nets = cpc.parse_allowed_ips(["203.0.113.0/24", "2001:db8::/32", "198.51.100.9"])
    ok = lambda text: cpc.address_allowed(nets, cpc.normalize_address(text))  # noqa: E731
    assert ok("203.0.113.77") and ok("2001:db8::1") and ok("198.51.100.9")
    assert ok("::ffff:203.0.113.77")  # IPv4-mapped caller against an IPv4 range
    assert not ok("203.0.114.1") and not ok("2001:db9::1") and not ok("198.51.100.10")
    assert not cpc.address_allowed(nets, None)
    mapped = cpc.parse_allowed_ips(["::ffff:10.1.0.0/112"])  # an IPv4-mapped range in the list
    assert cpc.address_allowed(mapped, IP("10.1.4.4")) and not cpc.address_allowed(mapped, IP("10.2.0.1"))
    assert cpc.address_allowed((), None)


# ---- enforcement ---------------------------------------------------------------

def test_inside_range_passes_and_outside_is_403_without_the_list(monkeypatch):
    _, up = _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.0/24"]})
    client = TestClient(auth_proxy.app)
    assert _chat(client, "203.0.113.5").status_code == 200
    r = _chat(client, "198.51.100.1")
    assert r.status_code == 403
    err = r.json()["error"]
    assert err["code"] == "ip_not_allowed" and "198.51.100.1" in err["message"]
    assert "203.0.113" not in r.text
    assert len(up.requests) == 1  # only the allowed call reached the router


def test_forged_forwarded_for_does_not_get_past_the_limit(monkeypatch):
    _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.5"]}, proxies=2)
    client = TestClient(auth_proxy.app)
    # The caller sends an allowed address first; the proxies append the real ones.
    assert _chat(client, "203.0.113.5, 198.51.100.1, 10.0.0.9").status_code == 403
    assert _chat(client, "198.51.100.1, 203.0.113.5, 10.0.0.9").status_code == 200


def test_two_callers_on_one_cached_key_get_different_answers(monkeypatch):
    cp, _ = _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.0/24"]})
    client = TestClient(auth_proxy.app)
    assert _chat(client, "203.0.113.5").status_code == 200
    assert _chat(client, "198.51.100.1").status_code == 403
    assert _chat(client, "203.0.113.6").status_code == 200
    assert cp.calls == 1


def test_unknown_address_is_refused(monkeypatch):
    _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.0/24"]}, proxies=2)
    client = TestClient(auth_proxy.app)
    r = _chat(client, "203.0.113.5")  # one entry for two trusted proxies
    assert r.status_code == 403 and r.json()["error"]["code"] == "ip_not_allowed"
    assert _chat(client, None).status_code == 403


def test_unrestricted_and_legacy_keys_are_unchanged(monkeypatch):
    for payload in (KEY, {**KEY, "allowed_ips": []}):
        cpc.reset_for_tests()
        _setup(monkeypatch, payload, proxies=2)
        assert _chat(TestClient(auth_proxy.app), None).status_code == 200


def test_streaming_is_checked_too(monkeypatch):
    _, up = _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.5"]})
    client = TestClient(auth_proxy.app)
    r = _chat(client, "198.51.100.1", stream=True)
    assert r.status_code == 403 and r.json()["error"]["code"] == "ip_not_allowed"
    assert not up.requests


def test_every_endpoint_that_takes_the_key_is_checked(monkeypatch):
    _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.5"]})
    client = TestClient(auth_proxy.app)
    for method, path in (("GET", "/v1/models"), ("GET", "/v1/usage"), ("GET", "/api/usage"),
                         ("GET", "/skill"), ("GET", "/v1/session/abc"), ("GET", "/x/fields"),
                         ("POST", "/x/policy/normalize"), ("POST", "/v1/decisions")):
        r = client.request(method, path, headers={"Authorization": "Bearer tok-ip",
                                                  "X-Forwarded-For": "198.51.100.1"}, json={})
        assert r.status_code == 403, (path, r.status_code, r.text)
        assert r.json()["error"]["code"] == "ip_not_allowed", path


def test_refusal_is_counted_before_any_rate_limit(monkeypatch):
    _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.5"], "rate_per_min": 1, "burst": 1})
    consumed = []
    monkeypatch.setattr(host_store, "consume_rate_token", lambda *a, **k: consumed.append(a) or (True, True, 0.0))
    client = TestClient(auth_proxy.app)
    for _ in range(3):
        assert _chat(client, "198.51.100.1").status_code == 403
    assert not consumed
    host_store._write_q.join()
    import time
    groups = host_store.ingress_refusals(7, 0, int(time.time()) + 3600)
    assert [(bytes(g["reason"]).decode() if isinstance(g["reason"], bytes) else g["reason"], g["count"])
            for g in groups] == [("ip_not_allowed", 3)]


def test_resolve_announces_support(monkeypatch):
    cp, _ = _setup(monkeypatch, KEY)
    seen = []
    get = cp.get

    async def spy(url, params=None, headers=None):
        seen.append(params)
        return await get(url, params=params, headers=headers)
    monkeypatch.setattr(cp, "get", spy)
    _chat(TestClient(auth_proxy.app), None)
    assert seen[0]["allowed_ips_version"] == "1"


_MALFORMED = ["203.0.113.5]", "203.0.113.5:80x", "203.0.113.5:99999", "203.0.113.5:", "203.0.113.5 junk",
              "[2001:db8::1]junk", "[2001:db8::1]:", "2001:db8::1%", "2001:db8::1%zone!x", "203.0.113.5%eth0",
              "[203.0.113.5", "1:2", "", "203.0.113.5,203.0.113.6", "203.0.113.5:80:81"]
_WELL_FORMED = {"203.0.113.5": "203.0.113.5", "203.0.113.5:8080": "203.0.113.5", " 203.0.113.5 ": "203.0.113.5",
                "[2001:db8::1]": "2001:db8::1", "[2001:db8::1]:443": "2001:db8::1",
                "2001:db8::1": "2001:db8::1", "::ffff:203.0.113.5": "203.0.113.5",
                "[::ffff:203.0.113.5]:80": "203.0.113.5"}


@pytest.mark.parametrize("text", _MALFORMED)
def test_malformed_address_is_unknown(text):
    assert cpc.normalize_address(text) is None


@pytest.mark.parametrize("text,expected", _WELL_FORMED.items())
def test_well_formed_address_forms(text, expected):
    assert cpc.normalize_address(text) == IP(expected)


@pytest.mark.parametrize("text", _MALFORMED[:-2])
def test_malformed_forwarded_entry_gets_403(monkeypatch, text):
    if not text.strip():
        pytest.skip("an empty header is covered by the unknown-address test")
    _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.5", "2001:db8::1"]})
    r = _chat(TestClient(auth_proxy.app), text)
    assert r.status_code == 403 and r.json()["error"]["code"] == "ip_not_allowed"


# ---- the server must not rewrite the peer --------------------------------------

def test_zero_trusted_proxies_ignore_forwarded_headers_through_the_server(monkeypatch):
    """Uvicorn rewrites the peer from X-Forwarded-For for loopback clients unless proxy
    headers are off; the shipped commands turn them off, and the check then sees the socket."""
    import socket
    import threading
    import time
    import uvicorn

    _setup(monkeypatch, {**KEY, "allowed_ips": ["203.0.113.5"]}, proxies=0)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(auth_proxy.app, host="127.0.0.1", port=port,
                                           proxy_headers=False, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        import httpx
        r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={"model": "route:production", "messages": []},
                       headers={"Authorization": "Bearer tok-ip", "X-Forwarded-For": "203.0.113.5"})
        assert r.status_code == 403 and "127.0.0.1" in r.json()["error"]["message"]
    finally:
        server.should_exit = True
        thread.join(5)


def test_shipped_server_commands_turn_proxy_headers_off():
    for name in ("Dockerfile", "compose.yml"):
        text = (ROOT / name).read_text()
        assert "--no-proxy-headers" in text, name
        assert "--proxy-headers" not in text.replace("--no-proxy-headers", ""), name
