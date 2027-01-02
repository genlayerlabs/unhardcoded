"""Monthly caps on the environment, project and organization above a key or key
group: contract parsing, admission, settlement and spend tracking."""
from __future__ import annotations

import asyncio
import threading
import time
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

import auth_proxy
import control_plane_client as cpc
import host_store
from conftest import require_host_store
from test_key_subject_limits import (  # noqa: F401
    KEY, ROUTE, SECRET, _budget, _clean, _JsonResp, _live_reservations, _post, _request, _saas,
    _set_allowance, _StreamResp, _Upstream)

SCOPE = {"scope_version": 2, "tenant_id": 5, "project_id": 4, "environment_id": 9}
SUBJECTS = {"environment": "e:9", "project": "p:4", "organization": "o:5"}
LEVELS = list(SUBJECTS)
SHARED = {"scope": "team", "monthly_budget_usd": Decimal("10"), "max_call_cost_usd": Decimal("0.05")}


def _nested(monkeypatch, caps=None, *, upstream=None, **limits):
    """A key of project 4, environment 9 whose route carries scope caps."""
    up = _saas(monkeypatch, upstream=upstream, limits={
        "monthly_budget_usd": None, "rate_per_min": None, "burst": None, **limits,
        "scope_budgets": {level: Decimal(cap) for level, cap in (caps or {}).items()}})
    auth = auth_proxy._caller_auth_async

    async def scoped(token):
        return {**await auth(token), **SCOPE}
    monkeypatch.setattr(auth_proxy, "_caller_auth_async", scoped)
    return up


def _spent():
    return {subject: _budget(subject)["spent_usd"] for subject in ("g:7", *SUBJECTS.values())}


def _everywhere(amount):
    return {subject: pytest.approx(amount) for subject in ("g:7", *SUBJECTS.values())}


# ---- contract ------------------------------------------------------------------

def _resolve(monkeypatch, limits, *, scoped=True, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(dict(request.url.params))
        return httpx.Response(200, json={**ROUTE, **SCOPE, "key": KEY, "limits": limits})
    monkeypatch.setattr(cpc, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    scope = {"project_id": 4, "environment_id": 9, "key_digest": "d" * 64} if scoped else {}
    return asyncio.run(cpc.resolve_route(5, "production", **scope))


def test_scope_budgets_are_parsed_exactly_and_announced(monkeypatch):
    seen = []
    data = _resolve(monkeypatch, {"scope_budgets": {
        "environment": "10.10", "project": None, "organization": 0}}, seen=seen)
    assert data["limits"]["scope_budgets"] == {
        "environment": Decimal("10.10"), "organization": Decimal(0)}
    assert seen[0]["scope_budgets"] == seen[0]["shared_allowance_settings"] == "1"


@pytest.mark.parametrize("limits", [{}, {"scope_budgets": None}, {"scope_budgets": {}}])
def test_absent_scope_budgets_mean_no_caps(monkeypatch, limits):
    assert "scope_budgets" not in _resolve(monkeypatch, limits)["limits"]


@pytest.mark.parametrize("scope_budgets", [
    {"team": "1"}, {"environment": "-1"}, {"project": "1e3"}, {"organization": True},
    {"environment": "0.0000000000001"}, ["environment"], "10",
])
def test_malformed_scope_budgets_make_the_route_unavailable(monkeypatch, scope_budgets):
    with pytest.raises(cpc.RouteUnavailable):
        _resolve(monkeypatch, {"scope_budgets": scope_budgets})


def test_scope_budgets_without_a_scope_make_the_route_unavailable(monkeypatch):
    with pytest.raises(cpc.RouteUnavailable):
        _resolve(monkeypatch, {"scope_budgets": {"organization": "1"}}, scoped=False)


def test_empty_scope_budgets_need_no_scope(monkeypatch):
    assert "scope_budgets" not in _resolve(monkeypatch, {"scope_budgets": {"organization": None}}, scoped=False)["limits"]


# ---- admission -----------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_exhausted_level_is_named_and_not_forwarded(monkeypatch, level):
    require_host_store()
    up = _nested(monkeypatch, {level: "0.10"}, monthly_budget_usd=Decimal("5"),
                 upstream=_Upstream(lambda: _JsonResp(cost=0.04)))
    client = TestClient(auth_proxy.app)
    for _ in range(2):
        assert _post(client).status_code == 200
        auth_proxy.drain_settles()
    denied = _post(client)
    assert denied.status_code == 402
    assert denied.json()["error"] == {
        "message": f"{level} budget exhausted", "type": "budget_error",
        "code": f"{level}_budget_exhausted", "budget_usd": 0.1, "budget_period": "monthly",
        "spent_usd": 0.08}
    assert len(up.requests) == 2
    assert _spent() == _everywhere(0.08)
    assert _live_reservations() == 0


@pytest.mark.parametrize("caps,code", [
    ({"environment": "0", "project": "0", "organization": "0"}, "organization"),
    ({"environment": "0", "project": "0"}, "project"),
    ({"environment": "0"}, "environment"),
    ({"organization": "1"}, "key"),
])
def test_the_widest_exhausted_level_is_reported(monkeypatch, caps, code):
    require_host_store()
    _nested(monkeypatch, caps, monthly_budget_usd=Decimal(0))
    assert _post(TestClient(auth_proxy.app)).json()["error"]["code"] == f"{code}_budget_exhausted"
    assert _live_reservations() == 0


def test_cap_smaller_than_the_flat_hold_still_admits_a_call(monkeypatch):
    require_host_store()
    _nested(monkeypatch, {"project": "0.01"}, monthly_budget_usd=Decimal("5"))
    assert _post(TestClient(auth_proxy.app)).status_code == 200


def test_levels_are_shared_by_every_key_below_them(monkeypatch):
    require_host_store()
    client = TestClient(auth_proxy.app)
    up = _nested(monkeypatch, {"organization": "0.06"}, upstream=_Upstream(lambda: _JsonResp(cost=0.04)))
    assert _post(client).status_code == 200
    auth_proxy.drain_settles()
    route = cpc.resolve_route

    async def other_key(*args, **kwargs):
        return {**await route(*args, **kwargs), "key": {**KEY, "id": 43, "subject": "k:43"}}
    monkeypatch.setattr(cpc, "resolve_route", other_key)
    assert _post(client).json()["error"]["code"] == "organization_budget_exhausted"
    assert len(up.requests) == 1


def test_store_failure_refuses_a_capped_call(monkeypatch):
    require_host_store()
    up = _nested(monkeypatch, {"environment": "1"})

    def down():
        raise RuntimeError("db down")
    monkeypatch.setattr(auth_proxy, "_rate_ok", lambda *a: True)
    monkeypatch.setattr(host_store, "_get_pool", down)
    assert _post(TestClient(auth_proxy.app)).json()["error"]["code"] == "key_budget_unavailable"
    assert up.requests == []


# ---- settlement and tracking ---------------------------------------------------

@pytest.mark.parametrize("capped", [[], ["environment"], ["project", "organization"], LEVELS])
@pytest.mark.parametrize("key_cap", [None, Decimal("5")])
def test_every_level_books_a_call_once(monkeypatch, capped, key_cap):
    require_host_store()
    _nested(monkeypatch, {level: "5" for level in capped}, monthly_budget_usd=key_cap)
    assert _post(TestClient(auth_proxy.app)).status_code == 200
    assert _spent() == _everywhere(0.02)
    assert _live_reservations() == 0


def test_cap_set_later_counts_the_spend_of_the_month(monkeypatch):
    require_host_store()
    client = TestClient(auth_proxy.app)
    _nested(monkeypatch, upstream=_Upstream(lambda: _JsonResp(cost=0.5)))
    assert _post(client).status_code == 200
    auth_proxy.drain_settles()
    _nested(monkeypatch, {"project": "0.4"})
    assert _post(client).json()["error"]["spent_usd"] == 0.5


def test_streamed_cost_reaches_every_level(monkeypatch):
    require_host_store()
    _nested(monkeypatch, {"environment": "1"}, upstream=_Upstream(lambda: _StreamResp(cost=0.03)))
    assert _post(TestClient(auth_proxy.app)).status_code == 200
    assert _spent() == _everywhere(0.03)


def test_failed_call_books_nothing(monkeypatch):
    require_host_store()
    _nested(monkeypatch, {"environment": "1"},
            upstream=_Upstream(lambda: _JsonResp(cost=None, status_code=500)))
    assert _post(TestClient(auth_proxy.app)).status_code == 500
    assert _spent() == _everywhere(0)
    assert _live_reservations() == 0


def test_unknown_cost_of_a_capped_call_books_the_hold_on_every_level(monkeypatch):
    require_host_store()
    _nested(monkeypatch, {"environment": "1"}, upstream=_Upstream(lambda: _JsonResp(cost=None)))
    assert _post(TestClient(auth_proxy.app)).status_code == 200
    assert _spent() == _everywhere(auth_proxy.CLOUD_BUDGET_RESERVATION_USD)


def test_uncapped_free_call_needs_no_settlement(monkeypatch):
    require_host_store()
    _nested(monkeypatch, upstream=_Upstream(lambda: _JsonResp(cost=0)))
    monkeypatch.setattr(auth_proxy, "_submit_settle", lambda *a: pytest.fail("settled"))
    assert _post(TestClient(auth_proxy.app)).status_code == 200


def test_blocked_unreserved_bookings_do_not_delay_settlements(monkeypatch):
    monkeypatch.setattr(auth_proxy, "SETTLE_RETRY_DELAYS_S", (0,))
    release, settled = threading.Event(), threading.Event()
    monkeypatch.setattr(host_store, "book_unreserved_spend", lambda *a: (release.wait(10), True))
    monkeypatch.setattr(host_store, "settle_subject_budget", lambda *a: (settled.set(), True))
    for n in range(300):
        auth_proxy._submit_settle(f"u{n}", 1, "t", (1, "2030-01", ["k:1"]), reserved=False)
    auth_proxy._submit_settle("reserved", 1, "t")
    try:
        assert settled.wait(5)
    finally:
        release.set()
        auth_proxy.drain_settles()


# ---- prepaid scopes ------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("prepaid", ["shared_budget", "shared_allowance"])
def test_prepaid_calls_respect_and_book_every_level(monkeypatch, prepaid, level):
    require_host_store()
    monkeypatch.setattr(cpc, "CONTROL_PLANE_INTERNAL_SECRET", "test-secret")
    client = TestClient(auth_proxy.app)
    _set_allowance(client, "1")
    scope = SHARED if prepaid == "shared_budget" else {"scope": "team"}
    up = _nested(monkeypatch, {level: "0.06"}, **{prepaid: scope})
    assert _post(client).status_code == 200
    assert _spent() == _everywhere(0.02)
    assert _budget("s:team")["spent_usd"] == 0.02
    denied = _post(client).json()["error"]
    assert denied["code"] == f"{level}_budget_exhausted" and denied["budget_usd"] == 0.06
    assert len(up.requests) == 1
    assert _budget("s:team")["spent_usd"] == 0.02


def test_unmeasured_prepaid_call_books_the_ceiling_on_every_level(monkeypatch):
    require_host_store()
    _nested(monkeypatch, {"project": "1"}, shared_budget=SHARED,
            upstream=_Upstream(lambda: _JsonResp(shared_charge=None)))
    assert _post(TestClient(auth_proxy.app)).status_code == 200
    assert _spent() == _everywhere(0.05)


@pytest.mark.parametrize("key_cap,allowance", [(None, "1"), ("0", "1"), (None, "0")])
def test_tenant_credentials_do_not_bypass_an_exhausted_cap(monkeypatch, key_cap, allowance):
    store = require_host_store()
    now = int(time.time())
    monkeypatch.setattr(auth_proxy, "REQUEST_ALLOWANCES_ENABLED", True)
    monkeypatch.setitem(ROUTE, "request_allowance", {
        "period_start": now - 1, "period_end": now + 3600, "request_count": 5})
    store.shared_budget_account(5, "team", change=(0, Decimal(allowance), Decimal(0), None))
    limits = {"monthly_budget_usd": key_cap and Decimal(key_cap),
              "shared_budget": {**SHARED, "tenant_fallback_usd": Decimal("0.02")}}
    client = TestClient(auth_proxy.app)
    up = _nested(monkeypatch, {"organization": "0"}, **limits)
    assert _post(client).json()["error"]["code"] == "organization_budget_exhausted"
    assert up.requests == []
    _nested(monkeypatch, {"organization": "5"}, **limits)
    assert _post(client).status_code == 200


# ---- ledger --------------------------------------------------------------------

def test_refused_level_holds_nothing_elsewhere(host_store_clean):
    hs = host_store_clean
    caps = [("o:1", Decimal("1")), ("p:1", Decimal("0.01"))]
    rejected, ok, *_ = hs.reserve_subject_budget(
        1, "k:1", "2030-01", Decimal("1"), Decimal("0.05"), "r1", scope_caps=caps)
    assert (rejected, ok) == ("p:1", True)
    assert all(row["reserved_usd"] == 0 for row in hs.subject_budgets(1, "2030-01", ["o:1", "p:1", "k:1"]))


def test_repeated_settlement_books_unreserved_levels_once(host_store_clean):
    hs = host_store_clean
    levels = (1, "2030-01", ["o:1", "p:1", "e:1", "k:1"])
    assert hs.reserve_subject_budget(1, "k:1", "2030-01", Decimal("1"), Decimal("0.05"), "r1")[:2] == (None, True)
    assert hs.settle_subject_budget("r1", Decimal("0.03"), levels) == (True, True)
    assert hs.settle_subject_budget("r1", Decimal("0.03"), levels) == (False, True)
    assert [row["spent_usd"] for row in hs.subject_budgets(*levels)] == [0.03] * 4


LEVELS_1 = (1, "2030-01", ["o:1", "p:1", "e:1", "k:1"])


def _spends(hs, levels=LEVELS_1):
    return [row["spent_usd"] for row in hs.subject_budgets(*levels)]


def test_racing_settlements_of_one_call_book_every_level_once(host_store_clean):
    hs = host_store_clean
    for n in range(10):
        assert hs.reserve_subject_budget(1, "k:1", "2030-01", Decimal("9"), Decimal("0.05"), f"r{n}")[:2] == (None, True)
        barrier, results = threading.Barrier(3), []

        def settle(rid=f"r{n}"):
            barrier.wait()
            results.append(hs.settle_subject_budget(rid, Decimal("0.03"), LEVELS_1))
        threads = [threading.Thread(target=settle) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sorted(results) == [(False, True), (False, True), (True, True)]
    assert _spends(hs) == [pytest.approx(0.3)] * 4


def test_fallback_hold_is_used_when_only_it_fits_a_cap(host_store_clean):
    hs = host_store_clean
    caps = [("o:1", Decimal("9")), ("e:1", Decimal("0.03"))]

    def reserve(rid):
        return hs.reserve_scoped_budget(1, "k:1", "2030-01", Decimal("9"), "team", None, Decimal("0.05"), rid, 900,
                                        fallback=Decimal("0.02"), scope_caps=caps)
    assert reserve("r1") == (None, True, 0, Decimal("0.02"))
    levels = (1, "2030-01", ["o:1", "e:1", "k:1", "s:team"])
    assert _spends(hs, levels) == [0.02] * 4
    assert reserve("r2")[0] == "e:1"
    assert _spends(hs, levels) == [0.02] * 4


def test_unreserved_spend_is_booked_once_per_call(host_store_clean):
    hs = host_store_clean
    assert hs.book_unreserved_spend("c1", Decimal("0.5"), LEVELS_1) == (True, True)
    assert hs.book_unreserved_spend("c1", Decimal("0.5"), LEVELS_1) == (False, True)
    assert hs.book_unreserved_spend("c2", Decimal("0.5"), LEVELS_1) == (True, True)
    assert _spends(hs) == [1.0] * 4
    assert all(row["reserved_usd"] == 0 for row in hs.subject_budgets(*LEVELS_1))


def test_a_call_is_booked_in_the_month_it_was_reserved(host_store_clean):
    hs = host_store_clean
    assert hs.reserve_subject_budget(1, "k:1", "2030-02", Decimal("1"), Decimal("0.05"), "r1")[:2] == (None, True)
    assert hs.settle_subject_budget("r1", Decimal("0.03"), LEVELS_1) == (True, True)
    assert _spends(hs) == [0] * 4
    assert _spends(hs, (1, "2030-02", LEVELS_1[2])) == [0.03] * 4


@pytest.mark.parametrize("capped", [False, True])
def test_the_organization_row_is_locked_last_and_briefly(host_store_clean, monkeypatch, capped):
    """Calls of one organization queue on its row, so round trips under the lock bound its throughput."""
    import psycopg
    hs = host_store_clean
    statements, execute = [], psycopg.Connection.execute

    def recorded(conn, query, params=None, **kwargs):
        statements.append((str(query), str(params)))
        return execute(conn, query, params, **kwargs)
    monkeypatch.setattr(psycopg.Connection, "execute", recorded)
    caps = [("o:1", Decimal("9")), ("p:1", Decimal("9")), ("e:1", Decimal("9"))] if capped else []

    def under_lock():
        locked = [i for i, (query, params) in enumerate(statements)
                  if "INSERT INTO subject_budget_usage" in query and "o:1" in params]
        count = len(statements) - locked[0] - 1 if locked else 0
        order = statements[locked[0]][1] if locked else ""
        statements.clear()
        return count, order.find("k:1") < order.find("o:1") if locked else None
    assert hs.reserve_subject_budget(1, "k:1", "2030-01", Decimal("9"), Decimal("0.05"), "r1", scope_caps=caps)[0] is None
    assert under_lock() == ((2, True) if capped else (0, None))
    assert hs.settle_subject_budget("r1", Decimal("0.03"), LEVELS_1) == (True, True)
    assert under_lock() == (1, True)


@pytest.mark.parametrize("days, total", [(["2030-01"], "2030-01"), (["2026-12-31", "2027-01-01"], "2026-W53")])
def test_concurrent_mixed_caps_never_exceed_a_limit_or_deadlock(host_store_clean, days, total):
    hs = host_store_clean
    outcomes, barrier = [], threading.Barrier(24)
    hs.shared_budget_account(1, "team", change=(0, Decimal("100"), Decimal(0), None))

    def worker(i):
        key, env, day = f"k:{i % 3 + 1}", f"e:{i % 2 + 1}", days[i // 4 % len(days)]
        periods = {"o:1": "weekly"} if len(days) > 1 else {}
        levels = (1, day, ["o:1", "p:1", env, key])
        caps = [("o:1", Decimal("1")), (env, Decimal("50"))][i % 2:]
        barrier.wait()
        for n in range(6):
            rid = f"c{i}-{n}"
            if i % 4 < 2:
                rejected, ok, *_ = hs.reserve_subject_budget(
                    1, key, day, Decimal("50"), Decimal("0.05"), rid, scope_caps=caps, limit_periods=periods)
            else:
                rejected, ok, *_ = hs.reserve_scoped_budget(
                    1, key, day, None, "team", None, Decimal("0.05"), rid, 900, flat=True, scope_caps=caps, limit_periods=periods)
            outcomes.append((ok, rejected))
            if ok and rejected is None:
                outcomes.append((hs.settle_subject_budget(rid, Decimal("0.05"), levels)[1], None))
            elif ok:
                assert rejected == "o:1"
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(outcomes) > 24 * 6 and all(ok for ok, _ in outcomes)
    admitted = sum(1 for ok, rejected in outcomes if rejected is None) / 2
    spent = {row["subject"]: row["spent_usd"] for row in hs.subject_budgets(
        1, total, ["o:1", "p:1", "e:1", "e:2", "k:1", "k:2", "k:3"])}
    assert spent["o:1"] == spent["p:1"] == pytest.approx(admitted * 0.05)
    assert spent["e:1"] + spent["e:2"] == pytest.approx(admitted * 0.05)
    assert sum(spent[f"k:{i}"] for i in (1, 2, 3)) == pytest.approx(admitted * 0.05)


def test_concurrent_calls_of_adjacent_days_never_exceed_a_weekly_limit(host_store_clean):
    barrier, admitted = threading.Barrier(20), []

    def worker(i):
        barrier.wait()
        day = ("2026-12-31", "2027-01-01")[i % 2]
        if _reserve(host_store_clean, f"w{i}", day, "weekly", limit="0.50") is None:
            admitted.append(i)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(admitted) == 10


def test_budgets_endpoint_reports_every_level(monkeypatch):
    require_host_store()
    _nested(monkeypatch)
    client = TestClient(auth_proxy.app)
    assert _post(client).status_code == 200
    auth_proxy.drain_settles()
    period = time.strftime("%Y-%m", time.gmtime())
    rows = client.get("/internal/budgets", headers=SECRET, params=[
        ("tenant_id", 5), ("period", period), *(("subject", s) for s in SUBJECTS.values())]).json()["subjects"]
    assert [row["spent_usd"] for row in rows] == [0.02] * 3


# ---- daily and weekly limits ------------------------------------------------------

FRIDAY = "2027-01-01"   # ISO week 2026-W53


def _reserve(hs, rid, day, kind, limit="0.10", **options):
    return hs.reserve_subject_budget(1, "k:1", day, Decimal(limit), Decimal("0.05"), rid,
                                     limit_periods={"k:1": kind}, **options)[0]


@pytest.mark.parametrize("kind, same, following", [
    ("daily", FRIDAY, "2027-01-02"),
    ("weekly", "2026-12-28", "2027-01-04"),    # the week spans 2 months and 2 years
    ("monthly", "2027-01-31", "2027-02-01"),
])
def test_a_limit_counts_its_own_period(host_store_clean, kind, same, following):
    hs = host_store_clean
    assert _reserve(hs, "held", FRIDAY, kind) is None
    assert _reserve(hs, "settled", FRIDAY, kind) is None
    assert _reserve(hs, "over", same, kind) == "k:1"      # both are still in flight
    for rid in ("held", "settled"):
        assert hs.settle_subject_budget(rid, Decimal("0.05"), (1, FRIDAY, ["k:1"])) == (True, True)
    assert _reserve(hs, "spent", same, kind) == "k:1"
    assert _reserve(hs, "next", following, kind) is None


def test_every_period_reports_the_spend_and_holds_of_a_call(host_store_clean):
    hs = host_store_clean
    levels = (1, FRIDAY, ["o:1", "k:1"])
    assert _reserve(hs, "r1", FRIDAY, "daily") is None
    periods = (FRIDAY, "2026-W53", "2027-01")
    assert [hs.subject_budgets(1, p, ["k:1"])[0]["reserved_usd"] for p in periods] == [0.05] * 3
    assert hs.settle_subject_budget("r1", Decimal("0.03"), levels) == (True, True)
    assert hs.book_unreserved_spend("c1", Decimal("0.01"), levels) == (True, True)
    for period in periods:
        assert hs.subject_budgets(1, period, ["o:1", "k:1"]) == [
            {"subject": s, "spent_usd": 0.04, "reserved_usd": 0.0} for s in ("o:1", "k:1")]


def test_a_hold_of_an_older_replica_counts_in_its_month_only(host_store_clean):
    hs = host_store_clean
    assert hs.reserve_subject_budget(1, "k:1", "2027-01", Decimal("1"), Decimal("0.05"), "old")[0] is None
    assert hs.subject_budgets(1, "2027-01", ["k:1"])[0]["reserved_usd"] == 0.05
    assert hs.subject_budgets(1, FRIDAY, ["k:1"])[0]["reserved_usd"] == 0
    assert hs.subject_budgets(1, "2026-W53", ["k:1"])[0]["reserved_usd"] == 0


def test_levels_with_different_periods_are_enforced_together(host_store_clean):
    hs = host_store_clean

    def reserve(rid, day):
        return hs.reserve_subject_budget(
            1, "k:1", day, Decimal("0.05"), Decimal("0.05"), rid, scope_caps=[("o:1", Decimal("0.10"))],
            limit_periods={"k:1": "daily", "o:1": "weekly"})[0]
    assert reserve("r1", "2027-01-01") is None
    assert reserve("r2", "2027-01-01") == "k:1"
    assert reserve("r3", "2027-01-02") is None
    assert reserve("r4", "2027-01-03") == "o:1"
    assert reserve("r5", "2027-01-04") is None


def test_old_day_and_week_totals_are_pruned_but_months_stay(host_store_clean):
    hs = host_store_clean
    assert hs.book_unreserved_spend("c1", Decimal("1"), (1, FRIDAY, ["k:1"])) == (True, True)
    with hs._get_pool().connection() as conn:
        conn.execute("UPDATE subject_budget_usage SET updated_at = updated_at - 40 * 86400")
    hs._prune()
    assert [hs.subject_budgets(1, p, ["k:1"])[0]["spent_usd"]
            for p in (FRIDAY, "2026-W53", "2027-01")] == [0, 0, 1]


def test_budget_periods_are_parsed_and_announced(monkeypatch):
    seen = []
    data = _resolve(monkeypatch, {"monthly_budget_usd": "1", "scope_budgets": {"organization": "2"},
                                  "budget_periods": {"key": "daily", "organization": "weekly"}}, seen=seen)
    assert data["limits"]["budget_periods"] == {"key": "daily", "organization": "weekly"}
    assert seen[0]["budget_periods"] == "1"
    assert "budget_periods" not in _resolve(monkeypatch, {"monthly_budget_usd": "1"})["limits"]


@pytest.mark.parametrize("periods", [{"key": "yearly"}, {"key": None}, {"team": "daily"}, {"key": ["daily"]}, ["daily"], "daily"])
def test_invalid_budget_periods_make_the_route_unavailable(monkeypatch, periods):
    with pytest.raises(cpc.RouteUnavailable):
        _resolve(monkeypatch, {"monthly_budget_usd": "1", "budget_periods": periods})


@pytest.mark.parametrize("level", ["key", *LEVELS])
@pytest.mark.parametrize("shared", [{}, {"shared_budget": SHARED}])
def test_a_refusal_names_the_period_of_the_limit(monkeypatch, level, shared):
    require_host_store()
    caps = {} if level == "key" else {level: "0.05"}
    _nested(monkeypatch, caps, monthly_budget_usd=Decimal("0.05") if level == "key" else None,
            budget_periods={level: "daily"}, **shared)
    client = TestClient(auth_proxy.app)
    assert _post(client).status_code == 200
    auth_proxy.drain_settles()
    refused = _post(client)
    assert refused.status_code == 402
    assert refused.json()["error"]["code"] == f"{level}_budget_exhausted"
    assert refused.json()["error"]["budget_period"] == "daily"


def test_budgets_endpoint_accepts_days_and_weeks(monkeypatch):
    require_host_store()
    client = TestClient(auth_proxy.app)

    def status(period):
        return client.get("/internal/budgets", headers=SECRET, params={
            "tenant_id": 5, "period": period, "subject": "g:7"}).status_code
    assert [status(p) for p in ("2026-12", "2026-12-31", "2026-W53")] == [200] * 3
    assert [status(p) for p in ("2026-12-32", "2026-02-30", "2025-W53", "2026-W00", "2026-13", "2026-1-1")] == [400] * 6
