"""An allowance without `settle_ledger_cost` still pays only for the calls that managed providers serve."""
import os

# auth_proxy parses its caller maps at import time. Collected before the dashboard
# tests, this module must not be the one to import it with the operator's environment.
os.environ["CALLER_KEYS_JSON"] = '{"internal":"default"}'
os.environ["CALLER_KEYS_SHA256_JSON"] = "{}"
os.environ["CALLER_KEYS_BOOTSTRAP_JSON"] = "{}"
os.environ["DASHBOARD_TRUSTED_USER_HEADER"] = ""

import time
from decimal import Decimal

import pytest

import shared_cost
from tests.test_credit_allowance import (  # noqa: F401
    ALLOWANCE, CAPS, OWN_DECISION, OWN_KEY, _clean, _nested, _post, _put_shared, _Upstream, client, committed, reply)
from tests.test_nested_budgets import _everywhere, _spent
from tests.test_key_subject_limits import _budget


@pytest.mark.parametrize("make,capped,scope", [
    (reply(cost_usd=0.03), "0.03", "0.03"),
    (reply(**OWN_KEY), "0.04", "0"),
    (reply(**OWN_DECISION), "0.09", "0.070000000001")])
def test_own_keys_cost_the_allowance_nothing(monkeypatch, client, make, capped, scope):
    _nested(monkeypatch, CAPS, shared_allowance=ALLOWANCE, upstream=_Upstream(make))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert committed(client) == Decimal(scope)
    # The monthly limits count the call whoever serves it.
    assert _spent() == _everywhere(float(capped))


# ---- an exhausted allowance: own keys serve, managed providers do not -------------

import control_plane_client as cpc  # noqa: E402
from tests.test_credit_allowance import CREDIT  # noqa: E402
from tests.test_key_subject_limits import _JsonResp  # noqa: E402


def _empty(client):
    _put_shared(client, 0, "0", int(time.time()) + 60)


@pytest.mark.parametrize("allowance", [ALLOWANCE, CREDIT])
def test_an_exhausted_allowance_still_serves_with_own_keys_only(monkeypatch, client, allowance):
    up = _nested(monkeypatch, CAPS, shared_allowance=allowance, upstream=_Upstream(reply(**OWN_KEY), own_keys=True))
    _empty(client)
    assert _post(client).status_code == 200
    assert [r["headers"].get(cpc.OWN_KEYS_ONLY_HEADER) for r in up.requests] == ["1"]
    assert committed(client) == 0
    assert _spent() == _everywhere(0.04)   # the monthly limits count it all the same


def test_a_funded_allowance_is_not_restricted_to_own_keys(monkeypatch, client):
    up = _nested(monkeypatch, CAPS, shared_allowance=CREDIT, upstream=_Upstream(reply(cost_usd=0.03)))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    assert _post(client).status_code == 200
    assert cpc.OWN_KEYS_ONLY_HEADER not in up.requests[0]["headers"]


def test_a_client_cannot_ask_for_own_keys_only_or_hide_the_refusal(monkeypatch, client):
    up = _nested(monkeypatch, CAPS, shared_allowance=CREDIT, upstream=_Upstream(reply(cost_usd=0.03)))
    _put_shared(client, 0, "1", int(time.time()) + 60)
    client.post("/v1/chat/completions", headers={"Authorization": "Bearer tok-a", cpc.OWN_KEYS_ONLY_HEADER: "1"},
                json={"model": "route:production", "messages": [{"role": "user", "content": "Hi"}]})
    assert cpc.OWN_KEYS_ONLY_HEADER not in up.requests[0]["headers"]


def test_an_exhausted_allowance_without_an_own_key_refuses_as_before(monkeypatch, client):
    def nothing():
        response = _JsonResp(status_code=402, shared_charge=None)
        response.headers[cpc.OWN_KEYS_UNAVAILABLE_HEADER] = "1"
        return response
    _nested(monkeypatch, CAPS, shared_allowance=CREDIT, upstream=_Upstream(nothing))
    _empty(client)
    answer = _post(client)
    assert (answer.status_code, answer.json()["error"]["code"]) == (402, "shared_allowance_exhausted")
    assert committed(client) == 0
    assert _spent() == _everywhere(0)


@pytest.mark.parametrize("level", ["organization", "project", "environment"])
def test_own_keys_do_not_pass_an_exhausted_monthly_limit(monkeypatch, client, level):
    up = _nested(monkeypatch, {**CAPS, level: "0"}, shared_allowance=CREDIT, upstream=_Upstream(reply(**OWN_KEY), own_keys=True))
    _empty(client)
    assert _post(client).json()["error"]["code"] == f"{level}_budget_exhausted"
    assert up.requests == []


@pytest.mark.parametrize("allowance", [ALLOWANCE, CREDIT])
def test_a_zero_key_limit_is_not_bypassed_by_an_empty_scope(monkeypatch, client, allowance):
    from decimal import Decimal as D
    up = _nested(monkeypatch, CAPS, monthly_budget_usd=D("0"), shared_allowance=allowance,
                 upstream=_Upstream(reply(**OWN_KEY), own_keys=True))
    _empty(client)
    answer = _post(client)
    assert (answer.status_code, answer.json()["error"]["code"]) == (402, "key_budget_exhausted")
    assert up.dispatched == [] and up.requests == []
    assert _spent() == _everywhere(0)


def test_an_empty_scope_holds_the_monthly_limits_before_dispatching(monkeypatch, client):
    up = _nested(monkeypatch, {"organization": "0.05"}, shared_allowance=CREDIT,
                 upstream=_Upstream(reply(**OWN_KEY), own_keys=True))
    _empty(client)
    assert _post(client).status_code == 200
    assert _post(client).json()["error"]["code"] == "organization_budget_exhausted"
    assert len(up.dispatched) == 1


def test_an_own_winner_after_a_failed_managed_attempt_counts_every_known_leg_monthly(monkeypatch, client):
    """A tenant-paid decision (0.01), a failed managed attempt (0.02) and an own-key winner (0.02): the
    aggregate is unknown, the legs are not. The scope pays the failed attempt only."""
    from tests.test_nested_budgets import SHARED
    from tests.test_key_subject_limits import _set_allowance

    def answer():
        response = reply(cost_usd=None, cost_basis="unknown_total", credential_origin="tenant",
                         winning_inference_cost_usd=0.02, winning_inference_cost_basis="reported",
                         decision_cost_usd=0.01, decision_credential_origin="tenant")()
        response.headers[shared_cost.CHARGE_HEADER] = "0.02"
        return response
    _nested(monkeypatch, {"organization": "5"}, shared_budget=SHARED, upstream=_Upstream(answer, own_keys=True))
    _set_allowance(client, "1")
    for _ in range(2):
        assert _post(client).status_code == 200
    import auth_proxy as proxy
    proxy.drain_settles()
    assert _budget("o:5")["spent_usd"] == pytest.approx(0.10)
    assert _budget("s:team")["spent_usd"] == pytest.approx(0.04)
