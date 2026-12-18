"""An allowance without `settle_ledger_cost` still pays only for the calls that managed providers serve."""
import time
from decimal import Decimal

import pytest

from tests.test_credit_allowance import (  # noqa: F401
    ALLOWANCE, CAPS, OWN_DECISION, OWN_KEY, _clean, _nested, _post, _put_shared, _Upstream, client, committed, reply)
from tests.test_nested_budgets import _everywhere, _spent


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
