"""An answer without usage data from a model that has no list price."""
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

from tests.test_credit_allowance import _clean, _put_shared, client, committed  # noqa: F401
from tests.test_stream_estimates import CALLS, WORD, cloud_debit, exported, served


@pytest.mark.parametrize("shape", CALLS)
def test_an_unpriced_answer_without_usage_costs_the_flat_estimate(monkeypatch, client, shape):
    _put_shared(client, 0, "1", int(time.time()) + 60)
    path, body = CALLS[shape]
    served(monkeypatch, {"text": WORD}, path=path, prices={}, **body)
    row = exported(client, monkeypatch)
    assert committed(client) == Decimal("0.05"), (shape, row["cost_basis"])
    assert cloud_debit(row) == committed(client)
