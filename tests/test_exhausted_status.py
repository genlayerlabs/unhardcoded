"""An exhausted request answers the same status however its attempts were ordered."""
import itertools
import json

import pytest

import shim

IMAGE_UNAVAILABLE = ("model_unavailable", 404, "No endpoints found that support image input")
BAD_REQUEST = ("bad_request", 400, "invalid request")
TIMEOUT = ("timeout", 504, "upstream timed out")
SERVER_ERROR = ("server_error", 500, "boom")
RATE_LIMIT = ("rate_limit", 429, "slow down")


def _failure(attempts, last=None):
    path = [{"event": "attempted", "provider_id": f"p{i}", "model_family": "m",
             "error_kind": kind, "http_status": status, "error_message": message}
            for i, (kind, status, message) in enumerate(attempts)]
    kind = last or attempts[-1][0]
    response = shim._openai_error_from_router(
        {"ok": False, "error": f"exhausted: {kind}", "trace": {"decision_path": path}})
    return response.status_code, json.loads(response.body)["error"]


@pytest.mark.parametrize("order", list(itertools.permutations([IMAGE_UNAVAILABLE, BAD_REQUEST, TIMEOUT])))
def test_input_rejections_with_a_timeout_are_a_400_in_any_order(order):
    # The ticket's reproduction: a timeout says nothing about whether the
    # request can be served, so it must not turn the answer into a 504.
    status, error = _failure(order)
    assert status == 400
    assert error["code"] == "exhausted: bad_request"


@pytest.mark.parametrize("order", list(itertools.permutations([IMAGE_UNAVAILABLE, BAD_REQUEST])))
def test_every_candidate_rejecting_the_input_is_a_400(order):
    status, error = _failure(order)
    assert status == 400
    assert error["code"] == "exhausted: bad_request"


@pytest.mark.parametrize("other", [RATE_LIMIT, SERVER_ERROR])
def test_a_rejection_alongside_another_failure_follows_the_precedence(other):
    status, _ = _failure([BAD_REQUEST, other])
    assert status == (429 if other is RATE_LIMIT else 502)


def test_the_ticket_reproduction_is_stable_for_the_rejections_alone():
    statuses = {_failure(order)[0] for order in itertools.permutations([IMAGE_UNAVAILABLE, BAD_REQUEST])}
    assert statuses == {400}


@pytest.mark.parametrize("order", list(itertools.permutations([TIMEOUT, SERVER_ERROR])))
def test_timeout_beats_server_error(order):
    status, error = _failure(order)
    assert status == 504 and error["code"] == "exhausted: timeout"


@pytest.mark.parametrize("order", list(itertools.permutations([RATE_LIMIT, TIMEOUT])))
def test_rate_limit_beats_timeout(order):
    status, error = _failure(order)
    assert status == 429 and error["code"] == "exhausted: rate_limit"


def test_server_error_alone_is_502():
    status, error = _failure([SERVER_ERROR])
    assert status == 502 and error["code"] == "exhausted: server_error"


def test_model_unavailable_for_another_reason_is_not_a_rejection_of_the_input():
    gone = ("model_unavailable", 404, "model not found")
    status, _ = _failure([gone, BAD_REQUEST])
    assert status == 502


def test_a_lone_unsupported_input_keeps_the_existing_mapping():
    status, error = _failure([IMAGE_UNAVAILABLE])
    assert status == 502 and error["code"] == "exhausted: model_unavailable"


@pytest.mark.parametrize("order", list(itertools.permutations(
    [("context_overflow", 400, "too long"), IMAGE_UNAVAILABLE])))
def test_mixed_rejections_are_one_bad_request(order):
    status, error = _failure(order)
    assert status == 400 and error["code"] == "exhausted: bad_request"


@pytest.mark.parametrize("order", list(itertools.permutations([SERVER_ERROR, ("auth_error", 401, "no")])))
def test_the_fallback_does_not_depend_on_the_last_attempt(order):
    status, error = _failure(order)
    assert status == 502 and error["code"] == "exhausted: server_error"


@pytest.mark.parametrize("order", list(itertools.permutations(
    [("model_unavailable", 404, "Model vision-v2 not found"), TIMEOUT])))
def test_a_model_name_is_not_an_input_restriction(order):
    status, error = _failure(order)
    assert status == 504 and error["code"] == "exhausted: timeout"


@pytest.mark.parametrize("order", list(itertools.permutations(
    [("model_unavailable", 404, "No endpoints found that support tool use"), BAD_REQUEST])))
def test_other_unsupported_capabilities_are_rejections(order):
    status, error = _failure(order)
    assert status == 400 and error["code"] == "exhausted: bad_request"


@pytest.mark.parametrize("kind,status", [
    ("bad_request", 400), ("context_overflow", 400), ("timeout", 504), ("rate_limit", 429),
    ("auth_error", 401), ("server_error", 502), ("network_error", 502),
])
def test_a_single_attempt_keeps_its_status(kind, status):
    got, error = _failure([(kind, None, "")])
    assert got == status and error["code"] == f"exhausted: {kind}"


def test_bare_and_unattempted_errors_are_unchanged():
    for error, status in (("no_candidates", 503), ("bad_request", 400), ("exhausted: no_candidates", 503)):
        response = shim._openai_error_from_router({"ok": False, "error": error, "trace": {}})
        assert response.status_code == status


def test_the_per_candidate_list_stays_in_the_message():
    _, error = _failure([IMAGE_UNAVAILABLE, BAD_REQUEST, TIMEOUT])
    assert "p0/m=model_unavailable(404)" in error["message"]
    assert "p2/m=timeout(504)" in error["message"]


@pytest.mark.parametrize("message,status,code", [
    ("This model is not supported in this region", 504, "exhausted: timeout"),
    ("Image input isn't supported by this model", 400, "exhausted: bad_request"),
    ("Image input isn\u2019t supported by this model", 400, "exhausted: bad_request"),
    ("Model vision-v2 is not supported", 504, "exhausted: timeout"),
    ("Model gpt-4o-audio is not supported in this region", 504, "exhausted: timeout"),
    ("Model v2-vision is not supported", 504, "exhausted: timeout"),
])
@pytest.mark.parametrize("timeout_first", [True, False])
def test_unsupported_reason_must_name_an_input_or_capability(message, status, code, timeout_first):
    attempts = [("model_unavailable", 404, message), TIMEOUT]
    got, error = _failure(attempts[::-1] if timeout_first else attempts)
    assert got == status and error["code"] == code
