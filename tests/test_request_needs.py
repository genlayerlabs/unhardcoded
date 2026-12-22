"""An image in a request must only reach models that accept images.

The capability need is derived from the request itself, in one place that every
route kind shares: a published route, a `profile:*` and a raw `policy_ir`.
"""
import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_router_host import LLMRouterHost
from policy_selection import constrain_request
from request_needs import with_derived_needs
from responses_api import input_to_messages
from shim import create_app

ROOT = Path(__file__).resolve().parents[1]

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
TEXT = {"type": "text", "text": "what is this?"}
ONLY_TEXT = ["text-only"]
# Prefers `blind` (10) over `seer` (1): the text-only model ranks first.
ORDERED = ["policy", ["and", ["meets_req"], ["not", ["is", "disabled"]]],
           ["add", ["scale", 10, ["gate", ["family_eq", "blind"], ["lit", 1]]],
                   ["scale", 1, ["gate", ["family_eq", "seer"], ["lit", 1]]]],
           ["argmax"], ["id"], ["always", {"action": "next_candidate"}]]


def config(vision_models=("seer",)):
    models = {"blind": False, "seer": True}
    rows = "\n".join(
        f"  {name} = {{served_by={{{{provider='{name}_co'}}}}, "
        f"capabilities={{context=128000, supports_tools=true, supports_vision={str(vision).lower()}}}}},"
        for name, vision in models.items())
    providers = "\n".join(
        f"  {name}_co = {{discovery='static', base_url='http://provider.test', api_kind='openai_compatible', "
        f"tier='partner'}}," for name in models)
    # `blind` is ranked first by a profile that prefers it; `seer` only after it.
    return f"""return {{
 providers = {{
{providers}
 }},
 models = {{
{rows}
 }},
 profiles = {{
  default = {{scorer={{'add', {{'scale', 10, {{'gate', {{'family_eq', 'blind'}}, {{'lit', 1}}}}}},
                              {{'scale', 1, {{'gate', {{'family_eq', 'seer'}}, {{'lit', 1}}}}}}}}}},
 }},
 policy_envelope = {{'and', {{'meets_req'}}, {{'not', {{'is','disabled'}}}}}},
}}
"""


def build_host(tmp_path, text=None):
    path = tmp_path / "vision.lua"
    path.write_text(text or config())
    host = LLMRouterHost(ROOT / "core/router.lua", path, now_ms=lambda: 1000, enforce_provider_auth=False)
    host.init()
    return host


@pytest.fixture
def host(tmp_path):
    return build_host(tmp_path)


def ok_call(calls):
    async def call(request):
        calls.append(request["model_family"])
        return {"ok": True, "latency_ms": 5, "response": {
            "text": "hi", "finish_reason": "stop", "tokens_in": 1, "tokens_out": 1, "tokens_total": 2}}
    return call


def chat(content):
    return {"messages": [{"role": "user", "content": content}]}


# ---- 1. the need is derived from the request --------------------------------

def needs(contract):
    return (with_derived_needs(contract).get("requirements") or {}).get("needs") or []


def test_image_url_part_needs_vision():
    assert "vision" in needs(chat([TEXT, IMAGE]))


def test_plain_string_message_does_not_need_vision():
    assert "vision" not in needs(chat("what is this?"))
    assert "vision" not in needs(chat([TEXT]))


def test_responses_input_image_item_needs_vision():
    messages = input_to_messages([{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "what is this?"},
        {"type": "input_image", "image_url": "https://example.test/cat.png"}]}])
    assert "vision" in needs({"messages": messages})
    assert "vision" in needs(chat([{"type": "input_image", "image_url": "https://example.test/cat.png"}]))


def test_existing_needs_and_requirements_are_kept():
    contract = {**chat([IMAGE]), "requirements": {"needs": ["tools"], "model_family": "seer"}}
    derived = with_derived_needs(contract)
    assert derived["requirements"] == {"needs": ["tools", "vision"], "model_family": "seer"}
    assert "requirements" not in contract.get("requirements", {}) and contract["requirements"]["needs"] == ["tools"]


def test_text_request_is_returned_unchanged():
    contract = {**chat("hello"), "requirements": {"model_family": "seer"}}
    assert with_derived_needs(contract) == contract


def test_automatic_routes_share_the_scan():
    limits = {"max_output_tokens": 10, "timeout_seconds": 1}
    assert constrain_request(chat([IMAGE]), limits)["requirements"]["needs"] == ["vision"]


# ---- 2. the engine serves an image request from the vision model -------------

def run(host, contract):
    calls = []
    result = asyncio.run(host.execute_async(contract, call_override=ok_call(calls)))
    return result, calls


def contracts(content):
    return {
        "profile": {**chat(content), "profile": "default"},
        "policy_ir": {**chat(content), "policy_ir": ORDERED},
    }


@pytest.mark.parametrize("kind", ["profile", "policy_ir"])
def test_image_request_skips_the_text_only_model(host, kind):
    result, calls = run(host, contracts([TEXT, IMAGE])[kind])
    assert result["ok"] and calls == ["seer"]


@pytest.mark.parametrize("kind", ["profile", "policy_ir"])
def test_text_request_ranks_as_before(host, kind):
    result, calls = run(host, contracts("hello")[kind])
    assert result["ok"] and calls == ["blind"]


def test_published_route_image_request_skips_the_text_only_model(host):
    # A published route reaches the router as a raw policy_ir plus the caller's body.
    from route_contract import apply_contract
    payload, _ = apply_contract({"messages": chat([IMAGE])["messages"]},
                                {"policy_ir": ORDERED, "policy_id": "0" * 64})
    result, calls = run(host, {"messages": payload["messages"], "policy_ir": payload["policy_ir"]})
    assert result["ok"] and calls == ["seer"]


# ---- 3. nobody accepts images ------------------------------------------------

def test_no_vision_model_fails_before_any_provider_call(tmp_path):
    text = config().replace("supports_vision=true", "supports_vision=false")
    host = build_host(tmp_path, text)
    result, calls = run(host, {**chat([IMAGE]), "profile": "default"})
    assert not result["ok"] and calls == []
    assert result["error"] == "no_candidates"
    reasons = {row["reason"] for row in result["trace"]["rejected"]}
    assert reasons == {"missing_capability:vision"}


def test_http_error_names_the_missing_capability(tmp_path):
    text = config().replace("supports_vision=true", "supports_vision=false")
    client = TestClient(create_app(build_host(tmp_path, text), default_profile="default"))
    response = client.post("/v1/chat/completions", json={"model": "profile:default", **chat([TEXT, IMAGE])})
    assert response.status_code == 503
    assert "missing_capability:vision" in response.text


def test_responses_translation_keeps_the_image_for_the_provider():
    messages = input_to_messages([{"role": "user", "content": [
        {"type": "input_text", "text": "what is this?"},
        {"type": "input_image", "image_url": "https://example.test/cat.png"}]}])
    assert messages == [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "https://example.test/cat.png"}}]}]


# ---- /v1/responses: every image representation reaches the capability filter ---

URL = "https://example.test/cat.png"
RESPONSES_IMAGES = {
    "input_image": [{"role": "user", "content": [{"type": "input_image", "image_url": URL}]}],
    "image_url_part": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": URL}}]}],
    "tool_output": [{"type": "function_call_output", "call_id": "c",
                     "output": [{"type": "input_image", "image_url": URL}]}],
}


def responses_client(host, calls):
    async def call(request):
        calls.append(request["model_family"])
        return {"ok": True, "latency_ms": 5, "response": {
            "text": "hi", "finish_reason": "stop", "tokens_in": 1, "tokens_out": 1, "tokens_total": 2}}
    host._async_call_hook = call
    return TestClient(create_app(host, default_profile="default"))


@pytest.mark.parametrize("kind", RESPONSES_IMAGES)
def test_responses_image_goes_to_the_vision_model(host, kind):
    calls = []
    response = responses_client(host, calls).post("/v1/responses", json={"input": RESPONSES_IMAGES[kind]})
    assert response.status_code == 200 and calls == ["seer"]


@pytest.mark.parametrize("kind", RESPONSES_IMAGES)
def test_responses_image_without_a_vision_model_makes_no_call(tmp_path, kind):
    host = build_host(tmp_path, config().replace("supports_vision=true", "supports_vision=false"))
    calls = []
    response = responses_client(host, calls).post("/v1/responses", json={"input": RESPONSES_IMAGES[kind]})
    assert response.status_code == 503 and calls == []
    assert "missing_capability:vision" in response.text


def test_responses_image_with_only_a_file_id_is_refused_before_dispatch(host):
    calls = []
    items = [{"role": "user", "content": [{"type": "input_image", "file_id": "file-1"}]}]
    response = responses_client(host, calls).post("/v1/responses", json={"input": items})
    assert response.status_code == 400 and calls == []
    assert response.json()["error"]["code"] == "unsupported_input"
    items = [{"type": "function_call_output", "call_id": "c", "output": [{"type": "input_image", "file_id": "f"}]}]
    assert responses_client(host, calls).post("/v1/responses", json={"input": items}).status_code == 400
    assert calls == []


# ---- 3. profile entries on GET /v1/models list what the profile serves -------

def listed(host):
    # the context manager runs the lifespan, which refreshes profile vision
    with TestClient(create_app(host)) as client:
        return {m["id"]: m for m in client.get("/v1/models").json()["data"]}


def test_mixed_profile_lists_image_input(host):
    # `blind` ranks first, but the profile can serve an image through `seer`.
    assert listed(host)["profile:default"]["input_modalities"] == ["text", "image"]


def test_text_only_profile_lists_text_only(tmp_path):
    host = build_host(tmp_path, config().replace("supports_vision=true", "supports_vision=false"))
    assert listed(host)["profile:default"]["input_modalities"] == ["text"]


def test_listing_never_ranks_on_the_request_path(host, monkeypatch):
    """Cold, warm and expired: the listing only reads what the background
    refresh stored, so it makes no rank call (and no database read behind one)."""
    import shim
    real_rank, ranks = host.rank, []

    def counting_rank(contract):
        ranks.append(contract)
        return real_rank(contract)

    monkeypatch.setattr(host, "rank", counting_rank)
    client = TestClient(create_app(host))  # no lifespan: nothing refreshed yet
    cold = client.get("/v1/models").json()["data"]
    assert ranks == []
    assert next(m for m in cold if m["id"] == "profile:default")["input_modalities"] == ["text"]
    for _ in range(3):
        client.get("/v1/models")
    assert ranks == []


def test_profile_vision_refreshes_in_the_background(host, monkeypatch):
    import shim
    monkeypatch.setattr(shim, "_PROFILE_VISION_REFRESH_S", 0.05)
    calls = []
    real_rank = host.rank
    monkeypatch.setattr(host, "rank", lambda c: (calls.append(c), real_rank(c))[1])
    import time
    with TestClient(create_app(host)) as client:
        started = len(calls)
        assert started >= 1  # the lifespan primed it before serving
        deadline = time.monotonic() + 3
        while len(calls) == started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(calls) > started  # expired values are refreshed by the poller
        data = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert data["profile:default"]["input_modalities"] == ["text", "image"]


def test_discovery_database_waits_do_not_stall_requests(tmp_path, host_store_clean, monkeypatch):
    """With AntSeed enabled, discovery reads the buyer status. The refresh runs
    every discover hook in a worker thread and ranks from those offers, so a
    stalled buyer-status read never delays a listing and never runs on the loop."""
    import threading
    import time
    import host_store
    import shim
    from serve import make_discover_hook
    from sources.antseed import AntSeedSource
    monkeypatch.setattr(shim, "_PROFILE_VISION_REFRESH_S", 0.05)
    slow, started, reads, ranked_on = threading.Event(), threading.Event(), [], []

    class SlowStore:
        def __getattr__(self, name):
            return getattr(host_store, name)

        def buyer_status(self, pid):
            if slow.is_set():
                reads.append(threading.get_ident())
                started.set()
                time.sleep(0.6)
            return host_store.buyer_status(pid)

    text = config().replace("providers = {", "providers = {\n  antseed = {discovery='marketplace', "
                            "discovery_id='antseed', api_kind='openai_compatible'},", 1)
    host = build_host(tmp_path, text)
    source = AntSeedSource(host.catalog(), store=SlowStore())
    host.set_discover_hook(make_discover_hook([source]))
    real_rank = host.rank

    def ranking(contract):
        ranked_on.append(threading.get_ident())
        return real_rank(contract)

    monkeypatch.setattr(host, "rank", ranking)
    with TestClient(create_app(host)) as client:
        slow.set()
        assert started.wait(3)  # a refresh is now waiting on the buyer status
        begun = time.monotonic()
        assert client.get("/v1/models").status_code == 200
        assert time.monotonic() - begun < 0.3
        time.sleep(0.8)  # let that refresh finish and rank
    assert reads and ranked_on and not set(reads) & set(ranked_on)  # never on the loop thread


def test_failed_refresh_keeps_known_image_support(host, monkeypatch):
    import time
    import shim
    monkeypatch.setattr(shim, "_PROFILE_VISION_REFRESH_S", 0.05)
    real_rank, mode, calls = host.rank, {"v": "real"}, []

    def ranking(contract):
        calls.append(mode["v"])
        if mode["v"] == "raise":
            raise RuntimeError("transient")
        if mode["v"] == "empty":
            return [], []
        return real_rank(contract)

    monkeypatch.setattr(host, "rank", ranking)

    def wait_for(kind):
        mark = len(calls)
        deadline = time.monotonic() + 3
        while kind not in calls[mark:] and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.15)  # let that refresh publish

    def profile(client):
        data = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        return data["profile:default"]["input_modalities"]

    with TestClient(create_app(host)) as client:
        assert profile(client) == ["text", "image"]
        mode["v"] = "raise"
        wait_for("raise")
        assert profile(client) == ["text", "image"]  # a failed rank forgets nothing
        mode["v"] = "empty"
        wait_for("empty")
        assert profile(client) == ["text"]  # a successful empty rank does


def test_refresh_does_not_restore_an_invalidated_seller(tmp_path, monkeypatch):
    """A seller dropped (and its discovery invalidated) while the refresh is
    between reading offers and ranking must not stay cached for live routing."""
    text = config().replace("providers = {", "providers = {\n  mk = {discovery='marketplace', "
                            "discovery_id='mk', api_kind='openai_compatible'},", 1)
    host = build_host(tmp_path, text)
    market = {"offers": [{"model_family": "ghost", "wire_model_id": "ghost",
                          "capabilities": {"context": 1000},
                          "seller_endpoint": "http://seller.test",
                          "price_in_usd_per_mtok": 1, "price_out_usd_per_mtok": 1}]}
    host.set_discover_hook(lambda did: {"ok": bool(market["offers"]), "offers": market["offers"],
                                        "fetched_at_ms": 1000, "error": "no offers"})
    real_prefetch, once = host.prefetch_discovery, []

    def prefetch():
        read = real_prefetch()  # the refresh read the seller...
        if not once:
            once.append(1)
            market["offers"] = []  # ...then its verdict flipped and discovery was invalidated
            host.invalidate_discovery("mk")
        return read

    monkeypatch.setattr(host, "prefetch_discovery", prefetch)
    with TestClient(create_app(host)):
        pass

    def families():
        ranked, _ = host.rank({"profile": "default"})
        return {row["candidate"]["model_family"] for row in ranked}

    assert "ghost" not in families()  # excluded by the very next ordinary rank
