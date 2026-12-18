"""Which AWS credentials sign a Bedrock call made for a tenant."""
from pathlib import Path

import pytest

import control_plane_client as cp
from llm_router_host import LLMRouterHost
from provider_adapters.aws_credentials import client as aws_client

ROOT = Path(__file__).resolve().parents[1]


class _Sent(Exception):
    pass


def _authorization(client):
    seen = {}

    def before_send(request, **_):
        seen["authorization"] = request.headers.get("Authorization")
        raise _Sent()

    client.meta.events.register("before-send.bedrock-runtime.*", before_send)
    with pytest.raises(_Sent):
        client.converse(modelId="m", messages=[{"role": "user", "content": [{"text": "hi"}]}])
    return seen["authorization"].decode()


def test_operator_bearer_token_never_replaces_the_tenants_aws_keys(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "operator-bearer-token")
    env = {"SAAS_TENANT_SCOPE": "7", "AWS_ACCESS_KEY_ID": "AKIATENANT", "AWS_SECRET_ACCESS_KEY": "tenant-secret"}
    header = _authorization(aws_client("bedrock-runtime", "us-east-1", env.get))
    assert header.startswith("AWS4-HMAC-SHA256 Credential=AKIATENANT/")
    assert "operator-bearer-token" not in header


def test_operator_bearer_token_still_serves_operator_calls(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "operator-bearer-token")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAOPERATOR")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "operator-secret")
    assert _authorization(aws_client("bedrock-runtime", "us-east-1", {}.get)) == "Bearer operator-bearer-token"


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setenv("SAAS_SHARED_PROVIDERS", "bedrock,bedrock_market,custom_cloud")
    host = LLMRouterHost(ROOT / "core/router.lua", ROOT / "tests/fixtures/managed.lua",
                         env={"BEDROCK_REGION": "eu-central-1"},
                         discover=lambda _: {"ok": True, "offers": []})
    host.init()
    return host


def _managed_client(monkeypatch, child):
    """The client the Bedrock adapter builds for a request-local engine."""
    import boto3
    from provider_adapters.bedrock import _aws_region, _bedrock_client
    built = []
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: built.append((args, kwargs)) or object())
    token = cp.activate_tenant_env(child._env)
    try:
        _bedrock_client(_aws_region({}, cp.env_get), 10, cp.env_get)
    finally:
        cp.reset_tenant_env(token)
    return built[0]


@pytest.mark.parametrize("own", [{}, {"CUSTOM_CLOUD_SECRET": "tenant-key"}])
def test_managed_bedrock_uses_the_operators_credentials(host, monkeypatch, own):
    child = host.for_tenant(7, own, ["bedrock"])
    assert "bedrock" in child._tenant_managed
    (args, kwargs) = _managed_client(monkeypatch, child)
    assert args == ("bedrock-runtime",)
    assert kwargs["region_name"] == "eu-central-1"
    assert not {"aws_access_key_id", "aws_secret_access_key", "aws_session_token"} & kwargs.keys()


def test_own_aws_connection_wins_over_a_managed_grant(host, monkeypatch):
    own = {"bedrock": {"access_key_id": "AKIATENANT", "secret_access_key": "s", "region": "eu-west-1"}}
    child = host.for_tenant(7, {}, ["bedrock"], own)
    (_, kwargs) = _managed_client(monkeypatch, child)
    assert (kwargs["aws_access_key_id"], kwargs["region_name"]) == ("AKIATENANT", "eu-west-1")


def test_a_tenant_without_a_grant_never_reaches_the_operators_credentials(host, monkeypatch):
    child = host.for_tenant(7, {"CUSTOM_CLOUD_SECRET": "tenant-key", "SAAS_MANAGED_AWS": "1"}, [])
    with pytest.raises(ValueError):
        _managed_client(monkeypatch, child)
