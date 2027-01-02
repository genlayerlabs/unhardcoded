"""Managed native and marketplace providers use the existing engine/adapters."""
import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import control_plane_client as cp

from llm_router_host import LLMRouterHost, ManagedProviderUnavailable
from provider_connections import connections, credential_names
from saas_routes import choices, compile_intent, preview
from shim import create_app
from test_control_plane_client import _FakeResp, _install

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def managed_host(monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'antseed,bedrock,bedrock_market')
    def discover(pid):
        if pid == 'antseed':
            return {'ok':True,'offers':[{'model_family':'shared-model','wire_model_id':'peer.model',
                'peer_id':'peer-one','seller_endpoint':'http://buyer.test/v1',
                'price_in_usd_per_mtok':1,'price_out_usd_per_mtok':2}]}
        return {'ok':True,'offers':[]}
    base = LLMRouterHost(ROOT/'core/router.lua', ROOT/'tests/fixtures/managed.lua',
                         discover=discover, now_ms=lambda:1000)
    base.init()
    base.update_metrics('__credits', 'antseed', {'free_credits_remaining_usd':5})
    return base


def test_managed_catalog_and_actual_engine_admission(managed_host):
    child = managed_host.for_tenant(7, {}, ['antseed','bedrock','bedrock_market'])
    assert {r['provider'] for r in choices(child)} == {'antseed','bedrock'}
    info = {c['id']:c for c in connections(child)}
    assert info['antseed']['mode'] == 'buyer' and info['antseed']['connected']
    assert info['bedrock']['mode'] == 'aws'
    assert info['bedrock']['shared_providers'] == ['bedrock', 'bedrock_market'] or set(info['bedrock']['shared_providers']) == {'bedrock','bedrock_market'}
    out = preview(child, {'targets':['antseed|shared-model','bedrock|shared-model']})
    assert [r['provider'] for r in out['ranked']] == ['antseed','bedrock']


def test_no_implicit_operator_access_and_grants_must_be_exposed(managed_host, monkeypatch):
    assert choices(managed_host.for_tenant(8, {})) == []
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', '')
    assert choices(managed_host.for_tenant(7, {}, ['antseed','bedrock'])) == []


def test_antseed_funding_gate_is_preserved(managed_host):
    managed_host.update_metrics('__credits', 'antseed', {'free_credits_remaining_usd':0})
    # Core EMA updates can smooth observations; force the snapshot to zero.
    state = managed_host.dump_state()
    state['ema_metrics']['__credits|antseed']['free_credits_remaining_usd'] = 0
    managed_host.restore_state(state)
    child = managed_host.for_tenant(7, {}, ['antseed','bedrock'])
    assert {r['provider'] for r in choices(child)} == {'bedrock'}


def test_catalog_declares_new_byok_provider_without_saas_whitelist(managed_host):
    assert 'CUSTOM_CLOUD_SECRET' in credential_names(managed_host.catalog())
    child = managed_host.for_tenant(7, {'CUSTOM_CLOUD_SECRET':'tenant-secret'})
    assert {r['provider'] for r in choices(child)} == {'custom_cloud'}
    assert preview(child, {'targets':['custom_cloud|shared-model']})['ranked']


def test_antseed_to_native_bedrock_fallback_uses_real_adapters(managed_host):
    from provider_adapters.openai_compatible import make_async_call_provider
    from provider_adapters.bedrock import make_bedrock_async_call_provider
    from provider_adapters.dispatcher import make_api_kind_dispatcher
    seen = []
    def buyer(request):
        seen.append(('buyer', request.headers.get('x-antseed-pin-peer')))
        return httpx.Response(503, json={'error':{'message':'unavailable'}})
    class AWS:
        def converse(self, **request):
            seen.append(('aws', request['modelId']))
            return {'output':{'message':{'content':[{'text':'Bedrock fallback'}]}},
                    'usage':{'inputTokens':2,'outputTokens':2},'stopReason':'end_turn'}
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(buyer)) as http:
            managed_host.set_async_call_hook(make_api_kind_dispatcher(
                make_async_call_provider(client=http),
                {'bedrock':make_bedrock_async_call_provider(client=AWS())}))
            child = managed_host.for_tenant(7, {}, ['antseed','bedrock'])
            return await child.execute_async({'policy_ir':compile_intent({'targets':['antseed|shared-model','bedrock|shared-model']}),
                                               'messages':[{'role':'user','content':'hello'}]})
    result = asyncio.run(run())
    assert result['ok'], result
    assert result['response']['text'] == 'Bedrock fallback'
    assert seen == [('buyer','peer-one'),('aws','aws.profile.model')]


@pytest.fixture
def scope_client(managed_host, monkeypatch):
    monkeypatch.setattr(cp, 'CONTROL_PLANE_URL', 'http://cp.test')
    monkeypatch.setattr(cp, 'CONTROL_PLANE_INTERNAL_SECRET', 'test-secret')
    tenant_headers = {'x-llm-router-tenant': '7', 'x-internal-secret': 'test-secret'}
    headers = {**tenant_headers, 'x-unhardcoded-scope-version': '2',
               'x-unhardcoded-project': '4', 'x-unhardcoded-environment': '9'}
    payload = {'scope_version': 2, 'tenant_id': 7, 'project_id': 4, 'environment_id': 9, 'env': {}}
    return TestClient(create_app(managed_host)), headers, tenant_headers, payload


@pytest.mark.parametrize('authorization', [
    {'managed_providers': None},
    {'managed_providers': 'custom_cloud'},
    {'managed_providers': [{'id': 'custom_cloud'}]},
    {'managed_providers': ['custom_cloud', 'custom_cloud']},
    {'managed_providers': ['custom_cloud'] * 129},
    {'managed_providers': ['custom_cloud', 'unknown']},
    {'managed_providers': ['bedrock']},
    {'managed_providers': ['bedrock_market'], 'environment_id': 10},
])
def test_scope_rejects_invalid_managed_grants(scope_client, monkeypatch, authorization):
    client, headers, _, payload = scope_client
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'custom_cloud,bedrock_market,unknown')
    fake = _install(monkeypatch, [_FakeResp(200, {**payload, **authorization})])
    response = client.get('/x/saas/catalog', headers=headers)
    assert response.status_code == 503
    assert len(fake.calls) == 1


def test_scoped_request_executes_with_managed_credentials_until_grant_removed(
        managed_host, scope_client, monkeypatch):
    client, headers, tenant_headers, payload = scope_client
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'custom_cloud,bedrock')
    managed_host.set_env('CUSTOM_CLOUD_SECRET', 'operator-test-key')
    granted = {**payload, 'managed_providers': ['custom_cloud']}
    fake = _install(monkeypatch, [
        _FakeResp(200, granted), _FakeResp(200, granted), _FakeResp(200, payload), _FakeResp(200, granted),
    ])
    calls = []

    async def provider(request):
        calls.append((request['provider_id'], cp.env_get('CUSTOM_CLOUD_SECRET')))
        return {'ok': True, 'latency_ms': 1, 'response': {'text': 'done', 'tokens_in': 1, 'tokens_out': 1}}

    managed_host.set_async_call_hook(provider)
    catalog = client.get('/x/saas/catalog', headers=headers)
    assert catalog.status_code == 200
    assert {model['provider'] for model in catalog.json()['models']} == {'custom_cloud'}
    response = client.post('/x/saas/test', headers=headers, json={
        'intent': {'targets': ['custom_cloud|shared-model']}, 'prompt': 'Hello',
    })
    assert response.status_code == 200, response.text
    assert calls == [('custom_cloud', 'operator-test-key')]
    assert client.get('/x/saas/catalog', headers=headers).json()['models'] == []
    assert client.get('/x/saas/catalog', headers=tenant_headers).json()['models'] == []
    assert [call['url'].split('/internal/')[1] for call in fake.calls] == [
        'tenants/7/projects/4/environments/9/provider-env',
    ] * 3 + ['tenants/7/provider-env']


def test_scope_combines_tenant_and_managed_credentials(managed_host, scope_client, monkeypatch):
    client, headers, _, payload = scope_client
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'custom_cloud,bedrock')
    managed_host.set_env('CUSTOM_CLOUD_SECRET', 'operator-test-key')
    _install(monkeypatch, [_FakeResp(200, {
        **payload, 'env': {'CUSTOM_CLOUD_SECRET': 'tenant-test-key'},
        'managed_providers': ['custom_cloud', 'bedrock']})])
    calls = []

    async def provider(request):
        calls.append((request['provider_id'], cp.env_get('CUSTOM_CLOUD_SECRET')))
        if request['provider_id'] == 'custom_cloud':
            return {'ok': False, 'error_kind': 'server_error', 'latency_ms': 1}
        return {'ok': True, 'latency_ms': 1, 'response': {'text': 'done', 'tokens_in': 1, 'tokens_out': 1}}

    managed_host.set_async_call_hook(provider)
    response = client.post('/v1/chat/completions', headers=headers, json={
        'model': 'auto', 'messages': [{'role': 'user', 'content': 'Hello'}],
        'policy_ir': compile_intent({'targets': ['custom_cloud|shared-model', 'bedrock|shared-model']})})

    assert response.status_code == 200, response.text
    assert calls == [('custom_cloud', 'tenant-test-key'), ('bedrock', 'tenant-test-key')]
    assert response.json()['x_router']['credential_origin'] == 'managed'


def test_response_names_the_tenant_connection_that_served(managed_host, scope_client, monkeypatch):
    client, headers, _, payload = scope_client
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'bedrock')
    credentials = {**payload, 'env': {'CUSTOM_CLOUD_SECRET': 'tenant-test-key'}, 'managed_providers': ['bedrock']}
    refs = {'env:CUSTOM_CLOUD_SECRET': '12', 'provider:bedrock': '13'}

    async def provider(request):
        return {'ok': True, 'latency_ms': 1, 'response': {'text': 'done', 'tokens_in': 1, 'tokens_out': 1}}

    managed_host.set_async_call_hook(provider)
    for target, extra, expected in (
        ('custom_cloud', {'connection_refs': refs}, ('tenant', '12')),
        ('bedrock', {'connection_refs': refs}, ('managed', None)),
        ('custom_cloud', {}, ('tenant', None)),
        # Attribution never blocks traffic.
        ('custom_cloud', {'connection_refs': ['12']}, ('tenant', None)),
        ('custom_cloud', {'connection_refs': {'env:CUSTOM_CLOUD_SECRET': 'not valid'}}, ('tenant', None)),
    ):
        _install(monkeypatch, [_FakeResp(200, {**credentials, **extra})])
        response = client.post('/v1/chat/completions', headers=headers, json={
            'model': 'auto', 'messages': [{'role': 'user', 'content': 'Hello'}],
            'policy_ir': compile_intent({'targets': [f'{target}|shared-model']})})
        assert response.status_code == 200, response.text
        metadata = response.json()['x_router']
        assert (metadata['credential_origin'], metadata['connection_ref']) == expected


def test_structured_connections_are_named_by_provider(managed_host):
    refs = {'provider:antseed': '21', 'provider:bedrock': '22'}
    child = managed_host.for_tenant(7, {}, (), {
        'antseed': {'gateway_url': 'https://buyer.tenant.test', 'token': 'tenant-token'},
        'bedrock': {'access_key_id': 'id', 'secret_access_key': 'secret', 'region': 'eu-west-1'},
    }, project_id=4, environment_id=9, connection_refs=refs)
    assert [child.connection_ref(provider) for provider in ('antseed', 'bedrock', 'custom_cloud')] == ['21', '22', None]


def test_tenant_credentials_take_precedence_over_a_managed_grant(managed_host, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'custom_cloud,bedrock')
    managed_host.set_env('CUSTOM_CLOUD_SECRET', 'operator-test-key')
    child = managed_host.for_tenant(7, {'CUSTOM_CLOUD_SECRET': 'tenant-test-key'}, ['custom_cloud', 'bedrock'],
                                    project_id=4, environment_id=9)
    assert child._env['CUSTOM_CLOUD_SECRET'] == 'tenant-test-key'
    assert child._tenant_allowed == {'custom_cloud', 'bedrock'}
    assert child._tenant_managed == {'bedrock'}


def test_managed_operator_key_does_not_reach_a_tenant_connection(managed_host, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'custom_cloud,antseed')
    managed_host.set_env('CUSTOM_CLOUD_SECRET', 'operator-test-key')
    buyer = {'antseed': {'gateway_url': 'https://buyer.tenant.test', 'token': 'tenant-token'}}
    child = managed_host.for_tenant(7, {}, ['custom_cloud', 'antseed'], buyer, project_id=4, environment_id=9)
    assert child._tenant_managed == {'custom_cloud'}
    provider = child.catalog()['providers']['antseed']
    assert child._env[provider['auth']['env']] == 'tenant-token'


@pytest.mark.parametrize('own', [
    {'env': {'CUSTOM_CLOUD_SECRET': 'tenant-test-key'}},
    {'connections': {'bedrock': {'access_key_id': 'id', 'secret_access_key': 'secret', 'region': 'us-east-1'}}},
])
def test_unavailable_managed_provider_leaves_tenant_credentials_usable(scope_client, monkeypatch, own):
    client, headers, _, payload = scope_client
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', '')
    _install(monkeypatch, [_FakeResp(200, {**payload, **own, 'managed_providers': ['antseed']})])
    response = client.get('/x/saas/connections', headers=headers)
    assert response.status_code == 200, response.text
    connected = {row['id'] for row in response.json()['connections'] if row['connected']}
    assert connected == ({'custom_cloud'} if 'env' in own else {'bedrock'})


@pytest.mark.parametrize('failure, expected_status', [
    (_FakeResp(403, {'error': 'Providers unavailable without credits.'}), 402),
    (_FakeResp(500, {}), 503),
    (_FakeResp(503, {}), 503),
    (httpx.ConnectError('down'), 503),
])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('scoped', [False, True])
def test_own_keys_only_distinguishes_withheld_credentials_from_outages(
        managed_host, scope_client, monkeypatch, failure, expected_status, stream, scoped):
    client, scope_headers, tenant_headers, _ = scope_client
    headers = scope_headers if scoped else tenant_headers
    calls = []

    async def provider(request):
        calls.append(request['provider_id'])
        return {'ok': True, 'latency_ms': 1, 'response': {'text': 'done', 'tokens_in': 1, 'tokens_out': 1}}

    managed_host.set_async_call_hook(provider)
    # A pod that is going away is asked once more; any other answer is final.
    tries = 2 if isinstance(failure, Exception) or failure.status_code in (502, 503, 504) else 1
    fake = _install(monkeypatch, [failure] * tries)
    response = client.post(cp.OWN_KEYS_PREFIX + '/v1/chat/completions', headers=headers, json={
        'model': 'route:own', 'stream': stream, 'messages': [{'role': 'user', 'content': 'Hi'}]})
    assert response.status_code == expected_status, response.text
    if expected_status == 402:
        assert response.headers[cp.OWN_KEYS_UNAVAILABLE_HEADER] == '1'
        assert response.json()['error']['code'] == 'own_keys_unavailable'
    else:
        assert cp.OWN_KEYS_UNAVAILABLE_HEADER not in response.headers
        assert response.json()['error']['message'] == 'Scoped credentials unavailable'
        assert response.json()['error']['code'] == 'scoped_credentials_unavailable'
    assert len(fake.calls) == tries and calls == []


def test_unavailable_managed_provider_is_rejected_without_usable_tenant_credentials(managed_host, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', '')
    with pytest.raises(ManagedProviderUnavailable):
        managed_host.for_tenant(7, {}, ['antseed'], {'bedrock': {}}, project_id=4, environment_id=9)


def test_tenant_key_is_never_mixed_with_an_operator_local_provider(managed_host, monkeypatch):
    monkeypatch.setenv('SAAS_SHARED_PROVIDERS', 'local_cloud,bedrock')
    managed_host.set_env('CUSTOM_CLOUD_SECRET', 'operator-test-key')
    catalog = managed_host.catalog()
    catalog['providers']['local_cloud'] = {**catalog['providers']['custom_cloud'],
                                           'base_url': 'http://127.0.0.1:9/v1'}
    env, allowed, managed = managed_host.tenant_provider_config(
        catalog, 7, {'CUSTOM_CLOUD_SECRET': 'tenant-test-key'}, ['local_cloud', 'bedrock'],
        project_id=4, environment_id=9)
    assert env['CUSTOM_CLOUD_SECRET'] == 'tenant-test-key'
    assert allowed == {'custom_cloud', 'bedrock'}
    assert managed == {'bedrock'}


def test_tenant_hosts_gate_on_the_base_hosts_current_credits(managed_host):
    # Tenant hosts are rebuilt per request from the base host's live state, so
    # one credits refresh on the base host reaches every managed tenant.
    managed_host.update_metrics('__credits', 'antseed', {'free_credits_remaining_usd': 0.9})
    assert {r['provider'] for r in choices(managed_host.for_tenant(7, {}, ['antseed', 'bedrock']))} == {'bedrock'}
    managed_host.update_metrics('__credits', 'antseed', {'free_credits_remaining_usd': 6.89})
    assert {r['provider'] for r in choices(managed_host.for_tenant(7, {}, ['antseed', 'bedrock']))} == {'antseed', 'bedrock'}


def test_the_log_says_why_a_tenant_got_no_credentials():
    """The answer to the client carries no detail, and no provider is tried, so
    the log line is the only record of the cause."""
    import httpx
    import saas_routes
    from llm_router_host import ManagedProviderUnavailable

    def unavailable(cause):
        try:
            raise cp.RouteUnavailable('Scoped credentials unavailable.') from cause
        except cp.RouteUnavailable as exc:
            return saas_routes._unavailable_reason(exc)

    request = httpx.Request('GET', 'https://cp.test/internal/tenants/3/provider-env')
    answered = httpx.HTTPStatusError('bad gateway', request=request, response=httpx.Response(502, request=request))
    assert unavailable(answered) == 'control plane answered 502'
    assert unavailable(httpx.ConnectError('refused')) == 'control plane: ConnectError'
    assert unavailable(ValueError('invalid connection scope')) == 'control plane: ValueError'
    assert saas_routes._unavailable_reason(ManagedProviderUnavailable('x')) == 'managed provider grant'
