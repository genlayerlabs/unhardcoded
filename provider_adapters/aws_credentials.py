"""AWS credentials from the request scope, never the operator chain for BYO."""


def client(service, region, env_get, **kwargs):
    import boto3
    if env_get('SAAS_TENANT_SCOPE'):
        key, secret = env_get('AWS_ACCESS_KEY_ID'), env_get('AWS_SECRET_ACCESS_KEY')
        if key and secret:
            from botocore.config import Config
            # Explicit credentials disable profile, container-role and IMDS fallback.
            kwargs.update(aws_access_key_id=key, aws_secret_access_key=secret,
                          aws_session_token=env_get('AWS_SESSION_TOKEN') or None)
            # Sign with these keys: boto3 prefers the operator's AWS_BEARER_TOKEN_BEDROCK
            # over them unless SigV4 is requested.
            signing = Config(signature_version='v4')
            kwargs['config'] = kwargs['config'].merge(signing) if kwargs.get('config') else signing
        elif not env_get('SAAS_MANAGED_AWS'):
            raise ValueError('Workspace AWS credentials are missing')
        # else: the operator shares Bedrock with this scope, and has no tenant keys to use
    return boto3.client(service, region_name=region, **kwargs)
