# Named OpenAI-compatible endpoints

The tenant provider environment can supply up to eight named connections in
`connections.openai_compatible`. Each name maps to a base URL including the
API version, a bearer token, and a pricing source. For example, a control
plane can build the following object using its saved credentials.

```python
connections = {
    "openai_compatible": {
        "Primary": {"base_url": "https://api.together.ai/v1",
                    "token": primary_token, "pricing": "together"},
        "Secondary": {"base_url": "https://gateway.example/v1",
                      "token": secondary_token, "pricing": "openrouter",
                      "multiplier": 1.2},
    }
}
```

Use the provider ID returned by `/x/saas/connections` for policy targets and
connection checks. To compute it before discovery, use
`tenant_endpoints.provider_id(tenant_id, name)`. It prefixes `byo_` to the
first 32 hex characters of SHA-256 over the ASCII-escaped compact JSON array
`[integer_tenant_id,name]`. Names are case sensitive. Rotation preserves
policy targets. Renaming creates a new identity. Pass the opaque usage
reference in `connection_refs["provider:" + provider_id]`. A saved connection
probe should return only the named entry for that identity.

The router appends `/models` and `/chat/completions` to the public HTTPS
base URL. An explicit connection check makes one chat request with a
one-token output limit. Ordinary discovery only reads the list. Each replica
caches up to 128 snapshots keyed by scope, provider ID, URL and token digest.
A listing may contain up to 512 rows and 4 MiB. The refresh interval is five
minutes, with a 30-second delay after failure. Model-specific 403 and 404
responses suppress that wire ID across refreshes for the same key. A cold
replica, cache eviction or restart can cause another attempt.

## Rates and usage

- The default `together` reader accepts a top-level array or an OpenAI
  `data` array with `pricing.input` and `pricing.output` in USD per million
  tokens. Register additional readers in `tenant_endpoints.PRICE_SOURCES`.
- `openrouter` scales a unique matching public family rate by a positive
  multiplier (default 1). Matching removes the vendor path, trims whitespace,
  folds case and replaces underscores with hyphens. Versions and suffixes
  must match exactly. An unmatched model requires its own endpoint rates.
- Both rates must be finite and between 0 and 1,000 inclusive. A failed
  refresh retains the last good rates. A rejected listing credential clears
  the offers. Inference uses the original model ID.
- With input and output token counts, `admission_cost_usd` records the cost
  at the admitted rates using the router's cached-token convention.
  A valid numeric `usage.cost`, including zero, takes precedence for
  `cost_usd`. In that case `cost_difference_usd` records reported minus
  calculated cost. Existing shared reservation limits remain operator-owned.
