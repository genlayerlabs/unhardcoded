# Named OpenAI-compatible endpoints

The tenant provider environment can supply up to eight named connections in
`connections.openai_compatible`. Each name maps to a base URL including the
API version, a bearer token, and a pricing source. An optional `label`
(printable, up to 100 characters) names the endpoint in listings and route
previews instead of its name; changing it keeps the provider ID. For example,
a control plane can build the following object using its saved credentials.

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

## Discovery and checks

The router appends `/models` and `/chat/completions` to the public HTTPS
base URL. Ordinary discovery only reads the list. An explicit check uses
fresh discovery and the configured pricing source. It sends one chat request
with a one-token output limit to the eligible model with the lowest sum of
input and output rates. If no priced, permitted model remains, the check
reports zero eligible models and skips generation.

The catalog's `connection_errors` reports a group error under
`openai_compatible` if the scope has more than eight named endpoints or
an invalid tenant ID. This disables the group for that scope. A listing
over 512 rows or 4 MiB is rejected in full and the error appears under the
provider ID. A previously good snapshot stays available during this error.

Each replica keeps up to 128 snapshots keyed by scope, provider
ID, URL and token digest. It evicts the least recently used entry first.
Discovery runs on the request path. On a miss,
after five minutes, or after a 30-second failure retry delay, callers for
the same cached identity wait together for a refresh with a 15-second
deadline. They do not receive stale offers while the refresh is running.

Round-robin traffic across more than 128 identities on a replica can evict
each snapshot before reuse, causing a `/models` request on every visit.
OpenRouter pricing also consults the shared reference snapshot, which has
its own refresh interval. If reference prices are unavailable, discovery
reports an OpenRouter error throughout the 30-second retry window, even
on first use. The next request after that window retries discovery. The
shared catalog waits 60 seconds after a failed fetch before contacting
OpenRouter again. A fresh probe reports zero eligible models and skips
generation when it cannot load reference prices.

Model-specific 403 and 404 responses suppress the
wire ID across refreshes for that key. Eviction removes both the rates and
the denial set. A cold replica or restart can also retry a denied model.

## Rates and usage

- Scrape mode (`"pricing": "together"`, the default) accepts a top-level array
  or an OpenAI `data` array with `pricing.input` and `pricing.output` in USD per million
  tokens. Models need no OpenRouter match. Register additional readers in
  `tenant_endpoints.PRICE_SOURCES`.
- DeepInfra mode (`"pricing": "deepinfra"`, base URL
  `https://api.deepinfra.com/v1/openai`) reads chat-tagged rows of the
  OpenAI `data` array. It takes `metadata.pricing.input_tokens` and
  `output_tokens` in USD per million tokens, less the promotional
  `metadata.discount` fraction. The context window comes from
  `metadata.context_length`. Rows without both rates, such as embedding
  and image models, are skipped.
- LiteLLM mode (`"pricing": "litellm"`) is for a self-hosted LiteLLM proxy,
  which has no default URL: the proxy decides which models exist and what
  they cost. Discovery reads `/models` for the aliases the key may call and
  `/model/info` for prices, both appended to the base URL, so include `/v1`.
  Prices are `model_info.input_cost_per_token` and `output_cost_per_token`
  in USD per token, and the context window is `max_input_tokens`. Rows
  whose `mode` is not `chat`, and models with either price unset, have no
  price and are not offered. An alias that fronts several deployments is
  priced only when they all agree. After a successful refresh, an alias that
  lost its price or became ambiguous is dropped. A transient failure of
  either listing keeps the last good rates, but a 401 or 403 from either
  clears the offers, even when the other request failed first. `/model/info` is bounded like
  `/models`: 512 rows and 4 MiB.
- Strict coefficient mode (`"pricing": "openrouter"`) multiplies both public
  OpenRouter rates by `multiplier` (positive, default 1). Matching removes the
  vendor path, trims whitespace, folds case and replaces underscores with
  hyphens. Versions and suffixes must match exactly. Probes and ranking
  require one matching chat family with one distinct valid rate pair.
  Identical reference rows count once. Different reference family spellings
  that normalize to the same name are ambiguous even when rates agree.
  For example, a reference for `model-v1` matches `vendor/Model_V1` but
  excludes `model-v1-turbo`, even if the endpoint publishes rates for it.
  If you previously relied on endpoint rates for unmatched models, choose
  `"pricing": "together"` to use endpoint rates for the entire connection.
  A cold reference outage yields no offers. A successful refresh drops
  models that no longer qualify.
- Both rates must be finite and between 0 and 1,000 inclusive. A failed
  refresh retains the last good rates for the same source and multiplier.
  A rejected listing credential clears the offers. Inference uses the original model ID.
- With input and output token counts, `admission_cost_usd` records the cost
  at the admitted rates using the router's cached-token convention.
  The reported cost is `usage.cost`, or DeepInfra's `usage.estimated_cost`
  when `usage.cost` is absent or null, or else the cost a LiteLLM proxy
  sends in the `x-litellm-response-cost` response header (USD). Without
  that header, the sum of `x-litellm-response-cost-input` and `-output`,
  plus `-cache-read` when sent, is used. Missing, negative or non-finite
  values are ignored. The header total outranks `usage.estimated_cost`.
  A proxy sends no header on a stream, and a stream's headers are never
  read: its cost is the final `usage.cost` only. Streamed requests to a
  named endpoint carry
  `x-litellm-include-cost-in-streaming-usage: true`, which puts the cost in
  the final `usage.cost`. A proxy that reports no cost for a model leaves
  the computed cost. A valid numeric reported cost,
  including zero, takes precedence for `cost_usd`. In that case
  `cost_difference_usd` records reported minus calculated cost. Existing
  shared reservation limits remain operator-owned.
