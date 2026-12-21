# Providers

Operational notes for the provider catalog in `../config.live.lua`. The router
itself is auth-agnostic: each provider declares how it authenticates and the
**host** resolves it (see `_resolve_auth_headers` in
`hosts/python/llm_router_host.py`). Three auth kinds:

| `auth`                                   | Header sent                | Used by              |
|------------------------------------------|----------------------------|----------------------|
| `auth_env = "X"` (or `{kind="bearer"}`)  | `Authorization: Bearer $X` | heurist, io_net, openrouter |
| `{ kind = "none" }`                      | *(none)*                   | antseed              |
| `{ kind = "oauth", provider = "codex" }` | `Authorization: Bearer <refreshed token>` | openai (codex) |

For a local HTTP relay, see [provider forwarding](PROVIDER-FORWARDING.md).

## Bearer providers (heurist, io.net, openrouter)

Standard OpenAI-compatible gateways. Put the key in the shim's process
environment under the provider's `auth_env` name. Clients hitting the shim do
**not** carry these keys.

## AntSeed (local node, no auth)

> ⚠️ **Spends real money on-chain.** The AntSeed provider pays peers in **real
> USDC on Base mainnet** from a funded hot wallet you control. It is **opt-in**:
> it ships behind the `antseed` Compose profile (off by default) and the wallet
> control server self-disables unless you set `ANTSEED_CONTROL_TOKEN`. Treat
> `ANTSEED_IDENTITY_HEX` as a private key — never commit it. Only enable this if
> you understand you are funding and spending a live mainnet wallet.

AntSeed is a decentralized meta-router: a local node speaks OpenAI Chat
Completions with **no Authorization header**, reachable on the container
network at `http://antseed:8378/v1` (the daemon binds `127.0.0.1:8377`; socat
exposes it — see `antseed/entrypoint.sh`).

**Quality is per-model, not per-provider.** AntSeed serves the same model
families as everyone else (`minimax-m2.7`, `claude-*`, `qwen3-235b-a22b`, …),
so each offer inherits that family's OpenRouter benchmark from `model_meta.lua`
exactly like an OpenRouter offer of the same family. AntSeed is therefore a
`marketplace` tier that **competes head-to-head on benchmark + price** (and,
being cheaper, often wins) — *not* a quality-blind fallback. The router learns latency, reliability and
model consistency from its own calls. Uncurated services remain visible
under their raw wire names.

The host pins the policy-selected peer per request via `x-antseed-pin-peer`
(the browse-mode buyer disables auto-selection), keeping peer choice inside
Σ_pol rather than an opaque buyer-side router.

### Seller model verification

The AntSeed rows in `/x/market` expose `model_verification` by buyer provider.
The router uses up to 64 attempts per seller and family in the last 24 hours.
Two mismatches exclude that route (trust 0), as does a published `DIFF` (see
Published verdicts below). Two matches without mismatches
earn trust 1. Other routes remain unexplored (null) and carry twice the
ranking risk of a matching seller. Evidence expires with the window.

A conflicting response model ID counts as a mismatch. Echoing the advertised
name earns no trust. For GPT-4o, GPT-4.1, GPT-5 and GPT-6 families we assume
the o200k_base tokenizer. For plain completions up to 4096 characters and at
least 64 local tokens, a reported count within 3% (minimum tolerance two
tokens) counts as a match. A difference over 15% counts as a mismatch.
Tool and reasoning responses skip this count check.

This passive check costs zero per UTC day. It makes no extra calls and
stores only a nullable verdict alongside existing route observations.
Shared tokenizers and fabricated metadata can hide substitutions. Different
tokenizers or deployment aliases can cause false mismatches.

The router image includes the tokenizer cache. For a local Python install,
prepare it once before starting the router in the same environment.

```sh
export TIKTOKEN_CACHE_DIR="$HOME/.cache/tiktoken"
python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"
```

Without a prewarmed cache the router only checks response model IDs.

### Published verdicts

AntSeed's auditors fingerprint sellers and publish, on Base, whether a seller
serves the model it advertises. The router reads these results and uses them
together with the passive check above. A verdict covers one seller and one
advertised service name, and counts only while it is live: the contract's current
epoch is below the verdict's valid-until epoch.

| Published verdict | Effect |
| -- | -- |
| `DIFF` | The seller is excluded for the model family (trust 0), even if its offer is free or our own check saw matches |
| `SAME` | The seller is trusted for that service (trust 1), unless our own check has 2 or more mismatches: those still exclude it |
| `UNDETERMINED`, expired or none | No effect. The passive check decides |

`SAME` applies only to the exact name the seller advertises. A `DIFF` on any name
that the router binds to a family excludes the seller for that family, so a seller
that lists one model as `claude-opus-5.5` and `claude-opus-5-5` is out under both.
The seller's other families are not affected. Models that AntSeed does not audit
keep the passive check only.

### Requiring verified sellers

A policy can use only the sellers with a published `SAME` through the boolean field
`model_verified`. This keeps the other providers and allows only verified AntSeed sellers:

```json
["or", ["not", ["provider_eq", "antseed"]], ["is", "model_verified"]]
```

`model_verified` is true only when the offered service name has a live published `SAME`
(under the expiry and 24 hour rules above) and our own check has fewer than 2 mismatches.
Our own matches never make it true; an `UNDETERMINED` or expired verdict, no verdict, a
read older than 24 hours, and every offer of another provider make it false. It is each
policy's choice: a policy that does not use the field is not filtered by it.

The shortlist keeps the best `antseed.offers_top_n` sellers of each family as before and
adds the best `antseed.offers_top_n` sellers that have a verified name, ranked by the same
formula, so a strict policy can reach a verified seller behind cheaper unverified ones. A
seller in both groups counts once, so a family has at most twice `offers_top_n` offers, and
a seller is offered once per family: under its verified name when it has one, even if
another of its names is cheaper. Policies without the field see the added sellers as extra
candidates.

The router caches offers for about a minute, so each offer also carries the end of its
verdict's 24 hours: `model_verified` turns false at that time even from a cached offer, and every
successful refresh of the source (its poll interval) drops the cached offers. Ordinary policies keep the
seller either way. Each seller of a family is scored once per rebuild of its offers, whatever
the size of the two groups.

Because AntSeed publishes verdicts only for the models its auditors cover, a strict policy
turns AntSeed off for any other model, such as `gpt-6.1-sol`: none of its sellers is
verified. With no other provider for that model the call fails with the usual "no
candidates" error.

The sidecar reads the verdicts once an hour (`ANTSEED_VERDICT_INTERVAL`, seconds)
in `antseed/write-verdicts.js`, never on the request path, and keeps one row per seller
and service name in `seller_verdicts`: `SAME`, `DIFF`, `UNDETERMINED` or `NONE`
(nothing live), each with the time it was read. It takes the RPC URL from the AntSeed
config, as `write-channels.js` does, and refuses a chain other than Base. Reads go
through Multicall3, 100 calls per request with a 10 second timeout, and are bounded per
poll: the `agentStatus` counts of at most 200 sellers (the longest unread first), then at
most 1000 `serviceStatus` calls. Their order is: every name already flagged, also one the
seller no longer advertises (so a `DIFF` cannot be shed by dropping an alias; it is
rechecked until it is cleared or expires, and the service is read to see a change to
`UNDETERMINED`, which the counts do not show), then every service of a seller with a live
`SAME` or `DIFF` count, then the rest. Each group goes never read first and then the longest
unread, and each of the last two always keeps 200 of the calls, so a new `DIFF`, a large
seller and an inconclusive audit are all found over successive polls. Each
service keeps its own read time, so a seller with more services than one poll reads is
covered over successive polls, and sellers with an inconclusive audit only are found the
same way. Errors are logged by class only, never with the URL.

A service read replaces its row, so a cleared or expired verdict becomes `NONE` at the
next read. Every poll also records the latest chain epoch any successful call observed, whatever
became of its individual results, (it never moves
back) and ends every stored verdict that this epoch has expired, whether the poll read
its service or not; the router applies the same epoch to the verdicts it holds. A failed or partial read changes nothing for what it did not finish: the router
keeps using the last good row for at most 24 hours, and after that it has no effect. An
RPC failure never blocks a request or empties the market. Rows not read for 48 hours are
removed.

The router never queries for verdicts while ranking. Each source takes the live rows
(at most 20,000) from the store into memory at start and in its 5 minute refresh, and
checks their age and the epoch again at every use. A refresh that cannot read the
store keeps what the source has, which still stops counting 24 hours after its read. A buyer's snapshot (the gateway's `/snapshot`) carries
the verdicts and their read times, so the same rules apply on that path.

`/x/market` shows `published_verdict` for each AntSeed row: the `verdict` for that exact
name (`SAME`, `DIFF`, `UNDETERMINED` or null), whether the seller is `excluded` for the
family (by a `DIFF` on any name of it, advertised or not), its `valid_until_epoch`, and
`read_at`, the time in milliseconds the verdict shown was read (the seller's last read
when there is none). `UNDETERMINED` changes no
trust. Excluded offers stay listed, with `tradable` false and trust 0.

### Local dev wallet (testing)

For local testing use a **dedicated dev wallet**, never your production key.
`./scripts/gen-dev-wallet.sh` prints a fresh `ANTSEED_IDENTITY_HEX` +
`ANTSEED_CONTROL_TOKEN` to paste into `.env`; bring the sidecar up
(`docker compose --profile antseed up -d`), read the derived address with
`docker compose exec antseed antseed buyer balance --json`, fund it with a little
USDC + ETH (gas) on Base, then **Deposit** into escrow from the dashboard Catalog
(wallet cell). Keep dev and prod wallet secrets separate. See `.env.example`.

> Note: the AntSeed deposits contract **locks** deposited funds — an immediate
> `withdraw` after a `deposit` reverts. Funds are safe in escrow and become
> withdrawable later, or are spent as the buyer routes paid calls.

### Running the node (vendored sidecar)

Built from `Dockerfile.antseed` (pinned `@antseed/cli`, `socat`) and run by
`antseed/entrypoint.sh` under the `antseed` compose profile — **not** a runtime
`npm install`, and **not** `network_mode: service:router` (whose orphaned netns
silently zeroed discovery on every router recreate). The entrypoint runs the
buyer proxy in browse mode, the socat forwarder, and a 300 s loop that validates
each `network browse --json` dump before writing it (the CLI prints a non-JSON
"No peers found" line even with `--json`) into `/market` for `sources/antseed.py`.

```bash
docker compose --profile antseed up -d --build antseed
```

- **Identity + wallet:** the buyer needs a secp256k1 identity and a **funded
  wallet** (USDC + a little ETH for gas on Base mainnet) to pay peers; staking
  is only for *selling*. Set `ANTSEED_IDENTITY_HEX` (compose env) so the funded
  wallet is durable — otherwise the CLI generates an ephemeral key in the
  `antseed-data` volume and losing the volume loses the funded address.
- **Wallet vs deposits:** the dashboard shows `depositsAvailable` — USDC moved
  into the AntSeed **deposits contract (escrow)**, which is what the buyer spends
  — NOT raw wallet USDC. Funding the wallet is not enough; you must `deposit`
  into escrow. (`reserved` is escrow locked in active payment channels — in use,
  not lost; it returns to available as channels settle.) The catalog wallet cell
  also shows the **raw wallet balance** — USDC sitting in the wallet, plus ETH for
  gas — read on-chain from Base, so you can tell at a glance whether you have funds
  to deposit and gas to move them. The RPC defaults to a public Base endpoint;
  override with `ANTSEED_WALLET_RPC_URL`, or set it to `off` to show escrow only.
- **Self-service (no kubectl):** set `ANTSEED_CONTROL_TOKEN` (shared by the
  `router` and `antseed` services) to enable the sidecar wallet control server;
  the catalog then offers **Deposit / Withdraw / Refresh** buttons. Unset → those
  endpoints return 503 and you fund via `antseed buyer deposit <amt>` over
  `kubectl exec`. In k8s the router + antseed share a pod, so set
  `ANTSEED_CONTROL_URL=http://127.0.0.1:8379`; the control port is pod-local
  (no Service/Ingress).
- **Per replica:** if you scale the shim horizontally, each replica needs a
  reachable AntSeed node — a sidecar per replica (own funded identity) or one
  shared instance. Decide this when you add replicas.
- **Funding autonomy (`wallet_keeper.py`) — off by default.** Escrow *ratchets*:
  every channel open reserves ~1 USDC, and a channel that never settles never
  gives it back, so a buyer whose `depositsAvailable` falls below one reserve
  answers 402 `insufficient_deposits` to *every* call until a human deposits or
  reclaims. Two things now cover that:
  - a **tourniquet** in `sources/antseed.py`: below
    `antseed.min_available_usdc` (1.1) the source stops offering AntSeed routes
    at all, rather than spending callers' requests on certain failures. It fails
    OPEN — an unreadable buyer status is a read error, not an empty escrow — and
    it does *not* bound the row's age, deliberately: the belt that does is the
    envelope. A status row older than 15 minutes (the sidecar rewrites it every
    60s) makes `balances()` publish **0** credits, which closes the envelope's
    `credits >= 1.0` clause and takes AntSeed out of ranking anyway.
  - the **wallet keeper**, a loop in the router (the buyer identity + sqlite are
    on an RWO PVC bound to this pod, and the control server is pod-local) that
    reclaims stuck channels and then tops the escrow up. It **reclaims before it
    tops up** — refilling a ratchet you have not unwound just feeds the leak —
    and only force-closes channels when the provider is provably not using them:
    either the offer tourniquet is suppressing every route right now (so there
    *cannot* be traffic), or there was traffic and none of it succeeded for an
    hour. Never when it is merely idle. Reclaim also fires when the escrow has
    been topped up but the reserve dwarfs it, so a deposit cannot lock the
    recovery path out permanently.

  It **ships dark**: `antseed.keeper_enabled` defaults to `0`, and arming it is a
  deliberate operator act (Config tab or `ANTSEED_KEEPER_ENABLED=1`). Its limits
  are the `antseed.topup_*` / `antseed.reclaim_min_usdc` knobs, cross-validated
  on load. It will **never** run `buyer withdraw` (escrow → wallet): that is the
  exfiltration path if `ANTSEED_CONTROL_TOKEN` leaks and stays human-only. Every
  action is written to `wallet_ops` as an INTENT *before* it fires — that table
  is the audit trail, the daily-cap ledger and the `/x/runtime` feed at once.

  Two breakers hard-halt top-ups until an operator clears the flag:

  - two deposits in a row that fail to raise the **escrow** (`depositsAvailable`
    *plus* `depositsReserved` — a deposit immediately reserved by an opening
    channel did arrive, it just moved one column right); and
  - three in a row that could not be *completed*. A deposit whose HTTP call
    timed out, reset, or came back `502`/`504` is recorded `unknown` and
    **counts against the daily cap and the cooldown** — it may have put a
    transaction on Base mainnet. A response that proves **no transaction could
    have been broadcast** is recorded `failed`: it consumes no cap and no
    cooldown, but it is **not free** — it still counts toward this breaker and
    still backs the retry interval off exponentially, or a misconfigured
    endpoint would be retried every 60s forever.

    That proof is the sidecar's to give, never the keeper's: the keeper only
    ever sees `(stderr || stdout)[:600]` of the run, one stream and truncated,
    while the buyer CLI prints its transaction hash on the other one. So
    `attempted: false` comes either from a request that never reached the CLI (a
    `400` from the amount validator, a `401` after a token rotation, a `429`
    from the sidecar's queue gate) or from `antseed/broadcast.js` recognising a
    CLI failure as provably pre-RPC — a process that never spawned, a module
    graph that would not load.

    It is a **narrow** set on purpose. `@antseed/cli` discards the transaction
    hash when a deposit fails *after* broadcasting, so a receipt poll that 403s
    is byte-identical to a 403 before signing; every failure from the moment the
    CLI's on-chain step starts therefore stays `unknown`. Deciding otherwise
    would move real USDC with the ledger recording nothing. Resolving that class
    needs evidence from outside the CLI's stdio (the wallet nonce around the
    run, or the escrow delta a status cycle later) and is not implemented.

    Because every `unknown` consumes the cap, three strikes are not always
    reachable — at the shipped knobs (cap 10, amount 5) only two deposits fit in
    a 24h window. So the breaker also halts on **two** strikes once the cap can
    no longer admit another attempt: at that point the keeper is not done
    spending for the day, it is wedged, and the halt costs nothing it could
    still have done.

  Both halts are cleared by an operator via `POST /x/wallet/clear-halt`
  (`{"kind": "topup"}` or `{"kind": "reclaim"}`); `GET /x/wallet/halts` shows
  what is set and why. Nothing self-clears — a breaker that re-arms itself is
  not a breaker — but a breaker with no reset is a trap, so there is a way back.

  Reclaim has its own cooldown (one challenge window) and its own breaker, and
  names the exact channels the sidecar may act on, so the per-cycle transaction
  cap and the dust filter bind on-chain rather than only in the log line. The
  sidecar echoes back what it acted on and the keeper **verifies** it: router
  and sidecar are separate images, and one that predates the channel-id list
  would silently act on every eligible channel, so a mismatch halts reclaim. A
  top-up halt does **not** stop reclaim: it means "stop putting money in", and
  reclaim moves money the other way.

  Dashboard-initiated deposits and withdrawals are ledgered too, under
  `topup_manual` / `withdraw_manual` — same wallet, same CLI, same need for an
  audit trail — but they do not consume the keeper's daily cap: two actors, two
  budgets, one wallet.

  > **`ANTSEED_WALLET_RPC_URL=off` disables top-ups.** The hot-wallet floor is
  > checked against a public Base RPC read, and an *absent* read vetoes just as a
  > low one does — otherwise taking the endpoint down removes the floor. With the
  > read off there is no floor to check, so every top-up is declined and reported
  > as `wallet_unreadable` on `/x/runtime`. Reclaim is unaffected.

The `model` field we send is the offer's wire id (the peer's service name),
forwarded verbatim; AntSeed translates protocols and serves it.

### Guided marketplace routing

Guided route intents can set `peer_signals` for up to four marketplace
providers and `provider_priority` for up to four distinct provider IDs.

```json
{
  "targets": ["antseed|qwen3-235b-a22b", "openrouter|qwen3-235b-a22b"],
  "provider_priority": ["antseed"],
  "peer_signals": {
    "antseed": {
      "thresholds": {"reputation_score": 70, "seller_stake_ants": 1000},
      "weights": {"success_rate": 0.6, "price_out": 0.4}
    }
  }
}
```

| Signal | Threshold | Range |
| --- | --- | --- |
| `reputation_score` | Minimum | 0–100 |
| `success_rate` | Minimum | 0–1 |
| `latency_ms` | Maximum | 0–120,000 ms |
| `price_in`, `price_out` | Maximum | 0–1,000 USD per million tokens, using effective ranking prices |
| `seller_stake_ants` | Minimum | 0–1,000,000 ANTS in the seller pool |

Each weight is between 0 and 1. The router scales each signal to the range
0–1 using the bounds above, caps it at those bounds, and adds the weighted
contribution to the goal score. Lower latency and prices contribute higher
scores. An unknown value contributes zero and fails any threshold for that
signal. Provider priority applies before within-provider ordering, with
unlisted providers still eligible for fallback. Explicit targets still
restrict which models can run. Ranking uses offers admitted by the source’s
existing health, funding, and per-model seller limits.

Preview includes the peer ID, score, and the six signal values for the
first 20 ranked peer offers. Missing values are returned as `null`.
Seller stake comes from the buyer's verified on-chain pool reading and
expires with the marketplace freshness window. The same compiled terms
apply to the route and any authorized per-task preferences.

### Private daily buyer spend

Enable the sidecar's read-only listener with `ANTSEED_SPEND_TOKEN` (a dedicated
secret of at least 32 characters), `ANTSEED_SPEND_BUYER` (the public wallet
address), and `ANTSEED_SPEND_RPC_URL` (a trusted RPC with finalized block
headers and historical logs). The listener defaults to `127.0.0.1:8381` and
Compose makes it reachable on its internal network. For a remote monitoring
client, expose only this port on the private network with transport encryption.
The client sends its token in `X-Antseed-Spend-Token`. The default source is
the AntSeed Channels contract on Base mainnet. Set `ANTSEED_SPEND_CHAIN_ID`
and `ANTSEED_SPEND_CHANNELS` for a compatible deployment on another chain.

Request `GET /daily-spend?date=YYYY-MM-DD` for one UTC day up to and including
today. The feed sums each finalized `ChannelSettled` event's incremental
charge, including its protocol fee, using the settlement block's timestamp.
If an earlier authorization is settled after midnight, its charge belongs
to the later settlement day. When a block finalizes late, rereading its
settlement date includes the event on that date.

The response identifies the buyer, chain, contract, and date.
`spend_micro_usdc` is an exact base-10 integer string.
`finalized_through` is the RPC's finalized block timestamp and `observed_at`
is when the feed returned the snapshot. `complete` becomes true once the
finalized head reaches the next UTC midnight and all log reads succeed.
Completeness applies to finalized settlements on the configured contract for
the configured buyer. An RPC failure returns HTTP 502. The listener serves
one scan at a time and returns HTTP 429 for overlapping reads.

## OpenAI via ChatGPT subscription (Codex proxy)

See [`docs/OPENAI-CODEX.md`](./OPENAI-CODEX.md). **Unofficial and ToS-risky** —
the Apps SDK OAuth does not grant inference on a subscription; only the Codex
login + local proxy path works, and OpenAI may close it (as Anthropic and Google
closed their equivalents in 2026). Use a normal OpenAI API key
(`auth_env = "OPENAI_API_KEY"`, `api_kind = "openai_compatible"`) if you want a
supported path instead.

## Check a tenant connection

Send a POST to `/internal/tenants/{tenant_id}/provider-connections/{provider_id}/check`
with `x-internal-secret`. Use the exact catalog provider ID, so two entries
sharing a key can be checked at their respective destinations. For a scoped
connection, pass both `project_id` and `environment_id` as query parameters.
The router loads the current credentials for that scope and honors its runtime
relay snapshot. The request takes no body.

A probe returns `working`, `reason`, `message`, `model_count` and `elapsed_ms`.
Reasons are `ok`, `bad_credential`, `expired`, `unreachable`, `unfunded`,
`rate_limited` and `unknown`. The message is a recognized, trimmed upstream
message or a fixed explanation. Arbitrary upstream text can contain credential
fragments and is discarded.

For HTTP providers, the count covers the first model-list response. AWS counts
the returned foundation-model catalog. An HTTP provider without a list can
receive a one-token generation request on a catalog model. The count is null
when no list was obtained.

AntSeed also returns `buyer_reachable` (the gateway provided a fresh buyer
status) and `funding_ready` (available escrow meets
`antseed.min_available_usdc`, or null when escrow cannot be verified). For
a fresh buyer, `model_count` counts distinct services with eligible offers
even when escrow is below the threshold. All three checks must pass for
`working` to be true.
The check is limited to tenant-owned credentials.

Credential lookup and probing share a four-second deadline. Across replicas,
each tenant can start one check every 12 seconds. A router-imposed limit returns
HTTP 429 with `Retry-After`. A provider-imposed limit returns HTTP 200 with
`reason: rate_limited`. Temporary router overload or a rate-store failure
returns HTTP 503. These checks do not contribute to traffic circuit breakers.

### Checking a saved connection

A control plane can send an authenticated
`POST /internal/tenants/{tenant_id}/provider-connections/{provider_id}/check?connection_ref={ref}`
to test one saved connection before assigning it to a project environment.
The reference is a non-secret, case-sensitive identifier of 1–128 ASCII letters,
digits, underscores or hyphens. It cannot be repeated or combined with
`project_id` or `environment_id`. Without a reference, the existing tenant-wide
and project/environment checks apply.

For a reference check the router sends a fresh authenticated
`POST /internal/tenants/{tenant_id}/provider-connections/probe-credentials`
to the configured control plane with JSON fields `provider_id` (the catalog ID)
and `connection_ref`. The control plane must resolve the reference within the
requested tenant and verify compatibility with the catalog provider, regardless
of assignment. A successful JSON response echoes the integer `tenant_id`, the
`provider_id` and the `connection_ref`, and supplies `env` and optional
`connections` in the same format as the provider-env contract. For a structured
connection, send an empty `env` and the selected entry in `connections`.

The router uses only the selected provider's credential field or structured
connection and applies its existing provider destination and transport rules.
A failed lookup or mismatched response ends the probe without a fallback.
This credential lookup is only used by the internal check.
