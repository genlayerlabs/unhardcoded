# Automatic policy catalog

`auto_policies.py` owns `auto/v1`: twelve workload policies and three
difficulty tiers, with their descriptions and examples. They compile to ordinary sigma-pol/v2 terms and are admitted and
identified by the existing Lua engine. They do not make network calls.

The initial catalog covers general assistance, conversation, classification,
structured extraction, translation, summarization, long documents, coding,
coding agents, reasoning, creative writing and vision. The tiers `simple`,
`normal` and `frontier` say how hard a task is and not what kind it is: they
weigh benchmark intelligence against cost at 0.1, 0.5 and 0.9, and are for a
task that fits no workload. A tier and a workload can both describe one task
(`frontier` and `reasoning`), so a route that publishes both leaves that
choice to the decision model. Different quality/cost
weights and capability requirements express execution preferences, not claims
of measured task quality. Benchmark intelligence is a model observation; it is
not a guarantee that a model solves a particular task.

Every compiled policy retains request requirements, disabled-provider exclusion,
reliability and token-price limits. Unknown prices fail closed. Open breakers
remain last-resort fallbacks. Optional exact model restrictions are hard filters;
otherwise new live candidates may qualify without changing the policy bytes.
Timeout/refusal/stream failure behavior uses the existing sequence algebra.

Set `constraints.provider_order` to an array of up to 16 distinct provider IDs
to try listed providers in order within each breaker-state group. Hard model,
price and capability filters still apply. Existing score order breaks ties
within a provider and ranks unlisted providers after listed ones. Unknown
provider IDs have no effect until an eligible candidate uses that ID.
Preview returns the general policy's order in `ranked`. A route test returns
the selected policy's order in `x_router.decision_trace.ranked`, subject to the
standard trace limit, and records actual attempts in `decision_path`.
Omitting the list or passing an empty list preserves contract version 1 and its
policy identities. A nonempty list publishes contract version 2, which older
routers reject as an unsupported automatic contract.

Set `constraints.greybox_mode` to `defensive` or `stochastic` to greybox every
policy of the route. Both normalize the prompt text (`NFKC`, `RmZeroWidth`,
`NormalizeWS`). `defensive` also jitters the temperature by 0.2 and keeps the
selection deterministic. `stochastic` samples the model by its rank in the
score: with the temperature of 1.0 used here, the best eligible model is
attempted first half of the time, the second a quarter, and so on, inside each
breaker-state and provider group. `chain` is an ordered list of models, which
an automatic route does not have, and is rejected. The mode is part of the
limits, so the engine compiles it and each policy has another identity: a
control plane cannot add it to a published bundle afterwards. Omitting it or
passing `none` preserves the policy identities. Older routers reject the
setting as an unknown routing limit.

Published contracts must store the normalized terms, engine identities, catalog
version and descriptions together. Existing revisions must never resolve a
policy by an unversioned mutable name. General is a mandatory fallback; if it
has no eligible candidate at execution time the request fails, never widens.

Token-price ceilings and the output-token cap are not a monthly spending quota.
The output-token cap lives in the frozen host constraints, not the policy term:
the host clamps the caller's limit before execution so a lower caller limit is
preserved. A constant Lua set_param would replace that lower limit. The bundle's
engine_version identifies the IR format; its fingerprint is a diagnostic cache
key, while policy_id is the canonical SHA-256 identity.
Accounting, admission controls and request requirements remain host concerns.
No production behavior changes merely by importing this catalog.

## Cloud runtime

`AUTOMATIC_ROUTING_ENABLED=1` enables automatic contract compilation and decision
calls on the dedicated Cloud data plane. It defaults off. Legacy non-tenant
requests never acquire automatic context. Cloud additionally supplies its live
environment mode on each route resolution. Off and unsampled requests use the
frozen general fallback without contacting Jev; shadow pays for a decision but
keeps that same fallback execution. Active selects only a currently eligible
published policy. Sampling hashes the tenant/environment, configuration and
session (or a fresh request identifier); it never uses process-randomized hashes.

Both API surfaces resolve `model="auto"` (or an omitted model) through the actual
key's default route. Explicit route aliases still undergo the same binding
check. The ingress overwrites internal automatic metadata, policies and timeout
overrides before forwarding. Selection runs inside the request-local tenant
host, after ingress rate/budget/capacity admission, with credentials fetched for
that environment. An assigned OpenRouter key is required; operator keys are
never a fallback.

The frozen terms a route publishes are admitted and ranked against the actual request
before sending any choices. All variants are recompiled from their fixed
catalog version and constraints to reject altered terms or descriptions. The
selected policy is rechecked immediately before execution. Every attempt keeps
the price/capability constraints and output-token cap, including fallbacks.
The existing total request deadline contains the decision deadline; cancellation
does not start a fallback chain in the background.

The decision sees only the saved use case, up to 8 KB of the latest user text,
and whether tools are requested. No system prompt, tool output, credentials,
image URL or previous conversation is projected. This is an explicit content
sharing choice, not a claim to detect all PII inside text supplied by a user.

Decision and inference cost are shown separately in x_router and summed only
when both are known. Missing usage is unknown, never a fabricated zero. The
bounded activity summary retains the actual executed policy and proposed
selection, latency, uncertainty and fallback reason, not task content. Existing
best-effort ledger admission remains unchanged; this release does not add hard
monthly budget reservations or claim measured savings without a baseline.
