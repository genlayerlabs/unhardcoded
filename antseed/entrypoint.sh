#!/bin/sh
# AntSeed buyer sidecar — vendored CLI, robust market writer, network-reachable
# proxy. Replaces the old inline `npm install + shell loop` in compose.yml.
#
# Why each piece exists (all four were live failure modes):
#   * vendored CLI (Dockerfile)  -> no runtime `npm install` (registry outage
#     killed cold starts; version drift rotted the DHT bootstrap nodes).
#   * socat forwarder            -> the buyer proxy binds 127.0.0.1 only (no
#     --host flag), so on its own Docker network the router can't reach it;
#     socat exposes it on the container network. This lets us DROP
#     `network_mode: service:router`, whose orphaned netns (router recreated,
#     antseed not) silently zeroed discovery on every deploy.
#   * validate-before-write      -> the writers reject the CLI's non-JSON
#     "No peers found" line (exit non-zero) instead of wiping the store row.
#   * --top high                 -> the CLI default is 20; we want the whole
#     peer set.
#
# The market book and buyer status are written to the host store (Postgres)
# by write-market.js / write-status.js — no market.json / status-*.json files.
# $MARKET_DIR is now just container-local scratch for the raw CLI dumps.
set -eu

PORT_PROXY="${ANTSEED_PROXY_PORT:-8377}"      # buyer proxy (binds 127.0.0.1)
PORT_PUBLIC="${ANTSEED_PUBLIC_PORT:-8378}"    # socat, on the container network
MARKET_DIR="${ANTSEED_MARKET_DIR:-/market}"
TOP="${ANTSEED_BROWSE_TOP:-500}"
INTERVAL="${ANTSEED_BROWSE_INTERVAL:-60}"     # browse cadence (s); 60s feeds the
                                              # observed_at sliding window in peer_offers
MAXIN="${ANTSEED_MAX_INPUT:-1000}"            # buyer spend rail; Σ_pol policy is
MAXOUT="${ANTSEED_MAX_OUTPUT:-1000}"          # the real per-call price ceiling
CLI_TIMEOUT="${ANTSEED_CLI_TIMEOUT:-45}"      # hard cap per browse/status CLI call.
                                              # WITHOUT it a single hung `antseed`
                                              # invocation (e.g. a concurrent buyer
                                              # command grabbing the sqlite store)
                                              # blocks the writer loop FOREVER — it
                                              # has no self-restart — so the
                                              # peer_offers / buyer_status rows
                                              # silently freeze and the catalog/wallet go stale.
LIB=/usr/local/lib/antseed

mkdir -p "$MARKET_DIR"

# A CHANGE_ME / non-hex ANTSEED_IDENTITY_HEX (the unset-secret placeholder) would
# make the CLI reject the identity; unset it so the buyer falls back to a
# generated key on the data volume — durable enough for dev, and the prod secret
# is a real 64-hex hot-wallet.
if ! printf '%s' "${ANTSEED_IDENTITY_HEX:-}" | grep -qiE '^[0-9a-f]{64}$'; then
    unset ANTSEED_IDENTITY_HEX
fi

# Buyer proxy in browse mode (no --peer: the host pins per request). A funded
# wallet is needed to transact; discovery/pricing work unfunded.
# bill-hook.mjs records what each seller bills in seller_bills.
node --import "$LIB/bill-hook.mjs" "$(command -v antseed)" buyer start -p "$PORT_PROXY" \
    --max-input-usd-per-million "$MAXIN" \
    --max-output-usd-per-million "$MAXOUT" &
PROXY_PID=$!

# Expose the localhost-only proxy on the container network for the router.
# Every call through it spends the funded wallet, so with ANTSEED_PROXY_TOKEN
# set the network face demands that bearer (public-proxy.js). Unset keeps the
# legacy unauthenticated socat forwarder for routers that do not send it yet —
# then only network policy stands between the pod network and the wallet.
if [ -n "${ANTSEED_PROXY_TOKEN:-}" ]; then
    node "$LIB/public-proxy.js" &
else
    echo "[entrypoint] WARNING: ANTSEED_PROXY_TOKEN unset — :${PORT_PUBLIC} forwards to the funded buyer without auth" >&2
    socat "TCP-LISTEN:${PORT_PUBLIC},fork,reuseaddr" "TCP:127.0.0.1:${PORT_PROXY}" &
fi

# Wallet control server (deposit/withdraw/status from the dashboard, no kubectl).
# Self-disables when ANTSEED_CONTROL_TOKEN is unset. See antseed/control.js.
node "$LIB/control.js" &

# Separate inference + read-only discovery token; no wallet control authority.
node "$LIB/byo-gateway.js" &

# Separate read-only settlement feed. Disabled unless configured.
node "$LIB/buyer-spend.js" &

write_market() {
    raw="$MARKET_DIR/.market.raw.$$"
    timeout -k 5 "$CLI_TIMEOUT" antseed network browse --services --top "$TOP" --json > "$raw" 2>/dev/null || true
    # upsert this browse into the host store's peer_offers (and validate: a
    # non-dump / DB error exits non-zero -> keep the last good window, no write)
    if ! node "$LIB/write-market.js" < "$raw"; then
        # record what we got for debugging; keep the last good window
        cp "$raw" "$MARKET_DIR/market.err" 2>/dev/null || true
    fi
    rm -f "$raw"
}

write_status() {
    raw="$MARKET_DIR/.status.raw.$$"
    timeout -k 5 "$CLI_TIMEOUT" antseed buyer status --json > "$raw" 2>/dev/null || true
    # upsert the buyer status into the host store's buyer_status (validate + DB
    # error -> exit non-zero, keep the last good row)
    node "$LIB/write-status.js" < "$raw" || true
    rm -f "$raw"
}

write_channels() {
    raw="$MARKET_DIR/.channels.raw.$$"
    timeout -k 5 "$CLI_TIMEOUT" antseed buyer channels --limit 1000 --json > "$raw" 2>/dev/null || true
    # the cursor of the reserve reads moves on once per poll and lives between runs
    ANTSEED_CHANNEL_CURSOR="$MARKET_DIR/.channels.cursor" node "$LIB/write-channels.js" < "$raw" || true
    rm -f "$raw"
}

(
    sleep 10   # let the buyer join the DHT before the first browse
    while true; do
        write_market
        write_status
        write_channels
        sleep "$INTERVAL"
    done
) &

# What sellers charge other buyers, once a day. Needs the advertised prices that
# the loop above writes to the store.
[ -z "${DATABASE_URL:-}" ] || (
    sleep 300
    while true; do
        if timeout -k 5 600 node "$LIB/write-history.js"; then sleep 86400; else sleep 3600; fi
    done
) &

# The model verification verdicts that auditors publish on Base, once an hour. Needs
# the agent ids and services that the loop above writes to the store. A failed read
# changes nothing: the router keeps the last good one for at most 24 hours.
[ -z "${DATABASE_URL:-}" ] || (
    sleep 120
    while true; do
        timeout -k 5 120 node "$LIB/write-verdicts.js" || true
        sleep "${ANTSEED_VERDICT_INTERVAL:-3600}"
    done
) &

wait "$PROXY_PID"
