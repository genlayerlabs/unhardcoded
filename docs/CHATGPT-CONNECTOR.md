# ChatGPT Connector

Lets a person use their own ChatGPT plan in their own routes, without giving anybody their OpenAI tokens.

```text
app → router → relay ⇄ WebSocket ⇄ connector on the person's computer → api.openai.com
```

- **Connector** (`connector/unhardcoded_connector.py`): signs in to ChatGPT, keeps and renews the tokens, sends the requests
- **Relay** (`connector_relay.py`): holds the WebSockets. To the router it looks like OpenAI's API
- **Router** (`chatgpt_plan.py`): builds the request and reads the answer

OpenAI's [terms](https://openai.com/policies/sign-in-with-chatgpt-terms/) apply. In particular, tokens must stay under
the person's control, and one person's plan must never serve another person. A paid or remotely hosted service needs
OpenAI's approval first.

## Using It

1. Create a token on the Providers page
2. Run the command shown there. It needs [uv](https://docs.astral.sh/uv/) and asks for the token, then opens ChatGPT's sign-in
3. Keep it running. While it is off, routes go on to their next model

It reconnects by itself. Every 5 minutes it prints whether it is connected and how many requests it had;
`--stats-minutes N` changes that, and 0 turns it off. It never prints tokens, prompts or answers.

After changing the ChatGPT account, the model list can be up to 5 minutes old.

`logout` ends the ChatGPT session and deletes the tokens; `logout --forget` also allows another account. The tokens are in
`~/.config/unhardcoded-connector`, readable only by you. `UNHARDCODED_CONNECTOR_TOKEN` replaces the saved connector token.

## Running the Relay

```bash
python connector_relay.py --host 0.0.0.0 --port 8080
```

| Variable | Where | Meaning |
| --- | --- | --- |
| `CONTROL_PLANE_URL`, `CONTROL_PLANE_INTERNAL_SECRET` | relay, router | As for the router. The router also signs its calls to the relay with this secret |
| `CHATGPT_RELAY_URL` | router | The relay's private address. Without it, the feature is off |

- Run exactly 1 replica: a WebSocket lives in the process that accepted it. A restart cuts running calls, and connectors
  come back within seconds
- Start it like this, not through `uvicorn`: it sets WebSocket limits that `connector_relay.py` explains
- Publish only `/v1/connector`, with WebSocket upgrades. `/connections/` is for the router
- A proxy in between must allow connections that are silent for 30 s

## Control Plane

`POST /internal/connectors/resolve` with `{"sha256": "<digest of the token>"}` returns `{"connection_id": 5}`, or 404 for a
token that is not valid. The relay asks when a connector connects and then every minute; only a 404 cuts a connector off.

The credentials of a tenant with a connector contain `"connections": {"chatgpt": {"connection_id": 5}}`.

## Protocol

JSON text messages over `/v1/connector`, authorized with `Authorization: Bearer uhc_…`.

| From | Message | Meaning |
| --- | --- | --- |
| relay | `{"id": 1, "op": "models"}` | `GET /v1/models` |
| relay | `{"id": 1, "op": "responses"}` | `POST /v1/responses`; the body follows |
| relay | `{"id": 1, "body": "…"}` | A piece of the body, as JSON text |
| relay | `{"id": 1, "body_end": true}` | The body is complete |
| relay | `{"id": 1, "op": "cancel"}` | Nobody waits for this answer any more |
| connector | `{"id": 1, "status": 200}` | First message of an answer |
| connector | `{"id": 1, "data": "…"}` | A piece of the body |
| connector | `{"id": 1, "end": true}` | The answer is complete |
| connector | `{"id": 1, "error": "…"}` | The answer broke off |

A message can have at most 1 MiB, and an answer 32 MiB. Close codes: 4401, the token is not valid any more; 4409, another connector with the same token took over.
