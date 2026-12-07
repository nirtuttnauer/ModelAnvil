# Agent access (MCP)

ModelAnvil is a [Model Context Protocol](https://modelcontextprotocol.io) server, so AI agents can drive it: browse and download models, build datasets, train, monitor and cancel runs, evaluate, compare models, export and deploy. Agents sign in with OAuth and only get the permissions a person approves.

## Connect an agent

1. In the app, open **Settings → Connect agents** and copy the server address (`https://<your host>/mcp`).
2. Add it to your agent as an HTTP MCP server. For example: `claude mcp add --transport http modelanvil https://<your host>/mcp`.
3. The first time the agent connects, ModelAnvil opens a sign-in page. Choose a project (or all projects) and the permissions to grant, then **Allow access**.

Connected agents are listed under **Settings → Connect agents**, with what they may do, when they were last used and their recent changes. You can remove permissions or disconnect an agent there; its tokens stop working at once.

Agents without OAuth support can send an API key instead (`Authorization: Bearer mkv_...`). They get every tool the key's role allows.

## Permissions

| Scope | Lets the agent | Role needed |
| --- | --- | --- |
| `modelanvil:read` | See projects, models, datasets, runs, evaluations and deployments | viewer |
| `models:write` | Search the hub, download and import models | engineer |
| `datasets:write` | Upload examples and publish dataset revisions | engineer |
| `training:write` | Start fine-tunes and training runs, cancel them | engineer |
| `evals:write` | Run evaluations and comparisons, chat with models | engineer |
| `deploy:write` | Export models, create release candidates, deploy and roll back endpoints | manager |

A connection's role is the lowest role that covers its scopes, capped by the approver's role, and it follows the approver's membership: if they are demoted or removed, the agent loses access too. Every tool call runs through the same REST API, tenancy, project restriction and role checks as the web app. Calls that change something are written to the audit log against the connection.

## Tools

`list_projects`, `list_models`, `list_chat_models`, `search_model_hub`, `inspect_hub_model`, `list_model_downloads`, `download_model`, `cancel_model_download`, `list_datasets`, `get_dataset_revision`, `upload_dataset`, `get_fine_tune_options`, `list_training_runs`, `get_training_run`, `start_fine_tune`, `start_training_run`, `cancel_training_run`, `list_evaluations`, `get_evaluation`, `evaluate_training_run`, `preview_run_comparison`, `compare_run_to_base`, `chat_with_model`, `compare_models`, `try_training_run`, `list_releases`, `list_endpoints`, `export_training_run`, `create_release_candidate`, `deploy_release`, `rollback_endpoint`.

A typical loop: `upload_dataset` → `start_fine_tune` → poll `get_training_run` → `evaluate_training_run` → `get_evaluation` → `compare_run_to_base` → `export_training_run` → `create_release_candidate` → `deploy_release`.

## Protocol details

- Transport: Streamable HTTP at `POST /mcp` with JSON responses. Supports protocol `2026-07-28` (stateless, `server/discover`, request header validation) and the initialize-based `2025-11-25`, `2025-06-18` and `2025-03-26`. No sessions are created. `GET /mcp` returns 405.
- Discovery: `/.well-known/oauth-protected-resource/mcp` (RFC 9728) and `/.well-known/oauth-authorization-server` (RFC 8414). A `401` from `/mcp` carries `WWW-Authenticate: Bearer resource_metadata=...`; a missing scope returns `403` with `error="insufficient_scope"`.
- Authorization: authorization code with PKCE (`S256` only), public clients, resource indicators bound to `/mcp` (RFC 8707), `iss` in redirects (RFC 9207). Clients register with a client ID metadata document (an HTTPS URL client ID, fetched from public addresses only) or with dynamic client registration at `/oauth/register`.
- Tokens: access tokens last 1 hour, refresh tokens 30 days and rotate on every use; reusing an old refresh token ends all sessions for that connection. Revoke at `/oauth/revoke`. Only SHA-256 hashes of codes and tokens are stored.

## Operators

- Behind a proxy, set `MODELANVIL_PUBLIC_URL` (for example `https://anvil.example.com`) so the issuer and resource URLs match what agents see.
- Browser-based MCP clients on other origins need `MODELANVIL_MCP_ALLOWED_ORIGINS` (comma separated). Other origins get `403`.
- With `MODELANVIL_OFFLINE=1`, client metadata documents are not fetched; agents can still use dynamic registration.

## MCP servers for chat (the other direction)

ModelAnvil's chat can also use tools from other MCP servers. In **Settings → Connect agents → MCP servers for chat**, a
workspace admin adds a server's Streamable HTTP address:

- **Sign in (OAuth).** ModelAnvil sends an unauthenticated request; a `401` with `WWW-Authenticate: Bearer resource_metadata=…`
  leads to the protected resource metadata (RFC 9728) and the sign-in server's metadata (RFC 8414, or OpenID discovery).
  ModelAnvil identifies itself with its client ID metadata document (`/oauth/mcp-client.json`) when the server supports
  them and this installation has a public https address, otherwise registers itself (RFC 7591), otherwise uses a client
  ID the admin enters under Advanced. The browser goes to the authorization endpoint with PKCE (S256), `state` and
  `resource` (RFC 8707), and returns to `/oauth/mcp-callback`, where `iss` is checked (RFC 9207) and the code exchanged.
  Servers without S256 support are refused.
- **API key or header.** The admin enters a header name and value; the value is sent as typed.
- **No sign-in**, for servers that answer without a credential.

Tokens, header values and PKCE verifiers are sealed with Fernet, keyed from `MODELANVIL_SECRETS_KEY` (falls back to
`SECRET_KEY`; set it so rotating the Django secret doesn't sign everyone out). Access tokens are refreshed shortly before
they expire; a failed refresh marks the server **Needs sign-in**. Disconnecting revokes tokens at the sign-in server
(RFC 7009, best effort) and deletes the stored credentials.

Connecting a server enables it in the project's Privacy settings. Read-only tools (`readOnlyHint: true`) are chosen at
first; tools that change data are opt-in, at most 8 per server, and a chat that includes them must use **Ask before
each tool call**, so every call is approved first. Changing the tool list or signing in again stops chats pinned to the
old setup; routine refresh does not.

Network rules: https only (plain http only for loopback in DEBUG), public addresses only (the checked address is the one
connected to, in the server and in the tool broker), no redirects, short timeouts and size caps, nothing while offline.
Operators can set `MODELANVIL_MCP_CONNECT_ORIGINS` (comma-separated origins) to allow only listed servers, and
`MODELANVIL_MCP_ALLOW_PRIVATE=1` to allow private addresses. API: `/api/v1/agent-access/servers/`.
