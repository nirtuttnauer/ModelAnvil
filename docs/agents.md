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
