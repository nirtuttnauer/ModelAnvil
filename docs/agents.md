# Agent access (MCP)

ModelAnvil is a [Model Context Protocol](https://modelcontextprotocol.io) server, so AI agents can drive it: browse and download models, build and mix datasets, train, monitor and cancel runs, read the training verdict, evaluate, compare and chat with models, deploy, and publish to the model hub. Agents sign in with OAuth and only get the permissions a person approves.

The same actions are available from a terminal with the `anvil` command. For step-by-step setup in Claude Code and Claude desktop, see [Use ModelAnvil from Claude](claude.md).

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
| `datasets:write` | Upload examples, mix datasets and publish dataset revisions | engineer |
| `training:write` | Get training advice, start fine-tunes and training runs, cancel them | engineer |
| `evals:write` | Run evaluations and comparisons, chat with models | engineer |
| `deploy:write` | Export models, create release candidates, deploy and roll back, publish to the model hub (publishing also needs admin) | manager |

A connection's role is the lowest role that covers its scopes, capped by the approver's role, and it follows the approver's membership: if they are demoted or removed, the agent loses access too. Every tool call runs through the same REST API, tenancy, project restriction and role checks as the web app. Calls that change something are written to the audit log against the connection.

## Tools

| Step | Tools |
| --- | --- |
| Workspace | `list_projects` |
| Build | `describe_model`, `start_model_build`, `list_model_builds`, `get_model_build`, `change_build_test_case`, `approve_model_build`, `cancel_model_build` |
| Models | `list_models`, `list_chat_models`, `search_model_hub`, `inspect_hub_model`, `list_model_downloads`, `download_model`, `cancel_model_download` |
| Data | `list_datasets`, `get_dataset_revision`, `upload_dataset`, `mix_datasets` |
| Training | `get_fine_tune_options`, `get_training_advice`, `start_fine_tune`, `start_training_run`, `list_training_runs`, `get_training_run`, `get_training_report`, `cancel_training_run` |
| Evaluation | `evaluate_training_run`, `list_evaluations`, `get_evaluation`, `check_regression_gate`, `preview_run_comparison`, `compare_run_to_base`, `compare_models`, `try_training_run`, `chat_with_model` |
| Ship | `deploy_model`, `list_deployments`, `rollback_deployment`, `export_training_run`, `create_release_candidate`, `list_releases`, `list_endpoints`, `deploy_release`, `rollback_endpoint`, `check_hub_publish`, `publish_to_hub` |

The shortest path: `describe_model` turns one sentence into a model spec, `start_model_build` runs the whole build in the background (a teacher-written blind test, then training examples, training, scoring against the base model), and `get_model_build` with `wait_seconds` answers when it finishes or waits for someone to approve the blind test (`approve_model_build`, after passing on any corrections with `change_build_test_case`). The blind test is ready first, about when `test_ready_at` says; training examples are written while it waits, and nothing trains before the approval. An approved test is a fixed version: pass its `test_version.id` from `get_model_build` as `test_version` to `start_model_build` to score another model on the same questions. `describe_model` also returns `comparison`: a row for each requested size, device or speed, marked `met`, `different` or `not_measured`. When a row is `different`, `start_model_build` is refused until the person agrees and the agent passes `accept_differences` with each of those rows as `code:actual`, for example `["device:this_computer"]`. `teachers` lists who may write the examples: `this_computer`, which sends nothing outside, and each connected model the project allows, with its provider, what it receives and whether it may learn from it. The person picks one and the agent passes its id as `teacher_model`; without it the start is refused with the same list. The build never moves to another teacher. `get_model_build` returns `sent`: `state` is `nothing`, `sent` or `not_recorded`, with the calls to each outside model (never their text; `testing` is a test message before the start that holds none of it) and, separately, the published model files. Jobs with `support.level` `preview` (extraction and chat) return both models' answers without a verdict and never deploy. A build deploys under the spec's name only with `deploy: "if_better"`, only when its blind test comes out `better`, and only on a connection granted `deploy:write`. `better` compares it with the base model and says nothing about whether its score is good enough, so use it only when the person asked for that. With `never`, the default here, in the app and in the API, the person sees the score and chooses.

From your own examples, two calls are enough: `upload_dataset` (a CSV takes `message_column` and `answer_column`), then `start_model_build` with a `description` and the returned revision's `id` as `dataset_revision`. ModelAnvil reads the job and the labels from the answers. Real rows are set aside for the blind test before anything else happens, and a teacher model only writes training rows for labels that have too few; it is never shown a row. When every label has enough rows, no teacher is used and `teacher_model` is not needed. The answer's `source` names the exact dataset version and `split` counts every row: trained on, tested on, written by a teacher, or left out and why. When the description names other labels than the file, the start is refused with a `labels:…` key until the person chooses. Pass `test_version` as well to score the new model on an approved test; then no row is set aside, and rows that repeat a test case are left out of training and counted as `repeats_test`.

Step by step: `upload_dataset` → `start_fine_tune` → `get_training_run` with `wait_seconds` → `get_training_report` (verdict and suggested next step) → `evaluate_training_run` → `get_evaluation` → `compare_run_to_base` → `chat_with_model` → `deploy_model` → `publish_to_hub`.

Every comparison has one of four outcomes: `better`, `worse`, `no_clear_difference` or `too_few_cases`. `get_model_build`, `get_evaluation` and `check_regression_gate` return it with the number of cases, wins, losses, the p-value and a reason in plain words. Better or worse needs at least 30 cases answered by both models and a p-value below 0.05. Report the outcome as given: a higher score alone is not a better model.

`get_training_run` and `get_evaluation` take `wait_seconds` (up to 55) and answer as soon as the run finishes, so an agent doesn't have to poll. `get_training_report` explains how the training went, not whether the model is better (`healthy`, `still_improving`, `overfitting`, `stopped_early`, `barely_learned`, `diverged`) and suggests one change for the next run, the same rules the app's **Train again** uses.

The CLI ships a copy of this tool list (`cli/src/modelanvil_cli/tools.json`) so its help works offline. After changing a tool, run `python manage.py export_mcp_tools`; a test fails while the copy is out of date.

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
this installation's own key; [change it](engineering/changing-keys.md) without connecting again). Example secrets published in this
repository are refused; `manage.py replace_example_secret` moves connections that an older setup saved under one. Access tokens are refreshed shortly before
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
