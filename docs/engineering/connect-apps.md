# Connect apps

**Settings → Connect apps** gives the base URL, a one-time project-scoped API key and ready-to-paste settings for curl, the OpenAI Python SDK, Continue, Aider, OpenCode and Open WebUI.

- Base URL: `<origin>/api/v1/inference`. Clients call `/chat/completions` and `/models` under it.
- Who can reach that address depends on where ModelAnvil runs, and the page of a live model says which of these applies:
  - **Desktop app, or a server opened at `localhost`:** `http://127.0.0.1:<port>`. It answers only programs on the same computer,
    and only while ModelAnvil is open; quitting the app or letting the computer sleep stops it. The app keeps its port between
    starts, unless another program has taken it: then it picks a new one, and the current address is on this page.
  - **Self-hosted server:** the server's own address. It answers every computer that can reach the server, as long as the server runs.
- "Create a key for this project" makes an engineer-role key restricted to the active project (`POST /api/v1/api-keys/`). The secret is shown once; administrators revoke keys through the API.
- `modelanvil/runners/openai_compat.py` accepts the fields these apps send when their value cannot change the answer: `n: 1`, `top_p: 1`, zero penalties, `logprobs: false`, empty `stop`, `response_format: {"type": "text"}`, `user`/`metadata`/`store` (dropped), `max_completion_tokens` (alias), `developer` role (as `system`), `name` on messages (dropped) and text-only content parts (joined). Other values are refused with a 400 that names the field.
- `max_tokens` above 256 is lowered to 256. Every adjustment is listed in the `X-ModelAnvil-Compatibility` response header.
- Not covered: Codex CLI (it now requires the Responses API), image content parts (use vision chat), and tool calling outside the native tool model.
