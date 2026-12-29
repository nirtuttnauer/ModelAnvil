# End-to-end browser tests

The Playwright suite in `web/e2e/` drives the built web app against a real API. It covers the journeys a new user takes: sign-up and sign-in, Data upload and publishing, local model import, Playground chat (including a blind side-by-side comparison), tool-call approvals, the guided fine-tune, evaluation suites and settings. `visual.spec.ts` keeps screenshots of the main screens so design changes are deliberate.

## What runs

`web/playwright.config.ts` starts two servers:

- `scripts/e2e_server.py` creates a fresh state directory with its own SQLite database and artifact root, runs `migrate` and `bootstrap_dev`, and starts `runserver` on port 8765. It also starts a fake OpenAI-compatible provider on port 8766 and installs it for the bootstrap project as two external models ("E2E echo provider" and "E2E second provider"). Replies are deterministic (`Echo: <prompt>` and `Second: <prompt>`), so no model weights or network are needed. A second workspace, opened with `BUILDS_KEY`, uses the same provider as the teacher of model builds: it writes made-up support tickets, and a build runner carries builds up to training.
- `vite build` then `vite preview` on port 4173, proxying `/api` to the API.

GPU training needs torch and an accelerator, which CI does not have. `stubManagedTraining()` in `e2e/fixtures.ts` intercepts the guided fine-tune's compute check and model setup in the browser. File inspection, column mapping and validation still go through the real API. The token-limit preview needs the pinned SmolLM2 tokenizer, so the fine-tune spec stubs that response too.

Tool runs need the pinned Qwen3 CPU tool model and a worker, so `tool-approvals.spec.ts` stubs the tool-run API in the browser with a small state machine that pauses before each call, like the worker does. The backend side is covered by `modelanvil/runners/test_tool_approvals.py`.

`accessibility.spec.ts` runs axe-core (WCAG 2.2 AA rules) on the main pages in both themes, on sign-in, and on Hebrew pages, and checks keyboard behaviour: focus stays in the chat composer while a reply streams, the reply is announced, `?` opens the shortcuts dialog, and the phone navigation keeps Tab inside the rail. axe-core is pinned in `web/package.json`. See [accessibility.md](accessibility.md).

Tests that need an empty workspace sign up a new account. Chat uses the bootstrap workspace, because the fake providers are installed there.

`scripts/e2e_server.py --newcomer` adds a practice account with one live and one unclear model, for watching a person use the app. See [newcomer sessions](../product/newcomer-sessions.md).

## Run locally

```sh
make setup            # or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install gguf==0.19.0
cd web && npm ci
npx playwright install chromium   # once
npm run test:e2e                  # or: make test-e2e
```

Useful flags: `npx playwright test e2e/chat.spec.ts`, `--headed`, `--ui`, `--debug`. Locally the servers are reused between runs; stop them to start from an empty database. To use an already installed Chromium, set `E2E_CHROMIUM_PATH`.

## Visual baselines

Baselines live in `web/e2e/__screenshots__/` and are rendered in the pinned `mcr.microsoft.com/playwright:v1.64.1-noble` container that CI uses, so fonts and rendering match from run to run. Screenshots rendered by a browser outside that container will differ, so don't commit them. `e2e/screenshot.css` hides live readings (the system monitor) while snapshots are taken.

When a screen changes on purpose, either render the baselines in that container from your machine:

```sh
cd web
docker run --rm --network host --init -v "$PWD/node_modules:/app/node_modules:ro" -w /app \
  mcr.microsoft.com/playwright:v1.64.1-noble node node_modules/playwright/cli.js run-server --port 3000 --host 127.0.0.1 &
E2E_WS_ENDPOINT=ws://127.0.0.1:3000/ npx playwright test e2e/visual.spec.ts --update-snapshots=all
```

or let CI render them:

1. Add the `update-snapshots` label to the pull request (or run the **E2E** workflow by hand with **update snapshots** checked).
2. Download the `e2e-snapshots` artifact from that run and copy the images into `web/e2e/__screenshots__/`.
3. Review the image diff in the pull request and commit it, then remove the label.

A screenshot that has no baseline yet is written on the first CI run and uploaded in the same artifact, so new screens can be added the same way.

## CI

`.github/workflows/e2e.yml` runs the suite on every pull request and on pushes to `main`, in under two minutes. On failure it uploads the HTML report and traces as `playwright-report`. Open a trace with `npx playwright show-trace <trace.zip>`.
