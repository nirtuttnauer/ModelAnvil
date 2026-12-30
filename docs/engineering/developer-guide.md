# Developer guide

How to run ModelAnvil from source, how it is put together, and which checks to run. To use ModelAnvil rather than change it, start with the [README](../../README.md).

## Local development

Use Python 3.12, Node.js 24 and npm to match CI. `.nvmrc` pins Node 24, so `nvm use` picks it up; Node 22's npm rejects the lockfile. `make setup` checks both versions before installing anything and reports an actionable error if either is wrong. It also finds an existing uv-managed Python 3.12 installation; `.python-version` lets uv and pyenv select the same interpreter automatically. Docker with Compose is optional for the local SQLite setup and required for the multi-service reference and container integration checks. Model execution needs the optional dependencies and hardware described by its runtime guide; installing the control plane does not provision a training worker or download model weights.

From a new checkout:

```sh
git clone https://github.com/nirtuttnauer/ModelAnvil.git
cd ModelAnvil
make setup
```

`make setup` runs these steps, which you can also run by hand:

```sh
make doctor
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements.dev.txt
make migrate
.venv/bin/python manage.py bootstrap_dev
make check
npm --prefix web ci
```

`bootstrap_dev` creates a local tenant, an admin user (`admin@modelanvil.local`, password `admin12345`), an empty project and a development API key for optional API-key connections. The guided browser flow starts with account creation instead. Run bootstrap only against a local development database; its shared defaults are deliberately insecure for public hosting. It does not create datasets, trained models or execution evidence. Use Storybook for populated demo screens.

Start the API in one terminal, from the repository root:

```sh
make run-api
```

In another terminal, also from the repository root:

```sh
make run-web
```

Open [localhost:5173](http://localhost:5173) and create an account, or sign in as the bootstrap admin. Vite proxies `/api` to the local Django server. The unauthenticated health endpoint is available while the API is running:

```sh
curl --fail http://127.0.0.1:8000/api/v1/health/
```

### Troubleshooting

- **Python 3.12 is missing**: run `uv python install 3.12` when uv is available, or install it with `brew install python@3.12` / `apt install python3.12-venv`. `make setup` discovers uv-managed interpreters; an explicit path also works with `make setup PYTHON3=/path/to/python3.12`.
- **Node.js 24 is missing**: run `nvm use` from the repository root, or install Node.js 24. `make setup` stops before dependency installation when the major version is wrong.
- **`npm ci` says the lockfile is out of sync, or warns `EBADENGINE`**: run `make doctor` to confirm both runtime versions, then retry `make setup`.
- **Port 8000 or 5173 is busy**: pass another port to `runserver`. Vite picks the next free port and prints it. The Vite proxy sends `/api` to `http://127.0.0.1:8000` unless you set `VITE_API_URL` to the API's address.
- **Start over with an empty database**: stop the API, delete `modelanvil.db` and `storage/artifacts/`, then run `make migrate` and `bootstrap_dev` again.

### Faster local GGUF inference

The GGUF engine from PyPI (`xllamacpp` in `requirements.inference.txt`) is a portable build. On x86 it uses AVX2 only, so on a CPU with AVX-512 or AMX it leaves about half the decode speed unused. `make engine-native` rebuilds it from source for the machine it runs on. It needs cmake and a C++ compiler, and takes about 10 minutes. `manage.py engine_check` tells you whether a rebuild would help, and the API logs the same advice the first time it loads a GGUF model. On a 4-core Xeon, SmolLM2-135M-Instruct Q8_0 streamed chat replies about 1.6x faster after the rebuild (about 106 to 175 tokens per second), and SmolLM2-360M about 2.1x faster (34 to 72). Prompt processing is also about 2x faster. The rebuilt engine rounds differently, so greedy replies can differ in wording. Quality is unchanged within noise: perplexity on the repo docs went from 47.16 to 47.29 and from 34.75 to 34.80 (KL divergence 0.003, the size of normal quantization noise).

### GGUF chat on the GPU

On a Mac, the GGUF engine from PyPI already includes Metal. Chat now runs GGUF models on the Apple GPU (`mps:0`) by default, with every layer and the KV cache on the GPU, and you can still pick `cpu` in the device menu. It shares the Apple GPU lease with MPS and MLX work, and it stays loaded between turns like a CPU model. On an Apple M5 Pro with SmolLM2 Instruct Q8_0:

| Model | Device | Prompt (t/s) | Time to first token, 1,375-token prompt | Streamed decode (t/s) |
|---|---|---|---|---|
| 135M | CPU (6 threads, the default) | 3,218 | 545 ms | 543 |
| 135M | Apple GPU | 22,426 | 56 ms | 274 |
| 360M | CPU (6 threads, the default) | 1,043 | 1,143 ms | 280 |
| 360M | Apple GPU | 9,813 | 108 ms | 186 |

The GPU reads prompts 7-10x faster, so replies start 7-10x sooner. For models this small it generates more slowly than the CPU, because each step is too small to keep the GPU busy, but still far faster than anyone reads. A 1B Q4_K_M model is also faster to generate on the GPU (about 300 vs 256 t/s). On the CPU, the default 6 threads (the performance cores) give the fastest decode; 12 threads read prompts about 1.5x faster but generate more slowly, and 16 or more are slower at everything.

On NVIDIA GPUs, build the engine with CUDA (`XLLAMACPP_BUILD_CUDA=1 make engine-native`) and set `MODELANVIL_EXPERIMENTAL_GGUF_GPU=1` to offer `cuda:N` for GGUF chat. This path is experimental until it has been benchmarked on real hardware. `manage.py engine_check` lists the GPUs the engine can use. The Apple GPU through Vulkan (`vulkan:0`) keeps its separate qualified server.

### Bounded CPU SmolLM2 checkout

`scripts/golden_path.sh <sha>` clones that 40-character commit into a temporary directory, runs only the install commands below, and trains 3 CPU LoRA steps on the pinned SmolLM2-135M base (`--steps` may be 1–10). The Apple MPS path is separate. This is a small execution check of a few optimizer updates, not a quality measurement. A failed or tampered model download exits non-zero and does not skip the training. The public snapshot is fetched only when `MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1`, with no Hub token.

<!-- golden-path-install:start -->
```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt -r requirements.gpu.txt
make migrate
.venv/bin/python manage.py bootstrap_dev
make check
```
<!-- golden-path-install:end -->

<!-- golden-path-train:start -->
```sh
MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false .venv/bin/python scripts/golden_path.py --train --steps 3
```
<!-- golden-path-train:end -->

### Development-only container

The root [Dockerfile](../../Dockerfile) is a development-only image. It installs the base requirements, applies migrations, runs `bootstrap_dev`, and serves the API with Django's `runserver` on `0.0.0.0`. Those defaults are for local development and are not a production deployment. Production uses [deploy/production/Dockerfile](../../deploy/production/Dockerfile). Self-hosting uses [deploy/selfhost/Dockerfile](../../deploy/selfhost/Dockerfile). Both of those stacks require real secrets.

SQLite is the local default. `DATABASE_ENGINE`, `DATABASE_NAME`, `DATABASE_USER`, `DATABASE_PASSWORD`, `DATABASE_HOST` and `DATABASE_PORT` select a PostgreSQL connection; `MODELANVIL_ARTIFACT_ROOT` selects local artifact storage. Configuration is read in [settings.py](../../modelanvil/settings.py). Keep credentials and private data out of source control.

### Explore the UI with fixtures

```sh
npm --prefix web run storybook
```

Open [localhost:6006](http://localhost:6006). Storybook uses the real components with synthetic API fixtures, including populated, empty, error, dark and mobile states. Its mock API resets between stories and is separate from the application backend. Story assertions verify UI behavior; their charts and outcomes are demo data. `npm --prefix web run build-storybook` builds the standalone demo.

For the Screens/States groups, action-story coverage, MSW behavior, axe checks and viewport tools, see [Storybook and browser verification](development-and-evidence.md#storybook-and-browser-verification). For API-backed interactions and their current limits, see the [frontend workspace guide](frontend-workspace.md).

## Architecture

The control plane includes tenant identity/RBAC, worker job protocol with lease fencing and reconciliation, a tenant-scoped RabbitMQ worker consumer, tenant-aware artifact and dataset metadata, source snapshots with canonical sample-envelope validation, runner/adapter registries, budget reservations/usage events, a React/Vite browser shell, and a local Compose reference.

```mermaid
flowchart LR
    Browser[React workspace] --> API[Django and DRF API]
    API --> DB[(SQLite locally / PostgreSQL in Compose)]
    API --> Artifacts[Filesystem or S3-compatible artifacts]
    DB --> Outbox[Transactional outbox publisher]
    Outbox --> Broker[RabbitMQ dispatch]
    Broker --> Worker[Trusted compatible worker]
    Worker -->|Claim, heartbeat, fenced result| API
    Worker -->|Verified inputs and outputs| Artifacts
```

The database owns workflow state. Broker notifications can be delivered more than once; workers still need a valid durable claim to publish results. A separate reconciler handles expired leases. Direct database polling and an outbound HTTP worker are also implemented; their credential, cancellation and transfer boundaries are documented in [worker operations](worker-operations.md).

| Location | Responsibility |
| --- | --- |
| `modelanvil/api/` | REST contracts and workspace actions |
| `modelanvil/data/`, `modelanvil/annotation/` | Source preparation, recipes and human review |
| `modelanvil/runners/` | Runtime contracts, training, evaluation and inference |
| `modelanvil/jobs/`, `modelanvil/artifacts/`, `modelanvil/budgets/` | Durable execution, stored artifacts and accounting |
| `web/` | React app, API clients, Storybook and frontend tests |
| `web/src/components/` | UI components grouped by product area (see [component layout](../../web/src/components/README.md)); `shared/`, `shell/` and `primitives/` hold cross-feature building blocks |
| `web/src/pages/` | Route pages, page-local subcomponents (`chat/`) and page stylesheets (`styles/`) |
| `contracts/`, `docs/engineering/` | Schemas, implementation guides and dated evidence |

The web API sits on top of the other packages. `modelanvil/api/` reads a request, calls a function in the package that owns the work, and writes the response. The other packages never import `modelanvil.api`. When two callers need the same action, such as a page and a background job, put it in the package that owns the data. For example, `modelanvil/data/prepared.py` reads a dataset version for everyone. `modelanvil/runners/training/launch.py` starts every training run: it takes a `Caller` (who asks) instead of a web request, and checks the role, access, compatibility and budget itself, so no caller can skip them. `modelanvil/runners/go_live.py` does the same for making a model live, and `modelanvil/data/publish.py` for publishing data. `modelanvil/test_layers.py` checks this and lists the files that still break the rule.

The [HTTP API reference](../api.md) covers authentication, pagination, the error envelope and an index of every route.

### Compose reference

```sh
docker compose -f compose.yaml up --build
```

This starts the development browser at `http://localhost:5173`, the API at `http://localhost:8000` and the SeaweedFS S3 endpoint at `http://localhost:8333`, alongside PostgreSQL, RabbitMQ, the outbox publisher and the lease reconciler. The database and object store use named volumes. `docker compose -f compose.yaml down` stops the stack; adding `-v` deletes its persisted volumes.

The first start makes private secrets for the database, the message broker, the file store and saved connections, and keeps them in a volume. An older stack gets them on its next start: saved connections are re-encrypted and nothing has to be entered again. The stack still uses a development sign-in and Django's development server. Keep it local. Its ports listen on `127.0.0.1` only. Setting `MODELANVIL_BIND_ADDRESS=0.0.0.0` exposes the stack to your network, together with its development sign-in and debug mode. With no email delivery configured, password reset never returns the code in the response. To get the code back in a local debug run, set `MODELANVIL_SHOW_RESET_CODE=1`. TLS, production secrets, backups and availability need an operator's deployment design. Managed S3 behavior and broader operational readiness remain unqualified.

### Worker and transfer reference

<a id="controlled-local-executor"></a>
<a id="worker-credentials"></a>
<a id="outbound-http-worker"></a>
<a id="result-egress-boundary"></a>
<a id="attempt-scoped-input-artifact-downloads"></a>
<a id="resumable-artifact-uploads"></a>

Read the preserved contracts for [local executors](worker-operations.md#controlled-local-executor), [worker credentials](worker-operations.md#worker-credentials), [outbound HTTP workers](worker-operations.md#outbound-http-worker), [result-egress restrictions](worker-operations.md#result-egress-boundary), [attempt-scoped downloads](worker-operations.md#attempt-scoped-input-artifact-downloads), and [resumable uploads](worker-operations.md#resumable-artifact-uploads).

## Checks

From the repository root, with the Python environment installed:

```sh
make premerge
make check migration-check smoke
make test
npm --prefix web ci
npm --prefix web test
npm --prefix web run build
npm --prefix web run build-storybook
```

`make premerge` is the local pre-merge command. It requires Python 3.12 and Node.js 24 (`.nvmrc` and `web/package.json` `engines`). On any other Node version, including Node.js 20, it exits immediately and names the version it found. It then runs the backend suite with `--exclude-tag=pg`, `npm test`, the production build, the Storybook build, and `manage.py test --tag=pg` against Docker images `pgvector/pgvector:pg16` and `rabbitmq:4.1-alpine` (the same images as `.github/workflows/ci.yml`). A failure, skip, expected failure, or timeout exits non-zero. A clean run from an empty `git status` writes one ANVIL-002 record labeled `local`. The three jobs in `.github/workflows/ci.yml` stay as they are. Branch protection remains the repository owner's optional setting.

CI uses Python 3.12 and Node.js 24. It also checks fresh migrations/bootstrap and runs the backend suite against file-backed SQLite. To use a file-backed test database locally, set `DATABASE_TEST_NAME` to a separate temporary SQLite path before `make test`; Django manages that test database independently of your development data.

The optional `make test-broker-integration`, `make test-accounting-integration`, `make test-worker-integration` and `make test-dataset-integration` targets start isolated Docker projects and remove their test stacks and volumes. They check specific PostgreSQL, broker or HTTP paths. The [test-target reference](development-and-evidence.md#automated-checks-and-integration-boundaries) preserves each target's precise coverage, including broker callbacks, worker HTTP paths and concurrent accounting. None substitutes for model-quality evaluation, managed-storage qualification or production operations testing. See [CONTRIBUTING.md](../../CONTRIBUTING.md).

## External compute and custom plugins

The [Runpod and custom plugin guide](runpod-and-custom-plugins.md) covers REST v2 GPU discovery, tenant-scoped allocation/worker bootstrap, verified release, expiry reconciliation, and trusted operator-installed compute and task plugins. Configure provider accounts outside the browser and run `manage.py reconcile_compute --loop` for automatic expiry cleanup. The [provider TODO](provider-integration-todo.md) tracks the remaining integrations and live qualification. Remote training runtimes and managed artifact transfer require their own qualification.

## Production deployment

The [production deployment runbook](../../deploy/production/README.md) covers the separate
Gunicorn, PostgreSQL and Caddy stack, explicit migrations, HTTPS verification,
backups and rollback. Run `make test-production` to build and exercise an isolated
HTTPS deployment, including authentication and restart persistence. The test
removes only its own containers and volumes. Hosted worker execution, account
invitations, billing and recovery qualification remain separate SaaS milestones.

The [engineering planning pack](README.md) and [implementation plan](implementation-plan.md) describe proposed scope. Use the capability guides and dated evidence for implemented behavior.
