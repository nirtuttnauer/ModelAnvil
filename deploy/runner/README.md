# ModelAnvil Runner Deployment

Runners are outbound-only HTTP workers (`modelanvil.worker_agent`). They require no inbound port, database or broker: they poll an HTTPS control-plane API. The runner image does **not** contain a usable default executor. `MODELANVIL_EXECUTOR` must explicitly select trusted, operator-installed `module:callable` code whose signature is `(descriptor, context)`. The database-backed `modelanvil.runners.training.executor:training_worker_executor` is not compatible with this standalone image and will not start without Django/database configuration.

For the supported self-hosted stack, use [deploy/selfhost](../selfhost/README.md). The [Helm chart](../helm/README.md) is an incomplete, disabled scaffold, not an installation path. See [worker operations](../../docs/engineering/worker-operations.md) for the execution protocol and its unqualified boundaries.

## 1. Enroll and provision a credential

Enrollment requires an organization-scoped administrator API key for the target tenant. Do not give that key to a runner. Enroll each physical/virtual runner separately; CPU and GPU runners must not share a worker ID or credential.

```bash
curl --fail-with-body -sS https://modelanvil.example.com/api/v1/workers/register/ \
  -H "Authorization: Bearer $MODELANVIL_ADMIN_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"worker_name":"cpu-01","pool":"default","slots":1,"capabilities":{}}'
```

The response contains `worker_id`, `pool`, `worker_token` and `worker_token_expires_at`. Capture it directly into your secret manager without printing it to logs or shell history. The plaintext token is shown only once; the server stores a hash. It expires after 30 days by default (`MODELANVIL_WORKER_CREDENTIAL_SECONDS` on the control plane), and may be revoked immediately.

Rotation is manual: provision the replacement token, restart the runner with it, then revoke the old credential with `POST /api/v1/workers/{worker_id}/credential/revoke/` using the administrator key. There is no automatic token-renewal endpoint. Drain/stop the old runner before replacement when uninterrupted single-worker execution matters; after an uncertain commit or lost lease, reconcile server state before restarting.

Use a protected environment file (mode `0600`), Docker secrets, or a Kubernetes Secret. Never put tokens in image layers, committed `.env` files, command-line arguments, or Helm values. Set the runner's `MODELANVIL_WORKER_TOKEN` from that secret. For private workloads, set `MODELANVIL_RESULT_EGRESS=metadata_only` locally as well as configuring the pool policy.

## 2. One-command Docker run

Set `MODELANVIL_EXECUTOR` to an executor available in the image or in a derived image you build and trust. For example only, `modelanvil.worker_agent:detect_hardware_capabilities` is loadable but is a diagnostic function, not a job executor.

```bash
docker run -d --name modelanvil-runner --restart unless-stopped \
  -e MODELANVIL_URL=https://modelanvil.example.com \
  -e MODELANVIL_WORKER_TOKEN \
  -e MODELANVIL_WORKER_ID \
  -e MODELANVIL_POOL=default \
  -e MODELANVIL_EXECUTOR=trusted_package.remote:execute \
  -e MODELANVIL_RESULT_EGRESS=metadata_only \
  ghcr.io/nirtuttnauer/modelanvil-runner@sha256:<verified-digest>
```

GPU runner (NVIDIA Container Toolkit), with its own enrolled ID, token and pool:

```bash
docker run -d --name modelanvil-runner-gpu --restart unless-stopped --gpus all \
  -e MODELANVIL_URL=https://modelanvil.example.com \
  -e MODELANVIL_WORKER_TOKEN \
  -e MODELANVIL_WORKER_ID \
  -e MODELANVIL_POOL=gpu \
  -e MODELANVIL_EXECUTOR=trusted_package.gpu:execute \
  -e MODELANVIL_RESULT_EGRESS=metadata_only \
  ghcr.io/nirtuttnauer/modelanvil-runner-gpu@sha256:<verified-digest>
```

### GHCR authentication and immutable images

Images currently published by CI are `ghcr.io/nirtuttnauer/modelanvil-api`, `-web`, `-runner`, and `-runner-gpu`. A public package can be pulled anonymously; a private package requires `docker login ghcr.io -u USERNAME` with a PAT that has `read:packages`. Do not use your administrator password. Kubernetes additionally needs an image-pull Secret referenced by `imagePullSecrets` (or a node-level registry credential); a runner's `MODELANVIL_WORKER_TOKEN` does not authenticate to GHCR.

`latest` and branch tags are mutable. Production deployments should use a verified `@sha256:` digest (or an immutable release tag) and `imagePullPolicy: IfNotPresent`; record the digest in change control. Pull explicitly when rotating digests. CI publishes `latest` only after the validation jobs and image smoke tests succeed, but a mutable tag is not a provenance guarantee.

## 3. Docker Compose profiles

Both services are profile-gated; plain `docker compose up` starts neither. Copy `.env.example` to a protected `.env` and fill in enrolled values. GPU settings are deliberately separate so enabling `gpu` cannot accidentally reuse the CPU identity, credential, pool or cache.

```bash
cd deploy/runner
cp .env.example .env
chmod 600 .env
# Edit URL, executor(s), CPU/GPU tokens, IDs and pools.
docker compose --profile cpu up -d       # CPU only
docker compose --profile gpu up -d       # GPU only
docker compose --profile cpu --profile gpu up -d  # distinct workers
```

Exact single-service alternatives:

```bash
docker compose --profile cpu up -d runner
docker compose --profile gpu up -d runner-gpu
```

Never point both services at one `MODELANVIL_WORKER_ID`. `runner_cpu_cache` and `runner_gpu_cache` are separate named volumes. Custom executor code must be installed into a derived runner image or the bare-metal venv; setting `MODELANVIL_EXECUTOR` alone does not install code.

## 4. Bare metal (Linux / macOS)

Run from a checkout (Python 3 and `venv`/pip are prerequisites):

```bash
./deploy/runner/install.sh                         # CPU
./deploy/runner/install.sh --gpu                   # GPU requirements
./deploy/runner/install.sh --dir /opt/modelanvil-runner
```

The installer copies a private runtime into the install directory and generates `start-runner.sh`; the source checkout can be removed afterwards. GPU requirements do not by themselves provide or qualify vendor drivers/toolkits. Start with the same securely provisioned environment variables and an explicit executor shown above. The generated launcher preserves shell-special characters in install paths.

## 5. Hardware diagnostics

```bash
python -m modelanvil.worker_agent --detect-hardware
```

Detection is diagnostic only. CPU and memory report the effective cgroup v1/v2 limits when available, otherwise host values, alongside `host_cpu_count`/`host_memory_bytes`. Fractional CPU allowances round down. It does not register a worker, reserve capacity, prove schedulability, or account for concurrent workloads. Accelerator detection is best-effort and must be qualified separately.

## 6. VM isolation

The runner is non-root (`10001:10001`) and communicates outbound over HTTPS. VM-isolated Docker runtimes can be selected with `--runtime=<vm-runtime>`. Isolation does not make an untrusted executor safe; only run trusted operator-controlled code.
