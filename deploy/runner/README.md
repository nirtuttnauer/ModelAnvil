# ModelAnvil Runner Deployment

ModelAnvil runners are outbound-only HTTP workers (`modelanvil.worker_agent`). They do not require inbound ports, database access, or a message broker connection—only HTTPS egress to your ModelAnvil control plane.

## 1. One-Command Docker Run

CPU runner:

```bash
docker run -d --name modelanvil-runner --restart unless-stopped \
  -e MODELANVIL_URL=https://modelanvil.example.com \
  -e MODELANVIL_WORKER_TOKEN=<token> \
  -e MODELANVIL_WORKER_ID=1 \
  -e MODELANVIL_POOL=default \
  ghcr.io/nirtuttnauer/modelanvil-runner:latest
```

GPU runner (NVIDIA Container Toolkit):

```bash
docker run -d --name modelanvil-runner-gpu --restart unless-stopped --gpus all \
  -e MODELANVIL_URL=https://modelanvil.example.com \
  -e MODELANVIL_WORKER_TOKEN=<token> \
  -e MODELANVIL_WORKER_ID=1 \
  -e MODELANVIL_POOL=gpu \
  ghcr.io/nirtuttnauer/modelanvil-runner-gpu:latest
```

### Docker VMs / MicroVM Isolation

Because the runner image is stateless, runs as non-root (`10001:10001`), and communicates strictly over outbound HTTPS, it can also be launched inside VM-isolated Docker runtimes (such as Docker Desktop VMs, Kata Containers, or Firecracker/microVM runtimes) by passing `--runtime=<vm-runtime>` to `docker run`.

## 2. Docker Compose

```bash
cd deploy/runner
cp .env.example .env
# Edit .env with your MODELANVIL_URL, MODELANVIL_WORKER_TOKEN, MODELANVIL_WORKER_ID, MODELANVIL_POOL
docker compose up -d              # CPU runner
docker compose --profile gpu up -d  # GPU runner
```

## 3. Kubernetes (Helm)

Create the worker token secret and deploy with the Helm chart in `deploy/helm`:

```bash
kubectl create secret generic modelanvil-worker-secret --from-literal=token=<token>
helm upgrade --install modelanvil ./deploy/helm \
  --set worker.endpoint=https://modelanvil.example.com/api/v1/workers/ \
  --set worker.pool=gpu \
  --set worker.workerId=1
```

## 4. Bare-Metal (Linux / macOS)

```bash
./deploy/runner/install.sh          # CPU
./deploy/runner/install.sh --gpu    # GPU
```

Inspect detected hardware capabilities at any time:

```bash
python -m modelanvil.worker_agent --detect-hardware
```
