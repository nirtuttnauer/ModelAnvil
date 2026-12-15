# Helm chart — experimental incomplete scaffold

**Do not install ModelAnvil with this chart.** The supported self-hosted path is the provisioned Linux arm64 Docker package in [deploy/selfhost](../selfhost/README.md), described in [self-host.md](../../docs/engineering/self-host.md) and [self-host-package.md](../../docs/engineering/self-host-package.md).

`helm template` renders no workloads by default. This is deliberate: the API deployment has no production settings, migration job, database, broker, storage, secret or Ingress wiring. `api.enabled=true` fails rendering with an explanatory error. Placeholder PostgreSQL/RabbitMQ/S3 values are not implemented. There is no Ingress template.

The optional worker template can be rendered for review with all of the following:

```bash
helm template modelanvil deploy/helm \
  --set worker.enabled=true \
  --set worker.endpoint=https://modelanvil.example.com/api/v1/workers/ \
  --set worker.executor=trusted_package.remote:execute \
  --set worker.workerId=1
```

`worker.endpoint` must be an explicit HTTPS URL. The chart rejects an empty or HTTP endpoint, including loopback; it does not weaken the agent's loopback-only development exception. `worker.executor` is also required: the runner image has no usable database-backed default executor. The token comes from the `token` key of `worker.existingSecret`; never place it in chart values. A custom executor must exist in the image or a derived image.

For a real Kubernetes worker deployment, use a reviewed production manifest, pin a verified image digest, configure `imagePullSecrets` for private GHCR packages, and provision the enrollment token through a Secret manager. This chart does not yet supply those production safeguards for the API. CI runs `python scripts/validate_runner_deployments.py` to check the disabled defaults, worker HTTPS/executor requirements and the API failure guard.
