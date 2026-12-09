# Kubernetes and Slurm connectors (experimental)

ModelAnvil can send training to a GPU cluster your team already runs. Each compute allocation starts one ModelAnvil worker on the cluster; the worker claims training jobs from its pool, exactly like a worker on your own machine. The connectors are off by default: set `MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS=1` on the API and reconciler processes.

They use the existing allocation lifecycle described in [Runpod and custom plugins](runpod-and-custom-plugins.md): a budget reservation in `allocation_seconds`, a scoped worker credential, status reconciliation and release. On top of that, both connectors offer worker logs.

| | Kubernetes | Slurm |
| --- | --- | --- |
| One allocation is | a `batch/v1` Job with one worker container | one `sbatch` job |
| Reached through | the Kubernetes API with a service-account token | slurmrestd (JWT) or SSH to a login node |
| GPUs | `nvidia.com/gpu` (or another resource name) limits | `--gres=gpu[:type]:N` |
| Time limit | `activeDeadlineSeconds` = allocation lifetime | `--time` = allocation lifetime |
| Worker credential | a Secret owned by the Job, deleted with it | a 0600 file that the job reads and deletes (SSH), or the job environment (slurmrestd) |
| Logs | the worker pod's log | `tail` of `log_dir/modelanvil-<job id>.out` (SSH), or the same file when that folder is mounted on the server (slurmrestd) |
| Cancel | delete the Job (background propagation) | `scancel` or `DELETE /job/{id}` |

## Training workers need the database and storage

Training executors read datasets and write checkpoints through the installation's database and artifact storage, so cluster workers run in **database mode** (`"worker_mode": "database"` with `"worker_profile": "any-model"`). Keep those settings on the cluster, never in ModelAnvil's plugin JSON:

- Kubernetes: create a Secret (for example `modelanvil-worker-env`) holding `DATABASE_*`, `MODELANVIL_S3_*` and the flags the profile needs (`MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1`), and name it in `options.env_secret`.
- Slurm: put the same variables in a file only the service account can read and name it in `options.env_file`.

The cluster must be able to reach PostgreSQL and the S3 bucket. A worker in the default **agent** mode needs only HTTPS to `/api/v1/workers/`, but agent mode cannot run training.

## Setup

1. Build a worker image from this repository with `requirements.gpu.txt` installed and note its digest. On Slurm without containers, set `options.container_runtime` to `none` and `options.python` to a cluster virtualenv's Python instead; leave `image` out.
2. Copy [the cluster example](../../deploy/compute-plugins.cluster.example.json), set `tenant_ids`, the image, the API addresses and paths, and add it to `MODELANVIL_PLUGINS`.
3. Provide the credential in the environment variable named by `credential_env`: a service-account token (Kubernetes), a Slurm JWT (slurmrestd) or a private key (SSH). For SSH also provide `known_hosts_file`; host keys are always checked.
4. Kubernetes RBAC for the token: create/get/list/delete `jobs` (batch), create/patch/delete `secrets`, get/list `pods` and `pods/log` in the namespace. Listing `nodes` is optional and only fills the GPU catalog.
5. Run `python manage.py reconcile_compute --loop`, then open Infrastructure > External compute with an organization admin key, choose the connector, a pool, GPUs and lifetime, and allocate.

`GET /api/v1/compute-allocations/{id}/logs/?lines=200` returns `{available, text, truncated, reason}`. It needs an organization-scoped admin key; worker and API keys in the text are replaced with `[redacted]`.

## This-machine connector

`modelanvil.compute.local_process:LocalProcessProvider` runs each allocation's worker as a separate process on the server's own machine. `scripts/cluster_worker_training_check.py <model dir> <new work dir> [steps]` uses it to run real training end to end: it imports a local Hugging Face model, allocates a worker through the connector path, launches a LoRA run through the API, waits for it, reads the worker logs and releases the allocation.

Recorded run (9 December 2026, [results](verification/cluster-connector-2026-12-09/apple-gpu-results.json)): on an Apple M5 Pro, 80 LoRA steps of SmolLM2-135M-Instruct ran on the Apple GPU (`mps:0`) in a connector-started worker. Training loss went from 0.459 to 0.008, validation loss was 0.036 at step 40 and 0.025 at step 80, the run published a new model version and the allocation was released, in 71 seconds end to end.

## Limits

- Tested against simulated Kubernetes and slurmrestd APIs over real HTTPS, and simulated SSH. Not yet run on a real cluster or on a separate GPU host; the recorded GPU run used the this-machine connector.
- One worker per allocation. A multi-node run is not split across nodes, and allocations do not reserve a whole GPU group.
- slurmrestd puts the worker credential in the job environment, which Slurm administrators can read. Use SSH if that matters.
