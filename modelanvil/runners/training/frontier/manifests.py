"""Launch bundles: cluster job templates generated from a frontier plan.

The bundle is honest about its state. It contains a verified plan, the model
architecture document, and job files for the chosen runtime. Every job file is a
template. Supported plans also include an independent FSDP2 training script.
The provider templates require an image and a training command
(``FRONTIER_TRAIN_CMD``). No network call is made and nothing is submitted.
"""
from __future__ import annotations

import json
import re
from typing import Any

from modelanvil.runners.training.frontier.custom_runner import render_runner_command, runner_environment_lines
from modelanvil.runners.training.frontier.scratch_script import scratch_script

SCHEMA_VERSION = "modelanvil.frontier-bundle.v1"
_JOB_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_TEMPLATE_MARK = "TEMPLATE ONLY"

# Vendor-specific hardware identifiers used in the API templates. Unknown ids fall
# back to an explicit REPLACE_WITH_* placeholder rather than guessing.
TOGETHER_GPU_TYPES = {
    "h100-sxm-80": "H100_SXM", "h200-sxm-141": "H200_SXM", "b200-sxm-180": "B200_SXM",
    "b300-sxm-288": "B300_SXM", "gb200-nvl72-186": "GB200_NVL", "gb300-nvl72-288": "GB300_NVL",
    "rtxpro6000-96": "RTX_6000",
}
SAGEMAKER_INSTANCE_TYPES = {
    "h100-sxm-80": "ml.p5.48xlarge", "h200-sxm-141": "ml.p5e.48xlarge", "h200-nvl-141": "ml.p5en.48xlarge",
    "b200-sxm-180": "ml.p6-b200.48xlarge", "b300-sxm-288": "ml.p6-b300.48xlarge",
    "gb200-nvl72-186": "ml.p6e-gb200.48xlarge", "gb300-nvl72-288": "ml.p6e-gb300.48xlarge",
}
VERTEX_ACCELERATOR_TYPES = {
    "h100-sxm-80": "NVIDIA_H100_80GB", "h200-sxm-141": "NVIDIA_H200_141GB",
    "b200-sxm-180": "NVIDIA_B200_180GB", "gb200-nvl72-186": "NVIDIA_GB200_186GB",
    "gb300-nvl72-288": "NVIDIA_GB300_288GB",
}
MODAL_GPU_TYPES = {
    "b300-sxm-288": "B300", "b200-sxm-180": "B200", "h200-sxm-141": "H200", "h100-sxm-80": "H100",
    "rtxpro6000-96": "RTXPRO6000", "a100-sxm-80": "A100", "a100-sxm-40": "A100", "l40s-48": "L40S",
    "l4-24": "L4", "t4-16": "T4",
}
FLUIDSTACK_GPU_TYPES = {
    "h100-sxm-80": "h100", "h200-sxm-141": "h200", "b200-sxm-180": "b200",
    "gb200-nvl72-186": "gb200-nvl72",
}
CRUSOE_NODE_TYPES = {
    "h100-sxm-80": "h100-80gb-sxm-ib.8x", "h200-sxm-141": "h200-141gb-sxm-ib.8x",
    "b200-sxm-180": "b200-180gb-sxm-ib.8x", "b300-sxm-288": "b300-288gb-sxm-ib.8x",
    "mi300x-192": "mi300x-192gb-ib.8x", "mi355x-288": "mi355x-288gb-ib.8x",
}
SFCOMPUTE_NODE_TYPES = {"h100-sxm-80": "H100_SXM5_80GB", "h200-sxm-141": "H200_SXM5_141GB"}
JOB_FILES = {
    "slurm": "slurm.sbatch", "kubernetes": "k8s-jobset.yaml", "runpod": "runpod-pod.json",
    "colab": "colab.ipynb", "skypilot": "skypilot.yaml", "runpod-clusters": "runpod-clusters.json",
    "together-clusters": "together-clusters.json", "aws-sagemaker-hyperpod": "sagemaker-hyperpod.json",
    "gcp-vertex": "vertex-customjob.json", "azure-ml": "azure-ml-job.yaml",
    "fluidstack": "fluidstack-cluster.json", "crusoe": "crusoe-cluster.json",
    "modal": "modal_app.py", "vast": "vast-instance.json", "sfcompute": "sfcompute-order.json",
    "dstack": "dstack-task.yaml", "custom": "custom-runner.sh",
}


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)


def _blocked_line() -> str:
    return (f"# {_TEMPLATE_MARK}: Provider job template. Review the storage and launch settings first.\n"
            "# Set FRONTIER_TRAIN_CMD (and the image if the runtime needs one) to your own command.\n")


def _env_block(plan: dict[str, Any], job: str) -> str:
    parallel = plan.get("parallel") or {}
    cluster = plan.get("cluster") or {}
    lines = [
        f"export FRONTIER_JOB_NAME={job!r}",
        f"export FRONTIER_NODES={int(cluster.get('nodes') or 0)}",
        f"export FRONTIER_GPUS_PER_NODE={int(cluster.get('gpus_per_node') or 0)}",
        f"export FRONTIER_WORLD_SIZE={int(cluster.get('total_gpus') or cluster.get('world_size') or 0)}",
        f"export FRONTIER_TENSOR_PARALLEL={int(parallel.get('tensor') or 1)}",
        f"export FRONTIER_PIPELINE_PARALLEL={int(parallel.get('pipeline') or 1)}",
        f"export FRONTIER_EXPERT_PARALLEL={int(parallel.get('expert') or 1)}",
        f"export FRONTIER_CONTEXT_PARALLEL={int(parallel.get('context') or 1)}",
        f"export FRONTIER_DATA_PARALLEL={int(parallel.get('data') or 1)}",
    ]
    return "\n".join(lines)


def torchrun_script(plan: dict[str, Any], job: str) -> str:
    parallel = plan.get("parallel") or {}
    cluster = plan.get("cluster") or {}
    nodes = int(cluster.get("nodes") or 0)
    gpus = int(cluster.get("gpus_per_node") or 0)
    return f"""#!/usr/bin/env bash
{_blocked_line()}set -euo pipefail
# One torchrun worker per node. Export NODE_RANK (0..nodes-1) and MASTER_ADDR on each node.
: "${{FRONTIER_TRAIN_CMD:?Set FRONTIER_TRAIN_CMD to the pretraining entrypoint command}}"
if [ "${{FRONTIER_TRAIN_CMD}}" = "REPLACE_ME" ]; then echo "Set FRONTIER_TRAIN_CMD first"; exit 1; fi
: "${{MASTER_ADDR:?Set MASTER_ADDR to the rank-0 hostname}}"
if [ "${{MASTER_ADDR}}" = "REPLACE_ME" ]; then echo "Set MASTER_ADDR first"; exit 1; fi
: "${{NODE_RANK:?Set NODE_RANK to this node's index (0..{max(nodes - 1, 0)})}}"
MASTER_PORT="${{MASTER_PORT:-29500}}"
BUNDLE_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
{_env_block(plan, job)}
echo "nodes={nodes} gpus_per_node={gpus} world_size={nodes * gpus} " \\
     "layout tp={int(parallel.get('tensor') or 1)} pp={int(parallel.get('pipeline') or 1)} " \\
     "ep={int(parallel.get('expert') or 1)} cp={int(parallel.get('context') or 1)} dp={int(parallel.get('data') or 1)}"
torchrun --nnodes={nodes} --nproc_per_node={gpus} --node_rank="$NODE_RANK" \\
  --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
  $FRONTIER_TRAIN_CMD --config "$BUNDLE_DIR/frontier-plan.json"
"""


def slurm_script(plan: dict[str, Any], job: str) -> str:
    cluster = plan.get("cluster") or {}
    nodes = int(cluster.get("nodes") or 0)
    gpus = int(cluster.get("gpus_per_node") or 0)
    parallel = plan.get("parallel") or {}
    return f"""#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node={gpus}
#SBATCH --output={job}-%j.out
{_blocked_line()}# Submit from the directory that holds this bundle: sbatch slurm.sbatch
set -euo pipefail
: "${{FRONTIER_TRAIN_CMD:?Export FRONTIER_TRAIN_CMD to the pretraining entrypoint command}}"
if [ "${{FRONTIER_TRAIN_CMD}}" = "REPLACE_ME" ]; then echo "Set FRONTIER_TRAIN_CMD first"; exit 1; fi
cd "${{SLURM_SUBMIT_DIR:-$(dirname "$0")}}"
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
if [ "${{MASTER_ADDR}}" = "REPLACE_ME" ]; then echo "Set MASTER_ADDR first"; exit 1; fi
export MASTER_PORT="${{MASTER_PORT:-29500}}"
{_env_block(plan, job)}
export FRONTIER_TRAIN_CMD
srun --nodes={nodes} --ntasks={nodes} --ntasks-per-node=1 --gpus-per-node={gpus} bash -lc '
  set -euo pipefail
  export NODE_RANK="$SLURM_NODEID"
  torchrun --nnodes={nodes} --nproc_per_node={gpus} --node_rank="$NODE_RANK" \\
    --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
    $FRONTIER_TRAIN_CMD --config frontier-plan.json
'
echo "parallel layout: tp={int(parallel.get('tensor') or 1)} pp={int(parallel.get('pipeline') or 1)} ep={int(parallel.get('expert') or 1)} cp={int(parallel.get('context') or 1)} dp={int(parallel.get('data') or 1)}"
"""


def _plan_env(plan: dict[str, Any], job: str) -> dict[str, str]:
    parallel = plan.get("parallel") or {}
    cluster = plan.get("cluster") or {}
    return {
        "FRONTIER_JOB_NAME": job,
        "FRONTIER_NODES": str(int(cluster.get("nodes") or 0)),
        "FRONTIER_GPUS_PER_NODE": str(int(cluster.get("gpus_per_node") or 0)),
        "FRONTIER_WORLD_SIZE": str(int(cluster.get("total_gpus") or cluster.get("world_size") or 0)),
        "FRONTIER_TENSOR_PARALLEL": str(int(parallel.get("tensor") or 1)),
        "FRONTIER_PIPELINE_PARALLEL": str(int(parallel.get("pipeline") or 1)),
        "FRONTIER_EXPERT_PARALLEL": str(int(parallel.get("expert") or 1)),
        "FRONTIER_CONTEXT_PARALLEL": str(int(parallel.get("context") or 1)),
        "FRONTIER_DATA_PARALLEL": str(int(parallel.get("data") or 1)),
    }


def _cluster_facts(plan: dict[str, Any]) -> tuple[int, int, int, dict[str, Any], str]:
    cluster = plan.get("cluster") or {}
    nodes = int(cluster.get("nodes") or 0)
    gpus = int(cluster.get("gpus_per_node") or 0)
    world = int(cluster.get("total_gpus") or cluster.get("world_size") or nodes * gpus)
    accelerator = cluster.get("accelerator") or {}
    return nodes, gpus, world, accelerator, str(accelerator.get("id") or "")


def _indent(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line else "" for line in text.splitlines())


def k8s_jobset(plan: dict[str, Any], job: str, *, data_claim: str | None = None) -> str:
    cluster = plan.get("cluster") or {}
    nodes = int(cluster.get("nodes") or 0)
    gpus = int(cluster.get("gpus_per_node") or 0)
    accelerator = (cluster.get("accelerator") or {}).get("id", "gpu")
    mount = volume = ""
    if data_claim is not None:
        if not isinstance(data_claim, str) or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", data_claim):
            raise ValueError("data_claim must be a lowercase Kubernetes claim name.")
        mount = """
                    - name: shared
                      mountPath: /data"""
        volume = f"""
                - name: shared
                  persistentVolumeClaim:
                    claimName: {json.dumps(data_claim)}"""
    plan_json = _json(plan)
    config_json = _json((plan.get("model") or {}).get("architecture_config") or {})
    return f"""# {_TEMPLATE_MARK}: JobSet for {nodes} node(s) x {gpus} GPU(s) ({accelerator}).
# Needs the JobSet API (jobset.x-k8s.io/v1alpha2) on the cluster, for example on Nebius Managed Kubernetes.
# 1. Replace the image and FRONTIER_TRAIN_CMD below.
# 2. Set MASTER_ADDR to the DNS name of trainer replica 0, pod 0 (verify the JobSet DNS pattern for your version).
# 3. kubectl apply -f k8s-jobset.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: {job}-bundle
data:
  frontier-plan.json: |
{_indent(plan_json, 4)}
  model-config.json: |
{_indent(config_json, 4)}
---
apiVersion: jobset.x-k8s.io/v1alpha2
kind: JobSet
metadata:
  name: {job}
  labels:
    app.kubernetes.io/managed-by: modelanvil
spec:
  network:
    enableDNSHostnames: true
  replicatedJobs:
    - name: trainer
      replicas: {nodes}
      template:
        spec:
          parallelism: 1
          completions: 1
          backoffLimit: 0
          template:
            metadata:
              labels:
                app: {job}
            spec:
              restartPolicy: OnFailure
              containers:
                - name: trainer
                  image: REPLACE_WITH_TRAINER_IMAGE
                  command: ["/bin/bash", "-lc"]
                  args:
                    - |
                      set -euo pipefail
                      : "${{FRONTIER_TRAIN_CMD:?Set FRONTIER_TRAIN_CMD to the pretraining entrypoint command}}"
                      if [ "${{FRONTIER_TRAIN_CMD}}" = "REPLACE_ME" ]; then echo "Set FRONTIER_TRAIN_CMD first"; exit 1; fi
                      : "${{MASTER_ADDR:?Set MASTER_ADDR to the rank-0 pod hostname}}"
                      if [ "${{MASTER_ADDR}}" = "REPLACE_ME" ]; then echo "Set MASTER_ADDR first"; exit 1; fi
                      export MASTER_PORT="${{MASTER_PORT:-29500}}"
                      torchrun --nnodes={nodes} --nproc_per_node={gpus} \\
                        --rdzv_backend=c10d --rdzv_id={job} --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
                        $FRONTIER_TRAIN_CMD --config /bundle/frontier-plan.json
                  env:
                    - name: FRONTIER_TRAIN_CMD
                      value: REPLACE_ME
                    - name: MASTER_ADDR
                      value: REPLACE_ME
                    - name: MASTER_PORT
                      value: "29500"
                    - name: FRONTIER_WORLD_SIZE
                      value: "{nodes * gpus}"
                  resources:
                    limits:
                      nvidia.com/gpu: "{gpus}"
                  volumeMounts:
                    - name: bundle
                      mountPath: /bundle
                      readOnly: true{mount}
              volumes:
                - name: bundle
                  configMap:
                    name: {job}-bundle{volume}
"""


def runpod_pod(plan: dict[str, Any], job: str) -> str:
    cluster = plan.get("cluster") or {}
    gpus = int(cluster.get("gpus_per_node") or 0)
    accelerator = (cluster.get("accelerator") or {}).get("id", "")
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: RunPod pods are limited to a single node of at most 8 GPUs, so this is a pilot template only.",
            "Replace image and FRONTIER_TRAIN_CMD. The existing RunPod provider creates pods in this API shape.",
        ],
        "create_pod": {
            "name": job,
            "image": "REPLACE_WITH_TRAINER_IMAGE",
            "gpu": {"id": accelerator, "count": gpus},
            "cloud": "SECURE",
            "disk_gb": 200,
            "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME"},
            "ports": [],
        },
    }
    return _json(doc) + "\n"


def colab_notebook(plan: dict[str, Any], job: str) -> str:
    parallel = plan.get("parallel") or {}
    warning = (f"{_TEMPLATE_MARK}: Colab gives one interactive GPU per session and sessions expire. "
               "Use this notebook only for a pilot; a frontier plan cannot run on it.")
    code = f"""# {_TEMPLATE_MARK}
import json, os, pathlib, subprocess, sys
# 1. Upload frontier-plan.json and model-config.json next to this notebook, or write them from the bundle.
plan = json.loads(pathlib.Path("frontier-plan.json").read_text())
print("plan feasible:", plan["feasible"], "| world size:", plan["cluster"]["total_gpus"])
FRONTIER_TRAIN_CMD = os.environ.get("FRONTIER_TRAIN_CMD", "REPLACE_ME")
assert FRONTIER_TRAIN_CMD != "REPLACE_ME", "Set FRONTIER_TRAIN_CMD to your pretraining entrypoint command."
# Colab offers one GPU; this template runs a single-process pilot only.
subprocess.run(["torchrun", "--standalone", "--nproc_per_node=1", *FRONTIER_TRAIN_CMD.split(), "--config", "frontier-plan.json"], check=True)
"""
    parallel_note = (f"Parallel layout: tp={int(parallel.get('tensor') or 1)} pp={int(parallel.get('pipeline') or 1)} "
                     f"ep={int(parallel.get('expert') or 1)} cp={int(parallel.get('context') or 1)} dp={int(parallel.get('data') or 1)}.")
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [f"# {job} (Colab pilot template)\n", warning, "\n", parallel_note]},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)},
        ],
    }
    return _json(notebook) + "\n"


def custom_runner_script(plan: dict[str, Any], job: str, runner: dict[str, Any]) -> str:
    if not plan.get("parallel"):
        raise ValueError("A custom runner needs a feasible parallel layout in the plan.")
    command = render_runner_command(runner, plan, bundle_dir="$(cd \"$(dirname \"$0\")\" && pwd)", job_name=job)
    env_lines = runner_environment_lines(runner.get("environment") or {}, runner.get("secret_env") or [])
    extra = "\n".join(env_lines) + "\n" if env_lines else ""
    author = " ".join((runner.get("created_by") or "unknown").splitlines())
    name = " ".join(runner.get("name", "runner").splitlines())
    return f"""#!/usr/bin/env bash
{_blocked_line()}# Custom runner: {name} ({runner.get('kind', 'command')})
# Registered by {author}
# Review the command below before running it on your cluster; ModelAnvil never executes it for you.
set -euo pipefail
{_env_block(plan, job)}
{extra}{command}
"""


def render_blueprint() -> str:
    return """# TEMPLATE ONLY: a Render blueprint that hosts the ModelAnvil control plane (server + database).
# Render does not provide GPU training runtimes; connect it to Nebius, Kubernetes, Slurm or a custom runner for GPUs.
# Verify field names against Render's current blueprint reference before use, and set the sync:false values in the dashboard.
services:
  - type: web
    name: modelanvil
    runtime: docker
    dockerfilePath: ./deploy/production/Dockerfile
    dockerContext: .
    healthCheckPath: /api/v1/health/
    dockerCommand: sh -c "python manage.py migrate && exec gunicorn --config deploy/production/gunicorn.conf.py modelanvil.wsgi:application"
    envVars:
      - key: DJANGO_SETTINGS_MODULE
        value: modelanvil.production
      - key: DJANGO_DEBUG
        value: "0"
      - key: DJANGO_SECRET_KEY
        generateValue: true
      - key: DJANGO_ALLOWED_HOSTS
        sync: false
      - key: MODELANVIL_PUBLIC_ORIGIN
        sync: false
      - key: DATABASE_ENGINE
        value: postgresql
      - key: DATABASE_NAME
        fromDatabase: {name: modelanvil-db, property: database}
      - key: DATABASE_USER
        fromDatabase: {name: modelanvil-db, property: user}
      - key: DATABASE_PASSWORD
        fromDatabase: {name: modelanvil-db, property: password}
      - key: DATABASE_HOST
        fromDatabase: {name: modelanvil-db, property: host}
      - key: DATABASE_PORT
        fromDatabase: {name: modelanvil-db, property: port}
databases:
  - name: modelanvil-db
    databaseName: modelanvil
    plan: basic-256mb
"""


def skypilot_yaml(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, accelerator, accel_id = _cluster_facts(plan)
    accel_name = accelerator.get("skypilot_name") or accel_id or "REPLACE_WITH_SKYPILOT_ACCELERATOR"
    envs = {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)}
    envs_yaml = "\n".join(f"  {key}: {json.dumps(value)}" for key, value in envs.items())
    run_block = f"""set -euo pipefail
: "${{FRONTIER_TRAIN_CMD:?Set FRONTIER_TRAIN_CMD to the pretraining entrypoint command}}"
if [ "${{FRONTIER_TRAIN_CMD}}" = "REPLACE_ME" ]; then echo "Set FRONTIER_TRAIN_CMD first"; exit 1; fi
export MASTER_ADDR="${{MASTER_ADDR:-$(echo "${{SKYPILOT_NODE_IPS:-}}" | head -n 1)}}"
: "${{MASTER_ADDR:?Set MASTER_ADDR (SkyPilot usually provides SKYPILOT_NODE_IPS)}}"
if [ "${{MASTER_ADDR}}" = "REPLACE_ME" ]; then echo "Set MASTER_ADDR first"; exit 1; fi
export NODE_RANK="${{SKYPILOT_NODE_RANK:-0}}"
export MASTER_PORT="${{MASTER_PORT:-29500}}"
{_env_block(plan, job)}
torchrun --nnodes={nodes} --nproc_per_node={gpus} --node_rank="$NODE_RANK" \\
  --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
  $FRONTIER_TRAIN_CMD --config frontier-plan.json"""
    return f"""# {_TEMPLATE_MARK}: SkyPilot task for {nodes} node(s) x {gpus} GPU(s) ({accel_id}).
# Replace the image, FRONTIER_TRAIN_CMD, cloud/infra selection and credentials from .env.
# Install SkyPilot and validate the provider first; then run: sky launch -c {job} skypilot.yaml
name: {job}
workdir: .
resources:
  accelerators: "{accel_name}:{gpus}"
  nodes: {nodes}
  image_id: "docker:REPLACE_WITH_TRAINER_IMAGE"
  disk_size: 200
envs:
{envs_yaml}
run: |
{_indent(run_block, 2)}
"""


def runpod_clusters_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: RunPod API v2 POST https://api.runpod.io/v2/clusters template; nothing is submitted.",
            "Self-serve clusters are 2-8 nodes (16-64 GPUs); larger clusters up to 512 GPUs are sales-assisted.",
            "Replace the data center id, image, template and command placeholders. Authenticate with RUNPOD_API_KEY (Bearer) from .env; never embed secret values.",
        ],
        "method": "POST",
        "url": "https://api.runpod.io/v2/clusters",
        "name": job,
        "type": "TRAINING",
        "compute": {
            "gpuTypeId": accel_id or "REPLACE_WITH_GPU_TYPE_ID",
            "gpuCountPerPod": gpus,
            "podCount": nodes,
            "dataCenterIds": ["REPLACE_ME"],
        },
        "imageName": "REPLACE_ME",
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
        "disk": 200,
        "networkVolumeId": "REPLACE_ME",
        "ports": [],
    }
    return _json(doc) + "\n"


def together_clusters_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    gpu_type = TOGETHER_GPU_TYPES.get(accel_id, "REPLACE_WITH_GPU_TYPE")
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: Together AI GPU clusters API POST https://api.together.ai/v1/compute/clusters template; nothing is submitted.",
            "Choose cluster_type KUBERNETES or SLURM, replace region, billing_type and volume placeholders. Requires TOGETHER_API_KEY (Bearer) from .env; never embed secret values.",
            "Self-serve 8-256 GPUs on demand; larger reservations up to 4,000+ GPUs are sales-assisted.",
        ],
        "method": "POST",
        "url": "https://api.together.ai/v1/compute/clusters",
        "cluster_name": job,
        "region": "REPLACE_ME",
        "gpu_type": gpu_type,
        "num_gpus": world,
        "cluster_type": "KUBERNETES",
        "billing_type": "REPLACE_ME",
        "duration_days": "REPLACE_ME",
        "volume": {
            "volume_id": "REPLACE_ME",
            "shared_volume_name": "REPLACE_ME",
            "shared_volume_size_tib": 1,
        },
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
    }
    return _json(doc) + "\n"


def sagemaker_hyperpod_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    instance_type = SAGEMAKER_INSTANCE_TYPES.get(accel_id, "REPLACE_WITH_INSTANCE_TYPE")
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: AWS SageMaker HyperPod CreateCluster request template; nothing is submitted.",
            "Create with: aws sagemaker create-cluster --cli-input-json file://sagemaker-hyperpod.json",
            "Orchestrator can be Eks (shown) or Slurm (SlurmConfigStrategy); after the cluster is ready, render the Kubernetes JobSet or Slurm sbatch into it.",
            "Replace the EKS cluster ARN, ExecutionRole, SecurityGroupIds and SubnetIds (VpcConfig.Subnets) placeholders. Use AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY/AWS_REGION from .env or an IAM role; never embed secret values.",
        ],
        "ClusterName": job,
        "Orchestrator": {"Eks": {"ClusterArn": "REPLACE_WITH_EKS_CLUSTER_ARN"}},
        "InstanceGroups": [{
            "InstanceGroupName": f"{job}-trainer",
            "InstanceType": instance_type,
            "InstanceCount": nodes,
            "ExecutionRole": "REPLACE_WITH_EXECUTION_ROLE_ARN",
            "ThreadsPerCore": 1,
        }],
        "VpcConfig": {
            "SecurityGroupIds": ["REPLACE_ME"],
            "Subnets": ["REPLACE_ME"],
        },
        "Tags": [{"Key": "managed-by", "Value": "modelanvil"}],
    }
    return _json(doc) + "\n"


def vertex_customjob_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    accel_type = VERTEX_ACCELERATOR_TYPES.get(accel_id, "REPLACE_WITH_ACCELERATOR_TYPE")
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: Vertex AI CustomJob request template; nothing is submitted.",
            "Replace project, location, machineType, acceleratorType/acceleratorCount, imageUri, args, bucket path and serviceAccount placeholders.",
            "DWS Flex-start (FLEX_START) jobs have a maximum 7-day timeout; A4X/A4X Max (GB200/GB300) are capacity-reservation-only. Credentials: GOOGLE_APPLICATION_CREDENTIALS and GOOGLE_CLOUD_PROJECT from .env; never embed secret values.",
        ],
        "method": "POST",
        "url": "https://REPLACE_WITH_LOCATION-aiplatform.googleapis.com/v1/projects/REPLACE_WITH_PROJECT/locations/REPLACE_WITH_LOCATION/customJobs",
        "displayName": job,
        "jobSpec": {
            "workerPoolSpecs": [{
                "machineSpec": {
                    "machineType": "REPLACE_WITH_MACHINE_TYPE",
                    "acceleratorType": accel_type,
                    "acceleratorCount": gpus,
                },
                "replicaCount": nodes,
                "containerSpec": {
                    "imageUri": "REPLACE_WITH_TRAINER_IMAGE",
                    "args": ["REPLACE_WITH_TRAIN_ENTRYPOINT", "--config", "gs://REPLACE_ME/frontier-plan.json"],
                },
            }],
            "scheduling": {"strategy": "FLEX_START", "maxWaitDuration": "3600s"},
            "serviceAccount": "REPLACE_WITH_SERVICE_ACCOUNT",
        },
        "labels": {"managed-by": "modelanvil"},
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
    }
    return _json(doc) + "\n"


def azure_ml_job_yaml(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, _accel_id = _cluster_facts(plan)
    command = f"""set -euo pipefail
: "${{FRONTIER_TRAIN_CMD:?Set FRONTIER_TRAIN_CMD to the pretraining entrypoint command}}"
if [ "${{FRONTIER_TRAIN_CMD}}" = "REPLACE_ME" ]; then echo "Set FRONTIER_TRAIN_CMD first"; exit 1; fi
export NODE_RANK="${{AZURE_ML_NODE_RANK:-0}}"
export MASTER_ADDR="${{MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node hostname}}"
if [ "${{MASTER_ADDR}}" = "REPLACE_ME" ]; then echo "Set MASTER_ADDR first"; exit 1; fi
export MASTER_PORT="${{MASTER_PORT:-29500}}"
{_env_block(plan, job)}
torchrun --nnodes={nodes} --nproc_per_node={gpus} --node_rank="$NODE_RANK" \\
  --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
  $FRONTIER_TRAIN_CMD --config frontier-plan.json"""
    return f"""# {_TEMPLATE_MARK}: Azure ML command job for {nodes} node(s) x {gpus} GPU(s).
# Replace the environment/image, compute, instance_type and identity placeholders; submit with az ml job create -f azure-ml-job.yaml.
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
experiment_name: "{job}"
display_name: "{job}"
command: |-
{_indent(command, 2)}
environment: "azureml:REPLACE_WITH_ENVIRONMENT"
# Environment image placeholder: REPLACE_WITH_TRAINER_IMAGE
compute: "azureml:REPLACE_WITH_COMPUTE"
instance_count: {nodes}
resources:
  instance_count: {nodes}
  instance_type: REPLACE_WITH_INSTANCE_TYPE
identity: "azureml:REPLACE_WITH_IDENTITY"
"""


def fluidstack_cluster_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: Fluidstack cluster create request template; nothing is submitted.",
            "Reserved/sales-led capacity: headline rates are unverified for self-serve use, so confirm a quote before planning. Requires FLUIDSTACK_API_KEY from .env; never embed secret values.",
            "Replace project_id, region, storage, ssh_keys and image placeholders; cluster_type is kubernetes or slurm.",
        ],
        "method": "POST",
        "url": "https://api.atlas.fluidstack.io/api/v1alpha1/clusters",
        "project_id": "REPLACE_ME",
        "cluster_name": job,
        "cluster_type": "kubernetes",
        "region": "REPLACE_ME",
        "node_pool": {
            "node_pool_name": f"{job}-pool",
            "gpu_type": FLUIDSTACK_GPU_TYPES.get(accel_id, "REPLACE_WITH_GPU_TYPE"),
            "node_count": nodes,
            "gpus_per_node": gpus,
            "storage": "REPLACE_ME",
            "image": "REPLACE_WITH_TRAINER_IMAGE",
        },
        "ssh_keys": ["REPLACE_ME"],
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
    }
    return _json(doc) + "\n"


def crusoe_cluster_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: Crusoe Managed Kubernetes (CMK) or Managed Slurm cluster create template; nothing is submitted.",
            "Use cluster_type KUBERNETES or SLURM and the matching crusoe kubernetes/slurm clusters create command. Replace location, project, ib_partition_id, ssh_public_key and node_type placeholders as needed.",
            "Requires CRUSOE_ACCESS_KEY_ID, CRUSOE_SECRET_KEY and CRUSOE_DEFAULT_PROJECT (or CRUSOE_CLIENT_ID/CRUSOE_CLIENT_SECRET) from .env; never embed secret values.",
        ],
        "method": "POST",
        "url": "https://api.crusoecloud.com/v1alpha5/clusters/REPLACE_ME",
        "cluster_name": job,
        "cluster_type": "KUBERNETES",
        "location": "REPLACE_ME",
        "project": "REPLACE_ME",
        "node_set": {
            "node_type": CRUSOE_NODE_TYPES.get(accel_id, "REPLACE_WITH_NODE_TYPE"),
            "node_count": nodes,
            "gpus_per_node": gpus,
            "ib_partition_id": "REPLACE_ME",
        },
        "ssh_public_key": "REPLACE_ME",
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
    }
    return _json(doc) + "\n"


def modal_app_py(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, accelerator, accel_id = _cluster_facts(plan)
    gpu_name = MODAL_GPU_TYPES.get(accel_id)
    gpu_spec = f"{gpu_name}:{gpus}" if gpu_name else f"REPLACE_WITH_GPU_TYPE:{gpus}"
    plan_env = _plan_env(plan, job)
    set_env = "\n".join(f'    os.environ.setdefault({key!r}, {value!r})' for key, value in plan_env.items())
    return f'''# {_TEMPLATE_MARK}: Modal app for {nodes} node(s) x {gpus} GPU(s) ({accel_id}).
# Replace the image and FRONTIER_TRAIN_CMD. The exact @modal.clustered API is version-sensitive;
# verify decorator names/arguments against your Modal version and docs before `modal deploy modal_app.py`.
# Credentials come from MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment, never from this file.
import os
import subprocess

import modal

app = modal.App("{job}")

assert "REPLACE_WITH_" not in "{gpu_spec}", "Set a supported Modal GPU type before deploying."
IMAGE = "REPLACE_WITH_TRAINER_IMAGE"
assert "REPLACE_WITH_" not in IMAGE, "Replace IMAGE with your trainer image before deploying."
image = modal.Image.from_registry(IMAGE)


@app.function(gpu="{gpu_spec}", image=image, timeout=3600)
@modal.clustered(size={nodes}, rdma=True)
def train():
{set_env}
    cmd = os.environ.get("FRONTIER_TRAIN_CMD", "REPLACE_ME")
    assert cmd and cmd != "REPLACE_ME", "Set FRONTIER_TRAIN_CMD to the pretraining entrypoint command."
    master_addr = os.environ.get("MASTER_ADDR", "REPLACE_ME")
    assert master_addr != "REPLACE_ME", "Set MASTER_ADDR to the rank-0 node hostname."
    master_port = os.environ.get("MASTER_PORT", "29500")
    node_rank = os.environ.get("MODAL_NODE_RANK", "0")
    subprocess.run([
        "torchrun", "--nnodes", "{nodes}", "--nproc_per_node", "{gpus}",
        "--node_rank", node_rank, "--rdzv_backend", "c10d",
        "--rdzv_endpoint", f"{{master_addr}}:{{master_port}}",
        *cmd.split(), "--config", "frontier-plan.json",
    ], check=True)
'''


def vast_instance_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: Vast.ai API instance template (PUT /api/v0/asks/{{offer_id}}/); single-node pilot only.",
            "Marketplace hosts vary and there is no guaranteed InfiniBand fabric; clusters only where hosts are local-networked. Search offers first and replace offer_id/image/onstart placeholders.",
            "Authenticate with VAST_API_KEY from .env; never embed secret values.",
        ],
        "method": "PUT",
        "url": "https://console.vast.ai/api/v0/asks/REPLACE_WITH_OFFER_ID/",
        "offer_id": "REPLACE_WITH_OFFER_ID",
        "image": "REPLACE_WITH_TRAINER_IMAGE",
        "disk": 200,
        "runtype": "ssh_direct",
        "label": job,
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
        "onstart": "REPLACE_WITH_ONSTART_COMMAND",
        "gpu_id": accel_id or "REPLACE_WITH_GPU_ID",
        "num_gpus": gpus,
    }
    return _json(doc) + "\n"


def sfcompute_order_json(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, _accelerator, accel_id = _cluster_facts(plan)
    doc = {
        "template_only": True,
        "notes": [
            f"{_TEMPLATE_MARK}: SF Compute order/pool request template (API v2 or `sf` CLI); nothing is purchased.",
            "Market blocks are H100/H200 with 8-GPU nodes and 3.2 Tb/s InfiniBand; delivery depends on the order book. Replace pool, start_at, end_at, max price and image placeholders.",
            "Authenticate with SF_API_KEY (or SF_BEARER_TOKEN) from .env; never embed secret values.",
        ],
        "method": "POST",
        "url": "https://api.sfcompute.com/v2/orders",
        "pool": "REPLACE_WITH_POOL_ID",
        "node_type": SFCOMPUTE_NODE_TYPES.get(accel_id, "REPLACE_WITH_NODE_TYPE"),
        "desired_count": nodes,
        "desired_gpus": world,
        "start_at": "REPLACE_WITH_ISO8601_START",
        "end_at": "REPLACE_WITH_ISO8601_END",
        "max_price_per_node_hour": "REPLACE_WITH_DECIMAL_PRICE",
        "image_id": "REPLACE_WITH_IMAGE_ID",
        "names": [job],
        "zone": "any",
        "env": {"FRONTIER_TRAIN_CMD": "REPLACE_ME", **_plan_env(plan, job)},
    }
    return _json(doc) + "\n"


def dstack_task_yaml(plan: dict[str, Any], job: str) -> str:
    nodes, gpus, world, accelerator, accel_id = _cluster_facts(plan)
    gpu_name = accelerator.get("skypilot_name") or accel_id or "REPLACE_WITH_GPU_TYPE"
    command = f"""set -euo pipefail
: "${{FRONTIER_TRAIN_CMD:?Set FRONTIER_TRAIN_CMD to the pretraining entrypoint command}}"
if [ "${{FRONTIER_TRAIN_CMD}}" = "REPLACE_ME" ]; then echo "Set FRONTIER_TRAIN_CMD first"; exit 1; fi
export MASTER_ADDR="${{MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node hostname}}"
if [ "${{MASTER_ADDR}}" = "REPLACE_ME" ]; then echo "Set MASTER_ADDR first"; exit 1; fi
export NODE_RANK="${{DSTACK_NODE_RANK:-0}}"
export MASTER_PORT="${{MASTER_PORT:-29500}}"
{_env_block(plan, job)}
torchrun --nnodes={nodes} --nproc_per_node={gpus} --node_rank="$NODE_RANK" \\
  --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \\
  $FRONTIER_TRAIN_CMD --config frontier-plan.json"""
    return f"""# {_TEMPLATE_MARK}: dstack task/fleet template for {nodes} node(s) x {gpus} GPU(s) ({accel_id}).
# Replace backends, image, command and per-backend credentials from .env; run `dstack apply -f dstack-task.yaml`.
type: task
name: {job}
nodes: {nodes}
backends: [REPLACE_WITH_BACKEND]
# regions: [REPLACE_WITH_REGION]
# placement: cluster  # for InfiniBand fleets
resources:
  gpu: "{gpu_name}:{gpus}"
image: REPLACE_WITH_TRAINER_IMAGE
env:
  - FRONTIER_TRAIN_CMD=REPLACE_ME
  - FRONTIER_WORLD_SIZE={world}
  - MASTER_ADDR=REPLACE_ME
commands:
  - |
{_indent(command, 4)}
"""


def bundle_readme(plan: dict[str, Any], job: str) -> str:
    cluster = plan.get("cluster") or {}
    runtime = cluster.get("runtime") or {}
    compute = plan.get("compute") or {}
    model = plan.get("model") or {}
    breakdown = model.get("breakdown") or {}
    lines = [
        f"# {job}: frontier launch bundle",
        "",
        f"**{_TEMPLATE_MARK}.** {plan['execution']['reason'] if 'reason' in plan.get('execution', {}) else 'Provider templates require your image, storage, and FRONTIER_TRAIN_CMD.'}",
        "",
        f"- Model: {model.get('name', 'unknown')} ({breakdown.get('total', 0) / 1e9:.3f}B total, {breakdown.get('active', 0) / 1e9:.3f}B active)",
        f"- Runtime: {runtime.get('name', runtime.get('id', 'unknown'))}",
        f"- Cluster: {cluster.get('nodes', 0)} node(s) x {cluster.get('gpus_per_node', 0)} x {(cluster.get('accelerator') or {}).get('name', 'GPU')}",
        f"- Feasible plan: {plan.get('feasible')}",
    ]
    if cluster.get("rack_nodes") is not None:
        lines.append(f"- Topology: {cluster.get('rack_nodes')} nodes per rack, {cluster.get('nvlink_domains', 0)} full NVLink domain(s)")
    if compute:
        lines.append(f"- Training: {compute.get('tokens', 0):,} tokens, {compute.get('steps', 0):,} steps, ~{compute.get('wall_days', 0)} days at {compute.get('mfu')} MFU, ~${compute.get('cost_usd', 0):,.0f}")
    if plan.get("warnings"):
        lines += ["", "## Warnings", "", *[f"- {warning}" for warning in plan["warnings"]]]
    blockers = plan.get("execution", {}).get("blocking_gaps") or []
    if blockers:
        lines += ["", "## Blocking gaps before a real run", "", *[f"- `{gap}`" for gap in blockers]]
    job_file = JOB_FILES.get(str(runtime.get("kind") or ""))
    files_list = ["- `frontier-plan.json`: the complete computed plan",
                  "- `model-config.json`: the architecture document"]
    if job_file:
        files_list.append(f"- `{job_file}`: template-only {runtime.get('manifest', 'runtime')} job file; replace image/command/credential placeholders before use")
    files_list.append("- `render-blueprint.yaml`: optional Render control-plane template")
    lines += ["", "## Files", "", *files_list]
    lines += ["", "Every job file is a template only; no cloud API is called and no credentials are embedded in the bundle.",
              "See `docs/engineering/frontier-program.md` for the runtime and custom-runner steps.", ""]
    return "\n".join(lines)


def launch_bundle(plan: dict[str, Any], *, job_name: str = "frontier-run",
                  custom_runner: dict[str, Any] | None = None) -> dict[str, Any]:
    """Generate every launch file for a saved or previewed plan. Pure; nothing is submitted."""
    if not isinstance(plan, dict) or plan.get("schema_version") != "modelanvil.frontier-plan.v1":
        raise ValueError("A frontier plan is required to build a launch bundle.")
    if not isinstance(job_name, str) or not _JOB_NAME.match(job_name):
        raise ValueError("job_name must be a lowercase slug of letters, digits and dashes (up to 40 characters).")
    cluster = plan.get("cluster") or {}
    runtime = cluster.get("runtime") or {}
    runtime_id, kind = runtime.get("id"), runtime.get("kind")
    if not runtime_id or not kind:
        raise ValueError("The plan has no runtime.")
    if kind == "custom" and not custom_runner:
        raise ValueError("A custom runtime needs a registered custom runner (runner_id) or an inline custom_runner.")
    files: dict[str, str] = {
        "frontier-plan.json": _json(plan) + "\n",
        "model-config.json": _json((plan.get("model") or {}).get("architecture_config") or {}) + "\n",
        "render-blueprint.yaml": render_blueprint(),
        "README.md": bundle_readme(plan, job_name),
    }
    script, reasons = scratch_script(plan)
    if script:
        files["pretrain.sh"] = script
        files["README.md"] += (
            "\n## Train from random weights\n\n"
            "Run `bash pretrain.sh inspect` in a ModelAnvil checkout with requirements.gpu.txt installed. "
            "For a separate tiny CPU run on synthetic stories, instruction tuning and preference alignment use "
            "`bash pretrain.sh demo output/tiny-demo`. "
            "The script includes the architecture and instructions for tokenizer and corpus preparation, "
            "training, instruction tuning, DPO alignment, recovery and generation. Start with a short run using `--stop-after`. "
            "The cluster memory and timing estimates require hardware validation.\n"
        )
    if plan.get("parallel"):
        files["torchrun.sh"] = torchrun_script(plan, job_name)
    if kind == "slurm":
        files["slurm.sbatch"] = slurm_script(plan, job_name)
    elif kind == "kubernetes":
        files["k8s-jobset.yaml"] = k8s_jobset(plan, job_name)
    elif kind == "runpod":
        files["runpod-pod.json"] = runpod_pod(plan, job_name)
    elif kind == "colab":
        files["colab.ipynb"] = colab_notebook(plan, job_name)
    elif kind == "skypilot":
        files["skypilot.yaml"] = skypilot_yaml(plan, job_name)
    elif kind == "runpod-clusters":
        files["runpod-clusters.json"] = runpod_clusters_json(plan, job_name)
    elif kind == "together-clusters":
        files["together-clusters.json"] = together_clusters_json(plan, job_name)
    elif kind == "aws-sagemaker-hyperpod":
        files["sagemaker-hyperpod.json"] = sagemaker_hyperpod_json(plan, job_name)
    elif kind == "gcp-vertex":
        files["vertex-customjob.json"] = vertex_customjob_json(plan, job_name)
    elif kind == "azure-ml":
        files["azure-ml-job.yaml"] = azure_ml_job_yaml(plan, job_name)
    elif kind == "fluidstack":
        files["fluidstack-cluster.json"] = fluidstack_cluster_json(plan, job_name)
    elif kind == "crusoe":
        files["crusoe-cluster.json"] = crusoe_cluster_json(plan, job_name)
    elif kind == "modal":
        files["modal_app.py"] = modal_app_py(plan, job_name)
    elif kind == "vast":
        files["vast-instance.json"] = vast_instance_json(plan, job_name)
    elif kind == "sfcompute":
        files["sfcompute-order.json"] = sfcompute_order_json(plan, job_name)
    elif kind == "dstack":
        files["dstack-task.yaml"] = dstack_task_yaml(plan, job_name)
    elif kind == "custom":
        if not plan.get("parallel"):
            raise ValueError("A custom runner needs a feasible parallel layout in the plan.")
    if custom_runner and plan.get("parallel"):
        files["custom-runner.sh"] = custom_runner_script(plan, job_name, custom_runner)
    notes = [
        f"{_TEMPLATE_MARK}: no job is submitted and no cloud API is called.",
        "Every job file requires the operator to supply the training image/command; credential names come from .env or your secret store and values are never embedded in the bundle.",
        f"Runtime manifest format: {runtime.get('manifest', kind)}.",
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "job_name": job_name,
        "runtime": runtime_id,
        "execution": {
            "status": "template_only",
            "executable": False,
            "reason": "Provider jobs are templates. Supply an image, shared storage and a training command before deployment.",
        },
        "scratch": {"entrypoint": "pretrain.sh" if script else None, "reasons": reasons},
        "files": files,
        "notes": notes,
    }


__all__ = [
    "SCHEMA_VERSION", "azure_ml_job_yaml", "bundle_readme", "colab_notebook", "crusoe_cluster_json",
    "custom_runner_script", "dstack_task_yaml", "fluidstack_cluster_json", "k8s_jobset",
    "launch_bundle", "modal_app_py", "render_blueprint", "runpod_clusters_json", "runpod_pod",
    "sagemaker_hyperpod_json", "sfcompute_order_json", "skypilot_yaml", "slurm_script",
    "together_clusters_json", "torchrun_script", "vast_instance_json", "vertex_customjob_json",
]
