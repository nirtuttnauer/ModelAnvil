"""Reference accelerators and GPU runtimes for frontier training plans.

Every number here is a planning reference checked into the repository, not a live
quote or a measured benchmark. Prices move weekly and rented providers change their
inventory; API callers override ``hourly_rate_per_gpu`` with their own quote and every
plan records the value it used. ``RUNTIMES`` says what a runtime can host and which
manifest the launch bundle carries for it. A runtime that cannot train a model says so.

References are the December 2026 vendor research report (``docs/engineering/
gpu-vendor-research-2026-12.md``); list prices were observed 28-30 December 2026.
"""
from __future__ import annotations

from typing import Any

AS_OF = "2026-12-30"

ACCELERATORS: dict[str, dict[str, Any]] = {
    "t4-16": {
        "name": "NVIDIA T4", "vendor": "NVIDIA", "memory_gib": 16, "bf16_tflops": 65.0, "fp8_tflops": None,
        "hbm_bandwidth_gbps": 320, "interconnect": "PCIe", "interconnect_gbps": 32, "power_watts": 70,
        "reference_usd_per_gpu_hour": 0.26, "skypilot_name": "T4",
    },
    "l4-24": {
        "name": "NVIDIA L4", "vendor": "NVIDIA", "memory_gib": 24, "bf16_tflops": 121.0, "fp8_tflops": 242.0,
        "hbm_bandwidth_gbps": 300, "interconnect": "PCIe", "interconnect_gbps": 32, "power_watts": 72,
        "reference_usd_per_gpu_hour": 0.44, "skypilot_name": "L4",
    },
    "l40s-48": {
        "name": "NVIDIA L40S", "vendor": "NVIDIA", "memory_gib": 48, "bf16_tflops": 362.0, "fp8_tflops": 733.0,
        "hbm_bandwidth_gbps": 864, "interconnect": "PCIe", "interconnect_gbps": 64, "power_watts": 350,
        "reference_usd_per_gpu_hour": 1.09, "skypilot_name": "L40S",
    },
    "l40-48": {
        "name": "NVIDIA L40", "vendor": "NVIDIA", "memory_gib": 48, "bf16_tflops": 181.0, "fp8_tflops": 362.0,
        "hbm_bandwidth_gbps": 864, "interconnect": "PCIe Gen4", "interconnect_gbps": 64, "power_watts": 300,
        "reference_usd_per_gpu_hour": 1.00, "skypilot_name": "L40",
    },
    "rtx6000ada-48": {
        "name": "NVIDIA RTX 6000 Ada", "vendor": "NVIDIA", "memory_gib": 48, "bf16_tflops": 91.1, "fp8_tflops": 182.2,
        "hbm_bandwidth_gbps": 960, "interconnect": "PCIe Gen4", "interconnect_gbps": 64, "power_watts": 300,
        "reference_usd_per_gpu_hour": 2.00, "skypilot_name": "RTX6000Ada",
    },
    "rtxpro6000-96": {
        "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "vendor": "NVIDIA", "memory_gib": 96,
        "bf16_tflops": 500.0, "fp8_tflops": 1000.0, "fp4_tflops": 2000.0,
        "hbm_bandwidth_gbps": 1597, "interconnect": "PCIe Gen5", "interconnect_gbps": 128, "power_watts": 600,
        "reference_usd_per_gpu_hour": 1.80, "skypilot_name": "RTXPRO6000",
    },
    "a100-sxm-40": {
        "name": "NVIDIA A100 SXM 40GB", "vendor": "NVIDIA", "memory_gib": 40, "bf16_tflops": 312.0, "fp8_tflops": None,
        "hbm_bandwidth_gbps": 1555, "interconnect": "NVLink", "interconnect_gbps": 600, "power_watts": 400,
        "reference_usd_per_gpu_hour": 1.29, "skypilot_name": "A100",
    },
    "a100-sxm-80": {
        "name": "NVIDIA A100 SXM 80GB", "vendor": "NVIDIA", "memory_gib": 80, "bf16_tflops": 312.0, "fp8_tflops": None,
        "hbm_bandwidth_gbps": 2039, "interconnect": "NVLink", "interconnect_gbps": 600, "power_watts": 400,
        "reference_usd_per_gpu_hour": 1.79, "skypilot_name": "A100-80GB",
    },
    "h100-pcie-80": {
        "name": "NVIDIA H100 PCIe 80GB", "vendor": "NVIDIA", "memory_gib": 80, "bf16_tflops": 756.0, "fp8_tflops": 1513.0,
        "hbm_bandwidth_gbps": 2000, "interconnect": "PCIe Gen5", "interconnect_gbps": 64, "power_watts": 350,
        "reference_usd_per_gpu_hour": 2.70, "skypilot_name": "H100",
    },
    "h100-nvl-94": {
        "name": "NVIDIA H100 NVL 94GB", "vendor": "NVIDIA", "memory_gib": 94, "bf16_tflops": 835.5, "fp8_tflops": 1670.5,
        "hbm_bandwidth_gbps": 3900, "interconnect": "NVLink bridge (2-GPU pair)", "interconnect_gbps": 600,
        "power_watts": 400, "reference_usd_per_gpu_hour": 2.80, "skypilot_name": "H100-NVL",
    },
    "h100-sxm-80": {
        "name": "NVIDIA H100 SXM 80GB", "vendor": "NVIDIA", "memory_gib": 80, "bf16_tflops": 989.4, "fp8_tflops": 1978.9,
        "hbm_bandwidth_gbps": 3350, "interconnect": "NVLink", "interconnect_gbps": 900, "power_watts": 700,
        "reference_usd_per_gpu_hour": 2.99, "skypilot_name": "H100",
    },
    "h200-nvl-141": {
        "name": "NVIDIA H200 NVL 141GB", "vendor": "NVIDIA", "memory_gib": 141, "bf16_tflops": 835.5,
        "fp8_tflops": 1670.5, "hbm_bandwidth_gbps": 4800, "interconnect": "NVLink bridge (2/4-way)",
        "interconnect_gbps": 900, "power_watts": 600, "reference_usd_per_gpu_hour": 5.00,
        "skypilot_name": "H200-NVL",
    },
    "h200-sxm-141": {
        "name": "NVIDIA H200 SXM 141GB", "vendor": "NVIDIA", "memory_gib": 141, "bf16_tflops": 989.4, "fp8_tflops": 1978.9,
        "hbm_bandwidth_gbps": 4800, "interconnect": "NVLink", "interconnect_gbps": 900, "power_watts": 700,
        "reference_usd_per_gpu_hour": 3.99, "skypilot_name": "H200",
    },
    "b200-sxm-180": {
        "name": "NVIDIA B200 SXM 180GB", "vendor": "NVIDIA", "memory_gib": 180, "bf16_tflops": 2250.0, "fp8_tflops": 4500.0,
        "hbm_bandwidth_gbps": 8000, "interconnect": "NVLink", "interconnect_gbps": 1800, "power_watts": 1000,
        "reference_usd_per_gpu_hour": 5.99, "skypilot_name": "B200",
    },
    "b300-sxm-288": {
        "name": "NVIDIA B300 SXM 288GB", "vendor": "NVIDIA", "memory_gib": 288, "bf16_tflops": 2250.0,
        "fp8_tflops": 4500.0, "fp4_tflops": 14000.0, "hbm_bandwidth_gbps": 7700, "interconnect": "NVLink 5",
        "interconnect_gbps": 1800, "power_watts": 1100, "reference_usd_per_gpu_hour": 9.50,
        "skypilot_name": "B300",
    },
    "gb200-nvl72-186": {
        "name": "NVIDIA GB200 NVL72 186GB", "vendor": "NVIDIA", "memory_gib": 186, "bf16_tflops": 2500.0,
        "fp8_tflops": 5000.0, "fp4_tflops": 10000.0, "hbm_bandwidth_gbps": 8000, "interconnect": "NVLink 5",
        "interconnect_gbps": 1800, "power_watts": 1200, "reference_usd_per_gpu_hour": 13.77,
        "rack_nodes": 18, "gpus_per_node": 4, "skypilot_name": "GB200",
    },
    "gb300-nvl72-288": {
        "name": "NVIDIA GB300 NVL72 288GB", "vendor": "NVIDIA", "memory_gib": 288, "bf16_tflops": 2500.0,
        "fp8_tflops": 5000.0, "fp4_tflops": 15000.0, "hbm_bandwidth_gbps": 8000, "interconnect": "NVLink 5",
        "interconnect_gbps": 1800, "power_watts": 1400, "reference_usd_per_gpu_hour": 18.00,
        "rack_nodes": 18, "gpus_per_node": 4, "skypilot_name": "GB300",
    },
    "mi300x-192": {
        "name": "AMD Instinct MI300X 192GB", "vendor": "AMD", "memory_gib": 192, "bf16_tflops": 1307.4,
        "fp8_tflops": 2614.9, "hbm_bandwidth_gbps": 5300, "interconnect": "Infinity Fabric",
        "interconnect_gbps": 896, "power_watts": 750, "reference_usd_per_gpu_hour": 2.49,
        "skypilot_name": "MI300X",
    },
    "mi325x-256": {
        "name": "AMD Instinct MI325X 256GB", "vendor": "AMD", "memory_gib": 256, "bf16_tflops": 1307.4,
        "fp8_tflops": 2614.9, "hbm_bandwidth_gbps": 6000, "interconnect": "Infinity Fabric",
        "interconnect_gbps": 896, "power_watts": 750, "reference_usd_per_gpu_hour": 3.80,
        "skypilot_name": "MI325X",
    },
    "mi355x-288": {
        "name": "AMD Instinct MI355X 288GB", "vendor": "AMD", "memory_gib": 288, "bf16_tflops": 2516.6,
        "fp8_tflops": 5033.2, "fp4_tflops": 10066.0, "hbm_bandwidth_gbps": 8000, "interconnect": "Infinity Fabric",
        "interconnect_gbps": 1075, "power_watts": 1400, "reference_usd_per_gpu_hour": 8.60,
        "skypilot_name": "MI355X",
    },
}

_ALL_ACCELERATORS = list(ACCELERATORS)
_SKYPILOT_CLASSES = [
    "t4-16", "l4-24", "l40s-48", "l40-48", "rtx6000ada-48", "rtxpro6000-96",
    "a100-sxm-40", "a100-sxm-80", "h100-pcie-80", "h100-nvl-94", "h100-sxm-80",
    "h200-nvl-141", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
    "gb200-nvl72-186", "gb300-nvl72-288", "mi300x-192", "mi325x-256", "mi355x-288",
]

# ``status``:
#   manifest_export - the bundle carries a job manifest; nothing is provisioned over a network.
#   control_plane   - hosts the ModelAnvil server, not a GPU training runtime.
# ``can_train`` says whether a training plan may target the runtime.
RUNTIMES: dict[str, dict[str, Any]] = {
    "nebius": {
        "name": "Nebius AI Cloud (Managed Kubernetes)", "provider": "Nebius", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["l40s-48", "h100-sxm-80", "h200-sxm-141", "b200-sxm-180",
                        "b300-sxm-288", "gb200-nvl72-186", "gb300-nvl72-288", "rtxpro6000-96"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a JobSet to apply to a GPU node group in your Nebius Managed Kubernetes (mk8s) cluster; "
                "node groups can attach a Compute GPU cluster for InfiniBand. GB200/GB300 are sales-assisted "
                "and need full racks. No Nebius API is called here.",
    },
    "kubernetes": {
        "name": "Kubernetes (self-managed or another cloud)", "provider": "your cluster", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": _ALL_ACCELERATORS, "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a JobSet with a rendezvous service; needs the JobSet and Prometheus Operator CRDs on the "
                "cluster. GB200/GB300 NVL72 nodes are 4-GPU trays; 18 nodes form one 72-GPU NVLink domain.",
    },
    "slurm": {
        "name": "Slurm cluster (self-owned or rented bare metal)", "provider": "your cluster", "kind": "slurm",
        "manifest": "slurm-sbatch", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": _ALL_ACCELERATORS, "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export an sbatch script with one torchrun task per node. Works on owned Slurm clusters and rented "
                "Slurm clusters (PCS/ParallelCluster, CycleCloud, Cluster Toolkit, OCI HPC Stack and managed Slurm).",
    },
    "runpod": {
        "name": "RunPod pods", "provider": "RunPod", "kind": "runpod",
        "manifest": "runpod-pods", "multi_node": False, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["a100-sxm-80", "h100-sxm-80", "h100-nvl-94", "h200-sxm-141", "h200-nvl-141",
                        "b300-sxm-288", "l40s-48"],
        "can_train": True, "pilot_only": True, "status": "manifest_export",
        "note": "Pods are single-node pilot only (at most 8 GPUs): fine for a pilot, not for a frontier run. "
                "For multi-node clusters use the runpod-clusters runtime (RunPod API v2 POST /v2/clusters). "
                "The existing RunPod connector manages single-node workers, not a multi-node cluster.",
    },
    "colab": {
        "name": "Google Colab notebook", "provider": "Google", "kind": "colab",
        "manifest": "colab-notebook", "multi_node": False, "max_gpus_per_node": 1, "default_gpus_per_node": 1,
        "gpu_classes": ["t4-16", "l4-24", "a100-sxm-40"],
        "can_train": True, "pilot_only": True, "status": "manifest_export",
        "note": "One interactive GPU per session and sessions expire: export a pilot notebook only. A frontier plan cannot run here.",
    },
    "render": {
        "name": "Render (ModelAnvil control plane)", "provider": "Render", "kind": "none",
        "manifest": "render-blueprint", "multi_node": False, "max_gpus_per_node": 0, "default_gpus_per_node": 0,
        "gpu_classes": [], "can_train": False, "pilot_only": False, "status": "control_plane",
        "note": "Render hosts the ModelAnvil server and database, not GPU training. Use it for the control plane and "
                "point it at Nebius, Kubernetes, Slurm, SkyPilot or a custom runner for GPUs.",
    },
    "custom": {
        "name": "Custom runner (your own cluster)", "provider": "your cluster", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 64, "default_gpus_per_node": 8,
        "gpu_classes": _ALL_ACCELERATORS, "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Register a runner command template and ModelAnvil fills in nodes, GPUs and parallelism. "
                "Register one under /api/v1/custom-runners/.",
    },
    "skypilot": {
        "name": "SkyPilot (multi-cloud and Kubernetes/Slurm)", "provider": "SkyPilot", "kind": "skypilot",
        "manifest": "skypilot-yaml", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": _SKYPILOT_CLASSES,
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a SkyPilot task YAML across 20+ clouds plus Kubernetes and Slurm (AWS, GCP, Azure, OCI, "
                "CoreWeave, Nebius, Lambda, RunPod, Fluidstack, DigitalOcean, Vast, Kubernetes, Slurm and more). "
                "Requires SkyPilot installed and cloud credentials from .env; not every vendor is SkyPilot-enabled, "
                "so validate the provider before export.",
    },
    "runpod-clusters": {
        "name": "RunPod Instant Clusters (API v2)", "provider": "RunPod", "kind": "runpod-clusters",
        "manifest": "runpod-clusters-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["a100-sxm-80", "h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Self-serve RunPod Instant Clusters: 2-8 nodes (16-64 GPUs) on demand, larger clusters up to 512 "
                "GPUs via sales; H100/H200/B200/B300/A100 nodes with 3.2 Tbps networking. Requires RUNPOD_API_KEY; "
                "API v2 POST /v2/clusters template.",
    },
    "together-clusters": {
        "name": "Together AI GPU Clusters", "provider": "Together AI", "kind": "together-clusters",
        "manifest": "together-clusters-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "gb200-nvl72-186", "gb300-nvl72-288", "rtxpro6000-96"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Together AI GPU clusters with 3.2 Tb/s InfiniBand: 8-256 GPUs on demand and up to 4,000+ GPUs "
                "reserved; choose KUBERNETES or SLURM at creation. Requires TOGETHER_API_KEY; GB200/GB300 are "
                "contact-sales.",
    },
    "lambda-1cc": {
        "name": "Lambda 1-Click Cluster", "provider": "Lambda", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "b200-sxm-180", "b300-sxm-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "1-Click Cluster reservations are handled in the Lambda console or via sales (no public "
                "provisioning API); minimum 16 GPUs, 2 weeks-1 year. Both Kubernetes JobSet and Slurm work on 1CC; "
                "this runtime exports the JobSet. LAMBDA_API_KEY is only for the on-demand Cloud API.",
    },
    "aws-sagemaker-hyperpod": {
        "name": "AWS SageMaker HyperPod", "provider": "AWS", "kind": "aws-sagemaker-hyperpod",
        "manifest": "sagemaker-hyperpod-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288", "gb200-nvl72-186"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a SageMaker HyperPod CreateCluster request (Eks or Slurm orchestrator) with ml.p5/p5e/"
                "p6-b200/p6-b300/p6e-gb200 instance groups, then render the JobSet or sbatch into the cluster. "
                "Credentials: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, optional AWS_SESSION_TOKEN and AWS_REGION "
                "(or AWS_DEFAULT_REGION / an IAM role). Capacity Blocks or UltraServer reservations are an AWS "
                "console/API step.",
    },
    "gcp-vertex": {
        "name": "Google Cloud Vertex AI", "provider": "Google Cloud", "kind": "gcp-vertex",
        "manifest": "vertex-customjob-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "gb200-nvl72-186", "gb300-nvl72-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a Vertex AI CustomJob request for A3 High/Mega H100, A3 Ultra H200, A4 B200 and A4X GB200. "
                "DWS Flex-start jobs have a maximum 7-day timeout; A4X/A4X Max (GB200/GB300) and A5X are "
                "capacity-reservation-only. Credentials: GOOGLE_APPLICATION_CREDENTIALS and GOOGLE_CLOUD_PROJECT "
                "(or gcloud ADC).",
    },
    "azure-ml": {
        "name": "Azure Machine Learning", "provider": "Microsoft Azure", "kind": "azure-ml",
        "manifest": "azure-ml-job-yaml", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export an Azure ML command job for ND H100 v5 / ND H200 v5 compute. GB200/GB300 multi-node is "
                "AKS/VM-centric (public preview, 4-GPU VMs in node pools of 18-node multiples): use the generic "
                "kubernetes runtime with GB200/GB300 instead. Credentials: AZURE_TENANT_ID, AZURE_CLIENT_ID, "
                "AZURE_CLIENT_SECRET, AZURE_SUBSCRIPTION_ID (plus resource group/workspace config).",
    },
    "fluidstack": {
        "name": "Fluidstack Clusters", "provider": "Fluidstack", "kind": "fluidstack",
        "manifest": "fluidstack-cluster-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "gb200-nvl72-186"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Reserved/sales-led Fluidstack managed Kubernetes or Slurm clusters with 3.2 Tb/s InfiniBand "
                "(8-10k+ GPUs by contract); headline rates are unverified for self-serve capacity, so get a "
                "confirmed quote. Requires FLUIDSTACK_API_KEY; Slurm provisioning may be support-assisted.",
    },
    "crusoe": {
        "name": "Crusoe Managed Kubernetes / Managed Slurm", "provider": "Crusoe", "kind": "crusoe",
        "manifest": "crusoe-cluster-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "mi300x-192", "mi355x-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a Crusoe cluster create request for Managed Kubernetes (CMK) or Managed Slurm with "
                "8-GPU InfiniBand node sets and an IB partition. Credentials: CRUSOE_ACCESS_KEY_ID, "
                "CRUSOE_SECRET_KEY, CRUSOE_DEFAULT_PROJECT (or CRUSOE_CLIENT_ID/CRUSOE_CLIENT_SECRET).",
    },
    "coreweave-cks": {
        "name": "CoreWeave Kubernetes Service (CKS)", "provider": "CoreWeave", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "gb200-nvl72-186", "gb300-nvl72-288", "rtxpro6000-96", "l40s-48"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a JobSet for a CoreWeave CKS cluster; create clusters via the CKS API (POST "
                "/v1beta1/cks/clusters) and NodePools (compute.coreweave.com/v1alpha1). GB200/GB300 NVL72 use "
                "4-GPU nodes and targetRacks with 18 nodes per rack. Credentials: COREWEAVE_API_TOKEN and "
                "KUBECONFIG for workloads (optional COREWEAVE_S3_ENDPOINT).",
    },
    "oci-hpc": {
        "name": "Oracle OCI HPC (Slurm)", "provider": "Oracle Cloud Infrastructure", "kind": "slurm",
        "manifest": "slurm-sbatch", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "gb200-nvl72-186", "gb300-nvl72-288", "mi300x-192", "mi355x-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export an sbatch script for an OCI HPC Stack (Terraform + Slurm) cluster; OKE compute-cluster "
                "node pools with a JobSet are the alternative. Bare-metal RDMA cluster networks/compute clusters "
                "are provisioned before job submission and quotas are sales/limit-driven. Credentials: OCI_CLI_* "
                "or OCI_CONFIG_FILE/OCI_CLI_PROFILE.",
    },
    "modal": {
        "name": "Modal Clusters", "provider": "Modal", "kind": "modal",
        "manifest": "modal-app-py", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["b300-sxm-288", "b200-sxm-180", "h200-sxm-141", "h100-sxm-80",
                        "rtxpro6000-96", "a100-sxm-80", "a100-sxm-40", "l40s-48", "l4-24", "t4-16"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a Python Modal app using @app.function plus @modal.clustered (up to 32 nodes / 256 GPUs "
                "with RDMA; gang-scheduled serverless). Exact clustered API is version-sensitive—verify against "
                "Modal docs before deploy. Credentials: MODAL_TOKEN_ID and MODAL_TOKEN_SECRET.",
    },
    "vast": {
        "name": "Vast.ai marketplace instance", "provider": "Vast.ai", "kind": "vast",
        "manifest": "vast-instance-json", "multi_node": False, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "rtxpro6000-96", "l40s-48"],
        "can_train": True, "pilot_only": True, "status": "manifest_export",
        "note": "Marketplace single-node pilot only: hosts vary, interrupts are common and there is no guaranteed "
                "InfiniBand fabric (clusters only where hosts are local-networked). Requires VAST_API_KEY; search "
                "offers first and replace the offer id placeholder.",
    },
    "sfcompute": {
        "name": "SF Compute market blocks", "provider": "SF Compute", "kind": "sfcompute",
        "manifest": "sfcompute-order-json", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Buy H100/H200 blocks on the SF Compute market: 8-GPU nodes, 3.2 Tb/s fully interconnected "
                "InfiniBand, 8-2,048+ GPUs depending on the order book; delivery is market-dependent. Requires "
                "SF_API_KEY (some CLI tooling also accepts SF_BEARER_TOKEN). B300 is advertised but not verified.",
    },
    "dstack": {
        "name": "dstack task/fleet", "provider": "dstack", "kind": "dstack",
        "manifest": "dstack-task-yaml", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": _ALL_ACCELERATORS,
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a dstack task/fleet YAML (dstack apply) across configured backends such as AWS, GCP, "
                "Nebius, RunPod, Crusoe, Kubernetes or bare metal; use placement cluster for InfiniBand fleets. "
                "Per-backend credentials come from .env; validate backend coverage and exact env names for your "
                "dstack version.",
    },
    "hyperstack": {
        "name": "Hyperstack (Kubernetes)", "provider": "Hyperstack", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-pcie-80", "h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "l40-48", "l40s-48", "rtxpro6000-96"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a Kubernetes JobSet on Hyperstack Kubernetes or reserved dedicated clusters; on-demand "
                "multi-node fabric details are thin, so verify InfiniBand/RDMA before planning frontier runs "
                "(SkyPilot does not list Hyperstack in its current docs). Reserved clusters are via sales/request. "
                "Requires HYPERSTACK_API_KEY.",
    },
    "digitalocean": {
        "name": "DigitalOcean GPU Droplets (SkyPilot)", "provider": "DigitalOcean", "kind": "skypilot",
        "manifest": "skypilot-yaml", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b300-sxm-288", "mi300x-192", "mi325x-256",
                        "l40s-48", "rtx6000ada-48"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a SkyPilot task YAML; DigitalOcean GPU Droplets are SkyPilot-supported, but multi-node is "
                "support-gated (multiples of 8 GPUs, manual NCCL/RoCE setup; B300 on rail-optimized RoCE fabric in "
                "MKC1). Requires DIGITALOCEAN_TOKEN. Paperspace is legacy console only (PAPERSPACE_API_KEY).",
    },
    "ibm-cloud": {
        "name": "IBM Cloud (IKS/ROKS)", "provider": "IBM Cloud", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b300-sxm-288", "mi300x-192"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a JobSet for IKS/ROKS GPU worker nodes, or self-managed Slurm on IBM Cloud VPC VMs. H200 "
                "is select-availability (allowlist) and B300 is sales/request; not a first-line frontier option. "
                "Requires IBMCLOUD_API_KEY (or IC_API_KEY) and IBMCLOUD_REGION.",
    },
    "scaleway": {
        "name": "Scaleway (SkyPilot)", "provider": "Scaleway", "kind": "skypilot",
        "manifest": "skypilot-yaml", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-pcie-80", "h100-sxm-80", "b300-sxm-288", "l4-24", "l40s-48"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a SkyPilot task YAML for Scaleway GPU instances; SkyPilot Scaleway support is unverified—"
                "verify before relying on it. GPU Cluster On Demand (16-504 H100 SXM, Spectrum-X) is request-led "
                "and human-assisted. Requires SCW_ACCESS_KEY, SCW_SECRET_KEY, SCW_DEFAULT_PROJECT_ID, "
                "SCW_DEFAULT_ZONE and SCW_DEFAULT_REGION.",
    },
    "verda": {
        "name": "Verda (formerly DataCrunch)", "provider": "Verda", "kind": "skypilot",
        "manifest": "skypilot-yaml", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288", "gb300-nvl72-288",
                        "rtxpro6000-96", "l40s-48", "rtx6000ada-48", "a100-sxm-80"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Export a SkyPilot task YAML (Verda has a SkyPilot integration). Instant clusters of 16-64 GPUs "
                "with InfiniBand are sales-assisted/on request; Finland/EU data centers. Requires "
                "VERDA_CLIENT_ID and VERDA_CLIENT_SECRET.",
    },
    "prime-intellect": {
        "name": "Prime Intellect Compute", "provider": "Prime Intellect", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "rtxpro6000-96", "l40s-48", "a100-sxm-80"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner: Prime Intellect is an aggregator/marketplace (1-256 GPUs "
                "on demand, dedicated clusters via API/team). Verify which underlying provider, fabric and SLA "
                "serve each cluster; not a guaranteed frontier SLA. Requires PRIME_API_KEY.",
    },
    "tensorwave": {
        "name": "TensorWave (AMD)", "provider": "TensorWave", "kind": "slurm",
        "manifest": "slurm-sbatch", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["mi300x-192", "mi325x-256", "mi355x-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "AMD-only bare metal with tenant Slurm or Kubernetes; there is no public self-serve cluster API "
                "(access via SSH/LDAP and scheduler, reserved contracts). 3.2 Tb/s RoCEv2 fabric; budget for "
                "ROCm/RCCL porting and full 8-GPU nodes.",
    },
    "jarvislabs": {
        "name": "Jarvis Labs", "provider": "Jarvis Labs", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "rtxpro6000-96",
                        "a100-sxm-80", "a100-sxm-40", "l4-24"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner (SDK/CLI `jl`): single-node 1-8 GPU instances are "
                "self-serve; multi-node reserved clusters are sales-led with InfiniBand and cluster API "
                "automation is unverified. Requires JL_API_KEY (or JARVISLABS_API_KEY).",
    },
    "yotta": {
        "name": "Yotta Labs", "provider": "Yotta", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "a100-sxm-80", "rtxpro6000-96", "rtx6000ada-48"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner; Yotta Labs is an India-focused cloud (Mumbai/Noida). API "
                "cluster automation beyond single instances is unverified; verify bare-metal/Slurm cluster terms "
                "and interconnect before planning frontier runs. Requires YOTTA_API_KEY (X-API-KEY header).",
    },
    "e2e-networks": {
        "name": "E2E Networks", "provider": "E2E Networks", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "a100-sxm-40", "a100-sxm-80",
                        "rtxpro6000-96", "l40s-48", "l4-24"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner; E2E Networks offers 1-8 GPU instances self-serve in India, "
                "but multi-node fabric (InfiniBand/RoCE) and cluster automation are unverified. Requires "
                "E2E_NETWORKS_API_KEY and E2E_NETWORKS_AUTH_TOKEN (optional E2E_NETWORKS_PROJECT_ID).",
    },
    "ovhcloud": {
        "name": "OVHcloud Public Cloud", "provider": "OVHcloud", "kind": "custom",
        "manifest": "custom-runner", "multi_node": False, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-pcie-80", "h200-sxm-141", "b300-sxm-288", "a100-sxm-80", "l40s-48", "l4-24"],
        "can_train": True, "pilot_only": True, "status": "manifest_export",
        "note": "Requires a registered custom runner; OVHcloud sells instances only with no managed multi-node "
                "cluster product and no documented InfiniBand fabric (H200 is two 4-GPU NVLink groups, up to 25 "
                "Gbps Ethernet). Pilot/EU-sovereign small clusters only—not frontier. Credentials: OVH_ENDPOINT, "
                "OVH_APPLICATION_KEY, OVH_APPLICATION_SECRET, OVH_CONSUMER_KEY.",
    },
    "nscale": {
        "name": "Nscale (NKS reserved clusters)", "provider": "Nscale", "kind": "kubernetes",
        "manifest": "k8s-jobset", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180",
                        "gb200-nvl72-186", "gb300-nvl72-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Reserved/private cloud with NKS managed Kubernetes, Slurm or bare metal, including GB300/GB200 "
                "NVL72 by reservation; quote-only with no public price list and no clearly documented public API "
                "token convention—contract and credentials are sales-led. Verify terms before planning.",
    },
    "baseten": {
        "name": "Baseten Training", "provider": "Baseten", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288",
                        "gb300-nvl72-288", "rtxpro6000-96", "a100-sxm-80", "l40s-48", "l4-24"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner: Baseten is a managed Training API (node_count, accelerator "
                "type/count, optional RDMA fabric), not raw cluster rental; good for managed fine-tuning and some "
                "pretraining, not arbitrary frontier topology. Requires BASETEN_API_KEY.",
    },
    "fireworks": {
        "name": "Fireworks Dedicated Training", "provider": "Fireworks AI", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180", "b300-sxm-288", "gb300-nvl72-288"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner: Fireworks Dedicated Training is consultation/provisioned "
                "by Fireworks Labs (default quota about 32 GPUs per accelerator type), not a raw cluster API; "
                "suited to managed post-training/pilot, not frontier from-scratch cluster control. Requires "
                "FIREWORKS_API_KEY.",
    },
    "genesiscloud": {
        "name": "Genesis Cloud (high risk)", "provider": "Genesis Cloud", "kind": "custom",
        "manifest": "custom-runner", "multi_node": True, "max_gpus_per_node": 8, "default_gpus_per_node": 8,
        "gpu_classes": ["h100-sxm-80", "h200-sxm-141", "b200-sxm-180"],
        "can_train": True, "pilot_only": False, "status": "manifest_export",
        "note": "Requires a registered custom runner. High risk: third-party registry reporting (unverified) "
                "says the German entity is in liquidation despite the pricing page still listing GPUs; do not "
                "recommend or plan production on it without written confirmation. Env names: GENESISCLOUD_TOKEN "
                "(Terraform/Go) and GENESISCLOUD_API_KEY (Python SDK).",
    },
}

CUSTOM_RUNNER_KINDS = ("slurm", "kubernetes", "ssh", "torchrun", "command")
RUNNER_PLACEHOLDERS = ("bundle_dir", "nodes", "gpus_per_node", "world_size", "tensor", "pipeline", "expert", "context", "data", "job_name")
MAX_RUNNER_TEMPLATE = 4000


def accelerator_rows() -> list[dict[str, Any]]:
    return [{"id": key, **value} for key, value in ACCELERATORS.items()]


def runtime_rows() -> list[dict[str, Any]]:
    return [{"id": key, **value} for key, value in RUNTIMES.items()]


def get_accelerator(identifier: Any) -> dict[str, Any]:
    if not isinstance(identifier, str) or identifier not in ACCELERATORS:
        raise ValueError(f"Unknown accelerator '{identifier}'. Choose one of: {', '.join(ACCELERATORS)}.")
    return {"id": identifier, **ACCELERATORS[identifier]}


def get_runtime(identifier: Any) -> dict[str, Any]:
    if not isinstance(identifier, str) or identifier not in RUNTIMES:
        raise ValueError(f"Unknown runtime '{identifier}'. Choose one of: {', '.join(RUNTIMES)}.")
    return {"id": identifier, **RUNTIMES[identifier]}


def catalog() -> dict[str, Any]:
    from modelanvil.runners.training.frontier.readiness import readiness

    return {
        "schema_version": "modelanvil.frontier-catalog.v1",
        "as_of": AS_OF,
        "pricing_note": "Accelerator prices are Dec 2026 planning references (public list rates observed 28-30 Dec 2026), not live quotes or procurement quotes. Pass hourly_rate_per_gpu to use your own.",
        "accelerators": accelerator_rows(),
        "runtimes": runtime_rows(),
        "custom_runner_kinds": list(CUSTOM_RUNNER_KINDS),
        "runner_placeholders": list(RUNNER_PLACEHOLDERS),
        "readiness": readiness(),
    }


__all__ = [
    "ACCELERATORS", "AS_OF", "CUSTOM_RUNNER_KINDS", "RUNTIMES", "RUNNER_PLACEHOLDERS",
    "accelerator_rows", "catalog", "get_accelerator", "get_runtime", "runtime_rows",
]
