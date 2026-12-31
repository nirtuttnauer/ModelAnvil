"""What the platform can and cannot do yet on the road to a frontier model.

Kept as data so the planner, the API and the docs say the same thing. ``implemented``
means the named code exists and is covered by tests; it never means a frontier training
run happened. Every plan carries the stages that still block execution.
"""
from __future__ import annotations

from typing import Any

STAGES: tuple[dict[str, Any], ...] = (
    {
        "id": "scaling_planning",
        "name": "Architecture arithmetic and cluster scaling planner",
        "state": "implemented",
        "blocks_execution": False,
        "note": "Dense, MoE, MLA, sliding-window, linear-attention hybrid, interleaved MoE, QK-norm, sink and MTP parameter/FLOP counts; sizing from 10M to 5T parameters; capacity advice; distributed memory, time, cost, data and checkpoint estimates. Arithmetic is approximate and is not a substitute for a measured run.",
        "evidence": ["modelanvil/runners/training/frontier/spec.py", "modelanvil/runners/training/frontier/planner.py",
                     "modelanvil/runners/training/frontier/sizing.py", "modelanvil/runners/training/frontier/capacity.py"],
    },
    {
        "id": "launch_bundles",
        "name": "Rented and own-cluster launch bundle export",
        "state": "implemented",
        "blocks_execution": False,
        "note": "Supported FSDP2 plans include pretrain.sh to inspect, prepare data, train, instruction-tune, preference-align, resume and generate on your machines. Provider jobs remain templates. No infrastructure is provisioned during export.",
        "evidence": ["modelanvil/runners/training/frontier/scratch_script.py",
                     "modelanvil/runners/training/frontier/manifests.py", "modelanvil/runners/training/frontier/catalog.py"],
    },
    {
        "id": "custom_runners",
        "name": "Custom runner registry for an owned cluster",
        "state": "implemented",
        "blocks_execution": False,
        "note": "Store a command template per project or tenant and fill it from a saved plan's parallelism and cluster shape. Secret variables are named only; values stay in the server's gitignored .env, loaded into the process environment at startup.",
        "evidence": ["modelanvil/compute/models.py", "modelanvil/compute/views.py", "modelanvil/core/env_file.py",
                     "modelanvil/api/views/_training/frontier.py", "modelanvil/runners/training/frontier/custom_runner.py"],
    },
    {
        "id": "scratch_pilot_pretraining",
        "name": "From-scratch pretraining pilot (bounded CPU reference)",
        "state": "implemented",
        "blocks_execution": False,
        "note": "A real single-process CPU/NumPy pretraining pilot starts from random initialization, tokenizes plain text into held-out train/validation windows, trains a decoder-only transformer with exact gradients and AdamW, resumes bit-exactly from checkpoints and exports a Safetensors bundle the existing runtime verifies and generates from. Bounded to 4 layers, 32 hidden, 64 context tokens, 1,000 steps and 2 MiB of text; it is not multi-node, GPU, or frontier-scale pretraining.",
        "evidence": ["modelanvil/runners/training/frontier/pretrain_pilot.py",
                     "modelanvil/runners/training/frontier/test_pretrain_pilot.py",
                     "scripts/run_frontier_pilot.py"],
    },
    {
        "id": "architecture_registry",
        "name": "From-scratch model instantiation for planned frontier architectures",
        "state": "partial",
        "blocks_execution": True,
        "note": "The distributed PyTorch runtime instantiates dense GQA/MQA/MHA transformers (RoPE, RMSNorm, SwiGLU, tied embeddings, optional QK-norm) and MoE models (routed + shared experts, first-dense/interleaved layout) from the architecture document with random initialization. MLA, linear-attention hybrids, sliding-window layers, per-layer inventories, MTP/encoder/Engram buckets and generative-media architectures are not instantiated yet; the bounded CPU pilot covers only its tiny byte-level shape.",
        "evidence": ["modelanvil/runners/training/frontier/distributed.py",
                     "modelanvil/runners/training/frontier/test_distributed_runtime.py"],
    },
    {
        "id": "tokenizer_training",
        "name": "Tokenizer training and versioned vocabulary",
        "state": "partial",
        "blocks_execution": True,
        "note": "The CLI trains native byte-level BPE vocabularies including the 131,072-token tier from a text sample. The corpus and FSDP2 checkpoint bind the tokenizer by digest. The API publishes bounded reference BPE versions with up to 4,096 tokens. Published version selection, chat templates and vocabulary quality evaluation remain open.",
        "evidence": ["modelanvil/runners/training/frontier/tokenizer_fast.py",
                     "modelanvil/runners/training/frontier/tokenizer_bpe.py",
                     "modelanvil/runners/training/frontier/tokenizer_registry.py",
                     "scripts/train_frontier_tokenizer.py",
                     "modelanvil/runners/training/frontier/test_tokenizer_bpe.py",
                     "modelanvil/runners/training/frontier/test_tokenizer_registry.py"],
    },
    {
        "id": "corpus_pipeline",
        "name": "Trillion-token corpus pipeline",
        "state": "partial",
        "blocks_execution": True,
        "note": "Weighted JSONL sources, quality filters, a temporary SQLite exact and MinHash index, streamed shards, distributed checksums and bounded memory mapping are available. Preparation is single-process. Trillion-token throughput, distributed ingestion, prefetching and benchmark decontamination remain unverified.",
        "evidence": ["modelanvil/runners/training/frontier/corpus_shards.py",
                     "modelanvil/runners/training/frontier/corpus_pipeline.py",
                     "scripts/prepare_frontier_corpus.py",
                     "scripts/build_frontier_corpus.py",
                     "modelanvil/runners/training/frontier/test_corpus_shards.py",
                     "modelanvil/runners/training/frontier/test_corpus_pipeline.py"],
    },
    {
        "id": "distributed_pretraining",
        "name": "Multi-node distributed pretraining trainer",
        "state": "partial",
        "blocks_execution": True,
        "note": "The PyTorch trainer starts from random weights. FSDP2 initializes rank-local shards, gathers decoder blocks and groups of experts, recomputes activations and chunks the output loss. DDP, flat FSDP, tensor, pipeline, context and expert parallel reference paths remain available. Small CPU runs are tested. GPU clusters, combinations of FSDP2 with other axes and frontier throughput remain unverified.",
        "evidence": ["modelanvil/runners/training/frontier/full_shard.py",
                     "modelanvil/runners/training/frontier/runtime_config.py",
                     "modelanvil/runners/training/frontier/test_scratch_workflow.py",
                     "modelanvil/runners/training/frontier/distributed.py",
                     "scripts/frontier_distributed_pretrain.py",
                     "modelanvil/runners/training/frontier/test_distributed_runtime.py",
                     "modelanvil/runners/training/frontier/submission.py"],
    },
    {
        "id": "pretraining_recovery",
        "name": "Multi-node distributed checkpointing and recovery",
        "state": "partial",
        "blocks_execution": True,
        "note": "FSDP2 writes checksummed Safetensors weights and AdamW shards, tokenizer and atomic generation metadata. Recovery and greedy generation use the original worker count. CPU recovery matches uninterrupted training. Offline conversion covers the older flat FSDP, DDP, tensor and standalone pipeline checkpoints. Online elastic recovery and asynchronous saves remain open.",
        "evidence": ["modelanvil/runners/training/frontier/shard_checkpoint.py",
                     "modelanvil/runners/training/frontier/test_scratch_workflow.py",
                     "scripts/generate_frontier.py",
                     "modelanvil/runners/training/frontier/distributed.py",
                     "modelanvil/runners/training/frontier/test_distributed_runtime.py"],
    },
    {
        "id": "post_training",
        "name": "Frontier post-training (SFT, preference optimization, RL)",
        "state": "partial",
        "blocks_execution": True,
        "note": "Scratch FSDP2 checkpoints can be instruction-tuned on assistant demonstrations and aligned with DPO on preference pairs, with held-out evaluation, greedy answer checks, checkpoint recovery and chat generation. Bounded CPU and Apple alignment recipes remain available for small models. Small CPU runs are tested; no frontier-scale GPU run, reward-model RLHF, verifier RL or safety evaluation is qualified.",
        "evidence": ["modelanvil/runners/training/frontier/post_training.py",
                     "modelanvil/runners/training/frontier/post_data.py",
                     "modelanvil/runners/training/frontier/decoding.py",
                     "modelanvil/runners/training/frontier/test_post_training.py",
                     "scripts/posttrain_frontier.py",
                     "modelanvil/runners/training/hf_runtime.py"],
    },
    {
        "id": "frontier_evaluation",
        "name": "Frontier-scale evaluation, safety and red-teaming",
        "state": "partial",
        "blocks_execution": True,
        "note": "Held-out comparison and decision reports exist for small task models. There is no broad capability, safety or red-team evaluation suite for a foundation model.",
        "evidence": ["modelanvil/runners/training/hf_runtime.py"],
    },
    {
        "id": "generative_media_training",
        "name": "Generative media training (image, video and music models)",
        "state": "partial",
        "blocks_execution": True,
        "note": "Three bounded CPU/NumPy rectified-flow pilots exist: an image pilot (media_pilot.py, scripts/run_frontier_media_pilot.py, POST /api/v1/training-runs/frontier-media-pilot/) on 4-16 px RGB P6 PPM images (2-32 images); an audio/music waveform pilot (audio_pilot.py, scripts/run_frontier_audio_pilot.py, POST /api/v1/training-runs/frontier-audio-pilot/) on mono 16-bit PCM WAV clips (64-512 samples, 4-48 kHz, 2-32 clips); and a video pilot (video_pilot.py, scripts/run_frontier_video_pilot.py, POST /api/v1/training-runs/frontier-video-pilot/) on 2-16 clips of 2-8 RGB PPM frames (4-8 px). All train a small MLP velocity field from scratch with exact hand-written gradients, global clipping, AdamW, digest-protected bit-exact resume, Euler sampling to P6 PPM / 16-bit WAV / PPM frame sequences, CLI and API. Planning arithmetic/presets still cover image (Nano Banana class), video (Kling class) and music (Suno class) envelopes. Still missing: VAE/latent space, convolutional or DiT/transformer backbone, temporal motion modeling, text/image/audio conditioning, audio codec/latent music model, stereo/arrangement modeling, real datasets and evaluators, real video codecs/long video, GPU/scale training; the media presets remain planning envelopes.",
        "evidence": ["modelanvil/runners/training/frontier/media.py",
                     "modelanvil/runners/training/frontier/media_pilot.py",
                     "modelanvil/runners/training/frontier/audio_pilot.py",
                     "modelanvil/runners/training/frontier/video_pilot.py",
                     "scripts/run_frontier_media_pilot.py",
                     "scripts/run_frontier_audio_pilot.py",
                     "scripts/run_frontier_video_pilot.py",
                     "modelanvil/runners/training/frontier/test_media_pilot.py",
                     "modelanvil/runners/training/frontier/test_audio_pilot.py",
                     "modelanvil/runners/training/frontier/test_video_pilot.py"],
    },
    {
        "id": "cluster_provisioning",
        "name": "Live cluster provisioning from this server",
        "state": "partial",
        "blocks_execution": False,
        "note": "The compute layer rents single-node workers through connectors (RunPod pods, Kubernetes Jobs, Slurm jobs, local processes) for existing runtimes. It does not yet provision a multi-node cluster or submit a frontier job itself; plans export jobs you apply on your runtime.",
        "evidence": ["modelanvil/compute/runpod.py", "modelanvil/compute/kubernetes.py", "modelanvil/compute/slurm.py"],
    },
)

STATES = ("implemented", "partial", "not_built")


def readiness() -> dict[str, Any]:
    rows = [dict(stage) for stage in STAGES]
    blockers = [stage["id"] for stage in rows if stage["blocks_execution"] and stage["state"] != "implemented"]
    return {
        "schema_version": "modelanvil.frontier-readiness.v1",
        "frontier_execution_ready": not blockers,
        "blocking_gaps": blockers,
        "stages": rows,
        "note": "Small CPU runs cover tokenizer training through instruction tuning, preference alignment and text generation. The largest model has passed a shape check only. Test memory, recovery and throughput on your hardware before scaling up.",
    }


def blocking_gaps() -> list[str]:
    return readiness()["blocking_gaps"]


__all__ = ["STAGES", "STATES", "blocking_gaps", "readiness"]
