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
        "note": "Kubernetes JobSet, Slurm, SkyPilot YAML, pilot notebooks/pods, custom-runner scripts and vendor cluster templates (RunPod clusters, Together, AWS SageMaker HyperPod, Google Vertex, Azure ML, Fluidstack, Crusoe, Modal, Vast, SF Compute, dstack) are generated from a saved plan. Nothing is provisioned over a network and the templates wait for a trainer command that is not built.",
        "evidence": ["modelanvil/runners/training/frontier/manifests.py", "modelanvil/runners/training/frontier/catalog.py"],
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
        "note": "A bounded byte-level BPE trainer exists: deterministic most-frequent-pair merges from the 260-token byte vocabulary up to 4,096 tokens, exact UTF-8 round-trip, digest-protected tokenizer artifact, CLI and tokenized corpus integration. Trained tokenizers can be published as immutable, versioned TokenizerVersion rows through the API (POST /api/v1/tokenizers/train-bpe/) with a committed stored artifact protected by byte SHA-256 and tokenizer digest; the stored artifact is served and verified at GET /api/v1/tokenizers/{id}/artifact/. Still missing: frontier-scale vocabulary training performance, special/chat template handling, vocabulary evaluation, and automatic binding of published tokenizer versions to frontier plans/models.",
        "evidence": ["modelanvil/runners/training/frontier/tokenizer_bpe.py",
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
        "note": "A tokenized sharded corpus writer/reader exists: little-endian uint16/uint32 shards, checksummed manifest, train/validation split, memory-mapped windows and deterministic sampling. A single-process streaming mixture pipeline (corpus_pipeline.py, scripts/prepare_frontier_corpus.py) reads weighted JSONL document sources, normalizes text, applies configurable quality filters (length, word count, control characters, duplicate lines, repeated words), exact normalized dedup, deterministic MinHash-LSH near-duplicate detection, weighted deterministic source scheduling, byte or BPE tokenization with document separators and streamed checksummed train/validation shards with manifest stats. Still missing for frontier scale: external-memory/distributed trillion-token processing, shard prefetching, stronger quality classifiers/benchmark validation, and canonical cross-dataset URL/fingerprint dedup; dedup state grows with unique documents.",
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
        "note": "A real multi-process PyTorch trainer starts from scratch: random init from the architecture document, deterministic token sampling from tokenized shards, data-parallel DDP, flat full-shard FSDP (parameters, gradients and optimizer state sharded), Megatron-style tensor model parallelism (attention heads/KV heads and MLP/expert weights split across a TP group), sequence context parallelism (each rank in a CP group projects its local token chunk, all-gathers full-sequence K/V, attends local queries causally and averages gradients over the CP group; combined with tensor parallelism as TP x CP x DP, with TP-sharded layers, CP groups per TP rank, CP-then-TP-aware loss/norm reduction and per-rank checkpoints), pipeline parallelism (GPipe or non-interleaved 1F1B schedule selectable via pipeline_schedule/--pipeline-schedule: layers split across PP stages, activations/gradients sent stage to stage, 1F1B alternating backward/forward after warmup with async sends, stage-local MoE auxiliary losses backpropagated through the stage graph, tied embedding/output weights synchronized by exchanging gradients between first and last stages, gradients averaged over data-parallel replicas and clipped with a norm reduced across the pipeline group; tensor+pipeline combined layout TP x PP x DP is supported with TP-sharded stage layers, TP-aware loss/parameter/norm reductions and pipeline communication between matching TP ranks) and expert parallelism for MoE models (routed experts split across an EP group with all-reduced expert outputs, EP-summed router gradients; shared experts and owned experts tensor-sharded across a TP group when combined as TP x EP x DP with TP-aware parameter/norm reductions, per-rank checkpoints), each combined with data parallelism over the remaining ranks, and validation averaging. Demonstrated on 2 CPU processes (TP=2, CP=2 match single-process loss and parameter count; PP=2 dense/tied/MoE matches single-process final losses and parameter counts; EP=2 MoE with and without shared experts matches single-process losses and parameter counts) and 4 CPU processes (TP=2 x DP=2, CP=2 x DP=2, PP=2 x DP=2, EP=2 x DP=2, TP=2 x PP=2 dense/tied/MoE, TP=2 x CP=2 dense/tied/MoE and TP=2 x EP=2 MoE with shared experts matching single-process losses and parameter counts). NOT yet built or qualified: interleaved pipeline schedules (multiple virtual chunks per stage), pipeline activation checkpointing, combining EP with CP/PP or other layouts beyond TP x PP x DP, TP x CP x DP and TP x EP x DP, high-performance kernels, GPU/multi-node hardware qualification and frontier-scale runs.",
        "evidence": ["modelanvil/runners/training/frontier/distributed.py",
                     "scripts/frontier_distributed_pretrain.py",
                     "modelanvil/runners/training/frontier/test_distributed_runtime.py",
                     "modelanvil/runners/training/frontier/submission.py"],
    },
    {
        "id": "pretraining_recovery",
        "name": "Multi-node distributed checkpointing and recovery",
        "state": "partial",
        "blocks_execution": True,
        "note": "Distributed checkpoints save per-rank FSDP, tensor-parallel, pipeline or expert-parallel shards, or one replicated file for DDP/context runs, with SHA-256 checksums and digest-protected metadata, and resume bit-exactly on the same world size and model-parallel size (verified on 2 CPU processes for FSDP, TP, CP, pipeline and expert; 4 processes for TP=2 x DP=2, CP=2 x DP=2, PP=2 x DP=2 and EP=2 x DP=2; a changed TP, CP, PP or EP size is refused). Offline resharding (checkpoint_reshard.py, scripts/reshard_checkpoint.py) converts ddp/fsdp checkpoints to a different data-parallel world size, tensor-parallel checkpoints to a new TP x DP layout, and standalone (TP=1) pipeline checkpoints to a new PP x DP layout by merging/re-splitting FSDP flat shards, TP column/row parameter and optimizer-moment shards, or mapping pipeline stage parameters/moments to canonical global names and repartitioning stages, with rewritten checksums and metadata; cross-world FSDP/TP/PP resume is verified (round-trip restores identical losses and, for TP/PP, model/optimizer tensors). Still missing: online elastic node-failure recovery, resharding CP/EP or combined TP+PP layouts, cross-strategy conversion, asynchronous saves and GPU/remote-storage qualification.",
        "evidence": ["modelanvil/runners/training/frontier/distributed.py",
                     "modelanvil/runners/training/frontier/test_distributed_runtime.py"],
    },
    {
        "id": "post_training",
        "name": "Frontier post-training (SFT, preference optimization, RL)",
        "state": "partial",
        "blocks_execution": True,
        "note": "Bounded CPU and Apple alignment recipes exist for small models (full SFT, DPO, reward models, RLOO, GRPO). No recipe is qualified at frontier scale.",
        "evidence": ["modelanvil/runners/training/hf_runtime.py"],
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
        "note": "Planning and launch templates can be used today. A frontier model cannot yet be trained end to end by this platform; the blocking gaps are the work that remains.",
    }


def blocking_gaps() -> list[str]:
    return readiness()["blocking_gaps"]


__all__ = ["STAGES", "STATES", "blocking_gaps", "readiness"]
