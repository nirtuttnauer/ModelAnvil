# Frontier foundation-model planning

ModelAnvil can plan a language model trained from scratch at any size, from a small
10M-parameter model to a frontier planning envelope. The layer lives inside the existing
training runners at `modelanvil/runners/training/frontier/`, not in a separate Django
app. Saved plans are `runners.FrontierPlan` (`runners/0041_frontierplan.py`) and custom
runners are `compute.FrontierRunner` (`compute/0004_frontierrunner.py`).

What works today: architecture arithmetic for dense, MoE, MLA, sliding-window, linear
hybrid and interleaved MoE models; planning envelopes for generative image, video and
music models; sizing to a parameter target for language models; distributed cluster
plans; a catalog of 20 reference accelerators and 37 runtimes; flavored configuration in
[`frontier.toml`](../../frontier.toml); tenant and project custom runners; capacity
advice; saved plans; and launch bundle templates for rented, hyperscaler, marketplace,
orchestrator and owned-cluster runtimes. The API actions are on the existing
training-runs resource and a custom-runners resource. The Training page has a **From
scratch** tab (`web/src/components/training/FrontierTraining.tsx`, backed by
`web/src/api/frontier.ts`) for language tiers, sized language plans, the three generative
media presets, architecture patterns, capacity, saved plans, bundles and custom runners.
The From-scratch model picker includes the media presets, and the tokens input is
disabled for media presets because media plans take samples and use the preset default.
Supported scratch plans also export tokenizer and corpus preparation, FSDP2
pretraining, SFT instruction tuning, DPO preference alignment and chat generation.

Background research is in [LLM architectures as of December 2026](llm-architecture-research-2026-12.md)
and [GPU vendors and training runtimes for LLM pretraining (December 2026)](gpu-vendor-research-2026-12.md).

## Train a language model from scratch

In **Training → From scratch**, choose a dense or MoE tier, set the cluster and
preview the plan. The API equivalent is `POST /api/v1/training-runs/frontier-plan/`
with `include_bundle: true`. A feasible pure FSDP2 plan with supported architecture,
bf16 precision and ZeRO stage 3 includes `bundle.files["pretrain.sh"]`. The same
file is available from a saved plan. Unsupported layouts return a null
`bundle.scratch.entrypoint` and explanations in `bundle.scratch.reasons`.

Download the script. It embeds the architecture, world size, token budget in
steps, batch settings, activation checkpointing, checkpoint schedule and
post-training defaults. These commands use `pretrain.sh` as the local filename.
Run the script from the root of a ModelAnvil checkout with a Python environment
containing `requirements.gpu.txt` and a PyTorch build for your hardware.

```sh
# Check module shapes on one machine without loading any training data or allocating weights.
bash pretrain.sh inspect

# Optional. Prove the workflow on this machine using a separate 123,712-parameter model.
bash pretrain.sh demo output/tiny-demo

# Run once. Use UTF-8 text for the tokenizer sample and one {"text":"..."} per JSONL line.
bash pretrain.sh prepare tokenizer-sample.txt documents.jsonl /shared/corpus

# Run on every node. For multiple nodes, set MASTER_ADDR to the host of node 0
# and set NODE_RANK to the zero-based node index on each machine.
bash pretrain.sh train /shared/corpus/manifest.json /shared/trial --stop-after 1
bash pretrain.sh train /shared/corpus/manifest.json /shared/trial --resume /shared/trial/checkpoint
bash pretrain.sh generate /shared/trial/checkpoint "The blue fox" --max-new-tokens 32

# Instruction tuning (SFT) then preference alignment (DPO) on a completed run.
bash pretrain.sh posttrain /shared/trial/checkpoint /shared/instructions /shared/post
bash pretrain.sh posttrain /shared/trial/checkpoint /shared/instructions /shared/post --resume
bash pretrain.sh generate /shared/post/dpo/checkpoint "What did the orange fox find?" --max-new-tokens 32
```

Use the same shared filesystem and worker count for training, restart,
post-training and generation. Training and generation default to CUDA, one
worker per configured GPU. For a **small** CPU test set `FRONTIER_DEVICE=cpu`.
Choose a plan with more than one step for the restart example. A one-step trial
still allocates the entire distributed model and optimizer. Start hardware
testing on a reduced model before using the full target. The script does not
rent machines.

The `demo` command runs a two-worker CPU test from raw synthetic stories
through pretraining, instruction tuning, DPO preference alignment and a chat
reply. Use a new directory. The sample and tokenizer, corpus, instruction data,
checkpoints, `run/metrics.json`, `generation.json`, `posttraining.json` and
`chat.json` stay there. The small model learns a repeated sentence structure
and a narrow question-answer pattern. This demonstrates the training and
post-training workflow and tells us little about general language ability.
You can also run `python scripts/demo_frontier_scratch.py output/tiny-demo`
directly from the checkout.

This API request creates the same two-worker MoE architecture.
It has 123,712 parameters and runs 500 optimizer steps. The tokenizer sample
must contain enough diverse, repeated text to learn 384 tokens. Include enough
distinct training documents to fill both splits after filtering.

```json
{
  "model": {
    "layers": 2, "hidden": 64, "heads": 4, "kv_heads": 2, "head_dim": 16,
    "intermediate": 128, "vocab": 384, "context": 512, "tied": true,
    "experts": 8, "active_experts": 2, "expert_intermediate": 32, "first_dense_layers": 1
  },
  "training": {"tokens": 128000, "sequence_length": 128, "checkpoint_every_steps": 125, "checkpoint_retention": 2},
  "cluster": {"runtime": "kubernetes", "accelerator": "h200-sxm-141", "nodes": 1, "gpus_per_node": 2},
  "include_bundle": true
}
```

The cluster in this example sets the worker count and the planning estimates.
With the CPU override, the GPU estimates do not describe the actual run.

### What the script does

- `inspect` builds the actual module graph on the PyTorch meta device. The
  `frontier` preset has 80 layers, 256 routed experts per layer, 8 active experts
  per token, a 131,072-token vocabulary and 1,045,188,321,280 parameters. This is
  a reference design. It makes no claim about a proprietary model's architecture,
  training recipe or capabilities. Shape inspection does not measure GPU memory.
- `prepare` trains a byte-level BPE tokenizer with the native `tokenizers` library.
  It fails if the requested vocabulary cannot be learned. Feed it a representative
  training-only sample. The tokenizer trainer stores pair statistics in memory.
  The corpus builder filters and deduplicates JSONL, writes a temporary SQLite
  index, and emits checksummed token shards, a tokenizer and a manifest. Provide
  local scratch disk for the index. For weighted sources use
  `scripts/prepare_frontier_corpus.py --tokenizer-file ...` directly.
- `train` starts from random local weight shards. PyTorch FSDP2 gathers the root,
  decoder blocks and groups of up to eight experts separately. Every worker
  joins the same collectives even if a group receives no local tokens. It uses
  causal scaled dot product attention, optional layer recomputation, a chunked
  output loss and AdamW. Workers split shared file verification, map at most
  eight recently accessed shards each and agree on the manifest digest.
  Each pass packs the training split into full sequences. A deterministic
  stride visits each sequence once, across all ranks, before reuse. One
  boundary token supplies the next-token target. Each pass omits fewer than
  one sequence of leftover targets and later passes can shift the start.
- Rank 0 records step metrics in `history.jsonl` and writes `metrics.json` at
  completion. Throughput counts only the current segment, including evaluation
  and checkpoint writes after the initial evaluation. GPU runs report the
  highest PyTorch allocation and reservation across ranks. Compare a trial
  with the plan before scaling. Each worker writes separate Safetensors
  weights and AdamW state.
  The latest `checkpoint/metadata.json` points to a complete generation with
  checksums, the architecture, tokenizer identity, corpus digest and training
  settings. Retention removes older complete generations after publishing the
  new one. The `peak_storage_gib` estimate budgets for the extra generation
  during rotation. Use a fresh output
  directory per run with one writer group. An interrupted save can leave orphan
  files. Recovery uses the latest committed generation.
- `--stop-after` preserves the intended learning rate schedule. Resume with the
  original step target, seed, batch, optimizer settings, model, worker count and
  corpus. Offline resharding for the older flat `fsdp` format does not apply
  to `fsdp2`. Each format has its own loader.
- `posttrain` loads a completed FSDP2 pretraining checkpoint and runs two
  stages on the same workers. The data directory holds exactly one `sft.jsonl`,
  one `preferences.jsonl` (or a `modelanvil.preference-pairs.v1` `.json`
  export) and one `evaluation.jsonl` (or `.json`). Rows accept `prompt` or
  `instruction` with `response` or `output`, or a `messages` list; preference
  and evaluation rows add `chosen` and `rejected`. Optional `system`,
  `category` and `source_group_id` fields are supported. Every role begins with
  BOS and ends with EOS, tokenization never merges across role boundaries, and
  only assistant answer tokens (including EOS) are supervised. Evaluation rows
  whose prompt or source group overlaps training are rejected, and overlong
  rows fail instead of being truncated.
  SFT trains on assistant demonstrations. DPO then scores preference pairs with
  the frozen SFT weights before any DPO update, caches the two reference
  log-probabilities per pair on the owning rank, and minimizes the DPO
  objective. Both stages use AdamW, gradient clipping, a deterministic
  rank-stride epoch order and checksummed FSDP2 model/optimizer checkpoints.
  `--stop-after` counts absolute steps across SFT then DPO, `--until sft` stops
  after instruction tuning, and `--resume` continues from the last committed
  stage checkpoint. `--sft-epochs`, `--dpo-epochs`, both learning rates,
  `--beta` and `--batch-size` default from the plan and can be overridden on
  the command line. A plan request can set those defaults in
  `training.post_training`.
  Rank 0 writes `report.json` with held-out preference accuracy, log-probability
  margin and chosen NLL per token by category for the pretrain, SFT and DPO
  checkpoints. `--eval-generate-tokens` also scores greedy answers for exact
  match and truncation. `regressions_vs_sft` lists categories where DPO lowers
  preference accuracy or exact match, or raises chosen NLL. The report is not a
  safety or capability evaluation.
- `generate` loads just the trained weights and the checkpoint tokenizer. It
  produces a greedy continuation on the same layout, recomputing the prefix for
  each token. Checkpoints with a chat template use chat formatting
  automatically: `--raw` forces plain continuation, `--chat` forces chat
  formatting, and `--system` plus `--history-file` add a system message or prior
  turns. Output includes `mode`, `stage` and `finish_reason` (`eos` or
  `length`). This is a workflow check, not production serving.

### Interpreting a large plan

`compute.fsdp2_collective_bytes_per_rank_per_step` estimates the collective
payload per worker for a pure bf16 FSDP2 layout. Each micro-batch uses two
weight gathers and a gradient reduce-scatter over the **total** parameter
count. This includes experts that saw no local tokens. The estimate excludes
padding, network topology, routing overhead and extra evaluation passes.
The time and cost projections use the supplied utilization and do not model
the network. Measure sustained throughput on the intended interconnect.

## What is not built yet

This layer plans, writes templates and now includes a real but bounded from-scratch
training stack. These pieces are not built yet or remain partial:

- the distributed pretraining runtime is partial: a real PyTorch multi-process trainer
  trains dense GQA and MoE models from random initialization with data-parallel DDP,
  FSDP2 or reference flat-shard FSDP, tensor model parallelism (TP x DP), sequence context parallelism
  (CP x DP), expert parallelism (EP x DP, MoE models), pipeline parallelism
  (PP x DP, GPipe or non-interleaved 1F1B schedule, dense/tied/MoE models) or combined
  tensor+pipeline / tensor+context / tensor+expert parallelism (TP x PP x DP,
  TP x CP x DP, TP x EP x DP), with sharded checkpoint recovery, demonstrated on 2 CPU
  processes (TP=2 and CP=2 match single-process loss; PP=2 dense/tied/MoE matches
  single-process final losses; EP=2 matches single-process loss and parameter count)
  and 4 CPU processes (TP=2 x DP=2, CP=2 x DP=2, PP=2 x DP=2, EP=2 x DP=2,
  TP=2 x PP=2, TP=2 x CP=2 and TP=2 x EP=2 MoE matching single-process losses).
  Interleaved pipeline schedules, other combined model-parallel axes (involving EP+CP/PP
  or CP+PP), high-performance kernels, GPU and multi-node hardware qualification and
  frontier-scale runs are not built;
- tokenizer training is partial: a bounded byte-level BPE trainer (260 to 4,096 tokens,
  up to 1 MiB text) produces digest-protected tokenizer artifacts and tokenized shards,
  and can publish them as immutable versioned TokenizerVersion rows with committed
  checksum-verified artifacts through the API. The native trainer supports larger
  vocabularies through the CLI. Chat templates, vocabulary evaluation and automatic
  binding of published tokenizers to
  frontier plans/models are not built;
- the trillion-token corpus pipeline is partial: tokenized checksummed shards, manifests,
  memory-mapped deterministic windows and a single-process streaming mixture pipeline
  (quality filters, exact + MinHash-LSH near-dup dedup, weighted sources, byte/BPE
  tokenization, incrementally written shards) exist; distributed
  trillion-token processing, shard prefetching, stronger quality classifiers and
  canonical cross-dataset fingerprinting do not;
- elastic multi-node recovery and async checkpointing are not built (same-layout
  sharded resume is verified bit-exact on CPU, and offline DDP/FSDP/TP/PP checkpoint
  resharding across world/layout sizes is implemented and tested);
- post-training is partial: SFT and DPO run on sharded FSDP2 scratch checkpoints
  with masked assistant-only loss, held-out preference metrics, greedy answer
  checks, chat generation and bit-exact resume, demonstrated on small CPU models.
  Full-scale GPU post-training, reward-model RLHF, verifier RL, reject sampling,
  RLHF safety gates and production serving are not built. DPO can trade off held-out
  likelihood or exact match; the report records those regressions rather than hiding
  them;
- frontier-scale evaluation, safety and red-teaming;
- generative-media training is partial: bounded CPU/NumPy rectified-flow pilots train
  tiny MLP velocity fields from scratch on 4-16 px PPM images, 64-512 sample mono 16-bit
  WAV waveform clips and 2-8 frame 4-8 px PPM video clips, with checkpoints, bit-exact
  resume, Euler sampling and CLI/API access; no VAE/latent space, DiT/conv/transformer
  backbone, temporal motion modeling, audio codec/latent music model, text/editing
  conditioning, real datasets/evaluators, real video codecs/long video or GPU-scale
  generative-media training exists. The platform's existing small vision and audio
  utilities are fine-tuning paths, not generative-media training.

The separate bounded CPU reference trainer in `pretrain_pilot.py` is useful for
a quick API check. Its export works with the existing general runtime. Use
`scripts/generate_frontier.py` for FSDP2 checkpoints.

Every frontier plan carries `execution.status: "plan_only"`,
`execution.frontier_execution_ready: false` and `execution.blocking_gaps` read from
`readiness.py`. The current gaps are `architecture_registry`, `tokenizer_training`,
`corpus_pipeline`, `distributed_pretraining`, `pretraining_recovery`, `post_training`,
`frontier_evaluation` and `generative_media_training`.

The provider template status stays `template_only`. The separate `scratch`
field identifies the locally runnable script and its requirements.

### From-scratch CPU pilot

`pretrain_pilot.py` is the first executable step, deliberately bounded and honest:

- random initialization from a seed (no base model, no downloaded weights);
- byte tokenizer (260 tokens) over plain text up to 2 MiB, overlapping fixed
  `context_window` windows with a held-out validation split;
- a real decoder-only transformer (`ArrayTransformer`) with exact gradients, gradient
  clipping and AdamW, cosine schedule with warmup;
- limits: at most 4 layers, 32 hidden units, 4 heads, 64 context tokens, 1,000 steps;
- checkpoint JSON holds weights, AdamW moments, step, tokens, seed, architecture and
  optimizer options with a SHA-256 digest; resume continues bit-exactly;
- export bundle is accepted by `registry.verify_bundle` and
  `registry.generate_completion`.

Run it from the terminal:

```sh
PY=.venv/bin/python
$PY scripts/run_frontier_pilot.py --text-file corpus.txt --output-dir /tmp/pilot \
  --steps 40 --layers 2 --heads 2 --hidden 16 --context 16 --checkpoint-every 20
# resume:
$PY scripts/run_frontier_pilot.py --text-file corpus.txt --output-dir /tmp/pilot-resumed \
  --steps 40 --layers 2 --heads 2 --hidden 16 --context 16 --resume /tmp/pilot/checkpoint.json
```

Or through the API (Engineer role): `POST /api/v1/training-runs/frontier-pilot/` with
`{"text": "...", "steps": 10, "arch": {"n_layer": 1, "n_head": 2, "n_embd": 8, "context_window": 8}}`
runs the pilot synchronously (steps 1-60, text up to 64,000 bytes), verifies the export
and returns metrics, checkpoint digest, verification result, sample completion and
bundle. `test_pretrain_pilot.py` covers learning (loss decrease), seed differences,
bit-exact resume, tamper refusal, export verification, CLI artifacts and the API.
This pilot proves the recipe; it does not satisfy `distributed_pretraining`,
`architecture_registry` for planned frontier shapes, or any media trainer.

### Distributed from-scratch pretraining runtime

`distributed.py` and `scripts/frontier_distributed_pretrain.py` are a real multi-process
PyTorch trainer that needs `torch` (requirements.gpu.txt; tests skip without it):

- **Model from the architecture document**: normalises a frontier plan's
  `model-config.json` (or a `ModelSpec` dict) into a decoder-only transformer with RoPE,
  RMSNorm, grouped/multi-query attention, SwiGLU, tied embeddings, optional QK-norm and
  optional MoE (top-k router, shared expert, first-dense/interleaved layout and load
  balancing aux loss). Unsupported patterns (MLA, linear attention, sliding-window,
  per-layer inventories, MTP/encoder/Engram buckets, media families) are refused with
  a named reason.
- **Tokenized shards** (`corpus_shards.py`, `scripts/build_frontier_corpus.py`): writes
  little-endian `uint16`/`uint32` train and validation `.bin` shards with SHA-256
  checksums and a digest-protected `manifest.json`. `ShardedCorpus` memory-maps shards,
  verifies manifests/checksums (or sizes), serves windows across shard boundaries and
  picks deterministic windows by global sample index and seed, so every data-parallel
  rank and every resumed run sees the same tokens. `corpus_pipeline.py` and
  `scripts/prepare_frontier_corpus.py` add streaming weighted JSONL sources, quality
  filters, exact and MinHash-LSH near-dup dedup, byte/BPE tokenization with document
  separators and incrementally written shards (see below).
- **Training**: data-parallel `ddp`, flat full-shard `fsdp` (all-gather parameters
  before forward, average gradients after backward, update the local shard; optimizer
  state stays sharded) and `tensor` model parallelism (`--tp-size N`, N>=2, world size
  divisible by N). Tensor parallelism splits Q/K/V/output projections by attention
  heads and KV heads, splits SwiGLU gate/up/down and MoE expert/shared experts by the
  intermediate dimension, all-reduces row-parallel outputs in forward and column
  parallel input gradients in backward, and keeps the remaining `world // tp_size`
  replicas data-parallel on a separate process group (DDP gradient sync over that
  group, data sampling and validation partitioning by data-parallel rank, gradient
  norm reduced over the TP group). Gradient accumulation, gradient clipping,
  warmup+cosine schedule, AdamW, fp32 (and CUDA bf16 autocast), validation averaging
  across data-parallel ranks.
- **Context parallelism**: `--strategy context --cp-size N` (sequence length divisible
  by N, world size divisible by N) splits the sequence across a contiguous CP group.
  Each rank embeds and projects its local token chunk (positions offset for RoPE),
  all-gathers the K/V chunks of the whole sequence through a custom autograd function
  (backward all-reduces K/V gradients and slices the local chunk), attends its local
  queries causally against all keys (masking future positions across chunks), and
  averages gradients over the CP group after backward (unused routed-expert parameters
  join the collective with zero gradients); remaining replicas are data-parallel on a
  separate DP group with DDP sync, data sampling and validation partitioned by DP rank.
  Losses are averaged across CP then DP ranks; training tokens are sliced from the same
  deterministic corpus window per replica. `--tp-size T` may be combined with
  `--strategy context --cp-size C` for a `TP x CP x DP` layout: rank layout is
  `dp*(cp*tp) + cp_rank*tp_size + tp_rank`, TP groups span TP ranks inside each CP chunk,
  CP groups connect the same TP rank across CP chunks, and DP groups connect matching
  local ranks across replicas. Attention/MLP layers use TP-sharded heads/MLP widths while
  CP all-gathers KV per TP rank over the local head shards; after backward all local
  parameter gradients are averaged over the CP group, then TP-sharded and replicated
  parameter norms are reduced over TP/CP for clipping; loss/count reduces over CP then DP
  groups. Checkpoints with `tp_size > 1` write one `rank-<r>.pt` per rank (rather than the
  single replica file used by pure CP) and resume validates TP/CP/world sizes.
- **Pipeline parallelism**: `--strategy pipeline --pp-size N` on dense, tied-embedding or
  MoE models (at least N layers). Layers are split into contiguous blocks per stage; the
  first stage holds the embedding, the last holds final norm and output head.
  `--pipeline-schedule gpipe` (default) runs all micro-batch forwards then all
  backwards with blocking `send`/`recv`; `--pipeline-schedule 1f1b` runs the standard
  non-interleaved 1F1B schedule: stage `s` warms up `min(accumulation, pp_size - s)`
  forwards, then alternates one backward with one forward for the steady state, then
  drains remaining backwards, using asynchronous `isend`/`irecv` so forward activations
  and backward gradients can cross in both directions without deadlock (send handles
  are waited before collectives). Both schedules send float32 activations forward and
  input gradients backward; the last stage computes cross-entropy scaled by
  `1/accumulation`. Stage-local MoE auxiliary losses are
  backpropagated through each stage's own graph alongside the incoming activation
  gradient, so router gradients and activation gradients include auxiliary terms and
  reported/evaluated losses include the global auxiliary objective. Tied embeddings are
  initialized identically on first and last stages (`wte.weight` canonical seed); after
  backward their gradients are exchanged point-to-point and summed so both copies receive
  the full tied gradient, and the gradient norm counts the tied weight once. Stage
  parameters accumulate gradients across micro-batches, are averaged over data-parallel
  replicas (manual all-reduce, no DDP wrapper), and are clipped with a squared-norm
  reduced across the pipeline group so every stage uses the same clipping factor. Loss
  is averaged over data-parallel replicas (CE from last stages plus auxiliary sums from
  all stages). Evaluation pipelines windows through all stages and reduces loss/count
  over all ranks. With `--tp-size T` combined in pipeline mode (`TP x PP x DP`,
  world = tp*pp*dp), each stage's layers are TP-sharded via the normal attention/MLP
  column/row-parallel modules, stage parameters are initialized as matching slices of
  the full model, ranks are laid out contiguously per stage (`base + stage*tp +
  tp_rank`), pipeline activations/gradients flow between matching TP ranks
  (`rank +/- tp_size`), pipeline loss uses a `dp*tp` denominator, parameter counts sum
  TP shards across TP then PP while counting replicated params once, gradient norms
  reduce TP-sharded and replicated params separately across TP then PP, and tied
  embedding gradients are exchanged per TP-rank pair between first and last stages.
  Not built: interleaved pipeline schedules (multiple virtual chunks per stage),
  activation checkpointing, cross-stage bf16 transport, combining pipeline with CP/EP
  or other multi-axis layouts beyond TP x PP x DP, and optimizer/state deduplication
  for tied weights in per-stage exports.
- **Expert parallelism**: `--strategy expert --ep-size N` (N>=2, world divisible by N
  and by `ep*tp` when combined with `--tp-size T`, MoE model with experts divisible by
  N). Routed experts are partitioned across a contiguous EP group; each rank instantiates
  only its owned experts (named by global expert index for deterministic alignment),
  computes the router on all tokens, sums owned-expert contributions and all-reduces the
  expert output across the EP group. A custom gradient-sum on the MoE input sums
  expert/router input gradients across EP; owned experts and shared experts use
  TP-column/row sharded SwiGLUs across the TP group (shared experts replicated across EP
  ranks; at TP=1 they are computed in full on each EP rank). Router parameter gradients
  are all-reduced SUM across EP after backward (the auxiliary loss is scaled by
  `1/ep_size` for backward so the summed router gradient matches the single-model
  objective). Replicated parameters keep identical full gradients on every rank; local
  experts and TP shards are owned per rank; gradient clipping and parameter counts
  reduce TP-sharded fixed params (attention/dense/shared) once, TP-shard + EP-sum owned
  experts across all EP ranks, and count replicated params (embeddings/norms/router)
  once. Rank layout for TP x EP x DP is `dp*(ep*tp) + ep_rank*tp + tp_rank` with TP
  groups per EP rank and EP groups per TP rank. Remaining `world // (ep*tp)` replicas
  are data-parallel with DDP over DP groups, data/validation partitioned by DP rank and
  loss averaged over DP ranks. Checkpoints are saved per rank and record `ep_size` and
  `tp_size` (resume refuses changed sizes). MoE EP with TP=1/TP>1 and shared experts
  matches single-process training; EP is not combined with CP or PP.
- **Sharded checkpoints**: `fsdp` writes `rank-<r>.pt` with the local shard and optimizer
  state; `tensor` writes one `rank-<r>.pt` per rank with that rank's model shard and
  optimizer state; `pipeline` writes one `rank-<r>.pt` per rank with that stage's weights
  and optimizer state; `expert` writes one `rank-<r>.pt` per rank with that expert
  slice/shared shard and optimizer state; all write `metadata.json` with per-file
  SHA-256, shard layout, model-config digest, tp/cp/pp/ep/dp layout, step, seed and
  optimizer options protected by a digest; `ddp` and `context` write one replica file.
  Resume refuses a changed metadata digest, wrong config/strategy/world size/TP/CP/PP/EP
  size, or a changed shard checksum. Resume at the same world size and model-parallel
  size continues bit-exactly (verified on 2 CPU processes for FSDP, TP, context and
  pipeline: resumed final checkpoint digest equals the uninterrupted run; expert-parallel
  resume reproduced identical losses and model tensors). Pipeline runs export one
  `model-rank-<r>.pt` per rank (each stage's state dict) instead of a single `model.pt`.
- **Offline checkpoint resharding**: `checkpoint_reshard.py` and
  `scripts/reshard_checkpoint.py --checkpoint DIR --output DIR --world-size N
  [--tp-size T] [--pp-size P]` convert `ddp`, `fsdp`, `tensor` or standalone
  `pipeline` (TP=1) checkpoints to a new world/layout size. FSDP rank shards and
  optimizer moments (`exp_avg`, `exp_avg_sq`, `step`) are concatenated with padding
  trimmed, re-split/re-padded for the target world, and saved with rewritten per-shard
  SHA-256 and metadata digest; DDP's single replica payload is copied with updated
  world/dp sizes and digest; tensor-parallel checkpoints reconstruct full model weights
  and optimizer moments from the canonical source DP replica using each parameter's
  column/row-parallel sharding rule, then slice them for each target TP rank and
  duplicate across target DP replicas (scalar optimizer `step` values are replicated);
  pipeline checkpoints map each source stage's local weights and optimizer moments
  (including tied embedding/head names and MoE layers) to canonical global parameter
  names using the layer split, then rebuild each target stage's payload and optimizer
  indices and duplicate across target DP replicas. Source metadata and every required
  shard checksum are verified, output directories must differ, stale rank files are
  removed, and tampered shards, unsupported strategies (CP/EP), invalid
  world/TP/PP sizes, non-divisible heads/KV heads, combined TP+PP and other model-parallel
  layouts are refused. This is an explicit offline operation; online elastic node-failure
  recovery, CP/EP or combined TP+PP resharding and cross-strategy conversion are not built.
- **Run locally** (spawn launcher, gloo, CPU; avoids torchrun rendezvous on macOS):

```sh
python scripts/build_frontier_corpus.py --text-file corpus.txt --output-dir /tmp/corpus
python scripts/frontier_distributed_pretrain.py --launcher spawn --world-size 2 \
  --model-config model-config.json --corpus-manifest /tmp/corpus/manifest.json \
  --output-dir /tmp/run --steps 6 --sequence-length 16 --micro-batch-size 2 \
  --strategy fsdp --checkpoint-every 3
# resume:
python scripts/frontier_distributed_pretrain.py --launcher spawn --world-size 2 \
  --model-config model-config.json --corpus-manifest /tmp/corpus/manifest.json \
  --output-dir /tmp/run2 --steps 8 --strategy fsdp --resume /tmp/run/checkpoint
```

On a cluster, use torchrun and the environment launcher (`--launcher env` or auto when
`RANK` is set): `torchrun --nnodes=$NODES --nproc_per_node=$GPUS ... scripts/frontier_distributed_pretrain.py --strategy fsdp ...`.
CPU demo evidence: 2 processes, 2 layers / 32 hidden, 26,912 parameters; DDP and FSDP
both lowered train loss from 5.5775 to 4.1066 and validation loss from 5.5716 to 4.0833
in 6 steps; an FSDP 4-step sharded checkpoint resumed to step 8 produced the identical
final checkpoint digest (`ad5de486…`) and losses as the uninterrupted 8-step run; MoE
(4 experts, top-1, first-dense layer) trained with DDP, FSDP and TP=2; a tampered shard
was refused. Tensor parallelism evidence: 2-process TP=2 on the dense model matched the
single-process run's initial train loss exactly (5.585927) and final losses within
5.6e-4 (4.642567 vs 4.643125 train, 4.607741 vs 4.608411 validation) with the same
parameter count (26,912); a 4-process TP=2 x DP=2 run trained 3 steps with global batch
4 (192 tokens) and wrote a 4-shard checkpoint; a TP=2 checkpoint resumed bit-exactly
(identical train/validation loss and checkpoint digest) and a TP=4 resume of a TP=2
checkpoint was refused with "tensor-parallel size does not match". Context parallelism
evidence: 2-process CP=2 matched the single-process run exactly (initial train 5.585927,
final train 4.643125, validation 5.560316 -> 4.608411, parameter count 26,912) and wrote
one replicated checkpoint; a 4-process CP=2 x DP=2 run trained 3 steps (global batch 4,
192 tokens) with one checkpoint and metadata cp_size=2, dp_size=2; a CP=2 checkpoint
resumed bit-exactly (identical losses and digest) and a CP=4 resume of it was refused
with "context-parallel size does not match"; MoE (4 experts, top-1) trained under CP=2
(train loss 5.6166 -> 4.8435). Pipeline parallelism evidence (untied 2-layer dense model,
35,232 parameters, gradient accumulation 2): 2-process PP=2 matched the single-process
run's final train loss 4.771549 and final validation loss 4.999652 exactly and reported
the same parameter count; 4-process PP=2 x DP=2 trained 3 steps (global batch 8, 384
tokens) and wrote a 4-shard checkpoint plus four `model-rank-<r>.pt` exports; a PP=2
4-step checkpoint resumed bit-exactly at step 2 (identical losses and digest); PP=4
resume of a PP=2 checkpoint was refused with "pipeline-parallel size does not match";
pp_size below 2, non-divisible world size and too many stages were refused. Tied and MoE
pipeline evidence: PP=2 tied dense model (26,912 parameters, accumulation 2) matched
single-process final train loss 4.524097 vs 4.524096 and validation 4.511210 exactly
with the same parameter count; PP=2 on the tied 4-expert MoE (55,072 parameters)
matched single-process final train 4.66737 vs 4.667139 and validation 4.63394 vs
4.633974 with the same parameter count and 2-shard checkpoint. Expert parallelism
evidence (4-expert top-1 MoE with first dense layer, 55,072
parameters): 2-process EP=2 matched single-process initial train loss 5.616526, final
train loss 4.723077 and validation 4.704574 vs 4.704575 with the same parameter count
and wrote a 2-shard checkpoint; a shared-expert MoE configuration (61,984 parameters)
matched single-process final train 4.725923 and validation 4.677200; 4-process EP=2 x
DP=2 trained 3 steps with accumulation 2 (global batch 8, 384 tokens) and wrote a
4-shard checkpoint; an EP=2 checkpoint resumed from step 2 reproduced identical losses
and model tensors, and an EP=4 resume was refused with "expert-parallel size does not
match"; combined TP x EP evidence (world=4, ep=2, tp=2, dp=1): both the 4-expert MoE
(55,072 params) and the shared-expert MoE configuration (61,984 params) matched
single-process initial validation and final train/validation losses exactly
(`5.601625`, `4.66737`, `4.63394` and `5.602851`, `4.652779`, `4.608901`) with 4-shard
per-rank checkpoints; a step-2 checkpoint resumed at TP=2 x EP=2 matched full-run losses;
non-divisible ep*tp world size was refused. Expert on dense models, missing/non-dividing
ep_size and ep_size on non-expert
strategies were refused. Checkpoint resharding evidence: an FSDP world=2 checkpoint at
step 2 (26,912 parameters) was resharded to world=4 (4 shards, shard_size 6,728) and
resumed at world=4 to step 4; resharding back to world=2 and resuming reproduced the
uninterrupted world=2 final losses and identical shard/optimizer-moment tensors; DDP
world=2 -> world=4 -> world=2 round-trip resumed with identical losses and model
tensors; tensor-parallel TP=2 world=2 checkpoint was resharded to TP=4 world=4 (4 shards,
metadata tp_size=4/dp_size=1), resumed at TP=4 to step 3, resharded back to TP=2/world=2
and resumed to step 4 with identical losses and bitwise-identical model and optimizer
tensors on both ranks; the CLI `--tp-size` path wrote a 4-shard TP checkpoint, and
tampered shards, context checkpoints, non-dividing TP sizes, invalid world sizes and
same source/output directory were refused. Pipeline PP resharding evidence: untied
3-layer dense PP=2 world=2 step-2 checkpoint resharded to PP=3 world=3 (3 shards), resumed
to step 4 at PP=3 (losses within 5e-3 of PP=2 full run), resharded back to PP=2/world=2
and resumed to step 4 with identical losses and bitwise-identical model/optimizer
tensors on both ranks; CLI `--pp-size` wrote the 3-stage checkpoint and invalid
pp/world/layer counts were refused. 1F1B schedule
evidence: PP=2 untied dense (accumulation 4), PP=3 dense (accumulation 5) and PP=2 tied
MoE each produced identical final train/validation losses and checkpoint digest under
`gpipe` and `1f1b`; using 1f1b on a non-pipeline strategy and an unknown schedule were
refused. Combined TP x PP evidence (world=4, tp=2, pp=2, dp=1): tied dense
(26,912 params) and untied dense (35,232 params) matched single-process initial
validation and final train/validation losses exactly (`5.560316`, `4.524097`,
`4.511210` tied; `5.558355`, `4.771549`, `4.999652` untied) with 4-shard checkpoints;
combined 1f1b matched combined GPipe losses and checkpoint digest; TP=2 x PP=2 on the
tied 4-expert MoE (55,072 params) matched single-process final train `5.233035` vs
`5.233026` and validation `4.913172` vs `4.913130`; non-divisible tp*pp world size was
refused. Combined TP x CP evidence (world=4, cp=2, tp=2, dp=1): tied dense
(26,912 params) matched single-process initial validation `5.560316` and final
train/validation `4.524097`/`4.511210` exactly with a 4-shard per-rank checkpoint;
resuming after a step-2 checkpoint matched full-run losses; tied 4-expert MoE
(55,072 params) matched single-process within 1.5e-3 (`4.668799` vs `4.66737` train,
`4.632426` vs `4.63394` validation); non-divisible cp*tp world size was refused.
`test_corpus_shards.py` (7 tests) runs without torch;
`test_distributed_runtime.py` (23 tests) runs when PyTorch is installed.
Post-training evidence: on the 123,712-parameter two-process CPU demo (2 layers, 8
experts), SFT over 120 synthetic demonstrations raised held-out preference accuracy
from 0.667 to 1.0 and exact-match greedy answers from 0/48 to 48/48; one DPO epoch
over 72 preference pairs increased mean log-probability margin from 37.98 to 40.20
with exact match 48/48, and the report flagged the small chosen-NLL increase.
Interrupted SFT and DPO runs resumed to identical weights and AdamW state, and chat
generation answered a held-out question from the DPO checkpoint. `test_post_training.py`
(7 tests) covers chat formatting, leakage and schema checks, settings validation and
a two-process CPU SFT/DPO run; the runtime test is skipped without PyTorch.

### Bounded BPE tokenizer training and tokenized corpora

`tokenizer_bpe.py` trains deterministic byte-level BPE from the 260-token byte
vocabulary: pre-tokenization never changes the text (`\S+|\s+` pieces concatenate back
exactly), merges are chosen by highest weighted frequency with lexicographic tie-breaks
and a minimum frequency, and ids 260.. grow to the requested vocabulary size (260 to
4,096, plain text up to 1 MiB). The artifact stores hex token bytes, ordered merges,
training-text SHA-256 and a canonical digest; `load_tokenizer` verifies the digest,
vocabulary, merge byte consistency and byte-v1 base tokens. `encode` applies merges in
rank order; `decode` rebuilds exact UTF-8 text (specials skipped); `add_special_tokens`
wraps BOS/EOS ids 1/2.

```sh
$PY scripts/train_frontier_tokenizer.py --text-file corpus.txt --output tokenizer.json \
  --vocab-size 300 --corpus-output /tmp/corpus --shard-tokens 256
$PY scripts/build_frontier_corpus.py --text-file corpus.txt --output-dir /tmp/corpus2 \
  --tokenizer bpe --vocab-size 280
```

The second command trains BPE on the text, saves `tokenizer.json` beside the shards and
records `{kind: bpe-v1, vocab_size, digest, trained_on_bytes, trained_on_sha256, file}`
in the manifest; `--tokenizer byte` remains the default 260-token mode. Verified demo:
10,480 bytes of text became 4,400 tokens (2.38 bytes/token, 40 merges at vocab 300); a
2-process FSDP run with a 300-vocabulary tiny model and BPE shards lowered train loss
from 5.71 to 3.98 in 6 steps and wrote 2 sharded checkpoints. `test_tokenizer_bpe.py`
(7 tests) covers determinism, compression, exact Unicode/whitespace round-trip, early
stop at the frequency floor, tamper/invalid artifact refusal, bounded inputs, the CLI
and byte/BPE corpus-builder modes. It is a reference trainer, not a frontier-speed
tokenizer library.

**Publishing a tokenizer in the registry.** `tokenizer_registry.py` and the
`TokenizerVersionViewSet` API publish a trained BPE tokenizer as an immutable
`TokenizerVersion` with a committed artifact:

```http
POST /api/v1/tokenizers/train-bpe/   (Engineer role, active project required)
{"name": "Tiny BPE", "text": "...", "vocab_size": 300, "min_frequency": 2}

GET /api/v1/tokenizers/{tokenizer_id}/artifact/   -> stored tokenizer.json
```

The publish call trains the bounded BPE tokenizer, serializes it with
`BPETokenizer.serialize()` (the same bytes as `save()`), uploads them to the configured
artifact backend in one transaction with an `Artifact` row (`sha256` of bytes, byte size,
media type `application/json`, metadata kind `frontier_bpe_tokenizer`), and creates a
`TokenizerVersion` whose `name` gets the next `revision_no` for that tenant/name pair.
`configuration_digest` is the tokenizer's canonical SHA-256 digest, `vocabulary_size` is
the learned vocabulary, `special_tokens` maps pad/bos/eos/unk to their token names,
`artifact_manifest_id` points at the committed artifact, and `compatibility` records the
schema, `bpe-v1` kind, byte SHA-256 and size, special token ids, training text bytes and
SHA-256, min frequency and requested vocabulary (plus `immutable_import` so later edits
are refused). A failed upload rolls back both database rows; the storage write is not
transactional with the database, so a crash between upload and commit can leave one
unreferenced object.

The artifact endpoint reads the committed local artifact through the verified reader
(`_read_verified_input` checks byte SHA-256 and size), parses it back through
`load_tokenizer` (which verifies its own canonical digest, vocabulary layout and merge
bytes), cross-checks `configuration_digest` and `vocabulary_size` against the
TokenizerVersion row, and returns the tokenizer JSON with `X-Tokenizer-Digest` and
`X-Artifact-SHA256` headers. A mutated file, missing object or metadata digest mismatch
returns 409. Requests are tenant/project-scoped: anonymous callers are refused, viewers
can list/read but not publish (403), non-accessible projects get 404, and publish/read
records an audit event `tokenizer.bpe.publish`. `test_tokenizer_registry.py` (6 tests) covers
service-level storage, revision increments, exact round-trip, tamper and metadata
mismatch refusal, storage-failure rollback, bad inputs, API roles, project isolation,
audit events, revisioning and the artifact endpoint integrity failures.

### Bounded generative-media image pilot

`media_pilot.py` is the first executable generative-media path, deliberately tiny and
honest about scope:

- **Data**: 2-32 square 8-bit RGB binary P6 PPM images, 4-16 px per side, with a
  deterministic held-out validation split. `encode_ppm`/`parse_ppm` round-trip binary
  bytes exactly (leading whitespace-valued pixel bytes survive header parsing) and refuse
  non-P6, non-square, oversized, maxval-other-than-255 and wrong-length inputs.
- **Model and objective**: a NumPy MLP velocity field (flattened normalized pixels plus
  8 sinusoidal/linear time features, SiLU hidden layers) trained from scratch with
  rectified-flow / conditional flow matching: `x_t = (1-t)x0 + t eps`, target `eps - x0`,
  MSE loss, exact hand-written gradients (checked against central finite differences in
  tests), global gradient clipping and AdamW.
- **Training and recovery**: per-step draws come from `(seed, step)` so runs are
  deterministic and resume is bit-exact from a JSON checkpoint carrying weights,
  AdamW moments, step, seen samples, dataset SHA-256 and optimizer options under a
  canonical SHA-256 digest. Resume refuses tampered digests, wrong family/format,
  architecture, seed, dataset digest, hyperparameters or a non-advancing step.
- **Sampling**: Euler integration from Gaussian noise at `t=1` to `t=0` produces uint8
  RGB images and P6 PPM bytes; a sampled image is returned as base64 with SHA-256, byte
  size, pixel range and mean RGB, and deterministic for a given sample seed/steps.
- **Run it**: `scripts/run_frontier_media_pilot.py --images-dir DIR --output-dir OUT
  --steps 40 --hidden 16 --depth 2` reads `*.ppm`, writes `metrics.json`,
  `checkpoint.json` (plus `checkpoint-step-<n>.json` when requested) and
  `sample-<n>.ppm`. `POST /api/v1/training-runs/frontier-media-pilot/` (Engineer role)
  accepts `{"images": [base64 PPM, ...], "steps": 1-60, "arch": {"hidden", "depth"},
  "learning_rate", "seed", "batch_size", "samples"}` and returns metrics, checkpoint
  summary and sampled PPM base64 images; unknown/bad inputs return 400 and viewers 403.
- **Limits and blockers**: pixel-space MLP only, no VAE/latent space, convolutional or
  DiT backbone, text/editing conditioning, real dataset curation/evaluators, video or
  GPU training. It moves `generative_media_training` from not_built to partial (still
  blocking `frontier_execution_ready`).

Demo evidence: 8 images of 8x8 colored horizontal gradients (6 train / 2 validation), 30 steps, hidden 16, depth 2, batch 2:
train loss 1.646937 -> 1.526259, validation 1.530505 -> 1.508839, 60 samples seen,
checkpoint digest `36f918ae893170ab8a3d0b9494e95d05ab583d9022c5d19f469b42ffcdf1d3c8`,
two 8x8 PPM samples written and parsed back. `test_media_pilot.py` (9 tests) covers PPM
round-trip/refusals, finite-difference gradient check, loss decrease, determinism,
bit-exact resume, tamper/mismatch refusal, bounded deterministic sampling, invalid
architectures/datasets, the CLI and resume, and the API endpoint (roles and bad inputs).

### Bounded generative-media audio/music waveform pilot

`audio_pilot.py` adds the audio/music family at the same bounded pilot scale:

- **Data**: 2-32 mono 16-bit PCM WAV clips of 64-512 samples at 4-48 kHz (WAV I/O via
  the stdlib `wave` module), with a deterministic held-out validation split. `encode_wav`/
  `parse_wav` round-trip int16 samples exactly and refuse stereo, non-16-bit,
  compressed, truncated, out-of-range-length/rate or oversized inputs.
- **Model and training**: a NumPy MLP velocity field over normalized waveform samples plus
  8 time features, trained from scratch with the same rectified-flow objective
  (`x_t=(1-t)x0+t eps`, target `eps-x0`, MSE), exact hand-written gradients, global
  clipping and AdamW; per-step draws derive from `(seed, step)` for deterministic
  bit-exact resume from JSON checkpoints carrying weights, moments, step, sample rate,
  dataset digest and options under a canonical SHA-256 digest.
- **Sampling and API/CLI**: Euler integration from Gaussian noise to int16 PCM clips,
  returned as base64 WAV with SHA-256, byte size, peak, RMS and duration.
  `scripts/run_frontier_audio_pilot.py --clips-dir DIR --output-dir OUT` reads `*.wav`,
  writes `metrics.json`, `checkpoint.json` (plus step checkpoints) and
  `sample-<n>.wav`; `POST /api/v1/training-runs/frontier-audio-pilot/` accepts
  `{"clips": [base64 WAV, ...], "steps": 1-60, "arch": {"hidden", "depth"},
  "learning_rate", "seed", "batch_size", "samples"}` and returns metrics, checkpoint
  summary and sampled WAV base64 clips; bad inputs return 400, viewers 403.
- **Limits**: short monophonic waveform MLP only; no audio codec/tokenizer, latent
  diffusion, convolutional/transformer backbone, stereo/arrangement/long-form music,
  text/audio conditioning, dataset curation/evaluator, video or GPU training.

Demo evidence: 8 clips of 128 samples at 8 kHz (6 train / 2 validation), 40 steps,
hidden 16, depth 2, batch 2, seed 3: train loss 1.186076 -> 1.142276, validation
1.175571 -> 1.166162, 80 samples seen; `test_audio_pilot.py` (9 tests) covers WAV
round-trip/refusals, finite-difference gradient check, loss decrease, determinism,
bit-exact resume, tamper/mismatch refusal, bounded deterministic sampling, invalid
architectures/clips/arguments, the CLI and resume, and the API endpoint (roles/bad inputs).

### Bounded generative-media video pilot

`video_pilot.py` extends the same bounded flow-matching pilot to temporal frame stacks:

- **Data**: 2-16 clips of 2-8 RGB P6 PPM frames, each frame square 4-8 px, with a
  deterministic held-out split; clips are validated for equal frame count and frame size.
  CLI reads clips as subdirectories of sorted `*.ppm` frames; PPM bytes use the shared
  image-pilot encoder/parser.
- **Model/training**: NumPy MLP velocity field over normalized flattened frame-stack
  pixels plus 8 time features, trained from scratch with rectified flow, exact gradients,
  clipping and AdamW; checkpoints contain weights, moments, step, geometry, dataset
  digest and options under a canonical SHA-256 digest with deterministic per-step draws
  and bit-exact resume; tamper/arch/family/dataset/option mismatches are refused.
- **Sampling/API/CLI**: Euler sampling from Gaussian noise to a uint8 RGB frame stack;
  each frame is returned as PPM base64 with its own SHA-256/pixel stats and the clip has
  a combined SHA-256. `scripts/run_frontier_video_pilot.py --clips-dir DIR --output-dir
  OUT` reads clip subdirectories, writes `metrics.json`, `checkpoint.json` (plus step
  checkpoints) and `sample-<i>-frame-<j>.ppm`; `POST /api/v1/training-runs/frontier-video-pilot/`
  accepts `{"clips": [[base64 PPM, ...], ...], "steps": 1-60, "arch": {"hidden", "depth"},
  "learning_rate", "seed", "batch_size", "samples"}` and returns metrics, checkpoint
  summary and sampled frame base64; bad inputs 400, viewers 403.
- **Limits**: flattened frame-stack MLP only; no temporal convolution/transformer,
  optical flow/motion modeling, latent/VAE, text/image conditioning, audio track, real
  video codecs or long-form video, dataset curation/evaluator, or GPU training.

Demo evidence: 6 clips of 4 frames at 4x4 (5 train / 1 validation), 40 steps, hidden 16,
depth 2, batch 2, seed 3: train loss 1.377752 -> 1.307447; 80 samples seen; 4 sampled
frames written and parsed; API test trains 24 steps and verifies each frame SHA-256 and
clip digest. `test_video_pilot.py` (9 tests) covers clip validation/splitting,
finite-difference gradients, loss decrease, determinism, bit-exact resume,
tamper/mismatch refusal, deterministic bounded sampling, invalid architectures/arguments,
the CLI and resume, and the API endpoint (roles/bad inputs).

### Streaming deduplicated, quality-filtered corpus mixtures

`corpus_pipeline.py` and `scripts/prepare_frontier_corpus.py` prepare a bounded-memory
mix of weighted JSONL document sources (`{"text": "..."}` per line):

```sh
$PY scripts/prepare_frontier_corpus.py \
  --source web=2=web.jsonl --source books=1=books.jsonl \
  --output-dir /tmp/corpus --shard-tokens 4096 --validation-fraction 0.05 \
  --near-dup-threshold 0.8 --tokenizer-file tokenizer.json
```

Sources are scheduled deterministically in proportion to weight (smooth weighted
round-robin over kept documents; rejected documents do not consume share, exhausted
sources drop out). Each document is normalized (whitespace collapsed), checked against
quality rules (empty, min/max chars, min words, control/replacement-char ratio,
duplicate-line ratio, repeated top-word ratio; all configurable and validated),
deduplicated exactly by normalized SHA-256, then checked with a deterministic word
3-shingle MinHash-LSH detector (32 permutations, 4-value bands, default Jaccard
threshold 0.8; `--near-dup-threshold 0` disables it, with a length-ratio prefilter).
Kept documents are tokenized with byte-v1 or a saved BPE tokenizer (`--tokenizer-file`
copies it to `tokenizer.json` beside the shards), get one EOS separator token, are
assigned to validation every `round(1/validation_fraction)`th kept document and are
streamed directly into little-endian `uint16`/`uint32` shard files (no full token array
in memory). The manifest is compatible with `ShardedCorpus` and adds a `pipeline`
section with quality config, dedup settings, source weights and per-source `seen`,
`kept`, `quality_rejected`, `exact_duplicates`, `near_duplicates`, `chars`, `tokens`,
split document counts, validation stride and quality-rejection counts, all covered by
`manifest_digest`. Errors (bad source spec, missing file, invalid JSON/text field,
overlong line, bad quality config, invalid thresholds, too few tokens for a split) are
reported without leaking document content. A temporary SQLite index stores exact
hashes, signatures and band matches. Disk space grows with unique documents.
One process still performs the filtering and tokenization.
`test_corpus_pipeline.py` (5 tests) covers filters, exact/near duplicates across
sources, streamed manifest/shard verification, BPE integration and shard tamper
detection, deterministic weighted scheduling and source exhaustion, MinHash duplicate
behavior, invalid inputs/limits and byte/BPE CLI runs.

### Rendering a Kubernetes submission

`submission.py` wires a dense/MoE plan to the real trainer in a Kubernetes JobSet:
`trainer_command(plan, corpus_manifest=..., output_dir=...)` builds the exact
`scripts/frontier_distributed_pretrain.py` command with the plan's steps, sequence length,
micro batch, accumulation, strategy (`fsdp2` for zero_stage 3, `ddp` for zero_stage 0,
`tensor --tp-size <plan parallel.tensor>` when the computed layout uses tensor
parallelism, `context --cp-size <plan parallel.context>` (plus `--tp-size` for
TP x CP x DP) when it uses context parallelism, `expert --ep-size <plan parallel.expert>`
(plus `--tp-size` for TP x EP x DP) when it uses expert parallelism, or
`pipeline --pp-size <plan parallel.pipeline>` (plus `--tp-size` when the layout is
TP x PP x DP)), precision and checkpoint cadence; plans using unimplemented patterns
are refused with the reason, as are unsupported combined model-parallel axes
(PP+CP/EP, EP+CP), tensor layouts that do not divide heads/KV heads or feed-forward
widths, context layouts that do not divide sequence length or world size, expert layouts
on dense models or that do not divide experts or world size, pipeline/TP layouts with
more stages/layers or a world size not divisible by tp*pp, tp*cp or tp*ep, and
TP/CP/PP/EP combined with ZeRO-3 (the runtime supports them with data-parallel DDP, not
with FSDP).
`render_k8s_submission(plan, image=..., master_addr=..., corpus_manifest=..., output_dir=...)`
fills the JobSet image, `MASTER_ADDR` and `FRONTIER_TRAIN_CMD` and returns
`render (not submitted)` metadata plus the exact `kubectl apply -f -` payload.
`submit_k8s(rendered, confirm=True, env=...)` is the only function that runs `kubectl`;
it refuses without `confirm=True` and a non-empty `KUBECONFIG` (for example in `.env`),
and reports a clear error when kubectl is missing or fails. The JobSet lets c10d assign ranks at rendezvous and passes the Python
script directly to `torchrun`. Pass `data_claim="cluster-data"` to mount an existing shared claim at
`/data` on all workers. Otherwise configure the storage before applying the
manifest. Verify that every pod can read the corpus and write checkpoints. `test_submission.py` covers rendering, guard refusals and a mocked
successful/failed kubectl call without touching a network.
No job is submitted, no cloud API is called and nothing is provisioned. `implemented` in
`readiness.py` means the named code exists and is covered by tests. It never means a
frontier training run happened. See [Decision 007](../decisions/007-frontier-foundation-program.md)
for why the layer is separate from the small-model build pipeline.

## Model arithmetic (`spec.py`)

`ModelSpec` describes one decoder-only transformer. `experts == 1` is a dense model;
`experts > 1` is a mixture of experts (MoE). Validation bounds include at most 512
layers, hidden size 65,536, vocabulary 256 to 2,000,000, context 512 to 10,000,000,
4,096 experts and intermediate/expert widths up to 16 x 1,048,576. Boolean flags must be
real booleans, not integers. `kv_heads` must divide `heads` for GQA/MHA/MQA.

`attention` is `gqa` (which covers MHA when `kv_heads == heads` and MQA when
`kv_heads == 1`) or `mla`. MLA sets `kv_heads = 0`, `head_dim = 0` and uses the
`mla_*` fields. A dense model has `active_experts == 1`, `intermediate > 0`, no
expert/shared widths, `first_dense_layers = 0` and `moe_layer_frequency = 1`. An MoE
model has `1 <= active_experts <= experts` and `expert_intermediate > 0`.

### Architecture patterns

The patterns follow the December 2026 architecture research and are planning
approximations:

| Pattern | Fields | What changes in the counts and cache |
| --- | --- | --- |
| GQA / MQA / MHA | `heads`, `kv_heads`, `head_dim` | `q_width = heads * head_dim`, `kv_width = kv_heads * head_dim` |
| Compressed latent attention (MLA) | `attention="mla"`, `mla_kv_lora_rank`, `mla_q_lora_rank`, `mla_qk_nope_head_dim`, `mla_qk_rope_head_dim`, `mla_v_head_dim` | Query LoRA (optional; `q_lora_rank` 0 means direct query projection), KV LoRA and up-projections, output projection. Cache per layer is `kv_lora_rank + qk_rope_head_dim`; NoPE MLA sets the RoPE dim to 0 |
| Sliding-window layers | `sliding_window`, `local_attention_layers` or pattern `l` | Attention FLOPs and KV cache of local layers cap at the window. Requires `sliding_window > 0` when local layers exist |
| Linear / SSM hybrid layers | `linear_attention_layers` or pattern `m`, `linear_kind`, `linear_expand`, `linear_state_bytes` | Approximate `3 * expand * H^2 + 6 * expand * H` parameters per layer; no sequence-quadratic attention term; constant recurrent state instead of per-token KV |
| Per-layer attention inventory | `attention_pattern`: one char per layer, `g` global, `l` local, `m` linear | Exact counts of each layer kind; length is `layers`; counts must match `linear_attention_layers` and `local_attention_layers`; `m` needs a `linear_kind`; `l` needs `sliding_window` |
| Per-layer FFN inventory | `ffn_pattern`: one char per layer, `d` dense, `m` MoE | Exact dense and MoE layer placement. Cannot be combined with `first_dense_layers` or `moe_layer_frequency != 1`; an `m` layer needs `experts > 1`; a `d` layer needs `intermediate > 0` |
| MoE placement without inventory | `first_dense_layers`, `moe_layer_frequency` | After the first dense layers, every `moe_layer_frequency`-th layer is MoE; dense and MoE layers are counted separately |
| K = V and cross-layer KV sharing | `k_eq_v`, `kv_shared_layers` | `k_eq_v` drops one KV projection and halves KV cache. `kv_shared_layers` softmax layers borrow an earlier layer's KV and have no KV projection or cache. Both apply to GQA/MHA, not MLA; shared layers must be fewer than softmax layers |
| Norms, biases and sinks | `qk_norm`, `sandwich_norm`, `attention_bias`, `output_bias`, `mlp_bias`, `attention_sinks` | Exact extra parameters: QK-norm, extra sandwich norms (`+2 * hidden` per layer), per-matrix biases, one sink scalar per head |
| MTP and extra buckets | `mtp_modules`, `encoder_parameters`, `engram_parameters` | MTP layers and encoder/Engram tables count in `total` but not in `active`; breakdown reports `mtp_total`, `encoder_total`, `engram_total`, `backbone_total` and `extras_total` |

Details of the count:

- A softmax GQA/MHA/MQA owner layer owns `hidden * q_width * 2` for Q and O
  projections plus `(1 if k_eq_v else 2) * hidden * kv_width` for K and V. A shared-KV
  layer keeps Q and O but has no KV projection. `attention_bias` adds
  `q_width + (1 if k_eq_v else 2) * kv_width` on an owner layer (only `q_width` on a
  shared layer; MLA adds `q_width + 2 * kv_width`). `output_bias` adds `hidden`.
  `qk_norm` adds `2 * head_dim` on a GQA owner layer (one `head_dim` on a shared layer);
  for MLA it adds `mla_kv_lora_rank + (mla_q_lora_rank or 0)`. `attention_sinks` adds
  one scalar per head.
- An MLA layer owns:
  - query: `hidden * q_lora_rank + q_lora_rank * heads * qk_head` when
    `mla_q_lora_rank > 0`, otherwise `hidden * heads * qk_head`;
  - KV: `hidden * (kv_lora_rank + qk_rope_head_dim) +
    kv_lora_rank * heads * (qk_nope_head_dim + v_head_dim)`;
  - output: `heads * v_head_dim * hidden`,

  where `qk_head = qk_nope_head_dim + qk_rope_head_dim`.
- A linear layer owns `3 * linear_expand * hidden^2 + 6 * linear_expand * hidden`.
  `linear_kind` is one of `mamba2`, `gated_deltanet`, `lightning` or `generic` when
  linear layers exist, and `none` when there are none.
- A dense MLP is `(3 if gated else 2) * hidden * intermediate`; `mlp_bias` adds
  `(3 if gated else 2) * hidden` per dense or expert matrix. Each routed expert is
  `(3 if gated else 2) * hidden * expert_intermediate` (plus its bias when
  `mlp_bias`). `total` counts every routed expert, the router (`hidden * experts`) and
  the shared expert; `active` counts only the `active_experts` routed experts per token,
  plus the router and shared expert on every token.
- Each layer has two RMSNorm widths (`2 * hidden`), or four with `sandwich_norm`; the
  final norm is `hidden`.
- The embedding is `vocab * hidden`. An untied LM head adds the same count again; a tied
  model adds zero.
- `mtp_modules` each add one layer (one softmax attention layer, a dense MLP or an MoE
  block depending on the model, its norms) plus a `2 * hidden^2` projection. They count
  in total, not active.
- `encoder_parameters` and `engram_parameters` are added as separate total-only buckets.

Then `total = backbone_total + mtp_total + encoder_total + engram_total` and `active` is
the main backbone count touched per token (excluding MTP, encoder and Engram). The
breakdown also reports `dense_total` (everything except routed backbone experts),
`routed_expert_parameters`, `routed_experts_per_token`, `non_embedding_total`, router,
shared-expert, norm, softmax-attention, linear-attention, `moe_layers`,
`dense_layers`, `local_attention_layers` and `global_attention_layers` totals.
`spec_digest` is the SHA-256 of canonical JSON (`sort_keys=True`, compact separators) of
the spec. `training_config(spec)` emits the neutral architecture document
(`modelanvil.frontier-architecture.v1`) used in `model-config.json`; it is
`decoder_only_transformer`, or `hybrid_decoder_only_transformer` when linear layers are
present, and includes MLA, MoE, pattern and topology fields when used.

Training FLOPs per token are:

```
softmax_layers_span = global_layers * sequence_length
                    + local_layers * min(sequence_length, sliding_window)
flops_per_token = 6 * active_parameters
                + head_cost * softmax_layers_span
```

`head_cost` is `12 * q_width` for GQA/MHA/MQA and
`6 * heads * (qk_nope + qk_rope + v_head_dim)` for MLA. Linear-attention layers add no
sequence-quadratic term beyond their parameters in `6 * active`. `sequence_length` must
be at most `context`.

KV cache at inference is summed per layer: global softmax layers store every token;
sliding-window layers store at most `sliding_window` tokens; KV-shared layers store
nothing; K=V layers store one tensor instead of two; MLA stores
`kv_lora_rank + qk_rope_head_dim` per layer; linear layers store a constant recurrent
state (`linear_state_bytes` or `linear_expand * hidden * 128 * element_bytes`).
`kv_cache_bytes_per_token` is the average per token at `context`;
`attention_kv_cache_bytes` is exact for a sequence length and batch. `element_bytes`
must be 1, 2 or 4 (default 2).

In the planner's memory estimate, parameters are still counted from `dense_total` and
`routed_expert_parameters` (with a simple uniform activation formula per layer), and
recomputation is charged in FLOPs, time and cost when activation checkpointing is on.

### Tiers

The tiers are owner-chosen planning envelopes, not claims about any company's model.
Change them or supply your own numbers. The last three exercise the pattern support and
are labelled as approximations of published architecture families.

| Tier | Label | Shape | Default tokens | Default sequence | Parameters | Patterns |
| --- | --- | --- | --- | --- | --- | --- |
| `pilot` | Pilot dense 1.7B | 24 layers, 2048 hidden, 16 heads / 4 KV, intermediate 8192, vocab 131072, context 32768, tied | 40B | 4096 | ~1.73B dense | dense, gqa, tied-embeddings |
| `lab` | Lab dense 70B | 80 layers, 8192 hidden, 64 heads / 8 KV, intermediate 28672, vocab 131072, context 32768 | 1.4T | 8192 | ~70.6B dense | dense, gqa |
| `frontier-lite` | Frontier-lite MoE 317B (26B active) | 64 layers, 6144 hidden, 48 heads / 8 KV, 128 experts, 8 active, expert intermediate 2048, vocab 131072, context 131072 | 5T | 8192 | ~316.5B total / ~26.6B active | moe, gqa, all-moe |
| `frontier` | Frontier MoE 1.05T (46B active) | 80 layers, 8192 hidden, 64 heads / 8 KV, 256 experts, 8 active, expert intermediate 2048, vocab 131072, context 131072 | 15T | 8192 | ~1.045T total / ~46.6B active | moe, gqa, all-moe |
| `mla-moe` | MLA MoE 683B (38B active, DeepSeek-V3 style) | 61 layers, 7168 hidden, 128 heads, MLA ranks 512/1536, 256 experts / 8 active + shared 2048, first 3 layers dense, 1 MTP module, vocab 129280, context 163840 | 14.8T | 4096 | ~682.6B total / ~37.6B active | moe, mla, first-dense-then-moe, shared-experts, multi-token-prediction |
| `hybrid-linear` | Hybrid linear-attention MoE 80B (3B active) | 48 layers (36 linear gated-DeltaNet, 12 GQA), 2048 hidden, 16 heads / 2 KV, 512 experts / 10 active + shared 512, expand 2, vocab 151936, context 262144 | 1.5T | 8192 | ~79.2B total / ~3.35B active | moe, gqa, all-moe, shared-experts, linear-attention-hybrid, gated_deltanet |
| `interleaved-moe` | Interleaved MoE 106B (34B active) | 48 layers alternating dense/MoE (`moe_layer_frequency = 2`), alternating local (8192) / global attention (24 each), QK-norm, 16 experts / 1 active + shared 2048, vocab 202048, context 1M | 8T | 8192 | ~106.0B total / ~33.5B active | moe, gqa, interleaved-moe, shared-experts, sliding-window, local-global-hybrid, qk-norm |

The `frontier` tier is the Claude-sized planning envelope: about 1.05T total parameters
with about 46B active, 15T training tokens, and 128 x 8 H200 GPUs as the starting
cluster (`nebius-frontier-h200`). The new pattern tiers are checked into `spec.py` and
covered by `test_spec.py`; their total/active numbers follow this platform's formulas
and may differ a few percent from a vendor's published figures.

## Generative media families (image, video, music) (`media.py`)

The planning layer is not language-model-only. `modelanvil/runners/training/frontier/media.py`
plans generative image models (a Nano Banana-class flow/diffusion transformer), video
models (a Kling-class spatiotemporal transformer) and music models (a Suno-class
codec-token autoregressive language model or latent diffusion generator). These are
**planning envelopes**, not descriptions of any company's undisclosed architecture and
not implementations of those products. Bounded image, audio/music and video pilot
trainers (`media_pilot.py`, `audio_pilot.py`, `video_pilot.py`, below) exist, but no
full generative-media trainer, dataset pipeline, VAE, audio codec, text encoder or
evaluator is built yet. Media plans carry the same
`execution: {"status": "plan_only", "frontier_execution_ready": false, "blocking_gaps": [...]}`
and `generative_media_training` in `execution.blocking_gaps`, and export the same
template-only launch bundles as language plans.

`planner.plan_training` routes a media model to `plan_media_training` when `model` is a
media preset id (`image-frontier`, `video-frontier`, `music-frontier`), a dict with a
`family` key (`{"family": "image", ...}`), or a single-key `{"preset": <media id>}`
object. A media plan still uses plan schema `modelanvil.frontier-plan.v1`; `model`
includes `family` and an architecture document with schema
`modelanvil.frontier-media-architecture.v1`. Media presets are not language tiers, and
`POST /api/v1/training-runs/frontier-size-model/` remains a language-model size search;
media plans are created from presets or explicit media specs.

A media spec requires `family` to be `image`, `video` or `music`; unknown fields are
refused. Common block validation accepts 1 to 256 layers, hidden 64 to 32,768, heads and
KV heads 1 to 2,048 with `kv_heads` dividing `heads`, head dimension 16 to 1,024,
intermediate 64 to 1,048,576, text dimension 64 to 32,768, text tokens 1 to 1,000,000,
and text-encoder, VAE, codec or audio-branch parameter counts up to 2^46. Flags
(`text_encoder_trainable`, `gated`, `cross_attention`) must be true or false. Names are
1 to 80 characters.

### Shared transformer accounting

Image and video use a rectified-flow/diffusion transformer; music uses a decoder
transformer (codec-token or latent-diffusion backbone). For one layer with `q_width =
heads * head_dim` and `kv_width = kv_heads * head_dim`:

```
self_attention = hidden * q_width * 2 + 2 * hidden * kv_width
cross_attention = 2 * text_dim * q_width                  (when cross_attention)
mlp = (3 if gated else 2) * hidden * intermediate
norms = 8 * hidden                                        (two RMSNorm widths plus AdaLN-style modulation)
layer_parameters = self_attention + cross_attention + mlp + norms
```

The `cross_attention` term exists for image and video when `cross_attention` is true
(default true). The music transformer block calls the same layer function with
`cross_attention=False`; text conditioning is a frozen text encoder plus an
autoregressive/diffusion generator.

For image and video:

```
patch_embed = latent_channels * patch_size^2 * hidden
final = hidden^2 + latent_channels * patch_size^2 * hidden + 2 * hidden
backbone = layers * layer_parameters + patch_embed + final
```

- Image: `trainable = backbone + (text_encoder_parameters if text_encoder_trainable else 0)`;
  `total = backbone + text_encoder_parameters + vae_parameters`.
- Video: `trainable = backbone + audio_branch_parameters + (text_encoder_parameters if text_encoder_trainable else 0)`;
  `total = backbone + audio_branch_parameters + text_encoder_parameters + vae_parameters`.
- Music codec-token (`generator="codec_ar"`):
  `backbone = layers * layer_parameters + 2 * codebooks * codebook_size * hidden`
  (token embeddings plus output heads); `trainable = backbone + (text_encoder_parameters if text_encoder_trainable else 0)`;
  `total = backbone + text_encoder_parameters + codec_parameters`.
- Music latent diffusion (`generator="latent_diffusion"`):
  `backbone = layers * layer_parameters + 2 * latent_dim * hidden`;
  `trainable = backbone + (text_encoder_parameters if text_encoder_trainable else 0)`;
  `total = backbone + text_encoder_parameters + codec_parameters`.

Text encoders are frozen by default (`text_encoder_trainable = false`), and VAEs/codecs
are always frozen. Frozen parts count in `total` and weight memory, but not in
`trainable`/`active`, and carry no gradients or optimizer state; setting
`text_encoder_trainable = true` moves the text encoder into `trainable`/`active` and
adds its gradients and optimizer state. `media_breakdown` reports `total`, `active`
(equal to `trainable`), `trainable`, `frozen` (`total - trainable`), `backbone`,
`encoder_total` (the frozen count), `dense_total = total`,
`per_layer_total = backbone // layers`, zero MoE/MTP/embedding fields, and
`non_embedding_total = total`. In a plan, `model.breakdown` and
`compute.parameters_active` use the same trainable count.

### ImageSpec (flow/diffusion image model)

Defaults: 1024 x 1024, VAE downsample 8, patch size 2, 16 latent channels, 48 layers,
hidden 4096, 32 heads / 8 KV heads, head dim 128, intermediate 12288, text dim 4096,
512 text tokens, frozen text encoder 4.7B parameters and VAE 84M parameters, gated,
cross-attention, `image_conditioning_tokens = 0` (the `image-frontier` preset uses 1024
reference-image tokens for instruction editing), 28 sampling steps.

The model is a flow/diffusion DiT over text tokens plus latent image patches and
optional reference-image tokens. It is trained with one random timestep per training
sample (sampling steps are for inference). The latent grid and sequence are:

```
latent_h = ceil(height / (vae_downsample * patch_size))
latent_w = ceil(width / (vae_downsample * patch_size))
image_tokens = latent_h * latent_w + image_conditioning_tokens
sequence = image_tokens + text_tokens
```

For the `image-frontier` preset, the latent grid is 64 x 64: 4,096 image tokens plus
1,024 reference-image tokens = 5,120 image tokens, plus 512 text tokens = **5,632
sequence tokens**.

Training FLOPs per sample:

```
weight_flops = 6 * backbone * sequence
attention = 12 * layers * q_width * sequence^2
cross = 12 * layers * q_width * sequence * text_tokens   (if cross_attention)
text_forward = 2 * text_encoder_parameters * text_tokens  (frozen or trainable)
train_flops = weight_flops + attention + cross + text_forward
forward_flops = 2 * backbone * sequence + attention / 3 + cross / 3 + text_forward
inference_flops = sampling_steps * forward_flops
```

`objective` is `"rectified-flow / diffusion transformer, one random timestep per training sample"`.

### VideoSpec (spatiotemporal video model)

Defaults: 1280 x 720, 24 fps, 5 seconds, spatial downsample 8, temporal compression 4,
patch size 2, 16 latent channels, `attention_mode = "factorized"` (or `"full3d"`), 48
layers, hidden 4096, 32 heads / 8 KV heads, head dim 128, intermediate 12288, text dim
4096, 512 text tokens, frozen text encoder 4.7B parameters and 3D VAE 700M parameters,
gated, cross-attention, `audio_latents = 0`, `audio_branch_parameters = 0`, 50 sampling
steps.

Frames are compressed by the 3D VAE and patchified in space and time:

```
frames = max(1, round(fps * seconds))
latent_frames = max(1, ceil(frames / temporal_compression))
spatial_tokens = ceil(height / (spatial_downsample * patch_size))
               * ceil(width / (spatial_downsample * patch_size))
video_tokens = latent_frames * spatial_tokens
sequence = video_tokens + text_tokens + audio_latents
```

For `video-frontier`: 120 frames compress to 30 latent frames; the spatial grid is
45 x 80 = 3,600 tokens per frame; 30 x 3,600 = 108,000 video tokens; plus 512 text
tokens = **108,512 sequence tokens**.

Optional joint audio latents extend the sequence by `audio_latents` tokens and
`audio_branch_parameters` count in trainable/total parameters. The current FLOP formula
does not add a separate audio-branch term; it uses the backbone and the extended
sequence.

Training FLOPs per sample:

```
weight_flops = 6 * backbone * sequence
attention = 12 * layers * q_width * sequence^2                              (full3d)
          = 12 * layers * q_width * (latent_frames * spatial_tokens^2
                                   + spatial_tokens * latent_frames^2)          (factorized)
cross = 12 * layers * q_width * sequence * text_tokens                     (if cross_attention)
text_forward = 2 * text_encoder_parameters * text_tokens
train_flops = weight_flops + attention + cross + text_forward
forward_flops = 2 * backbone * sequence + attention / 3 + cross / 3 + text_forward
inference_flops = sampling_steps * forward_flops
```

Factorized attention applies spatial attention within each latent frame and temporal
attention across frames at each spatial position. `full3d` attends over the whole
spatiotemporal sequence and is more expensive. Training uses one random timestep per
clip. `objective` names the attention mode, for example
`"video diffusion transformer, factorized attention, one random timestep per clip"`.

### MusicSpec (codec-token or latent-diffusion music model)

Defaults: `generator = "codec_ar"` (or `"latent_diffusion"`), 48 kHz sample rate, 8
codebooks, codebook size 4096, 50 Hz frame rate, maximum 180 seconds, latent frame rate
25, latent dimension 64, 30 diffusion steps, 32 layers, hidden 4096, 32 heads / 8 KV
heads, head dim 128, intermediate 12288, text dim 4096, 256 text tokens, frozen text
encoder 1B parameters and audio codec 300M parameters, gated.

For a codec-token autoregressive language model:

```
tokens_per_second = frame_rate * codebooks                  (8 * 50 = 400 tokens/s)
context_tokens = max_seconds * tokens_per_second             (180 * 400 = 72,000 tokens)
backbone = layers * layer_parameters + 2 * codebooks * codebook_size * hidden
```

For latent diffusion:

```
tokens_per_second = latent_frame_rate
context_tokens = max_seconds * tokens_per_second
backbone = layers * layer_parameters + 2 * latent_dim * hidden
```

The codec provides `tokens_per_second` acoustic tokens (or latent frames) and long
context; text/lyrics conditioning comes from the frozen text encoder, with the text
encoder forward charged once per clip and amortized over `max_seconds`. For both
generators:

```
weight_flops_per_second = 6 * backbone * tokens_per_second
attention_per_second = 12 * layers * q_width * context_tokens * tokens_per_second
text_forward = 2 * text_encoder_parameters * text_tokens
train_flops_per_second = weight_flops_per_second + attention_per_second + text_forward / max_seconds
train_flops_per_sample = train_flops_per_second * max_seconds
forward_per_second = 2 * backbone * tokens_per_second + attention_per_second / 3 + text_forward / max_seconds
inference_per_second = forward_per_second                         (codec_ar)
                     = diffusion_steps * forward_per_second       (latent_diffusion)
inference_flops_per_sample = inference_per_second * max_seconds
```

`objective` is `"codec-token autoregressive language model, one training step per token
stream"` or `"latent diffusion over audio latents, one random timestep per sample"`.
`media.unit_seconds` is the clip length (`max_seconds`) for music and null for image and
video.

### Media presets

The three presets are planning envelopes; their labels name a class of model, not a
vendor architecture. Values below are computed by the current code:

| Preset | Label / unit | Shape | Target samples | Sequence tokens | Total / trainable (frozen) | Train FLOPs/sample | Inference FLOPs/sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `image-frontier` | Image frontier (Nano Banana-class envelope), images | 1024 x 1024, 48 layers, hidden 4096, 32/8 heads, intermediate 12288, text 512, 1024 reference-image tokens, sampling 28 | 200,000,000 | 5,632 | 15,674,518,528 / 10,890,518,528 (4,784,000,000) | 454,463,940,460,544 | 4,331,502,377,631,744 |
| `video-frontier` | Video frontier (Kling-class envelope), clips | 1280 x 720 at 24 fps for 5 s (120 frames -> 30 latent frames), factorized attention, 48 layers, hidden 4096, 32/8 heads, intermediate 12288, text 512, sampling 50 | 2,000,000 | 108,512 | 16,290,518,528 / 10,890,518,528 (5,400,000,000) | 8,151,340,989,808,640 | 136,016,109,830,144,000 |
| `music-frontier` | Music frontier (Suno-class envelope), songs | codec-token AR, 48 kHz, 8 codebooks x 50 Hz = 400 tokens/s, up to 180 s, 32 layers, hidden 4096, 32/8 heads, text 256 | 200,000 | 72,000 | 7,743,499,520 / 6,443,499,520 (1,300,000,000) | 10,937,830,768,640,000 | 3,646,284,922,880,000 |

The frozen totals are 4.7B text encoder + 84M VAE for image; 4.7B text encoder + 700M VAE
for video; and 1B text encoder + 300M codec for music. Image and video share the same
10,890,518,528-parameter backbone. `media_rows()` exposes each preset as `id`, `family`,
`label`, `description`, `target_samples`, `unit`, `spec`, `breakdown`, `sequence_tokens`,
`flops_per_sample`, `inference_flops_per_sample` and a `unit_note` stating that the
trainer, pipeline, VAE/codec and evaluators are not built.

### Media training inputs, parallelism and memory

Media plans accept only `TRAINING_KEYS` for media:
`samples`, `precision`, `zero_stage`, `activation_checkpointing`, `micro_batch_size`,
`gradient_accumulation_steps`, `mfu`, `parallel`, `checkpoint_every_steps`,
`checkpoint_retention`, `checkpoint_write_gbps` and `checkpoint_every_minutes`.
Language-model keys such as `tokens`, `unique_tokens`, `sequence_length`,
`tokens_per_active_param`, `micro_batch` alternatives or `parallel.pipeline`/`expert`
are unknown fields and refused with `ValueError` (API 400). `samples` defaults to the
preset's `target_samples` (200M images, 2M clips, 200k songs) or 1,000,000 for an
explicit spec, and must be an integer from 1 to 10^12. Other defaults and ranges:
`precision` `bf16` (or `fp8`), `zero_stage` 3 (0 to 3), `activation_checkpointing` true,
`micro_batch_size` 1 (1 to 4096), `gradient_accumulation_steps` 1 (1 to 1,000,000),
`mfu` 0.35 (0.01 to 0.95), `parallel` `"auto"` or `{tensor, context}` values 1 to 1024,
and checkpoint cadence/retention/write-speed defaults matching language plans. A
non-object body or bad type is 400; `fp8` requires an accelerator with FP8 compute.

Media parallelism uses FSDP/ZeRO, tensor parallelism and context parallelism over the
sequence; there is no pipeline or expert dimension. Automatic candidates try tensor
parallelism 1, 2, 4 or 8 dividing both `heads` and `kv_heads`, and context parallelism
1, 2, 4 or 8 dividing `sequence_tokens`. A candidate is valid when
`world % (tp * cp) == 0`; it records `pipeline: 1`, `expert: 1` and `data = world / (tp *
cp)`. Candidates are sorted by `(tensor * context, tensor, context)`, preferring the
most data-parallel layout, then tensor, then context. Auto layout takes the first layout
that fits, or the smallest estimated memory; an explicit `parallel` object is validated
and an impossible value raises `ValueError`. The result reports `layout` as `auto` or
`explicit` and counts of candidates checked and fitting.

For one GPU, with `tp`, `cp`, `dp = world / (tp * cp)` and `sequence = sequence_tokens`
(or `context_tokens` for music):

```
weights   = total_parameters * weight_bytes / (tp * dp if zero_stage == 3 else tp)
gradients = trainable_parameters * 4 / (tp * dp if zero_stage >= 2 else tp)
optimizer = trainable_parameters * 12 / (tp * dp if zero_stage >= 1 else tp)
tokens_per_rank = micro_batch_size * sequence / (tp * cp)
```

Activations use a constant `16 * hidden` per token-layer plus a checkpointed layer term:

```
with activation_checkpointing:
  activations = tokens_per_rank * (16 * hidden * 2 + layers * 2 * hidden * 2)
without:
  activations = tokens_per_rank * layers * 16 * hidden * 2
```

There are no logits bytes (`logits_bytes: 0`). Total memory is
`(weights + gradients + optimizer + activations) * 1.06 + 1 GiB`, usable memory is 90% of
the accelerator's memory, and `fits = total <= usable`. Frozen encoders occupy weight
memory but no gradients or optimizer state. If a layout does not fit, advice suggests
activation checkpointing, Zero stage 3, `fp8`, more nodes, a smaller micro-batch, or
tensor/context parallelism; when pure FSDP fits it says so.

### Media plan fields, compute and checkpoints

A media plan has the same top-level fields as a language plan plus `media`:

- `model`: `name`, `family` (`image`, `video` or `music`), `spec`, `breakdown`, `digest`,
  and `architecture_config` (`modelanvil.frontier-media-architecture.v1` with
  family-specific fields such as latent grid, frames, sequence tokens, attention mode,
  codebooks or generator).
- `media`: `family`, `unit` (`images`, `clips` or `songs`), `unit_seconds` (180 for music,
  null for image/video), `samples`, `sequence_tokens`, `facts` (family-specific metrics
  such as `image_tokens`, `frames`, `latent_frames`, `spatial_tokens_per_frame`,
  `video_tokens`, `tokens_per_second`, `context_tokens`, `seconds_per_sample`,
  backbone/trainable/total parameters, training/inference FLOPs, `text_tokens`,
  `audio_latents`, `objective`) and `objective`; the architecture config also carries
  fields such as the image latent grid.
- `training`, `cluster`, `parallel`, `memory`, `compute`, `data`, `checkpoints`,
  `feasible`, `warnings`, `advice`.

`compute` reports `parameters_total`/`parameters_active` (active is trainable),
`flops_per_token: 0`, `flops_per_sample`, `global_batch_samples` and `global_batch_tokens`
(both `micro_batch_size * gradient_accumulation_steps * dp`), `steps = ceil(samples /
global_batch_samples)`, `tokens`/`samples` and `tokens_processed`/`samples_processed`,
`model_flops`, `recompute_factor` (4/3 with activation checkpointing on, else 1.0),
`total_flops`, wall time, GPU-hours, cost, energy, step seconds, samples/tokens per
second and `inference_flops_per_sample`. As with language plans, checkpointing charges
one extra forward pass.

`data` reports `samples`, `unit`, `sequence_tokens`, `tokenized_bytes`/`tokenized_gib`
and `shards_1gib` at 2 bytes per sequence token per training sample (null for more than
10^10 samples), `required_read_gbps`, and a note that latent/token storage is an
approximation and raw media bytes depend on resolution, duration and codec.

A checkpoint stores full weights for all parameters plus FP32 master weights and AdamW
moments for trainable parameters only:
`bytes_per_checkpoint = total_parameters * weight_bytes + trainable_parameters * 12`
(frozen encoders are stored without optimizer state). `sharded_bytes_per_rank` uses
`total * weight_bytes / (tp * (dp if zero_stage == 3 else 1))` plus
`trainable * 12 / (tp * (dp if zero_stage >= 1 else 1))`. Auto cadence is
`max(checkpoint_every_minutes * 60, 10 * write_seconds)` converted to steps with the
same formula as language plans; explicit `checkpoint_every_steps` is capped at `steps`.
The plan reports every-steps/minutes, count, GiB per checkpoint, sharded bytes/GiB per
rank, write seconds, retention/storage, overhead fraction and maximum lost work.
Warnings cover pilot-only runtimes, checkpoint overhead above 5%, MFU above 55%, the
planning-envelope/not-built note, and always that numbers are planning estimates.

Blocked runtimes follow the same cluster validation as language plans:
`render` (or any `can_train: false` runtime) returns `feasible: false` with null
parallel/memory/compute/data/checkpoints and `media.unit: null`, plus a warning and
advice to pick a GPU runtime; an unsupported accelerator, single-node/pilot limit, bad
`rack_nodes` divisibility or invalid explicit parallel value raises `ValueError`. Media
plans are saved, previewed and exported through the same `/api/v1/training-runs/frontier-plan/`,
`frontier-plans/` and bundle routes as language plans.

## Sizing any model (`sizing.py`)

`size_model(target_parameters, ...)` searches valid dense or MoE shapes and returns the
closest one under the same parameter definitions as `spec.py`. The target is total
parameters and must be an integer from 10,000,000 to 5,000,000,000,000 inclusive.

Options:

- core: `kind` (`dense` default or `moe`), `vocab`, `context`, `tied`, `gated` (default
  true), `head_dim`;
- MoE: `experts`, `active_experts`, `active_fraction`, `moe_layer_frequency`,
  `first_dense_layers`, `shared_expert_ratio`;
- patterns: `attention` (`gqa` default or `mla`), `mla_kv_lora_rank`,
  `mla_q_lora_rank`, `linear_attention_fraction`, `linear_kind`, `linear_expand`,
  `local_attention_fraction`, `sliding_window`, `qk_norm`, `attention_sinks`,
  `mtp_modules`.

Defaults:

- `head_dim`: 128 for `attention="mla"`; otherwise 64 below 300M parameters and 128 at
  or above 300M. Allowed values are 64, 128 and 256.
- `vocab`: 8192 below 50M, 32768 below 2B, otherwise 131072. Allowed range is 256 to
  2,000,000.
- `context`: 4096 below 10B parameters, otherwise 8192. Allowed range is 512 to
  10,000,000.
- `tied`: true below 2B parameters, otherwise false.
- MoE `experts`: 16 below 5B, 32 below 30B, 64 below 150B, 128 below 500B, 256 below
  2T, otherwise 512.
- MoE `active_fraction` defaults to 0.06 (6%) and must be from 0.005 to 1. The active
  expert count is `round(experts * active_fraction)`, at least 1. Giving both
  `active_experts` and `active_fraction` is refused.
- MoE placement: `first_dense_layers` 0 to 511 (default 0); `moe_layer_frequency` 1 to
  512 (default 1); `shared_expert_ratio` 0 to 4 (default 0.0). A nonzero shared ratio
  makes the shared expert width the rounded expert width times the ratio, rounded to a
  multiple of 128.
- Pattern defaults: `attention="gqa"`, MLA LoRA ranks `16` to `65,536` when given
  (otherwise derived from hidden size; `q_lora_rank` defaults to three times
  `kv_lora_rank`); `linear_kind="none"`, `linear_expand=2` (1 to 16),
  `linear_attention_fraction=0.0`, `local_attention_fraction=0.0`,
  `sliding_window=0`, `qk_norm=false`, `attention_sinks=false`, `mtp_modules=0` (0 to
  8). All fractions are from 0 to 1 and
  `linear_attention_fraction + local_attention_fraction <= 1`. A nonzero linear
  fraction requires a `linear_kind` other than `none`; a zero linear fraction requires
  `none`. A nonzero local fraction requires `sliding_window >= 16` (maximum
  10,000,000). MLA fields only apply when `attention="mla"`.

Strict validation applies to every option:

- `vocab` 256 to 2,000,000; `context` 512 to 10,000,000; `active_fraction` 0.005 to 1;
  `shared_expert_ratio` finite 0 to 4; `mtp_modules` 0 to 8; `first_dense_layers` and
  `moe_layer_frequency` integers (booleans and floats refused); `qk_norm` and
  `attention_sinks` booleans.
- Dense models refuse `experts`, `active_experts`, `active_fraction`,
  `first_dense_layers`, a non-default `moe_layer_frequency` and `shared_expert_ratio`.
- MLA LoRA ranks must be integers from 16 to 65,536, and cannot be given for GQA.

The search is deterministic. Dense models solve the MLP width for each (layers, hidden)
pair; MoE models solve the expert width. For each layer count, linear layers are
`round(layers * linear_attention_fraction)` and local layers are
`round((layers - linear_layers) * local_attention_fraction)`. MoE layers follow
`first_dense_layers` and `moe_layer_frequency`; when dense layers remain, a dense width
of `round(3 * hidden, 128)` is used. Widths are rounded to a multiple of 128 and searched
within sensible bounds. Candidate score is relative parameter error plus a small depth
penalty (`ideal_layers = max(6, 0.0085 * hidden)`). If the best shape is more than 15%
away from the target, sizing raises `ValueError`. Typical sizes land within 2%.

The response schema is `modelanvil.frontier-sized-model.v1`. It includes the spec (named
`sized-dense-...` or `sized-moe-...`), breakdown, digest, `patterns` (short pattern
names such as `mla`, `linear-attention-hybrid`, `gated_deltanet`, `interleaved-moe`,
`sliding-window`, `qk-norm`), `flops_per_token` at
`sequence_length = min(8192, context)`, `recommended_tokens` (20 x active parameters),
the architecture document and notes. A note says linear-attention and state estimates
are approximations and that no training runtime instantiates the architecture yet.

A plan request accepts `{"target_parameters": 7000000000}` as its `model`, with the other
sizing options beside it. Unknown fields are rejected. The sized spec is used directly;
the default sequence length comes from the sized model and tokens default to 20 x active
parameters unless supplied.

## Planner (`planner.py`)

`plan_training(model, training, cluster)` is pure arithmetic over a spec, training
settings and a cluster shape. It returns schema `modelanvil.frontier-plan.v1` with:

- `execution`, `model`, `training`, `cluster`, `parallel`, `memory`, `compute`, `data`,
  `checkpoints`, `feasible`, `warnings` and `advice`.

The `model` input may be a tier id, `{"tier": "frontier"}` / `{"preset": "frontier"}`, an
explicit spec object, a catalog row with `spec`, or a sizing request with
`target_parameters`.

### Training settings

| Field | Default | Accepted |
| --- | --- | --- |
| `tokens` | tier default, or `tokens_per_active_param * active` | integer, 1 to 10^16 |
| `tokens_per_active_param` | 20 | 0.1 to 10,000 |
| `unique_tokens` | `tokens` | 1 to `tokens` |
| `sequence_length` | `min(8192, context)` | 128 to `context` |
| `micro_batch_size` | 1 | 1 to 4096 |
| `gradient_accumulation_steps` | 1 | 1 to 1,000,000 |
| `precision` | `bf16` | `bf16` or `fp8` |
| `zero_stage` | 3 | 0 to 3 |
| `activation_checkpointing` | true | boolean |
| `mfu` | 0.35 | 0.01 to 0.95 |
| `checkpoint_every_steps` | 0 (auto) | 0 to 10^9 |
| `checkpoint_retention` | 3 | 1 to 20 |
| `checkpoint_write_gbps` | 4.0 | 0.01 to 100,000 |
| `checkpoint_every_minutes` | 30 | 0.1 to 10,080 |
| `parallel` | `"auto"` | `"auto"` or `{tensor, pipeline, expert, context}` with values 1 to 1024 |

If a tier is named and `tokens_per_active_param` is supplied without `tokens`, the tier's
default token budget is dropped and tokens are derived from active parameters.
`unique_tokens` cannot exceed `tokens`. Unknown fields are rejected.

### Cluster and runtime validation

The cluster has these keys:

| Field | Default | Notes |
| --- | --- | --- |
| `accelerator` | required | Catalog accelerator id |
| `runtime` | `kubernetes` | Catalog runtime id |
| `nodes` | 1 | 1 to 4096; single-node runtimes require `nodes = 1` |
| `gpus_per_node` | runtime default (8; Colab 1; GB200/GB300 4) | Bounded by runtime `max_gpus_per_node` |
| `hourly_rate_per_gpu` | accelerator reference price | 0 to 100,000 |
| `rack_nodes` | accelerator `rack_nodes` if defined (GB200/GB300: 18) | 1 to 4096; if explicit, `nodes` must be a multiple of it |

Validation rules:

- A trainable runtime (`can_train: true`) accepts only accelerators in its
  `gpu_classes`; an unsupported pair raises `ValueError`.
- A runtime with `multi_node: false` refuses `nodes != 1`. A `pilot_only` runtime also
  refuses a world size above `max_gpus_per_node` (and has no multi-node layout).
- `gpus_per_node` defaults to the runtime default, except that an accelerator with its
  own `gpus_per_node` (GB200/GB300 NVL72 trays have 4 GPUs) sets the default. Explicit
  values are still checked against the runtime maximum (8 for most trainable runtimes;
  64 for `custom`; 1 for `colab`).
- The world size `nodes * gpus_per_node` cannot exceed 65,536 GPUs.
- `rack_nodes`: when omitted, an accelerator with `rack_nodes` (18 for GB200/GB300
  NVL72, meaning 18 four-GPU nodes in a 72-GPU NVLink domain) uses that value and adds
  `rack_nodes` and `nvlink_domains = nodes // rack_nodes` to the plan cluster. A partial
  domain is feasible and gets a warning. If `rack_nodes` is supplied explicitly,
  `nodes` must be a multiple of it; otherwise the request is refused (omit `rack_nodes`
  for a partial-domain plan). Explicit racks also work on other accelerators (for
  example 4 nodes with `rack_nodes: 2` gives 2 domains).
- A runtime with `can_train: false` (such as `render`) is not an error: the plan is
  returned with `feasible: false`, null parallel/memory/compute/data/checkpoints,
  `total_gpus: 0`, a warning and advice to pick a GPU runtime.
- `fp8` requires an accelerator with `fp8_tflops`; A100 and T4 have none.

### Memory accounting

One GPU's memory is estimated as follows. `tp`, `pp`, `ep`, `cp` are tensor, pipeline,
expert and context parallelism, `world = nodes * gpus_per_node`, and
`dp = world / (tp * pp * cp)`. `dense_total` excludes routed backbone experts;
`routed_expert_parameters` is the routed-expert part.

- Weights use 2 bytes per parameter in `bf16` and 1 byte in `fp8`. Dense weights are
  divided by `tp * pp * (dp if zero_stage == 3 else 1)`. Routed experts are divided by
  `tp * pp * (dp if zero_stage == 3 else ep)`.
- Gradients use 4 bytes per parameter (FP32 gradient copy). Dense gradients divide by
  `tp * pp * (dp if zero_stage >= 2 else 1)`; routed experts by
  `tp * pp * (dp if zero_stage >= 2 else ep)`.
- AdamW optimizer state uses 12 bytes per parameter (FP32 master weight plus two AdamW
  moments). Dense optimizer state divides by
  `tp * pp * (dp if zero_stage >= 1 else 1)`; routed experts by
  `tp * pp * (dp if zero_stage >= 1 else ep)`.
- Activations are bf16 estimates. For one token and one layer the elements are
  `5 * hidden + 4 * q_width + 3 * kv_width + 4 * active_mlp_width`, times 2 bytes,
  divided by `tp` (at least 1). `tokens_per_rank = micro_batch_size * sequence_length / cp`
  and `layers_per_stage = layers / pp`. With activation checkpointing, activations are
  `tokens_per_rank * (per_token_layer + layers_per_stage * hidden * 2)`; without it,
  `tokens_per_rank * per_token_layer * layers_per_stage`.
- Logits use a chunk of at most 1,024 tokens:
  `min(tokens_per_rank, 1024) * vocab * 4 * 3`.
- For multi-worker pure FSDP2, `gather_buffer_bytes` allows for the root,
  two decoder blocks including their expert groups, and matching gradient buffers.
  Allow extra space for hardware-specific kernels, collectives and allocator behavior.
- Add a 1 GiB workspace. Total is
  `(weights + gradients + optimizer + activations + logits + gather_buffer_bytes) * 1.06 + 1 GiB`.
  The 1.06 factor is fragmentation. Usable memory is 90% of the accelerator's memory in
  GiB. The plan fits when total is at most usable; `utilization` is total / usable.

This is a uniform per-layer memory model; it uses the architecture's `q_width`,
`kv_width`, `active_mlp_width` and parameter buckets but does not simulate per-layer
heterogeneity or interconnect bandwidth.

### Parallel layout

Automatic search tries tensor parallelism 1, 2, 4 or 8 (dividing `heads` and `kv_heads`;
for MLA `kv_heads` is 0 so only `heads` constrains it); pipeline stages that divide the
layer count up to 64; context parallelism 1, 2, 4 or 8 (dividing `sequence_length`); and
for MoE expert parallelism 1 plus divisors of `experts` among 2, 4, 8, 16, 32 and 64. A
layout is valid only when:

- the world size divides by `tp * pp * cp`;
- pipeline stages divide the layers;
- tensor parallelism divides heads and KV heads;
- context parallelism divides the sequence length;
- for MoE, expert parallelism divides both `experts` and `dp`; dense models require
  `ep == 1`.

Candidates are sorted by the product `tp * pp * cp * ep`, then pipeline, tensor, context
and expert parallelism. Auto layout takes the first layout that fits, or the layout with
the smallest estimated memory when none fits. The result reports `layout` as `auto` or
`explicit` and counts of candidates checked and fitting. An explicit `parallel` object
is honored; values that cannot form any valid layout raise an error.

When a layout does not fit, `advice` suggests turning on activation checkpointing, using
Zero stage 3, using `fp8` when supported, adding nodes or pipeline stages, or reducing
per-device state. When the pure FSDP2 memory estimate fits, the plan recommends a
trial to measure memory, sustained throughput and checkpoint writes.

### Time, cost and energy

Let `sequence = sequence_length` and `sample_replicas = strategy.data / strategy.expert`.
Expert ranks in each replica process the same tokens.

```
flops_per_token     = 6 * active_parameters + attention_term(spec, sequence)
global_batch_tokens = micro_batch_size * gradient_accumulation_steps * sequence * sample_replicas
steps               = ceil(tokens / global_batch_tokens)
processed_tokens    = steps * global_batch_tokens
model_flops         = flops_per_token * processed_tokens
recompute_factor    = 4/3 when activation_checkpointing is on, else 1.0
total_flops         = round(model_flops * recompute_factor)
effective_flops     = world * peak_flops_per_gpu * mfu
wall_seconds        = total_flops / effective_flops
gpu_hours           = wall_seconds / 3600 * world
cost_usd            = gpu_hours * hourly_rate_per_gpu
energy_kwh          = world * power_watts / 1000 * wall_hours * 1.15
```

`peak_flops_per_gpu` uses the accelerator's `bf16_tflops` or `fp8_tflops` (times 10^12).
Full activation checkpointing recomputes one forward pass, so the three training passes
become four and FLOPs, wall time, cost and energy carry `recompute_factor = 4/3`;
`model_flops` and `recompute_factor` are reported beside `total_flops`. The energy
estimate uses power usage effectiveness 1.15. The plan also reports step seconds, tokens
per second and wall days. Every number is an estimate for planning; no GPU was measured.

### Data and checkpoints

Data estimates assume 2 bytes per token when `vocab <= 65536` and 4 bytes above that
(uint16 vs uint32 storage). `repeat = tokens / unique_tokens`. Tokenized bytes are
`tokens * token_bytes`; the plan reports tokenized bytes and GiB, raw text GB at about 4
UTF-8 bytes per token, required tokens and read bandwidth per second, and a count of
1 GiB shards. The raw-text factor is an assumption; measure your tokenizer's fertility.

The planner budgets `total_parameters * (weight_bytes + 12)` for a checkpoint.
`weight_bytes` is 1 for `fp8` and 2 for `bf16`. This allows for a low-precision
weight copy alongside the FP32 weights and AdamW moments. The FSDP2 writer
saves only the FP32 weights and moments plus step counters, metadata and the
tokenizer. Budget an additional generation during rotation, shown in
`peak_storage_gib`. The planner uses
`write_seconds = checkpoint_bytes / (checkpoint_write_gbps * 10^9)`.

With `checkpoint_every_steps == 0`, cadence is automatic:
`target_seconds = max(checkpoint_every_minutes * 60, 10 * write_seconds)`, then
`every_steps = max(1, min(steps, round(target_seconds / step_seconds)))`. In other words
the configured interval is used unless saving would otherwise take more than about 10%
of wall time, in which case the interval grows to at least ten times the write time.
Because activation checkpointing increases wall time, the automatic step cadence also
changes. An explicit `checkpoint_every_steps` is capped at the total step count.

Per-rank checkpoint size uses the same dense/routed and ZeRO-stage shard denominators
as memory, for weights plus optimizer state (no gradients):

```
sharded_bytes_per_rank =
    dense * weight_bytes / (tp * pp * (dp if zero_stage == 3 else 1))
  + routed * weight_bytes / (tp * pp * (dp if zero_stage == 3 else ep))
  + dense * 12 / (tp * pp * (dp if zero_stage >= 1 else 1))
  + routed * 12 / (tp * pp * (dp if zero_stage >= 1 else ep))
```

The plan reports `sharded_bytes_per_rank` and `sharded_gib_per_rank` (rounded), checkpoint
count, GiB per checkpoint, write seconds, retained checkpoints and storage, overhead
seconds and fraction of wall time, and maximum lost work
(`every_steps * step_seconds + write_seconds`). Warnings appear for a partial rack/NVL72
domain, pilot-only runtimes, expert parallelism combined with Zero stage 3, context
parallelism, synchronous checkpoint overhead above 5%, MFU above 55%, repeating the
unique corpus more than 4 times, and always that all numbers are planning estimates.

### Validation and errors

Unknown training, cluster or parallel fields raise `ValueError`; the API turns these into
400 responses (including non-object JSON bodies). Invalid ranges, bad types, unknown
tiers, unknown accelerators or runtimes, an accelerator not in the runtime's
`gpu_classes`, a sequence longer than context, FP8 on an accelerator without FP8, invalid
explicit parallel values, multi-node requests on single-node or pilot-only runtimes,
explicit `rack_nodes` that does not divide `nodes`, and world sizes above 65,536 are
refused. A control-plane runtime such as `render` is not an error: it returns 200 with
`feasible: false` and null compute fields, plus advice to choose a GPU runtime.

For reference, the `nebius-frontier-h200` plan (1,024 H200 GPUs, 15T tokens, bf16, 35%
MFU, activation checkpointing on) is feasible in the model: about 1.045T total / 46.6B
active parameters, 224.6 days, about $22.0M at the dated $3.99 per GPU-hour reference
price, 13,627.7 GiB per checkpoint and 13.31 GiB sharded per rank. Those are arithmetic
estimates, not a measured run.

## Cluster catalog and runtimes (`catalog.py`)

The catalog is dated `2026-12-30`. Prices are dated planning references (public list
rates observed 28-30 December 2026), not live quotes or procurement quotes. Pass
`hourly_rate_per_gpu` to use your own quote; the plan records the value used. The full
vendor research is in [GPU vendors and training runtimes for LLM pretraining (December 2026)](gpu-vendor-research-2026-12.md).
Catalog entries also carry HBM bandwidth, interconnect type/bandwidth, power and a
SkyPilot accelerator name; the planner uses memory, bf16/fp8 TFLOPs, power and price, and
does not model interconnect performance or simulate a network.

### Accelerators

There are 20 reference accelerators:

| Accelerator id | GPU | Memory | bf16 TFLOPs | fp8 TFLOPs | fp4 TFLOPs | Reference $/GPU-hour |
| --- | --- | --- | --- | --- | --- | --- |
| `t4-16` | NVIDIA T4 | 16 GiB | 65.0 | none | none | 0.26 |
| `l4-24` | NVIDIA L4 | 24 GiB | 121.0 | 242.0 | none | 0.44 |
| `l40s-48` | NVIDIA L40S | 48 GiB | 362.0 | 733.0 | none | 1.09 |
| `l40-48` | NVIDIA L40 | 48 GiB | 181.0 | 362.0 | none | 1.00 |
| `rtx6000ada-48` | NVIDIA RTX 6000 Ada | 48 GiB | 91.1 | 182.2 | none | 2.00 |
| `rtxpro6000-96` | NVIDIA RTX PRO 6000 Blackwell Server Edition | 96 GiB | 500.0 | 1,000.0 | 2,000.0 | 1.80 |
| `a100-sxm-40` | NVIDIA A100 SXM 40GB | 40 GiB | 312.0 | none | none | 1.29 |
| `a100-sxm-80` | NVIDIA A100 SXM 80GB | 80 GiB | 312.0 | none | none | 1.79 |
| `h100-pcie-80` | NVIDIA H100 PCIe 80GB | 80 GiB | 756.0 | 1,513.0 | none | 2.70 |
| `h100-nvl-94` | NVIDIA H100 NVL 94GB | 94 GiB | 835.5 | 1,670.5 | none | 2.80 |
| `h100-sxm-80` | NVIDIA H100 SXM 80GB | 80 GiB | 989.4 | 1,978.9 | none | 2.99 |
| `h200-nvl-141` | NVIDIA H200 NVL 141GB | 141 GiB | 835.5 | 1,670.5 | none | 5.00 |
| `h200-sxm-141` | NVIDIA H200 SXM 141GB | 141 GiB | 989.4 | 1,978.9 | none | 3.99 |
| `b200-sxm-180` | NVIDIA B200 SXM 180GB | 180 GiB | 2,250.0 | 4,500.0 | none | 5.99 |
| `b300-sxm-288` | NVIDIA B300 SXM 288GB | 288 GiB | 2,250.0 | 4,500.0 | 14,000.0 | 9.50 |
| `gb200-nvl72-186` | NVIDIA GB200 NVL72 186GB | 186 GiB | 2,500.0 | 5,000.0 | 10,000.0 | 13.77 |
| `gb300-nvl72-288` | NVIDIA GB300 NVL72 288GB | 288 GiB | 2,500.0 | 5,000.0 | 15,000.0 | 18.00 |
| `mi300x-192` | AMD Instinct MI300X 192GB | 192 GiB | 1,307.4 | 2,614.9 | none | 2.49 |
| `mi325x-256` | AMD Instinct MI325X 256GB | 256 GiB | 1,307.4 | 2,614.9 | none | 3.80 |
| `mi355x-288` | AMD Instinct MI355X 288GB | 288 GiB | 2,516.6 | 5,033.2 | 10,066.0 | 8.60 |

GB200 and GB300 NVL72 entries carry `rack_nodes: 18` and `gpus_per_node: 4` (18
four-GPU trays per 72-GPU NVLink domain). FP4 figures are catalog metadata; the planner
selects `bf16` or `fp8` only.

### Runtimes

There are 37 runtimes. All except `render` have `status: manifest_export` and
`can_train: true`; the catalogs describe what a launch bundle template can target, not a
submission API. The runtime `kind` selects the bundle file. Credentials are environment
variable names only; values live in `.env` or the process environment.

#### Orchestrators and owned clusters

| Runtime id | Kind | Manifest | Multi-node | Max GPUs/node | Notes |
| --- | --- | --- | --- | --- | --- |
| `kubernetes` | kubernetes | `k8s-jobset` | yes | 8 | Self-managed or another cloud. All 20 accelerators. Needs the JobSet and Prometheus Operator CRDs. GB200/GB300 are 4-GPU trays; 18 nodes form a 72-GPU NVLink domain. |
| `slurm` | slurm | `slurm-sbatch` | yes | 8 | Self-owned or rented Slurm (PCS/ParallelCluster, CycleCloud, Cluster Toolkit, OCI HPC Stack, managed Slurm). All 20 accelerators. Exports an sbatch with one torchrun task per node. |
| `skypilot` | skypilot | `skypilot-yaml` | yes | 8 | SkyPilot across 20+ clouds plus Kubernetes and Slurm. All 20 accelerators. Requires SkyPilot installed and cloud credentials from `.env`; validate the provider before export. |
| `dstack` | dstack | `dstack-task-yaml` | yes | 8 | dstack task/fleet on configured backends (AWS, GCP, Nebius, RunPod, Crusoe, Kubernetes, bare metal, and so on). All 20 accelerators. Use `placement: cluster` for InfiniBand fleets; verify backend env names for your dstack version. |
| `custom` | custom | `custom-runner` | yes | 64 | Command template for an owned cluster, registered under `/api/v1/custom-runners/`. All 20 accelerators. |

#### Hyperscalers

| Runtime id | Kind | Manifest | Multi-node | Max GPUs/node | Notes |
| --- | --- | --- | --- | --- | --- |
| `aws-sagemaker-hyperpod` | aws-sagemaker-hyperpod | `sagemaker-hyperpod-json` | yes | 8 | AWS SageMaker HyperPod `CreateCluster` request (EKS or Slurm orchestrator). H100, H200, B200, B300, GB200. Render JobSet/sbatch into the cluster; Capacity Blocks/UltraServer reservations are a separate console/API step. Credentials: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`, `AWS_REGION` (or default/IAM role). |
| `gcp-vertex` | gcp-vertex | `vertex-customjob-json` | yes | 8 | Google Cloud Vertex AI CustomJob. H100, H200, B200, GB200, GB300. DWS Flex-start jobs cap at 7 days; A4X/A4X Max are reservation-only. Credentials: `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT` (or `gcloud` ADC). |
| `azure-ml` | azure-ml | `azure-ml-job-yaml` | yes | 8 | Azure Machine Learning command job for ND H100 v5 / ND H200 v5. H100, H200. GB200/GB300 multi-node is AKS/VM-centric (use `kubernetes`). Credentials: `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_SUBSCRIPTION_ID` plus resource group/workspace config. |
| `oci-hpc` | slurm | `slurm-sbatch` | yes | 8 | Oracle OCI HPC Stack (`sbatch`) on a provisioned cluster. H100, H200, B200, B300, GB200, GB300, MI300X, MI355X. Bare-metal RDMA cluster networks are provisioned before job submission. Credentials: `OCI_CLI_*` or `OCI_CONFIG_FILE`/`OCI_CLI_PROFILE`. |
| `ibm-cloud` | kubernetes | `k8s-jobset` | yes | 8 | IBM Cloud IKS/ROKS GPU worker nodes. H100, H200, B300, MI300X. H200 is select-availability and B300 is request-based; not a first-line frontier option. Credentials: `IBMCLOUD_API_KEY` (or `IC_API_KEY`) and `IBMCLOUD_REGION`. |

#### Neoclouds and specialist cluster providers

| Runtime id | Kind | Manifest | Multi-node | Max GPUs/node | Notes |
| --- | --- | --- | --- | --- | --- |
| `nebius` | kubernetes | `k8s-jobset` | yes | 8 | Nebius AI Cloud mk8s: export a JobSet for a GPU node group; attach a Compute GPU cluster for InfiniBand. L40S, H100, H200, B200, B300, GB200, GB300, RTX PRO 6000. GB200/GB300 are sales-assisted and require full racks. No Nebius API is called. Credentials: `NEBIUS_IAM_TOKEN`, `NEBIUS_PROJECT_ID` (or service-account `SA_ID`/`AUTHKEY_ID`/`AUTHKEY_PRIV_PATH`). |
| `coreweave-cks` | kubernetes | `k8s-jobset` | yes | 8 | CoreWeave Kubernetes Service JobSet. H100, H200, B200, B300, GB200, GB300, RTX PRO 6000, L40S. GB200/GB300 use 4-GPU nodes and 18-node racks (`targetRacks`). Credentials: `COREWEAVE_API_TOKEN` and `KUBECONFIG` for workloads (optional `COREWEAVE_S3_ENDPOINT`). |
| `lambda-1cc` | kubernetes | `k8s-jobset` | yes | 8 | Lambda 1-Click Cluster reservation; console/sales managed (minimum 16 GPUs, 2 weeks to 1 year). H100, B200, B300. Exports a JobSet; Slurm also works on 1CC. `LAMBDA_API_KEY` is only for the on-demand Cloud API. |
| `fluidstack` | fluidstack | `fluidstack-cluster-json` | yes | 8 | Fluidstack reserved/sales-led managed Kubernetes or Slurm clusters. H100, H200, B200, GB200. Headline rates are unverified for self-serve capacity; get a confirmed quote. Requires `FLUIDSTACK_API_KEY`; Slurm may be support-assisted. |
| `crusoe` | crusoe | `crusoe-cluster-json` | yes | 8 | Crusoe Managed Kubernetes (CMK) or Managed Slurm cluster with 8-GPU InfiniBand node sets. H100, H200, B200, B300, MI300X, MI355X. Credentials: `CRUSOE_ACCESS_KEY_ID`, `CRUSOE_SECRET_KEY`, `CRUSOE_DEFAULT_PROJECT` (or `CRUSOE_CLIENT_ID`/`CRUSOE_CLIENT_SECRET`). |
| `runpod-clusters` | runpod-clusters | `runpod-clusters-json` | yes | 8 | RunPod Instant Clusters through API v2 (`POST /v2/clusters`). A100 80GB, H100, H200, B200, B300. Self-serve 2-8 nodes (16-64 GPUs) on demand; larger up to 512 GPUs sales-assisted. `RUNPOD_API_KEY`. |
| `together-clusters` | together-clusters | `together-clusters-json` | yes | 8 | Together AI GPU clusters (Kubernetes or Slurm). H100, H200, B200, B300, GB200, GB300, RTX PRO 6000. 8-256 GPUs on demand and up to 4,000+ reserved; GB200/GB300 are contact-sales. `TOGETHER_API_KEY`. |
| `modal` | modal | `modal-app-py` | yes | 8 | Modal Clusters serverless app (`@app.function` plus `@modal.clustered`, up to 32 nodes / 256 GPUs). B300, B200, H200, H100, RTX PRO 6000, A100 80/40, L40S, L4, T4. Exact clustered API is version-sensitive. Credentials: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`. |
| `hyperstack` | kubernetes | `k8s-jobset` | yes | 8 | Hyperstack Kubernetes/reserved dedicated clusters. H100 PCIe/SXM, H200, B200, B300, L40, L40S, RTX PRO 6000. On-demand multi-node fabric details are thin; verify InfiniBand/RDMA before frontier planning. Requires `HYPERSTACK_API_KEY`. |
| `digitalocean` | skypilot | `skypilot-yaml` | yes | 8 | DigitalOcean GPU Droplets via SkyPilot. H100, H200, B300, MI300X, MI325X, L40S, RTX 6000 Ada. Multi-node is support-gated (multiples of 8 GPUs, manual NCCL/RoCE setup; B300 on rail-optimized RoCE in MKC1). `DIGITALOCEAN_TOKEN`; Paperspace is legacy (`PAPERSPACE_API_KEY`). |
| `scaleway` | skypilot | `skypilot-yaml` | yes | 8 | Scaleway GPU instances via SkyPilot; SkyPilot support is unverified. H100 PCIe/SXM, B300, L4, L40S. Cluster On Demand (16-504 H100 SXM, Spectrum-X) is request-led. Credentials: `SCW_ACCESS_KEY`, `SCW_SECRET_KEY`, `SCW_DEFAULT_PROJECT_ID`, `SCW_DEFAULT_ZONE`, `SCW_DEFAULT_REGION`. |
| `verda` | skypilot | `skypilot-yaml` | yes | 8 | Verda (formerly DataCrunch) via SkyPilot. H100, H200, B200, B300, GB300, RTX PRO 6000, L40S, RTX 6000 Ada, A100 80GB. Instant clusters of 16-64 GPUs with InfiniBand are sales-assisted. Credentials: `VERDA_CLIENT_ID`, `VERDA_CLIENT_SECRET`. |
| `sfcompute` | sfcompute | `sfcompute-order-json` | yes | 8 | SF Compute market blocks: H100/H200, 8-GPU nodes, 3.2 Tb/s InfiniBand. Delivery is market-dependent; B300 is advertised but not verified. Credentials: `SF_API_KEY` (some CLI tooling accepts `SF_BEARER_TOKEN`). |
| `tensorwave` | slurm | `slurm-sbatch` | yes | 8 | TensorWave AMD-only bare metal with tenant Slurm or Kubernetes. MI300X, MI325X, MI355X. No public self-serve cluster API; reserved contracts, SSH/LDAP/scheduler access; budget for ROCm/RCCL porting. |
| `nscale` | kubernetes | `k8s-jobset` | yes | 8 | Nscale reserved/private cloud with NKS managed Kubernetes, Slurm or bare metal. H100, H200, B200, GB200, GB300. Quote-only, sales-led; no documented public token convention in `.env.example`. |
| `prime-intellect` | custom | `custom-runner` | yes | 8 | Prime Intellect aggregator/marketplace. H100, H200, B200, B300, RTX PRO 6000, L40S, A100 80GB. Requires a registered custom runner; verify the underlying provider and fabric. `PRIME_API_KEY`. |
| `jarvislabs` | custom | `custom-runner` | yes | 8 | Jarvis Labs. H100, H200, B200, RTX PRO 6000, A100 80/40, L4. Requires a registered custom runner; multi-node is sales-led and cluster API automation is unverified. `JL_API_KEY` (or `JARVISLABS_API_KEY`). |
| `yotta` | custom | `custom-runner` | yes | 8 | Yotta Labs (India). H100, H200, B200, B300, A100 80GB, RTX PRO 6000, RTX 6000 Ada. Requires a registered custom runner; cluster API automation beyond single instances is unverified. `YOTTA_API_KEY`. |
| `e2e-networks` | custom | `custom-runner` | yes | 8 | E2E Networks (India). H100, H200, B200, A100 40/80GB, RTX PRO 6000, L40S, L4. Requires a registered custom runner; multi-node fabric and cluster automation are unverified. Credentials: `E2E_NETWORKS_API_KEY`, `E2E_NETWORKS_AUTH_TOKEN`, optional `E2E_NETWORKS_PROJECT_ID`. |
| `ovhcloud` | custom | `custom-runner` | no | 8 | OVHcloud Public Cloud instances only. H100 PCIe, H200, B300, A100 80GB, L40S, L4. Requires a registered custom runner; pilot/EU-sovereign only, no managed multi-node cluster product or documented InfiniBand fabric. Credentials: `OVH_ENDPOINT`, `OVH_APPLICATION_KEY`, `OVH_APPLICATION_SECRET`, `OVH_CONSUMER_KEY`. |
| `baseten` | custom | `custom-runner` | yes | 8 | Baseten managed Training API (not raw cluster rental). H100, H200, B200, B300, GB300, RTX PRO 6000, A100 80GB, L40S, L4. Requires a registered custom runner; good for managed fine-tuning/some pretraining, not arbitrary frontier topology. `BASETEN_API_KEY`. |
| `fireworks` | custom | `custom-runner` | yes | 8 | Fireworks Dedicated Training (consultation/provisioned; default quota about 32 GPUs per accelerator type). H100, H200, B200, B300, GB300. Requires a registered custom runner; suited to managed post-training/pilot. `FIREWORKS_API_KEY`. |
| `genesiscloud` | custom | `custom-runner` | yes | 8 | Genesis Cloud (high risk). H100, H200, B200. Requires a registered custom runner. The catalog note records unverified third-party liquidation reporting despite a live pricing page; do not plan production on it without written confirmation. Credentials: `GENESISCLOUD_TOKEN`, `GENESISCLOUD_API_KEY`. |

#### Pilot marketplaces and notebooks

| Runtime id | Kind | Manifest | Multi-node | Max GPUs/node | Notes |
| --- | --- | --- | --- | --- | --- |
| `runpod` | runpod | `runpod-pods` | no | 8 | Single-node RunPod pods, pilot only (at most 8 GPUs). A100 80GB, H100 SXM/NVL, H200 SXM/NVL, B300, L40S. For multi-node use `runpod-clusters`. The existing RunPod connector manages single-node workers, not a multi-node cluster. `RUNPOD_API_KEY`. |
| `colab` | colab | `colab-notebook` | no | 1 | Google Colab interactive notebook, one GPU per session, pilot only. T4, L4, A100 40GB. Sessions expire; a frontier plan cannot run here. No credentials named. |
| `vast` | vast | `vast-instance-json` | no | 8 | Vast.ai marketplace single-node instance, pilot only. H100, H200, B200, B300, RTX PRO 6000, L40S. Hosts vary, interrupts are common and there is no guaranteed InfiniBand fabric. `VAST_API_KEY`. |

#### Control plane

| Runtime id | Kind | Manifest | Multi-node | Max GPUs/node | Notes |
| --- | --- | --- | --- | --- | --- |
| `render` | none | `render-blueprint` | no | 0 | Render hosts the ModelAnvil server and database, not GPU training (`can_train: false`, `status: control_plane`). Point it at Nebius, Kubernetes, Slurm, SkyPilot or a custom runner for GPUs. |

The catalog payload includes `schema_version`, `as_of`, `pricing_note`, `accelerators`,
`runtimes`, `custom_runner_kinds`, `runner_placeholders` and readiness. The API catalog
endpoint adds language tier presets, flavors, `flavors_error`, sizing bounds and
`media: {"families": ["image", "video", "music"], "presets": [...]}` (the three rows from
`media_rows()` with `id`, `family`, label, target samples, unit, spec, breakdown,
sequence tokens and FLOPs). It strips the server-local `flavor_file` path from flavors
and replaces filesystem paths in `flavors_error` with `<path>`. Its schema is
`modelanvil.frontier-catalog.v1`.

## Flavored configuration (`frontier.toml`)

[`frontier.toml`](../../frontier.toml) holds named flavors: non-secret profiles for a
runtime, accelerator, cluster shape, rack size, model tier, optional training overrides
and secret variable names. It never holds secrets.

The file schema is `modelanvil.frontier-flavors.v1`. Top-level sections are `schema`,
optional `as_of`, and `flavors`. At least one flavor is required. Flavor ids are
lowercase slugs matching `^[a-z0-9][a-z0-9-]{0,39}$` (up to 40 characters). Allowed
flavor fields are `label`, `description`, `runtime`, `accelerator`, `nodes`,
`gpus_per_node`, `rack_nodes`, `hourly_rate_per_gpu`, `tier`, `training` and
`secret_env`; required fields are `runtime`, `accelerator`, `nodes`, `gpus_per_node` and
`tier`.

Validation errors are explicit: wrong schema, unknown top-level sections, unknown flavor
fields, unknown tiers, unknown runtimes or accelerators, a non-training runtime such as
`render`, an accelerator not in the runtime's `gpu_classes`, non-positive nodes or GPUs,
GPUs above the runtime maximum, `rack_nodes` outside 1 to 4096, more than 65,536 GPUs,
unknown training fields, bad hourly rates, bad `secret_env` names or more than 32 names,
missing required fields, invalid TOML and missing files all raise `ValueError`. Labels
and descriptions are truncated to 120 and 500 characters. The catalog returns flavors
with `flavors_error` set and an empty list when the file is invalid (paths sanitized);
plan and capacity requests that use a flavor return 400. Plan requests using a flavor
also validate the resulting cluster through the planner (for example `rack_nodes` must
divide `nodes` when set explicitly).

`MODELANVIL_FRONTIER_CONFIG` overrides the file path. The default is the repository root
`frontier.toml`. The file is read when flavors are needed; there is no separate
registration step. Keep each `secret_env` name in [`.env.example`](../../.env.example) as
a blank entry; tests check that.

Current flavors (14):

| Flavor id | Runtime | Accelerator | Nodes x GPUs | Rack | Tier | Training overrides | `secret_env` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nebius-pilot-h100` | `nebius` | `h100-sxm-80` | 1 x 8 | — | `pilot` | none | `NEBIUS_IAM_TOKEN`, `NEBIUS_PROJECT_ID` |
| `nebius-lab-h200` | `nebius` | `h200-sxm-141` | 8 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `NEBIUS_IAM_TOKEN`, `NEBIUS_PROJECT_ID` |
| `nebius-frontier-h200` | `nebius` | `h200-sxm-141` | 128 x 8 | — | `frontier` | Zero 3, bf16, sequence 8192, MFU 0.35 | `NEBIUS_IAM_TOKEN`, `NEBIUS_PROJECT_ID` |
| `nebius-frontier-b200` | `nebius` | `b200-sxm-180` | 128 x 8 | — | `frontier` | Zero 3, fp8, sequence 8192, MFU 0.35 | `NEBIUS_IAM_TOKEN`, `NEBIUS_PROJECT_ID` |
| `runpod-pilot-h100` | `runpod` | `h100-sxm-80` | 1 x 8 | — | `pilot` | none | `RUNPOD_API_KEY` |
| `colab-pilot-a100` | `colab` | `a100-sxm-40` | 1 x 1 | — | `pilot` | none | none |
| `owned-slurm-lab` | `slurm` | `h100-sxm-80` | 8 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `SLURM_SSH_HOST`, `SLURM_SSH_USER`, `SLURM_SSH_KEY_FILE` |
| `skypilot-aws-pilot` | `skypilot` | `h100-sxm-80` | 1 x 8 | — | `pilot` | sequence 4096 | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` |
| `runpod-clusters-lab` | `runpod-clusters` | `h200-sxm-141` | 2 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `RUNPOD_API_KEY` |
| `together-lab-h200` | `together-clusters` | `h200-sxm-141` | 8 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `TOGETHER_API_KEY` |
| `coreweave-gb200-frontier-lite` | `coreweave-cks` | `gb200-nvl72-186` | 18 x 4 | 18 | `frontier-lite` | Zero 3, bf16 | `COREWEAVE_API_TOKEN` |
| `aws-hyperpod-lab` | `aws-sagemaker-hyperpod` | `h200-sxm-141` | 8 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION` |
| `gcp-vertex-lab` | `gcp-vertex` | `h200-sxm-141` | 8 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT` |
| `azure-ml-lab` | `azure-ml` | `h200-sxm-141` | 8 x 8 | — | `lab` | Zero 3, bf16, sequence 8192 | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_SUBSCRIPTION_ID` |

To add or edit a flavor, add or change a `[flavors.<id>]` table in `frontier.toml` (or in
the file named by `MODELANVIL_FRONTIER_CONFIG`) and keep it free of secret values. Keep
`runtime`/`accelerator` compatible, set `rack_nodes` when the cluster shape needs a rack
definition, and keep each `secret_env` name in `.env.example` as a blank entry.

When a plan request names a `flavor` and also sends explicit `model`, `training` or
`cluster` values, the flavor supplies defaults and explicit values win. Training and
cluster merging are shallow: for example, `cluster: {"nodes": 32}` keeps the flavor's
runtime, accelerator, GPUs per node and `rack_nodes`. The saved plan request records the
flavor id. For capacity requests, only flavor training settings that are supported
capacity constraints (`CONSTRAINT_KEYS`) become constraint defaults; unsupported
training settings such as checkpoint cadence, micro-batch size or parallel layout are
ignored. Explicit constraints win.

## Secrets and `.env`

`.env` and `.env.*` are gitignored; `.env.example` is tracked (`!.env.example` in
`.gitignore`). Copy [`.env.example`](../../.env.example) to `.env` and uncomment
only the entries you need. An unchanged copy leaves local defaults intact.

### Automatic loader and deployment

`modelanvil/core/env_file.py` loads simple `KEY=VALUE` pairs into the process environment:

- `settings.py` calls `load_env_file()` on startup with `MODELANVIL_ENV_FILE` when set,
  otherwise the repository-root `.env`. The loader itself uses the same default when
  called without a path.
- The loader is skipped when running `manage.py test` (`sys.argv[1:2] == ["test"]`) so a
  developer's `.env` cannot change the test database or add credentials.
- Real process environment variables win: a name already present, even with an empty
  value, is never overwritten.
- Parsing is deliberately small and inert: full-line `#` comments are ignored, an
  optional `export ` prefix is accepted, surrounding matching single or double quotes are
  stripped, inline `#` text stays in the value, invalid key names are ignored, and there
  is no shell expansion, command substitution or interpolation. Files over 256 KiB, more
  than 500 keys, missing files and unreadable paths are ignored. The loader returns only
  the names it loaded, never values.
- Production Compose only forwards explicitly configured settings. Supply cluster
  credentials to the process submitting the job. The API, migrations, cleanup and
  live services do not inherit the repository's credential file.

### Secret boundary

- `frontier.toml` never holds secrets. Flavors name environment variables in
  `secret_env` (up to 32 names each; uppercase letters, digits and underscore).
- The catalog lists each flavor's `secrets_ready` as a map of variable name to
  `true`/`false` from the process environment. Values are never returned, responses are
  marked `Cache-Control: no-store`, and the catalog strips `flavor_file` and sanitizes
  filesystem paths in `flavors_error`.
- The frontier layer today exports templates only. No API route uses a secret value to
  provision a cluster or start a job. Bundle templates carry credential names and
  instructions, never values; tests check that secret values are not embedded.
- Custom runners have two environment fields. `environment` holds non-secret literal
  values only. Names must match uppercase env syntax; keys that look like credentials
  (`SECRET`, `TOKEN`, `PASSWORD`, `PASSWD`, `CREDENTIAL`, `PRIVATE`, `API_KEY`/`APIKEY`,
  `AUTH`, ending `_KEY`, or `KEY` itself) are refused. `secret_env` is a list of at most
  16 variable names. Its values are required from the server's gitignored `.env` or
  process environment at run time and are never stored in the database or embedded in a
  bundle. A name cannot be both a literal and a `secret_env` name.

The generated `custom-runner.sh` checks each secret name with
`: "${NAME:?Set NAME in your .env or execution environment before running this script}"`
before exporting it, so a missing value stops the script.

### Credential names in `.env.example`

`.env.example` groups names by service (all values blank or placeholders):

| Group | Environment variables from `.env.example` |
| --- | --- |
| Control plane | `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS`, `MODELANVIL_PUBLIC_ORIGIN`, `DATABASE_ENGINE`, `DATABASE_NAME`, `DATABASE_USER`, `DATABASE_PASSWORD`, `DATABASE_HOST`, `DATABASE_PORT`; commented `MODELANVIL_FRONTIER_CONFIG` |
| Nebius | `NEBIUS_IAM_TOKEN`, `NEBIUS_PROJECT_ID`; optional service account `SA_ID`, `AUTHKEY_ID`, `AUTHKEY_PRIV_PATH` |
| RunPod | `RUNPOD_API_KEY` |
| Together AI | `TOGETHER_API_KEY` |
| Lambda | `LAMBDA_API_KEY` |
| Fluidstack | `FLUIDSTACK_API_KEY`, `FLUIDSTACK_PROJECT_ID` |
| Crusoe | `CRUSOE_ACCESS_KEY_ID`, `CRUSOE_SECRET_KEY`, `CRUSOE_DEFAULT_PROJECT`, `CRUSOE_CLIENT_ID`, `CRUSOE_CLIENT_SECRET` |
| CoreWeave | `COREWEAVE_API_TOKEN`, `COREWEAVE_S3_ENDPOINT` (plus `KUBECONFIG` under Kubernetes) |
| Modal | `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` |
| Vast.ai | `VAST_API_KEY` |
| SF Compute | `SF_API_KEY`, `SF_BEARER_TOKEN` |
| AWS | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`, `AWS_DEFAULT_REGION` |
| Google Cloud | `GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_REGION`, `CLOUDSDK_COMPUTE_REGION` |
| Microsoft Azure | `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `AZURE_ML_WORKSPACE_NAME` |
| Oracle OCI | `OCI_CLI_USER`, `OCI_CLI_TENANCY`, `OCI_CLI_FINGERPRINT`, `OCI_CLI_KEY_FILE`, `OCI_CLI_REGION`, `OCI_CLI_PASSPHRASE`, `OCI_CONFIG_FILE`, `OCI_CLI_PROFILE` |
| Kubernetes and Slurm | `KUBECONFIG`, `SLURM_SSH_HOST`, `SLURM_SSH_USER`, `SLURM_SSH_KEY_FILE`, `SLURM_JWT` |
| SkyPilot | `SKYPILOT_API_SERVER_ENDPOINT` (optional) |
| dstack | `DSTACK_SERVER_URL`, `DSTACK_SERVER_TOKEN` (optional) |
| Hyperstack | `HYPERSTACK_API_KEY` |
| DigitalOcean and legacy Paperspace | `DIGITALOCEAN_TOKEN`, `PAPERSPACE_API_KEY` |
| IBM Cloud | `IBMCLOUD_API_KEY`, `IC_API_KEY`, `IBMCLOUD_REGION` |
| Scaleway | `SCW_ACCESS_KEY`, `SCW_SECRET_KEY`, `SCW_DEFAULT_PROJECT_ID`, `SCW_DEFAULT_ZONE`, `SCW_DEFAULT_REGION` |
| Verda | `VERDA_CLIENT_ID`, `VERDA_CLIENT_SECRET` |
| Prime Intellect | `PRIME_API_KEY` |
| Jarvis Labs | `JL_API_KEY`, `JARVISLABS_API_KEY` |
| Yotta | `YOTTA_API_KEY` |
| E2E Networks | `E2E_NETWORKS_API_KEY`, `E2E_NETWORKS_AUTH_TOKEN`, `E2E_NETWORKS_PROJECT_ID` |
| OVHcloud | `OVH_ENDPOINT`, `OVH_APPLICATION_KEY`, `OVH_APPLICATION_SECRET`, `OVH_CONSUMER_KEY` |
| Baseten | `BASETEN_API_KEY` |
| Fireworks AI | `FIREWORKS_API_KEY` |
| Genesis Cloud | `GENESISCLOUD_TOKEN`, `GENESISCLOUD_API_KEY` |
| Nscale | No credential names defined in `.env.example`; contract/credentials are sales-led |

## Custom runners for an owned cluster

`FrontierRunner` stores a command template with fields `runner_id`, `name`, `kind`,
`command_template`, `environment`, `secret_env`, `notes`, `created_by` and `created_at`.
Kinds are `slurm`, `kubernetes`, `ssh`, `torchrun` and `command`.

Runners are project-scoped by default: creating one with an active project stores that
project. A runner with no project is tenant-wide and is visible and usable in every
project of the same tenant. Another project does not see or use a different project's
runner (404 for direct reads, 400 when named in a plan). Names are unique per tenant,
project and name; tenant-wide runner names (`project` null) are unique per tenant.
Duplicate names return 400. A saved plan snapshots the runner definition it used, so a
later edit or deletion of the runner does not change the saved plan's bundle.

Validation rules:

- Name is 1 to 120 printable characters. Notes are at most 2,000 characters.
- `command_template` is 1 to 4,000 characters with no NUL byte and valid Python
  format-string braces.
- Only these placeholders are allowed, with no format specs or conversions:
  `bundle_dir`, `nodes`, `gpus_per_node`, `world_size`, `tensor`, `pipeline`, `expert`,
  `context`, `data` and `job_name`. Unknown placeholders are refused.
- `environment` is an object of at most 32 literal variables. Names use uppercase
  letters, digits and underscore; values are strings of at most 2,000 characters with no
  NUL byte. Secret-looking names are refused as described above.
- `secret_env` is a list of at most 16 uppercase env names. Overlap with `environment` is
  refused.

API CRUD uses `/api/v1/custom-runners/` (GET list, POST create) and
`/api/v1/custom-runners/<runner_id>/` (GET, PATCH, DELETE; PUT is not enabled). A Viewer
can list and read runners; an Engineer can create, change and delete them. The custom
runner actions write audit events `frontier.runner.create`, `frontier.runner.update` and
`frontier.runner.delete`.

How a runner affects a plan:

- Send `runner_id` for a saved runner (project-scoped or tenant-wide), or
  `custom_runner` inline with `name`, `kind`, `command_template`, `environment`,
  `secret_env` and `notes`. Inline runners are validated but not saved as runner records.
  Using a runner snapshots its non-secret definition into the saved plan request.
- If the cluster omits `runtime` or sets it to `"custom"`, the runner kind chooses the
  runtime: `slurm` maps to `slurm`, `kubernetes` maps to `kubernetes`, and `ssh`,
  `torchrun` and `command` map to `custom`. If the cluster sets a different runtime, the
  request is refused.
- A plan whose runtime is `custom` needs a runner, either `runner_id` or `custom_runner`,
  for preview and save even when `include_bundle` is false. Catalog runtimes whose kind
  is `custom` (Prime Intellect, Jarvis Labs, Yotta, E2E Networks, OVHcloud, Baseten,
  Fireworks, Genesis Cloud) likewise export custom-runner templates and require a
  runner for bundle generation.

When a plan has a parallel layout, the bundle includes `custom-runner.sh` (also when a
custom runner is supplied alongside another runtime kind). It starts with the
template-only warning, exports the `FRONTIER_*` plan values, then exports the runner's
literal `environment` values in sorted order, checks and exports `secret_env` names, and
finally runs the command template with the plan's bundle directory, node and GPU counts,
world size, parallel dimensions and job name filled in. All filled values are numbers
from the plan or a slug, the secret check refuses a missing value, and the template is
re-validated on render. ModelAnvil never executes the command.

## Capacity advisor (`capacity.py`)

`POST /api/v1/training-runs/frontier-capacity/` suggests the largest dense and MoE model
each connected cluster can train. The input has up to 12 clusters and/or flavor ids,
plus optional `constraints`:

- `precision` (`bf16` or `fp8`), `sequence_length` (128 to 1,000,000),
  `zero_stage` (0 to 3), `activation_checkpointing`, `mfu`;
- `max_wall_days` (0.001 to 36,500), `max_cost_usd` (0 to 10^12);
- `tokens_per_active_param` (0.1 to 10,000), `context` (512 to 10,000,000), `vocab`
  (256 to 2,000,000), `active_fraction` (0.005 to 1).

`sequence_length` cannot exceed `context`; the default context is `max(8192, sequence_length
or 8192)`. Each cluster is a planner cluster (optionally with `label`). Flavor ids add
clusters using their runtime, accelerator, nodes, GPUs per node and `rack_nodes` (when
present), with the flavor label; their training settings are used as constraint defaults
only when the key is a supported capacity constraint, and explicit constraints win.
Runtimes that cannot train are refused. Unknown fields and non-object bodies are 400.

For each cluster and for both `dense` and `moe`, the advisor binary-searches the target
parameter count from 10M to 5T using `size_model` and `plan_training`. Feasibility means
the plan fits device memory, meets any `max_wall_days` cap and meets any `max_cost_usd`
cap. Evaluations are memoized per cluster (keyed by kind, target, context and
constraints) so repeated binary-search, probe and memory-ceiling evaluations do not
recompute the same size and plan. The search starts at the minimum, checks the maximum,
bisects geometrically (`mid = round(sqrt(lo * hi))`) until the upper and lower bounds
are within 1%, and probes a few points in between because sizing rounds widths. It then
probes 3%, 10%, 25% and 50% larger to report what limits the result.

`limited_by` is normally `memory`, `wall_time`, `cost` or `ceiling` (the 5T upper bound).
If even the smallest model cannot be sized or planned, that result is null and
`limited_by` can be `sizing` or `invalid`. Each row includes the suggested model, a
replayable `plan_request` (model spec, training values including `tokens`, and a cluster
object with accelerator/runtime ids, nodes, GPUs per node, hourly rate and `rack_nodes`
when present), a summary of parallel layout, memory, compute and checkpoints. When
`max_wall_days` or `max_cost_usd` is present, `memory_only_max_dense` is the dense
ceiling ignoring those caps; it can be null if even the 10M minimum is not feasible, and
is null when no wall-time or cost cap is given. The overall `recommendation` is the
largest suggested target across rows and kinds; the response also repeats the execution
blocking gaps and notes.

Verified examples with the current arithmetic (default 20 tokens per active parameter,
bf16, 35% MFU, activation checkpointing on with recompute factor 4/3, reference prices,
30-day cap):

- **1 x 8 H100 (`nebius`)**: dense ceiling about 5.55B parameters, limited by
  `wall_time` (29.0 days, about $16,671); MoE ceiling about 30.37B total / 3.23B active,
  limited by `memory` (99.8% memory utilization, 9.6 days, about $5,489). The
  memory-only dense ceiling is about 29.7B. The recommendation is the 30.37B MoE.
- **64 H200 (8 nodes x 8, `nebius`)**: dense ceiling about 17.80B parameters, limited by
  `wall_time` (29.9 days, about $182,946); MoE ceiling about 222.0B total / 15.92B
  active, limited by `wall_time` (23.5 days, about $143,990). The memory-only dense
  ceiling is about 408.26B. The recommendation is the 222.0B MoE.

These are planning estimates, not benchmarks. A capacity recommendation inherits every
blocking gap before execution.

## API summary

All routes require authentication. GET, HEAD and OPTIONS need Viewer; POST, PATCH and
DELETE need Engineer. Catalog, readiness, sizing, capacity, plan and bundle responses
are marked `Cache-Control: no-store`. Unknown fields and non-object JSON bodies are
rejected with 400. Project scope comes from `X-Project-ID` and the caller's accessible
projects.

| Method and path | Role | Purpose |
| --- | --- | --- |
| `GET /api/v1/training-runs/frontier-catalog/` | Viewer | Catalog: schema, date, 20 accelerators, 37 runtimes, 7 language tiers with patterns, 3 media presets (`media.families`, `media.presets`), 14 flavors, secret readiness, sizing bounds, readiness |
| `GET /api/v1/training-runs/frontier-readiness/` | Viewer | Readiness report with stages, blocking gaps and `frontier_execution_ready` |
| `POST /api/v1/training-runs/frontier-size-model/` | Engineer | Size a dense or MoE language architecture to `target_parameters`, with optional pattern options (not a media size search) |
| `POST /api/v1/training-runs/frontier-plan/` | Engineer | Preview a plan; returns `plan` and by default `bundle` (`include_bundle: false` omits it; `job_name` defaults to `frontier-run`). `model` accepts a language tier/sized/spec object or a media preset id/`{family: ...}` spec |
| `POST /api/v1/training-runs/frontier-pilot/` | Engineer | Run the bounded from-scratch CPU pretraining pilot synchronously (1-60 steps, text up to 64,000 bytes), verify the export and return metrics, checkpoint digest, sample completion and bundle |
| `POST /api/v1/training-runs/frontier-capacity/` | Engineer | Suggest the largest dense and MoE models for clusters and/or flavors |
| `GET /api/v1/training-runs/frontier-plans/` | Viewer | List saved plans in the active project (newest 100) |
| `POST /api/v1/training-runs/frontier-plans/` | Engineer | Save a computed plan (language or media); requires a project and a `name` of 1 to 140 characters |
| `GET /api/v1/training-runs/frontier-plans/<plan_id>/` | Viewer | Read a saved plan, its request and digest |
| `DELETE /api/v1/training-runs/frontier-plans/<plan_id>/` | Engineer | Delete a saved plan |
| `GET /api/v1/training-runs/frontier-plans/<plan_id>/bundle/?job_name=...` | Viewer | Generate the launch bundle for a saved plan |
| `GET /api/v1/custom-runners/` | Viewer | List saved custom runners (active project plus tenant-wide) |
| `POST /api/v1/custom-runners/` | Engineer | Create a custom runner |
| `GET /api/v1/custom-runners/<runner_id>/` | Viewer | Read a custom runner |
| `PATCH /api/v1/custom-runners/<runner_id>/` | Engineer | Change a custom runner |
| `DELETE /api/v1/custom-runners/<runner_id>/` | Engineer | Delete a custom runner |

Plan request keys are `flavor`, `model`, `training`, `cluster`, `runner_id` and
`custom_runner`; preview also accepts `include_bundle`, `job_name` and `name` (name is
ignored there); saving adds `name` and rejects preview-only keys. A request needs a
flavor or both model and cluster. A custom runtime needs a runner for both preview and
save, even when `include_bundle` is false. Plans are scoped to the active tenant and
project; another project gets 404 for plan detail or bundle reads and an empty list.
Saving a plan requires an active project. Custom runners include tenant-wide runners
(no project) plus the active project's own runners; see the custom runner section.

A saved plan stores the request, the computed plan and `plan_digest`: the SHA-256 of
`json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()` in hex. The request
record keeps the resolved model, training and cluster (when present), plus `flavor`,
`custom_runner` snapshot and `runner_id` when used. List rows include `plan_id`, `name`,
`feasible`, `model_name`, `accelerator`, `runtime` and `created_at`.

Audit events:

- `frontier.plan.create` on `frontier_plan` with a snapshot of feasibility, runtime,
  accelerator, model name and whether a custom runner was used;
- `frontier.plan.delete` on `frontier_plan`;
- `frontier.runner.create` and `frontier.runner.update` on `frontier_runner` with the
  runner kind; `frontier.runner.delete`.

Schema versions: catalog `modelanvil.frontier-catalog.v1`, readiness
`modelanvil.frontier-readiness.v1`, sized model `modelanvil.frontier-sized-model.v1`,
capacity `modelanvil.frontier-capacity.v1`, plan `modelanvil.frontier-plan.v1`, bundle
`modelanvil.frontier-bundle.v1`, architecture `modelanvil.frontier-architecture.v1`,
media architecture `modelanvil.frontier-media-architecture.v1`, config
`modelanvil.frontier-flavors.v1`.

Media plans accept a media preset id or a `{family: ...}` spec as `model` (or
`{"preset": <media id>}`) and media training keys (`samples`, precision, ZeRO,
checkpointing, micro-batch, accumulation, MFU, `{tensor, context}` parallel and
checkpoint settings). `tokens` and `sequence_length` are rejected with 400. Media plans
use `model.family` and the `media` section described above; LLM plans do not have a
media section.

The Agent Access MCP server also exposes `size_language_model`,
`plan_from_scratch_model`, `suggest_largest_models`, `save_from_scratch_plan` and
`list_from_scratch_plans` over the same API.

## Launch bundles (`manifests.py`)

`launch_bundle(plan, job_name="frontier-run", custom_runner=None)` builds files from a
plan whose schema is `modelanvil.frontier-plan.v1`. `job_name` is a lowercase slug of up
to 40 letters, digits and dashes. The bundle schema is
`modelanvil.frontier-bundle.v1`. It always carries:

```json
{
  "execution": {
    "status": "template_only",
    "executable": false,
    "reason": "Provider jobs are templates. Supply an image, shared storage and a training command before deployment."
  }
}
```

`notes` state that no job is submitted and no cloud API is called, that every job file
requires the operator to supply the training image/command (credential names come from
`.env` or a secret store and values are never embedded), and which manifest format the
runtime uses. Files:

| File | When | What it is |
| --- | --- | --- |
| `pretrain.sh` | supported, feasible FSDP2 recipes | Run inspect, prepare, train, post-train (SFT then DPO) and generate from a checkout |
| `frontier-plan.json` | always | The complete computed plan |
| `model-config.json` | always | The neutral architecture document (`training_config`) |
| `render-blueprint.yaml` | always | Optional Render blueprint for hosting the control plane (server and database), not GPUs |
| `README.md` | always | Bundle summary: model, runtime, cluster, topology when `rack_nodes` is present, feasibility, training estimate, warnings, blocking gaps and the runtime's job file |
| `torchrun.sh` | when the plan has a parallel layout | Bash wrapper with one torchrun worker per node; requires `FRONTIER_TRAIN_CMD`, `MASTER_ADDR` and `NODE_RANK`; guards against `REPLACE_ME` |
| `slurm.sbatch` | runtime kind `slurm` | sbatch script with `srun` and torchrun per node; requires `FRONTIER_TRAIN_CMD`; guards placeholders |
| `k8s-jobset.yaml` | runtime kind `kubernetes` (including `nebius`, `lambda-1cc`, `coreweave-cks`, `hyperstack`, `ibm-cloud`, `nscale`) | ConfigMap plus JobSet (`jobset.x-k8s.io/v1alpha2`); replace image and `FRONTIER_TRAIN_CMD`, check `MASTER_ADDR` and mount shared storage; guards placeholders |
| `runpod-pod.json` | runtime kind `runpod` | Single-node pilot pod create JSON; replace image and `FRONTIER_TRAIN_CMD` |
| `colab.ipynb` | runtime kind `colab` | One-GPU pilot notebook; valid notebook newlines, loads `frontier-plan.json`, sets `FRONTIER_TRAIN_CMD` |
| `skypilot.yaml` | runtime kind `skypilot` (including `digitalocean`, `scaleway`, `verda`) | SkyPilot task YAML with mapped accelerator name, nodes, image placeholder, envs and torchrun; guards placeholders |
| `runpod-clusters.json` | runtime kind `runpod-clusters` | RunPod API v2 cluster request template (`POST https://api.runpod.io/v2/clusters`, type `TRAINING`); placeholders for data center, image, templates and command |
| `together-clusters.json` | runtime kind `together-clusters` | Together AI cluster request template (`POST https://api.together.ai/v1/compute/clusters`); mapped GPU type, world size, placeholders for region/billing/volume |
| `sagemaker-hyperpod.json` | runtime kind `aws-sagemaker-hyperpod` | SageMaker HyperPod `CreateCluster` request template (EKS shown, Slurm noted); mapped instance type, nodes, VPC/role/ARN placeholders |
| `vertex-customjob.json` | runtime kind `gcp-vertex` | Vertex AI CustomJob request template; mapped accelerator type/count, replica count, image/args/project/location/account placeholders, `FLEX_START` |
| `azure-ml-job.yaml` | runtime kind `azure-ml` | Azure ML command job YAML; shell command with torchrun and placeholder guards; environment/compute/identity/image placeholders |
| `fluidstack-cluster.json` | runtime kind `fluidstack` | Fluidstack cluster create template; mapped GPU type, node count/GPUs and project/region/storage/ssh placeholders |
| `crusoe-cluster.json` | runtime kind `crusoe` | Crusoe managed Kubernetes/Slurm cluster create template; mapped node type, node count/GPUs and location/project/IB/SSH key placeholders |
| `modal_app.py` | runtime kind `modal` | Modal app using `@app.function` and `@modal.clustered(size=nodes, rdma=True)`; mapped GPU, image/command/master placeholder asserts, torchrun |
| `vast-instance.json` | runtime kind `vast` | Vast.ai instance template (`PUT /api/v0/asks/{offer_id}/`); offer/image/onstart/GPU placeholders; single-node pilot |
| `sfcompute-order.json` | runtime kind `sfcompute` | SF Compute order/pool template (`POST https://api.sfcompute.com/v2/orders`); mapped node type, counts, start/end/price/image/pool placeholders |
| `dstack-task.yaml` | runtime kind `dstack` | dstack task/fleet YAML; nodes, backend placeholder, mapped GPU, image, envs and placeholder-guarded torchrun |
| `custom-runner.sh` | when a custom runner and parallel layout exist | Rendered custom runner script; see above |
| no runtime job file | runtime `render` (blocked plan) | No `torchrun.sh`, `slurm.sbatch`, `k8s-jobset.yaml`, `runpod-pod.json`, `colab.ipynb`, `custom-runner.sh` or vendor job file because the plan has no parallel layout and `render` kind is `none` |

Other details:

- Runtime-specific manifests also map accelerator ids where known: SkyPilot and dstack
  use the accelerator's `skypilot_name`; Together, SageMaker, Vertex, Modal, Fluidstack,
  Crusoe and SF Compute map supported ids to vendor type names and fall back to explicit
  `REPLACE_WITH_*` placeholders for unknown ids.
- Job files are templates and carry `TEMPLATE ONLY`. Shell and Python manifests guard
  against untouched placeholder values: `FRONTIER_TRAIN_CMD` and `MASTER_ADDR` equal to
  `REPLACE_ME` exit or assert; the
  Modal app asserts the image, GPU and command placeholders are replaced. JSON/YAML
  request templates carry `REPLACE_ME` and `REPLACE_WITH_*` placeholders for the
  operator to replace.
- Provider templates require operator-supplied `FRONTIER_TRAIN_CMD` (the training
  entrypoint) and, for image-based runtimes, a trainer image; credential names come from
  `.env` or another secret store and values are never embedded. Plan export never submits a job.
- The Render blueprint is also template-only: verify field names against Render's
  current blueprint reference and set its `sync: false` values in the dashboard. It
  references `deploy/production/Dockerfile` and serves `/api/v1/health/`.

## Worked examples

### Preview a frontier plan with a flavor

```http
POST /api/v1/training-runs/frontier-plan/
Content-Type: application/json

{"flavor": "nebius-frontier-h200", "include_bundle": false}
```

Abridged response (the real response has the full spec, breakdown and memory items):

```json
{
  "plan": {
    "schema_version": "modelanvil.frontier-plan.v1",
    "execution": {
      "status": "plan_only",
      "frontier_execution_ready": false,
      "blocking_gaps": [
        "architecture_registry", "tokenizer_training", "corpus_pipeline",
        "distributed_pretraining", "pretraining_recovery", "post_training",
        "frontier_evaluation", "generative_media_training"
      ]
    },
    "model": {
      "name": "frontier",
      "breakdown": {"total": 1045188321280, "active": 46608424960}
    },
    "training": {
      "tokens": 15000000000000, "sequence_length": 8192, "precision": "bf16",
      "zero_stage": 3, "activation_checkpointing": true, "mfu": 0.35
    },
    "cluster": {
      "runtime": {"id": "nebius"}, "accelerator": {"id": "h200-sxm-141"},
      "nodes": 128, "gpus_per_node": 8, "total_gpus": 1024
    },
    "parallel": {
      "tensor": 1, "pipeline": 1, "expert": 1, "context": 1, "data": 1024,
      "layout": "auto", "candidates_checked": 445, "candidates_fitting": 356
    },
    "memory": {"utilization": 0.3664, "gather_buffer_bytes": 13036060672, "fits": true},
    "compute": {
      "steps": 1788140, "sample_replicas": 1024,
      "fsdp2_collective_bytes_per_rank_per_step": 8353341036480,
      "model_flops": 5161127783550790139904000,
      "recompute_factor": 1.3333,
      "total_flops": 6881503711401053519872000,
      "wall_days": 224.61,
      "gpu_hours": 5520023.13,
      "cost_usd": 22024892.28,
      "energy_kwh": 4443618.62
    },
    "data": {"tokenized_gib": 55879.35, "shards_1gib": 55880},
    "checkpoints": {
      "every_steps": 3371, "every_minutes": 609.75, "count": 531,
      "gib_per_checkpoint": 13627.7, "sharded_bytes_per_rank": 14289684080,
      "sharded_gib_per_rank": 13.31, "storage_gib": 40883.11, "peak_storage_gib": 54510.82,
      "overhead_fraction": 0.1001
    },
    "feasible": true,
    "warnings": [
      "FSDP2 transfers about 7,779.7 GiB per GPU per step in collectives. Time and cost use the requested compute utilization. Benchmark the interconnect before scaling.",
      "Synchronous checkpoints take about 10.0% of wall time; use asynchronous checkpointing or lower the cadence.",
      "All numbers are planning estimates, not measurements. Speed, memory and cost must be verified on the rented hardware."
    ],
    "advice": [
      "The FSDP2 layout fits the memory estimate. Check measured peak memory, tokens per second and checkpoint writes on a trial run."
    ]
  }
}
```

Set `include_bundle` to true (the default) to get `bundle` too. Override fields by
sending `cluster: {"nodes": 32}`, `training: {"mfu": 0.4}` or a sized `model`. The
`frontier-lite` flavor on CoreWeave (`coreweave-gb200-frontier-lite`) returns
`rack_nodes: 18` and `nvlink_domains: 1` for its 18 x 4 GB200 cluster.

### Size a 7B model

```http
POST /api/v1/training-runs/frontier-size-model/
Content-Type: application/json

{"target_parameters": 7000000000}
```

Abridged response (the real spec also carries all default pattern fields):

```json
{
  "schema_version": "modelanvil.frontier-sized-model.v1",
  "kind": "dense",
  "target_parameters": 7000000000,
  "actual_parameters": 7001112576,
  "active_parameters": 7001112576,
  "relative_error": 0.000159,
  "spec": {
    "layers": 35, "hidden": 4096, "heads": 32, "kv_heads": 8, "head_dim": 128,
    "intermediate": 10368, "vocab": 131072, "context": 4096,
    "experts": 1, "active_experts": 1, "expert_intermediate": 0,
    "shared_intermediate": 0, "tied": false, "gated": true,
    "attention_bias": false, "attention": "gqa", "linear_kind": "none",
    "moe_layer_frequency": 1, "qk_norm": false, "attention_sinks": false,
    "mtp_modules": 0, "name": "sized-dense-7b"
  },
  "sequence_length": 4096,
  "recommended_tokens": 140022251520,
  "flops_per_token": 49053106176,
  "patterns": ["dense", "gqa"],
  "digest": "761ce1c33deea2d897abdaf660a429e1b23b0b67c2e4602a535a982bc13c4602"
}
```

To plan without sizing first, send `"model": {"target_parameters": 7000000000}` to
`/api/v1/training-runs/frontier-plan/`; add `"kind": "moe"` for a sparse model. Pattern
options work in both places, for example
`{"target_parameters": 30000000000, "kind": "moe", "attention": "mla"}` returns
`patterns` containing `mla`, and
`{"target_parameters": 100000000000, "kind": "moe", "moe_layer_frequency": 2, "local_attention_fraction": 0.5, "sliding_window": 4096}`
returns `patterns` containing `interleaved-moe`.

### Capacity for connected clusters

```http
POST /api/v1/training-runs/frontier-capacity/
Content-Type: application/json

{
  "clusters": [
    {"label": "H100 pilot", "accelerator": "h100-sxm-80", "nodes": 1, "gpus_per_node": 8, "runtime": "nebius"},
    {"label": "A100 lab", "accelerator": "a100-sxm-40", "nodes": 1, "gpus_per_node": 8, "runtime": "kubernetes"}
  ],
  "constraints": {"max_wall_days": 30}
}
```

Abridged response:

```json
{
  "schema_version": "modelanvil.frontier-capacity.v1",
  "constraints": {"max_wall_days": 30.0},
  "clusters": [
    {
      "index": 0, "label": "H100 pilot", "runtime": "nebius", "accelerator": "h100-sxm-80",
      "nodes": 1, "gpus_per_node": 8, "world_size": 8,
      "largest_dense": {"target_parameters": 5551156228, "limited_by": "wall_time"},
      "largest_moe": {"target_parameters": 30366682185, "active_parameters": 3226097664, "limited_by": "memory"},
      "memory_only_max_dense": {"target_parameters": 29703651879, "limited_by": "memory"},
      "limited_by": {"dense": "wall_time", "moe": "memory"}
    },
    {
      "index": 1, "label": "A100 lab", "runtime": "kubernetes", "accelerator": "a100-sxm-40",
      "nodes": 1, "gpus_per_node": 8, "world_size": 8,
      "largest_dense": {"target_parameters": 3451897188, "limited_by": "wall_time"},
      "largest_moe": {"target_parameters": 14265781275, "active_parameters": 1883768832, "limited_by": "memory"},
      "memory_only_max_dense": {"target_parameters": 12996952177, "limited_by": "memory"},
      "limited_by": {"dense": "wall_time", "moe": "memory"}
    }
  ],
  "recommendation": {
    "cluster_index": 0, "cluster_label": "H100 pilot", "kind": "moe",
    "target_parameters": 30366682185, "active_parameters": 3226097664,
    "limited_by": "memory"
  },
  "execution": {"status": "plan_only", "frontier_execution_ready": false, "blocking_gaps": ["..."]}
}
```

A `largest_dense.plan_request.cluster` in this response has the replayable keys
`accelerator`, `runtime`, `nodes`, `gpus_per_node` and `hourly_rate_per_gpu` (and
`rack_nodes` when set). `flavors: ["nebius-pilot-h100"]` can replace or add clusters.
The 64-GPU H200 check in the capacity section gives about 17.80B dense or 222.0B MoE
with the same 30-day cap, both limited by `wall_time`.

### Register a custom runner

```http
POST /api/v1/custom-runners/
Content-Type: application/json

{
  "name": "Owned Slurm",
  "kind": "slurm",
  "command_template": "sbatch --nodes={nodes} --gpus-per-node={gpus_per_node} {bundle_dir}/slurm.sbatch",
  "environment": {"NCCL_DEBUG": "WARN"},
  "secret_env": ["SLURM_SSH_HOST"],
  "notes": "login node"
}
```

Response (201):

```json
{
  "runner_id": "01a2c479-0000-7000-8000-000000000000",
  "name": "Owned Slurm",
  "kind": "slurm",
  "command_template": "sbatch --nodes={nodes} --gpus-per-node={gpus_per_node} {bundle_dir}/slurm.sbatch",
  "environment": {"NCCL_DEBUG": "WARN"},
  "secret_env": ["SLURM_SSH_HOST"],
  "notes": "login node",
  "created_by": "engineer",
  "created_at": "2026-12-30T01:03:42Z"
}
```

Send `runner_id` (and a cluster with `runtime: "slurm"`, `"custom"` or no runtime) to a
plan request to include `custom-runner.sh`. An inline `custom_runner` object with the
same fields works for a one-off plan. A runner created without a project is tenant-wide
and usable in every project of the same tenant.

### Fetch a bundle

```http
GET /api/v1/training-runs/frontier-plans/<plan_id>/bundle/?job_name=pilot-run
```

Abridged response (each value in `files` is the file text):

```json
{
  "schema_version": "modelanvil.frontier-bundle.v1",
  "job_name": "pilot-run",
  "runtime": "nebius",
  "execution": {
    "status": "template_only",
    "executable": false,
    "reason": "Provider jobs are templates. Supply an image, shared storage and a training command before deployment."
  },
  "files": {
    "frontier-plan.json": "<plan JSON>",
    "model-config.json": "<architecture JSON>",
    "render-blueprint.yaml": "<Render control-plane blueprint>",
    "README.md": "<bundle readme>",
    "torchrun.sh": "<torchrun wrapper>",
    "k8s-jobset.yaml": "<Kubernetes JobSet and ConfigMap>"
  },
  "notes": [
    "TEMPLATE ONLY: no job is submitted and no cloud API is called.",
    "Every job file requires the operator to supply the training image/command; credential names come from .env or your secret store and values are never embedded in the bundle.",
    "Runtime manifest format: k8s-jobset."
  ]
}
```

Other runtimes replace `k8s-jobset.yaml` with their runtime-kinded file (for example
`skypilot.yaml`, `runpod-clusters.json`, `together-clusters.json`,
`sagemaker-hyperpod.json`, `vertex-customjob.json`, `azure-ml-job.yaml`,
`modal_app.py`, `vast-instance.json`, `sfcompute-order.json`, `dstack-task.yaml` or
`custom-runner.sh`).

## Honest gaps

From `modelanvil/runners/training/frontier/readiness.py`:

| Stage id | Name | State | Blocks execution? | What is missing |
| --- | --- | --- | --- | --- |
| `scaling_planning` | Architecture arithmetic and cluster scaling planner | implemented | no | Dense, MoE, MLA, sliding-window, linear hybrid, interleaved MoE, norms, sinks and MTP counts plus sizing, capacity and distributed planning exist; arithmetic is approximate and not a substitute for a measured run |
| `launch_bundles` | Rented and own-cluster launch bundle export | implemented | no | Supported FSDP2 plans include pretrain.sh to inspect, prepare data, train, instruction-tune, preference-align, resume and generate on your machines. Provider jobs remain templates. No infrastructure is provisioned during export. |
| `custom_runners` | Custom runner registry for an owned cluster | implemented | no | Stores a command template (project or tenant-wide) and fills it from a plan; does not execute it; secret variables are names only |
| `scratch_pilot_pretraining` | From-scratch pretraining pilot (bounded CPU reference) | implemented | no | Real random init, tokenized text windows, AdamW training, bit-exact checkpoint resume and verified export for at most 4 layers / 32 hidden / 64 context / 1,000 steps; single process only |
| `architecture_registry` | From-scratch model instantiation for planned frontier architectures | partial | yes | Distributed runtime instantiates dense GQA/MQA/MHA and MoE (routed + shared, first-dense/interleaved) with random init; MLA, linear hybrids, sliding window, per-layer inventories, MTP/encoder/Engram buckets and media transformers are not instantiated yet |
| `tokenizer_training` | Tokenizer training and versioned vocabulary | partial | yes | The CLI trains native byte-level BPE vocabularies including the 131,072-token tier from a text sample. The corpus and FSDP2 checkpoint bind the tokenizer by digest. The API publishes bounded reference BPE versions with up to 4,096 tokens. Published version selection, chat templates and vocabulary quality evaluation remain open. |
| `corpus_pipeline` | Trillion-token corpus pipeline | partial | yes | Weighted JSONL sources, quality filters, a temporary SQLite exact and MinHash index, streamed shards, distributed checksums and bounded memory mapping are available. Preparation is single-process. Trillion-token throughput, distributed ingestion, prefetching and benchmark decontamination remain unverified. |
| `distributed_pretraining` | Multi-node distributed pretraining trainer | partial | yes | The PyTorch trainer starts from random weights. FSDP2 initializes rank-local shards, gathers decoder blocks and groups of experts, recomputes activations and chunks the output loss. DDP, flat FSDP, tensor, pipeline, context and expert parallel reference paths remain available. Small CPU runs are tested. GPU clusters, combinations of FSDP2 with other axes and frontier throughput remain unverified. |
| `pretraining_recovery` | Multi-node distributed checkpointing and recovery | partial | yes | FSDP2 writes checksummed Safetensors weights and AdamW shards, tokenizer and atomic generation metadata. Recovery and greedy generation use the original worker count. CPU recovery matches uninterrupted training. Offline conversion covers the older flat FSDP, DDP, tensor and standalone pipeline checkpoints. Online elastic recovery and asynchronous saves remain open. |
| `post_training` | Frontier post-training (SFT, preference optimization, RL) | partial | yes | Scratch FSDP2 checkpoints support SFT on assistant demonstrations and DPO on preference pairs with held-out evaluation, greedy answer checks, recovery and chat generation. Bounded CPU/Apple alignment recipes remain for small models. Small CPU runs are tested; frontier-scale GPU runs, reward-model RLHF, verifier RL and safety evaluation are not qualified |
| `frontier_evaluation` | Frontier-scale evaluation, safety and red-teaming | partial | yes | Small task-model comparison reports exist; no broad foundation-model suite |
| `generative_media_training` | Generative media training (image, video and music models) | partial | yes | Bounded CPU/NumPy rectified-flow image (4-16 px P6 PPM), audio/music waveform (64-512 sample mono 16-bit WAV, 4-48 kHz) and video (2-8 frames, 4-8 px PPM frame stacks) pilots with MLP velocity fields, exact gradients, AdamW, digest checkpoints with bit-exact resume, Euler PPM/WAV/frame samples, CLI and API, plus image/video/music planning envelopes; no VAE/latent space, DiT/conv/transformer backbone, temporal motion modeling, text/editing or audio conditioning, codec/latent music model, real datasets/evaluators, real video codecs/long video, or GPU-scale media training |
| `cluster_provisioning` | Live cluster provisioning from this server | partial | no | Compute connectors rent single-node workers through connectors; frontier plans export jobs to apply yourself |

`frontier_execution_ready` stays false while any blocking stage is not implemented. The
same list is copied into every plan, capacity response and bundle README.

## Running the tests

Use the project virtual environment and run the frontier tests, the `.env` loader tests
and the API reference checks:

```sh
PY=.venv/bin/python
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.runners.training.frontier
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.core.test_env_file
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.api.test_api_reference modelanvil.api.test_openapi modelanvil.api.test_openapi_envelope
```

With the PyTorch environment active, also run the distributed, post-training and
workflow tests. The workflow test builds the 80-layer graph on the meta device and
exercises a two-process script, including recovery, post-training, generation and
corrupted checkpoint refusal.

```sh
python manage.py test modelanvil.runners.training.frontier.test_distributed_runtime \
  modelanvil.runners.training.frontier.test_post_training \
  modelanvil.runners.training.frontier.test_scratch_workflow
```

The frontier suite includes `test_media.py`, which covers
image reference-token and frozen-encoder arithmetic, video factorized vs full-3D
attention and joint audio latents, music codec-token vs latent-diffusion formulas,
media preset catalog rows, preset planner routing, context-parallel layout and
validation, blocked runtimes, explicit media specs, LLM training-key refusal, and the
media catalog/preview/save API paths. Run that file alone with:

```sh
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.runners.training.frontier.test_media
```

Refresh the route index in [`docs/api.md`](../api.md) after changing routes:

```sh
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY scripts/api_routes.py
```
