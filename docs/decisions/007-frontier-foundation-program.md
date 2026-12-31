# 007 Frontier foundation-model program

- **Date:** 30 December 2026
- **Status:** Accepted
- **Owner:** Engineering

## Problem

The existing build pipeline and training runtimes start from a registered base model or
fine-tune an imported one on bounded data. They cannot plan a language model trained from
scratch at frontier scale, and stretching the small-model build pipeline to cover
trillion-parameter plans would mix two different jobs: bounded fine-tuning of small
models, and architecture arithmetic, cluster sizing, rental cost, checkpoints and launch
templates for a multi-node pretraining run.

The project still needs to show what a frontier run would cost and require without
claiming it can execute one. The missing execution pieces are substantial: distributed
pretraining, tokenizer training, a trillion-token corpus pipeline, multi-node checkpoint
recovery, frontier evaluation and generative-media training. The planning layer has to
say so on every plan rather than hide it behind a launch button. It also has to cover
the language, image, video and music architecture families and GPU vendors people
actually consider in December 2026, without turning estimates into claims.

Secrets need a clear boundary. Cluster profiles, tiers, architecture patterns and
accelerator choices are non-secret configuration that people edit in the repository.
API keys, IAM tokens, project ids and SSH details must not enter the repository, the
database or generated bundles.

## Options

1. **Do nothing.** Existing continued pretraining and scale fine-tuning remain the whole
   story. No one can size a from-scratch run or compare clusters.
2. **Stretch the build pipeline and trainer.** Add frontier planning and execution paths
   to `modelanvil/builds` and the existing trainer. That couples two different lifecycle
   models and implies execution exists when the distributed trainer, corpus and recovery
   do not.
3. **A separate top-level Django app and API service.** Easy to isolate at first, but it
   duplicates tenancy, audit, project scoping and routing that training and compute
   already provide, and splits saved plans away from the training resource they belong
   to. An earlier iteration did this and was folded into the existing apps.
4. **A planning layer inside the existing training and compute apps.** Keep pure
   arithmetic and template modules together under the training runners, save plans and
   runners in the existing apps, expose actions on the training-runs resource plus a
   custom-runners resource, split non-secret profiles (`frontier.toml`) from secrets
   (`.env`), and gate execution honestly until the trainer exists.

## Decision

Option 4.

The planning modules live in `modelanvil/runners/training/frontier/`:

- `spec.py`: parameter, FLOP and KV-cache arithmetic for dense and MoE transformers,
  GQA/MHA/MQA and compressed latent attention (MLA), sliding-window local/global
  hybrids, linear-attention/SSM hybrids (Mamba-2, gated DeltaNet, lightning, generic),
  interleaved and first-dense MoE placement, per-layer attention and FFN inventories,
  K=V, cross-layer KV sharing, QK-norm, sandwich norms, biases, attention sinks,
  multi-token-prediction modules, and encoder/Engram total-only buckets.
- `sizing.py`: deterministic sizing from 10M to 5T total parameters with those pattern
  options and strict validation; the response lists the patterns used.
- `planner.py`: distributed memory, layout search, recompute accounting (activation
  checkpointing adds a fourth pass, `recompute_factor = 4/3`), time, cost, energy, data
  and checkpoint estimates, including rack/NVL72 topology (`rack_nodes`,
  `nvlink_domains`) and per-rank checkpoint sharding from the same dense/routed and
  ZeRO-stage denominators as memory. It routes media models to `plan_media_training`.
- `media.py`: planning envelopes for generative image (flow/diffusion transformer with
  text and reference-image tokens, frozen text encoder and VAE), video (spatiotemporal
  transformer with 3D VAE compression, factorized or full-3D attention and optional
  joint audio latents/branch) and music (codec-token autoregressive language model or
  latent diffusion generator) families, with three presets (`image-frontier`,
  `video-frontier`, `music-frontier`). These are planning envelopes, not descriptions of
  undisclosed vendor architectures.
- `catalog.py`: 20 reference accelerators and 37 runtimes grouped as hyperscalers,
  neoclouds, pilot marketplaces/notebooks, orchestrators, control plane and custom;
  dated planning prices, vendor-specific manifests, and GPU-class/runtime validation.
- `capacity.py`: memoized binary search for the largest dense and MoE model per cluster,
  with constraints, replayable `plan_request` objects, optional memory-only dense
  ceiling and `limited_by` reasons.
- `flavors.py`: `frontier.toml` profiles including `rack_nodes`.
- `custom_runner.py` and `manifests.py`: custom runner validation and template-only
  launch bundles for Slurm, Kubernetes JobSet (including Nebius), RunPod pods and
  clusters, Colab, SkyPilot, Together, SageMaker HyperPod, Vertex, Azure ML, Fluidstack,
  Crusoe, Modal, Vast, SF Compute, dstack and custom runners, with placeholder guards.
- `readiness.py`: the gap list carried by every plan, capacity response and bundle.

Saved plans use `runners.FrontierPlan` (`runners/0041_frontierplan.py`) and custom
runners use `compute.FrontierRunner` (`compute/0004_frontierrunner.py`). There is no new
Django app.

The HTTP surface is added to existing resources:

- Actions on `/api/v1/training-runs/`: `frontier-catalog`, `frontier-readiness`,
  `frontier-size-model`, `frontier-plan` (preview), `frontier-capacity`,
  `frontier-plans` (list/create), `frontier-plans/<plan_id>/` (read/delete) and
  `frontier-plans/<plan_id>/bundle/` (GET). The catalog includes a `media` field with
  `families` and `presets`; plan preview and save accept language tiers/specs or media
  preset ids and `{family: ...}` specs as `model`.
- `/api/v1/custom-runners/` and `/api/v1/custom-runners/<runner_id>/` for CRUD.

Viewers read the catalog, readiness, plans and bundles. Engineers size models, preview
and save plans, use the capacity advisor, and change custom runners. Plans are scoped
to the caller's tenant and active project. Custom runners are project-scoped by default
and can also be tenant-wide (no project); a tenant-wide runner is visible and usable in
every project of the same tenant. Names are unique per tenant/project and, for
tenant-wide runners, per tenant. Changes write the audit events
`frontier.plan.create`, `frontier.plan.delete`, `frontier.runner.create`,
`frontier.runner.update` and `frontier.runner.delete`. Unknown fields and non-object
JSON bodies are refused with 400.

### Configuration and secrets

Non-secret profiles live in the repository root `frontier.toml`: runtime, accelerator,
nodes, GPUs per node, optional `rack_nodes`, tier, training overrides and secret variable
names. The file never holds secret values. `.env` and `.env.*` stay gitignored;
`.env.example` is tracked with commented placeholders for every runtime credential.

`modelanvil/core/env_file.py` loads simple `KEY=VALUE` pairs from the root `.env` into
the process environment on startup when not running `manage.py test`; real environment
variables win, parsing is inert (no shell expansion or interpolation), and missing or
oversized files are ignored. `MODELANVIL_ENV_FILE` overrides the path when the loader is
called without an explicit path. Production Compose passes only the explicit service
settings. Keep cloud credentials with the job submitter.

Flavors name secret variables in `secret_env`. The catalog reports only a boolean
`secrets_ready` map, never values, strips the server-local `flavor_file` field and
sanitizes filesystem paths in `flavors_error`. Custom runners accept non-secret literal
`environment` entries (with credential-looking names refused) and `secret_env` names
whose values are required at run time from `.env` or the process environment. Secret
values are never stored in the database or embedded in a plan or bundle.
`MODELANVIL_FRONTIER_CONFIG` can point at another flavor file.

### Generative media

The same planning and launch-template layer covers generative image, video and music
families as planning envelopes under the same honesty gate. Media plans accept samples
and media-shaped training settings (no `tokens` or `sequence_length`), use FSDP/ZeRO plus
tensor and context parallelism, and export the same template-only bundles. The
`generative_media_training` blocking stage is carried by every plan alongside the
language gaps: no generative-media trainer, dataset pipeline, VAE, audio codec, text
encoder or evaluator is built. Existing small vision and audio fine-tuning utilities do
not change that. The media presets are planning envelopes and are not descriptions of
any company's undisclosed architecture.

### Execution gate and review hardening

Execution stays gated as data. Every plan carries
`execution: {"status": "plan_only", "frontier_execution_ready": false, "blocking_gaps": [...]}`
from `readiness.py`. Every bundle carries
`execution: {"status": "template_only", "executable": false}` and its job files require
an operator-supplied `FRONTIER_TRAIN_CMD` and image. Shell/Python templates guard against
untouched `REPLACE_ME` and `REPLACE_WITH_*` placeholders; credential names are guidance
only and values are never embedded. The planner only computes; nothing is provisioned or
submitted over a network, and vendor templates are not vendor API guarantees.

The bundle also carries `scratch.entrypoint`. For feasible pure FSDP2 layouts
this points to a separate `pretrain.sh` script. It embeds a validated architecture
and takes data paths from the operator. The script instantiates the module graph
on the meta device, initializes local shards, gathers layers and bounded groups
of experts, and writes a complete checkpoint generation to shared storage.
This avoids requiring any one rank to materialize a trillion-parameter model.
Generation and resume require the original worker count. See the
[operator instructions](../engineering/frontier-program.md#train-a-language-model-from-scratch)
for hardware and validation limits.

Review hardening changed some details: non-object JSON bodies return 400 instead of 500;
a custom runtime needs a runner for preview and save even without a bundle; the capacity
advisor ignores flavor training keys that are not supported constraints; catalog errors
do not leak server paths; capacity `plan_request.cluster` is a replayable cluster shape;
and the planner validates accelerator support, node limits and rack divisibility.

The Training page includes a **From scratch** tab backed by these actions
(`web/src/components/training/FrontierTraining.tsx` and `web/src/api/frontier.ts`) for
tier or sized plans, the three media presets, pattern selection, capacity, saved plans,
bundles and custom runners. The model picker includes the media presets; the tokens
input is disabled for them because media plans take samples and use the preset default.
The full engineering description is
[the frontier program guide](../engineering/frontier-program.md).

## Consequences

- People can size any language model from 10M to 5T parameters across dense, MoE, MLA,
  sliding-window, linear-hybrid and interleaved layouts, compare plans, estimate memory,
  time, cost, data and checkpoints, and export templates for 20 accelerators and 37
  runtime targets before a trainer exists.
- People can also plan generative image, video and music models from three planning
  envelopes (Nano Banana, Kling and Suno classes), with sequence/token counts, frozen
  encoder/VAE/codec parameter counts, FLOPs, memory and checkpoints. These are estimates
  over chosen envelopes, not implementations or vendor architecture claims.
- Every estimate is arithmetic, not a benchmark. GPU speed, memory fragmentation,
  network topology and actual MFU must be measured on the rented hardware. The planner
  says this in every plan and does not simulate fabric performance.
- A first executable from-scratch path exists at pilot scale: the bounded CPU reference
  trainer (`pretrain_pilot.py`, `scripts/run_frontier_pilot.py`,
  `POST /api/v1/training-runs/frontier-pilot/`) starts from random initialization,
  tokenizes plain text into train/validation windows, trains a small byte-level
  transformer with AdamW, resumes bit-exactly from checkpoints and exports a Safetensors
  bundle the general runtime verifies and generates from. Its limits (4 layers, 32
  hidden, 64 context, 1,000 steps, 2 MiB text, one CPU process) are enforced and it is
  reported as `scratch_pilot_pretraining` implemented, not as distributed pretraining.
- A real multi-process distributed trainer now exists and is reported as partial:
  `distributed.py` and `scripts/frontier_distributed_pretrain.py` train dense GQA and
  MoE models from random initialization on tokenized shards with PyTorch DDP, flat
  full-shard FSDP, tensor model parallelism (TP x DP, heads/KV heads/MLP/expert weights
  split across a TP group), sequence context parallelism (CP x DP, all-gather K/V
  with causal local-chunk attention and CP-averaged gradients), combined TP x CP x DP
  (TP-sharded layers with CP groups per TP rank and CP/TP-aware loss/norm reductions),
  expert parallelism (EP x DP for MoE, routed experts split across EP ranks with
  all-reduced outputs, EP-summed router gradients and TP-sharded owned/shared experts;
  combined TP x EP x DP) or pipeline parallelism (PP x DP, GPipe or non-interleaved 1F1B schedule with
  stage-to-stage activation and gradient sends, tied embedding gradient exchange and
  stage-local MoE auxiliary loss backprop for dense/tied/MoE models) or combined
  TP x PP x DP (TP-sharded stage layers with TP-aware loss/count/norm reductions and
  matching-rank pipeline sends), save
  per-rank or replicated checkpoints with
  checksum/digest protection, resume bit-exactly at the same world/model-parallel size,
  and are demonstrated on 2 CPU processes (TP=2 and CP=2 match single-process loss;
  PP=2 dense/tied/MoE matches single-process final losses; EP=2 MoE matches single-process
  loss and parameter count) and 4 CPU processes (TP=2 x DP=2, CP=2 x DP=2, PP=2 x DP=2,
  EP=2 x DP=2, combined TP=2 x PP=2 / TP=2 x CP=2 dense/tied/MoE and TP=2 x EP=2 MoE
  with shared experts matching single-process losses).
  `corpus_shards.py` and `scripts/build_frontier_corpus.py` write/read checksummed
  uint16/uint32 shards with deterministic memory-mapped windows. `submission.py`
  renders a Kubernetes JobSet that runs the real trainer and gates `kubectl apply`
  behind `confirm=True` plus `KUBECONFIG`. These move `architecture_registry`,
  `corpus_pipeline`, `distributed_pretraining` and `pretraining_recovery` from
  not_built to partial; interleaved pipeline schedules, other combined model-parallel
  axes (EP with CP/PP, CP+PP), tokenizer training, trillion-token data processing,
  elastic recovery and GPU hardware qualification remain missing.
- A single-process streaming corpus mixture pipeline now exists (`corpus_pipeline.py`,
  `scripts/prepare_frontier_corpus.py`): weighted JSONL sources scheduled
  deterministically, configurable quality filters, exact normalized dedup, deterministic
  word-shingle MinHash-LSH near-duplicate detection, byte or BPE tokenization with EOS
  document separators, deterministic validation assignment, incrementally written
  checksummed shards and a `pipeline` stats section in the digest-protected manifest.
  `corpus_pipeline` stays partial because distributed trillion-token
  processing, shard prefetching, stronger quality classifiers and canonical cross-dataset
  fingerprinting are still missing.
- Offline checkpoint resharding now exists for DDP, FSDP, tensor-parallel and
  standalone (TP=1) pipeline checkpoints (`checkpoint_reshard.py`,
  `scripts/reshard_checkpoint.py`): FSDP flat shards and optimizer moments are
  merged/re-split for a new data-parallel world size, DDP replica payloads get updated
  world sizes, tensor-parallel checkpoints reconstruct full weights and moments from
  canonical TP shards using column/row rules and slice them for the target TP x DP
  layout, and pipeline checkpoints map stage weights/moments to canonical global
  parameter names and repartition them across target PP stages, with rewritten
  per-shard SHA-256 and metadata digest; cross-world FSDP/TP/PP resume is verified;
  tampered inputs and unsupported strategies/layouts are refused. Online elastic failure
  recovery, CP/EP or combined TP+PP resharding and cross-strategy conversion remain
  missing.
- Bounded generative-media image, audio/music and video pilots now exist and are
  reported as partial: `media_pilot.py` / `scripts/run_frontier_media_pilot.py` /
  `POST /api/v1/training-runs/frontier-media-pilot/` train a tiny NumPy MLP velocity
  field with rectified flow on 4-16 px P6 PPM images; `audio_pilot.py` /
  `scripts/run_frontier_audio_pilot.py` / `POST /api/v1/training-runs/frontier-audio-pilot/`
  do the same on mono 16-bit PCM WAV waveform clips (64-512 samples); and `video_pilot.py`
  / `scripts/run_frontier_video_pilot.py` / `POST /api/v1/training-runs/frontier-video-pilot/`
  do the same on 2-8 frame 4-8 px PPM frame-stack clips, all with exact hand-written
  gradients, AdamW, digest-protected bit-exact checkpoints and Euler PPM/WAV/frame
  sampling. They move `generative_media_training` from not_built to partial;
  latent/VAE/DiT/conv/transformer backbones, temporal motion modeling, text/edit/audio
  conditioning, audio codec or latent music models, real video codecs/long video, real
  datasets/evaluators and GPU-scale media training remain missing.
- The platform still cannot train a frontier model or video/music generative-media model
  end to end. The missing stages, including `distributed_pretraining`,
  `architecture_registry`, `corpus_pipeline`, `pretraining_recovery` and
  `generative_media_training`, are listed in `execution.blocking_gaps` (partial stages
  still block); `frontier_execution_ready` stays false. No live cluster submission has
  been executed because no `KUBECONFIG`/provider credential was provided.
- Vendor runtime entries and their notes include unverified, request-only, quote-only,
  sales-led or high-risk services. A template existing does not qualify a vendor or
  promise capacity; operators must validate credentials, quota, fabric and API terms.
- A flavor file with bad schema, unknown fields, a runtime/accelerator mismatch, an
  unknown tier or an out-of-range rack is refused. The catalog returns `flavors_error`
  with an empty list and sanitized paths; plan and capacity requests return 400.
- Adding the two tables is additive; existing training and compute rows are unchanged.
  Existing single-machine training, fine-tuning, continued pretraining and compute
  connectors keep their behavior and routes.
- The new routes are documented in the generated route index in `docs/api.md`, which
  must be refreshed with `scripts/api_routes.py`.

## Verification

- `modelanvil/runners/training/frontier/test_*.py` covers architecture arithmetic
  (including MLA, local/global, linear hybrids, interleaved MoE, K=V, KV sharing,
  norms, biases, sinks, inventories, MTP and extra buckets), sizing with patterns,
  planner memory/layout/recompute/topology/checkpoint-sharding math, every trainable
  runtime's bundle and placeholder guards, custom runner validation and secret
  handling, flavor validation (including `rack_nodes` and runtime accelerator support),
  capacity suggestions and replayable requests, API roles, project isolation,
  tenant-wide runners, saved plan digests, audit events, review-hardening cases and the
  `.env`/`.env.example` boundary. `test_media.py` covers image/video/music parameter and
  FLOP arithmetic, frozen encoders and reference-image/audio/codec cases, media preset
  rows, planner routing and parallelism, blocked runtimes, validation, and the media
  catalog/preview/save API paths. `test_pretrain_pilot.py` covers the bounded CPU pilot:
  corpus windows, random init, loss decrease, seed differences, bit-exact resume,
  tamper refusal, export verification and generation, CLI artifacts and the API endpoint.
  `test_corpus_shards.py` (7 tests) covers tokenized shard manifests, checksums,
  cross-shard windows and deterministic sampling; `test_corpus_pipeline.py` (5 tests)
  covers quality filters, exact/near dedup, streamed weighted mixtures, BPE tokenizer
  mode, shard tamper detection, source exhaustion, invalid inputs and the corpus CLI;
  `test_tokenizer_bpe.py` (7 tests)
  covers deterministic bounded BPE training, compression, exact Unicode/whitespace
  round-trip, early stopping, artifact tamper refusal, the tokenizer CLI and byte/BPE
  corpus-builder modes; `test_tokenizer_registry.py` (6 tests) covers publishing BPE
  tokenizers as immutable TokenizerVersion rows with committed stored artifacts,
  revision increments, verified artifact read-back, tamper/content/metadata mismatch
  refusal, storage rollback, API roles, project isolation, audit events and the artifact
  endpoint; `test_media_pilot.py` (9 tests) covers the bounded rectified-flow image
  pilot: PPM round-trip/refusals, finite-difference gradient check, loss decrease,
  determinism, bit-exact resume, tamper/mismatch refusal, deterministic bounded
  sampling, invalid architectures/datasets, the CLI and the media-pilot API endpoint;
  `test_audio_pilot.py` (9 tests) covers the bounded rectified-flow audio/music waveform
  pilot: WAV round-trip/refusals, finite-difference gradient check, loss decrease,
  determinism, bit-exact resume, tamper/mismatch refusal, deterministic bounded
  sampling, invalid architectures/clips/arguments, the CLI and the audio-pilot API
  endpoint; `test_video_pilot.py` (9 tests) covers the bounded rectified-flow video
  pilot: clip splitting/validation, finite-difference gradient check, loss decrease,
  determinism, bit-exact resume, tamper/mismatch refusal, deterministic bounded frame
  sampling, invalid architectures/arguments, the CLI and the video-pilot API endpoint;
  `test_submission.py` covers the rendered Kubernetes JobSet
  command and the confirm/KUBECONFIG-gated submit path; `test_distributed_runtime.py`
  (23 tests, run in a PyTorch environment) runs real 2-process DDP, FSDP, tensor,
  context, pipeline (dense/tied/MoE, GPipe and 1F1B) and expert parallelism training,
  4-process TP=2 x DP=2, CP=2 x DP=2, PP=2 x DP=2, EP=2 x DP=2, combined TP=2 x PP=2
  (dense/tied/MoE, GPipe/1F1B), TP=2 x CP=2 and TP=2 x EP=2 training, bit-exact
  sharded/TP/CP/PP resume and EP loss/model-tensor resume, DDP/FSDP/TP/PP checkpoint
  resharding with cross-world resume and CLI, TP/CP/PP/EP-size mismatch and tamper
  refusal, MoE training in all applicable strategies (including EP shared experts) and
  bad-request cases. The default-environment frontier suite currently has 174 tests plus
  23 torch-dependent distributed tests.
- `modelanvil/core/test_env_file.py` covers the `.env` parser and loader.
- `modelanvil/api/test_api_reference.py` checks that `docs/api.md` lists the new routes;
  the OpenAPI tests check the published contract.
- Run with the project environment:

```sh
PY=.venv/bin/python
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.runners.training.frontier
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.core.test_env_file
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY manage.py test modelanvil.api.test_api_reference modelanvil.api.test_openapi modelanvil.api.test_openapi_envelope
DJANGO_SETTINGS_MODULE=modelanvil.settings PYTHONPATH=. $PY scripts/api_routes.py --check
```

## When to look again

When the distributed pretraining trainer, tokenizer training, corpus pipeline,
multi-node recovery, frontier evaluation and generative-media training (trainer,
dataset pipeline, VAE, audio codec, text encoder and evaluators) exist, or when measured
cluster runs replace the planning constants with measured throughput. At that point
update `readiness.py`, revisit the arithmetic against measurements, and allow execution;
until then the templates stay template-only.
