# Training imported models of any size (experimental)

The pinned runtimes train one small model with fixed settings. This runtime
(`modelanvil.hf-causal-lm.v1`) trains any decoder-only Hugging Face model you
imported as Safetensors, from about 0.5B up to 8B parameters and beyond:
Qwen, Llama, Gemma, Phi, SmolLM, Mistral and others that ship without remote
code.

It is off by default. Turn it on with:

```
MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1
```

Turning it on also raises the model import limit from 8 GiB to 40 GiB
(`MODELANVIL_MODEL_MAX_GIB` overrides both).

## What it does

- Full fine-tuning, LoRA or QLoRA (4-bit NF4 base with double quantization).
- bf16 or fp16 mixed precision with fp32 master weights and adapters.
- Real micro batches, exact token-weighted gradient accumulation, packing of
  short examples into long sequences (attention never crosses examples).
- Gradient checkpointing and a chunked cross-entropy, so the logits of a 128k
  vocabulary never sit in memory at once.
- AdamW (fused on NVIDIA), or 8-bit AdamW with bitsandbytes. Warmup plus cosine,
  linear or constant schedules.
- Several GPUs in one machine with DDP, or FSDP that shards weights, gradients
  and optimizer state. Results match one GPU with the same effective batch.
- Durable checkpoints (Safetensors plus JSON, no pickle) that resume bit-exactly,
  including optimizer, scaler, random state and data order.
- Early stopping and best-checkpoint export. The result is merged into a normal
  Safetensors model that can be the base of the next run.

## Memory planning

Every run is planned before it starts. The planner reads the model's own
configuration (grouped-query attention, gated MLPs, mixture of experts, tied
embeddings) and estimates peak memory per device for weights, gradients,
optimizer state and activations. A plan that would run out of memory is refused
at preflight with the changes that would make it fit, in order.

`POST /api/v1/training-runs/memory-plan/` returns the same plan for the
Training page's live gauge. `POST /api/v1/training-runs/advice/` returns
settings sized from the real model shape.

## Connecting a machine

1. Install the training packages in the worker's environment:
   `pip install -r requirements.gpu.txt` (torch, transformers, peft,
   safetensors). Add `bitsandbytes` for QLoRA or 8-bit AdamW on NVIDIA or AMD.
2. Set `MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1` on the server and the worker.
3. On the Infrastructure page, set up a worker with the profile
   "Any imported model on this machine's GPUs". The profile shows which device
   it found.
4. Start it with the command shown, for example
   `python manage.py run_worker --worker-id <id> --profile any-model`.

The worker picks the first available GPU (`cuda:0`, `rocm:0`, then `mps:0`),
falling back to CPU. Set `MODELANVIL_TRAINING_DEVICE` (for example `cuda:0`)
and `MODELANVIL_TRAINING_DEVICE_COUNT` (for example `4`) to choose.

Apple GPUs train with bf16 LoRA or full fine-tuning. QLoRA and 8-bit AdamW need
an NVIDIA or AMD GPU. CPU training runs in fp32 and is only practical for
small models.

## Limits

- 200,000 steps and 200,000 rows per run, up to 64 devices in one machine.
- Models that need `trust_remote_code` are refused.
- No training run on an NVIDIA or AMD card is recorded yet, so those paths are
  untested.
- Chat in the app with the trained model still follows the inference limits for
  Safetensors models; larger models are best exported to GGUF for chat.
- Training speed estimates are rough until measured on your hardware.
