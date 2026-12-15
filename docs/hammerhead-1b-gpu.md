# Pretraining Hammerhead-1B on a GPU

Hammerhead-1B is a 1.005B-parameter decoder (20 layers, 2,048 wide, 16 heads,
4 KV heads, 128 head width, 8,192 context). It has been executed on this Mac for
a bounded smoke run (2 steps, checkpoint written); a real pretrain needs a GPU.
This page is the runbook for that run.

## What it costs

| | Estimate |
| --- | --- |
| Training memory | ~16.3 GiB per device (bf16, gradient checkpointing, micro batch 1, 2,048 tokens) |
| Tokens | ~20B (20 tokens per parameter) |
| Compute | ~4 GPU-days at 400 TFLOP/s sustained, so budget 4–10 days on one high-end GPU |
| Checkpoint | ~12 GiB per save (4 GiB weights + 8 GiB AdamW moments) |

The trainer admits a size by the memory it actually observes on the device, so
`1b` runs on any machine with enough memory and refuses with advice when it
does not. `5b` needs ~76 GiB and does not fit a single 80 GiB GPU for full
training (LoRA does fit).

## Setup

```sh
python -m venv .venv && . .venv/bin/activate
pip install torch transformers tokenizers
git clone https://github.com/nirtuttnauer/ModelAnvil.git && cd ModelAnvil
```

Bring the corpus with you (the UIBank exports from `uibank export`, or any
directory of text). Keep the output on persistent storage, not the ephemeral
notebook disk: the checkpoint is written to `--out`.

## Train

```sh
python scripts/hammerhead_train.py --size 1b --steps 20000 --batch 1 --context 2048 \
  --tokenizer bpe --vocab-size 32768 --corpus /path/to/corpus --out /path/to/hammerhead-1b
```

`--steps` is the total step count, not the number of new steps: a resumed run
continues from the checkpoint's step and keeps the same learning-rate schedule.
`--batch` is the micro batch the memory planner admits; start at 1.

## Resume across sessions

Colab sessions are time-limited, so every session continues the same run:

```sh
python scripts/hammerhead_train.py --size 1b --steps 40000 --batch 1 --context 2048 \
  --tokenizer bpe --vocab-size 32768 --corpus /path/to/corpus --out /path/to/hammerhead-1b \
  --resume /path/to/hammerhead-1b/hammerhead.pt
```

The checkpoint carries weights, AdamW moments, the step and the data-order
generator, so the continuation is the same as an uninterrupted run. Increase
`--steps` each session; a checkpoint already at or beyond the requested steps is
refused.

## After training

- The checkpoint is `hammerhead.pt` plus `report.json` (loss history, corpus
  manifest, tokenizer info, validation loss).
- `hammerhead export --size 1b --out DIR` writes a Hugging Face snapshot with a
  byte tokenizer, importable into ModelAnvil as a model version.
- Inside ModelAnvil, a scratch run can also be launched from the Fine-tune page:
  pick "Train from scratch", set the block stack (the Layers / heads / width
  fields or a preset), and the any-model worker plans and trains it.
