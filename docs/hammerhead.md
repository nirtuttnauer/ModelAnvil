# Hammerhead

Hammerhead is the language-model family this workspace builds itself. One shape
table in `modelanvil/hammerhead.py` feeds the memory planner, the CLI and the
from-scratch training loop, so a size is described exactly once.

| Size | Parameters | Context | Meaning |
| --- | --- | --- | --- |
| `nano` | 5.8M | 256 | The largest Hammerhead this checkout pretrains locally in minutes. |
| `1b` | 1.005B | 8,192 | A 1B decoder: the first real Hammerhead. |
| `5b` | 4.983B | 16,384 | A 5B decoder: Hammerhead scaled from the 1B recipe. |

The 1B and 5B shapes are real architectures, not placeholders: the planner reads
them like any imported `config.json` and answers with parameters, inference cache
and the fastest training plan that fits a device. Pretraining them is a different
question from defining them: at the usual ~20 tokens per parameter they need
about 20B and 100B tokens, which is tens of GPU-days. `hammerhead train --size 5b`
therefore refuses with that estimate instead of pretending to run.

## From the CLI

```sh
python -m modelanvil.cli.main hammerhead sizes
python -m modelanvil.cli.main hammerhead plan --size 1b --backend mps --memory-gib 48
python -m modelanvil.cli.main hammerhead train --size nano --steps 600 --out hammerhead-nano
python -m modelanvil.cli.main hammerhead train --size nano --tokenizer bpe --vocab-size 4096 \
    --focus ui --uibank --out hammerhead-ui
```

`hammerhead train` performs real pretraining on this repository's text: byte-level
or BPE tokenization, random initialization, causal attention, next-token cross
entropy, AdamW with warmup and cosine decay, a held-out split, a PyTorch
checkpoint and a sample. `scripts/hammerhead_train.py` is the same path as a
standalone script.

## Corpus, tokenizer and behavior

- **Curation.** Files above 512 KiB, minified lines, binary-ish text, large JSON
  data dumps and exact duplicates are dropped before training. The manifest in
  the run report records how many files were kept and why the rest were dropped.
- **UI focus.** `--focus ui` keeps `web/`, `design/` and `docs/`. `--uibank` adds
  UIBank's exported design-system text when the `uibank` CLI is on the machine;
  without it the run still works, just without those references.
- **Tokenizer.** The default is byte-level (vocabulary 256). `--tokenizer bpe`
  trains a byte-level BPE on the corpus itself, so the vocabulary follows the
  data and the round trip stays lossless.
- **Uncensored by construction.** Hammerhead is pretrained only: this recipe has
  no supervised refusals, preference optimization or safety fine-tuning. It is a
  base model, so there is no alignment stage to remove.

## Architectures the planner understands

`modelanvil/runners/training/scale/planner.py` models the hybrid stacks behind
two 2026 families, so their shapes can be planned without pretending they are
plain Llama decoders:

- **Qwen4** (Gated DeltaNet + Qwen Sparse Attention, gated residual lanes, a
  per-layer n-gram embedding table, MTP head). The published Qwen4-35B-A3B
  figures reproduce within about 1%: 56.4B stored, 3.8B active per token, a
  20.7 GiB cache at one million tokens (20 GiB attention, 640 MiB indexer,
  60 MiB fixed recurrent state).
- **DeepSeek-V4.1** (causal encoder-decoder sharing the decoder's global KV,
  CSA2 with MLA latents in an FP4 cache, sliding windows, DeepSeekMoE, Engram
  conditional memory). KV storage is itemized by kind: at one million tokens the
  synthetic reference config holds 5.67 GiB in FP4 against 22.68 GiB in FP16,
  with Engram counted in storage but not in per-token compute.

`kv_cache(shape, sequence)` returns that itemization, and `layer_mix(shape)`
returns how many layers are dense, sparse or linear.
