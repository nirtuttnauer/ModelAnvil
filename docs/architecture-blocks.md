# Architecture blocks

The block system describes a decoder as a small JSON cell that repeats. It is
implemented in `modelanvil/runners/training/architecture.py` (`BLOCK_CATALOG`, `BLOCK_PRESETS`,
`shape_from_blocks`, `describe_blocks`) and planned by
`modelanvil/runners/training/scale/planner.py` (`Shape`, `parameter_counts`,
`kv_cache`, `fit`). The same shape object feeds parameter counts, inference
cache accounting and training-memory planning.

## 1. The idea: a decoder is a repeating cell

A block stack is one cell plus a repeat count:

```
repeat 6 x [ attention, mlp ]        -> 6 transformer layers
           + [ loop x2 ]            -> the same 6 layers applied twice
```

- **`repeat` runs the cell.** The cell is the `blocks` list.
- **Each attention block is one transformer layer.** The layer count is
  `repeat * (number of attention blocks in the cell)`.
- **Feed-forward, n-gram, residual, loop, engram and MTP blocks attach to those
  layers** rather than creating layers of their own.
- **Weights are counted once.** A `loop` block applies the same stack again:
  `parameter_counts` counts `shape.layers` once, while `kv_cache` walks
  `shape.layers * shape.loops` applications. Compute and KV cache grow with
  recurrent depth; parameters do not. That is the reported Astra design.

`modelanvil/runners/training/test_architecture.py::BlockStackTests::test_loop_block_reuses_weights_but_deepens_compute`
asserts exactly that: a looped stack has the same parameter total as the plain
one and a larger cache.

## 2. The JSON spec

The spec is a plain object. Only `hidden`, `repeat` and `blocks` are required.

| Key | Required | Meaning |
| --- | --- | --- |
| `hidden` | yes | Residual width. Positive integer. |
| `repeat` | yes | How many times the cell runs. Positive integer. |
| `blocks` | yes | One cell: a non-empty list of block objects. |
| `context` | no | Maximum positions. Defaults to 4096 when absent. |
| `vocab` | no | Vocabulary size. Defaults to the `vocab` argument of `shape_from_blocks` (32000). |
| `tied` | no | Tie input embedding and output head. Defaults to `False`. |
| `loops` | no | Extra passes over the stack. Defaults to `1`; multiplied by every `loop` block. |
| `kv_element_bytes` | no | Bytes per cached element. Defaults to `2.0`; `0.5` is FP4. |
| `encoder_layers` | no | Encoder layers whose decoder layers share global KV (DeepSeek CED). |
| `kv_shared_layers` | no | Decoder layers that share the encoder's KV. |
| `kv_lora_rank` | no | MLA latent width stored per token instead of full K and V. |
| `qk_rope_dim` | no | RoPE dimensions stored alongside the MLA latent. |
| `name` | no | Display label used by presets. `shape_from_blocks` ignores it. |

Worked example:

```json
{"hidden":256,"repeat":6,"context":256,"tied":true,"vocab":256,"blocks":[
  {"type":"attention","kind":"gqa","heads":8,"kv_heads":2,"head_dim":32},
  {"type":"mlp","kind":"dense","intermediate":1024}]}
```

`describe_blocks` on that spec reports:

| Field | Value |
| --- | --- |
| `parameters` | 5,770,496 |
| `active_parameters` | 5,770,496 |
| `layers` | 6 |
| `loops` / `applications` | 1 / 6 |
| `blocks` / `repeat` | 2 / 6 |
| `cache.total` at 256 tokens | 393,216 bytes (384 KiB) |

It is the `hammerhead-nano` preset, and `shape_from_blocks` returns exactly the
nano family shape for it (asserted in `test_attention_blocks_are_layers_and_mlp_blocks_attach`).

Validation performed by `shape_from_blocks`:

- at least one `attention` block and one `mlp` block;
- every dense or sparse attention block shares `heads`, `kv_heads` and
  `head_dim`; linear-attention blocks share their own geometry;
- `hidden % heads == 0` and `heads % kv_heads == 0`;
- one feed-forward kind per stack (all dense or all MoE);
- `active_experts <= experts`;
- every `type`/`kind` pair exists in `BLOCK_CATALOG`.

## 3. The block catalog

`BLOCK_CATALOG` is the palette. Each entry has a `label` and a set of `kinds`,
and each kind has a `label` and the `fields` it reads.

| Type | Kind | Label | Fields | What it does to the shape |
| --- | --- | --- | --- | --- |
| `attention` | `gqa` | Dense attention (GQA) | `heads`, `kv_heads`, `head_dim` | One layer per block per repeat; full KV cache. |
| `attention` | `sparse` | Sparse attention (QSA / CSA2) | `heads`, `kv_heads`, `head_dim`, `budget`, `indexer_heads`, `window` | A layer plus a block indexer; `window` caps cached tokens. |
| `attention` | `linear` | Linear attention (Gated DeltaNet) | `heads`, `kv_heads`, `head_dim` | A layer with a fixed-size recurrent state instead of a growing KV cache. |
| `mlp` | `dense` | Dense SwiGLU | `intermediate` | One feed-forward per layer. |
| `mlp` | `moe` | Mixture of experts | `intermediate`, `experts`, `active_experts`, `shared_intermediate` | All experts stored; only `active_experts` plus the shared expert run per token. |
| `ngram` | `ple` | Per-layer n-gram table | `rows`, `dim`, `lookups` | A table plus the projections that gate it into the residual; counted once. |
| `residual` | `gated` | Multi-lane residual | `branches`, `rank` | Two bottleneck blocks per layer across the residual lanes. |
| `loop` | `repeat` | Run this stack again (shared weights) | `times` | Multiplies `loops`; weights stay shared. |
| `engram` | `memory` | Sparse conditional memory | `parameters` | Added to total parameters; counted in storage, not per-token compute. |
| `mtp` | `head` | MTP head | `parameters` | Added to total parameters as an extra head. |

Field defaults, as read by `shape_from_blocks`:

- `sparse`: `budget`, `window` and `indexer_heads` default to `0`.
- `moe`: `experts` and `active_experts` default to `1`, `shared_intermediate` to `0`.
- `residual`: `branches` defaults to `1`, `rank` to `0` (no parameters are added
  unless both are set).
- `engram` / `mtp`: `parameters` defaults to `0`.
- `loop`: `times` is required and at least `1`.

Things to know when composing a stack:

- Only the **first** `ngram` and the **first** `residual` block are read
  (`table = ngram[0]`, `lanes = residual[0]`). `engram` and `mtp` parameters are
  summed, and every `loop` block multiplies.
- The first sparse block's `budget`, `window` and `indexer_heads` apply to every
  sparse layer, because they live on `planner.Shape`, not on individual layers.
- All dense/sparse attention blocks must share head geometry, and all linear
  blocks must share theirs. Mixing widths inside one cell is refused.

## 4. Presets and what they represent

`BLOCK_PRESETS` is a dictionary of named specs. The totals below come from
`describe_blocks`, so the cache column is at `min(context, 2048)` tokens, not at
the full context.

| Preset | Represents | Parameters (total / active) | Layers x loops | Status |
| --- | --- | --- | --- | --- |
| `hammerhead-nano` | This workspace's local size | 5.77M / 5.77M | 6 x 1 | Executable locally |
| `hammerhead-1b` | The 1B target | 1.001B / 1.001B | 20 x 1 | Target, not trainable here |
| `hammerhead-5b` | The 5B target | 4.978B / 4.978B | 40 x 1 | Target, not trainable here |
| `llama-dense` | An ordinary dense decoder | 7.24B / 7.24B | 32 x 1 | Illustrative |
| `qwen4-hybrid` | Qwen4-35B-A3B-style hybrid | 56.30B / 3.71B | 40 x 1 | Published totals; reconstructed fields |
| `deepseek-v4-hybrid` | DeepSeek-V4.1-Flash-style hybrid | 904.8B / 42.8B | 40 x 1 | Report mechanisms; illustrative numbers |
| `astra-looped` | Reported Astra looped transformer | 7.24B / 7.24B | 32 x 2 (64 applications) | Idea only |

### Hammerhead: `hammerhead-nano`, `hammerhead-1b`, `hammerhead-5b`

This workspace's own family. `docs/hammerhead.md` is the reference: `nano` is the
largest size this checkout pretrains locally, while `1b` and `5b` are real
architectures that the planner can size but that `hammerhead train` refuses with
a GPU-day estimate.

`hammerhead-nano` matches `FAMILIES['nano']` exactly. The `1b` and `5b` presets
mirror the family geometry but omit `vocab` and `tied`, so they resolve with the
default 32000-token untied vocabulary; `FAMILIES` uses 32768. That is why the
preset totals (1.001B, 4.978B) differ slightly from the family table (1.005B,
4.983B).

### `llama-dense`

An ordinary dense decoder: 32 layers, hidden 4096, 32 query heads and 8 KV
heads of width 128, a 14336-wide SwiGLU feed-forward, 8192 context. It is a
shape, not a specific checkpoint, and it is the baseline the hybrid presets are
meant to be compared against.

### `qwen4-hybrid`

Built from the Qwen4-35B-A3B model card and the 2026 architecture write-ups:
hybrid Gated DeltaNet + Qwen Sparse Attention, 256 experts (8 routed + 1 shared),
gated residual, a per-layer n-gram table and an MTP head.

- **Published:** the 35B-A3B naming, the hybrid attention mix, 256 experts with
  8 routed plus 1 shared, gated residual lanes, the n-gram table and the MTP
  head. `docs/hammerhead.md` quotes the card's 56.4B stored, 3.8B active and
  20.7 GiB cache at one million tokens.
- **Reconstructed / illustrative:** hidden 2048, expert width 512, head
  geometry, context 1,048,576, vocabulary 248,320, the 160,003,584 x 128 n-gram
  table (20.48B values) and the 860M MTP head. These fields are chosen so the
  planner lands within a few percent of the published totals; they are not
  dimensions quoted one by one from the card.
- The cell is three linear-attention layers plus one sparse layer, repeated 10
  times: 30 linear and 10 sparse layers, 40 layers total. Parameter totals
  reproduce the card to roughly 1%; the planner cache at 1M tokens is 21.3 GiB
  against the published 20.7 GiB.

### `deepseek-v4-hybrid`

Built from the DeepSeek-V4.1-Flash report (arXiv 2609.19969): a causal
encoder-decoder with shared decoder KV, CSA2, MLA latents, an FP4 cache, sliding
windows and Engram.

- **Published / described by the report:** the encoder-decoder split with shared
  global KV, CSA2 sparse attention with MLA latents in an FP4 cache, sliding
  windows, DeepSeekMoE and Engram conditional memory.
- **Illustrative:** hidden 7168, 128 query and KV heads of width 192, a 512-wide
  KV latent plus 64 RoPE dimensions, CSA2 budget 512 with a 4096 window and 32
  indexer heads, 384 experts with 6 active plus a 2048-wide shared expert, and a
  196B Engram. These are a reference config for planning, not the model's
  published dimensions.

The preset sets `encoder_layers: 20`, `kv_shared_layers: 20` and
`kv_element_bytes: 0.5`, so the cache is counted once for the shared decoder KV
and in FP4. `docs/hammerhead.md` describes a different synthetic reference
config: 5.67 GiB in FP4 against 22.68 GiB in FP16 at one million tokens, with
Engram counted in storage but not per-token compute. For this preset
`planner.kv_cache` reports 6.6 GiB at one million tokens; both figures are
planning arithmetic on synthetic shapes, so do not expect them to match exactly.

### `astra-looped`

The reported, not confirmed, Astra looped-transformer design. It is a 32-layer
dense decoder (hidden 4096, 32 query / 8 KV heads, 14336 feed-forward) with
`loops: 2`, so it has 32 layers of weights but 64 layer applications and twice
the KV cache of the same stack with one loop (512 MiB vs 256 MiB at 2048
tokens).

OpenAI has not published exact shapes, so this preset is the published *idea*
of recurrent depth, not a reverse-engineered config. Every number in it is
illustrative; the looped accounting it demonstrates is the real part.

## 5. Adding a block

The Python catalog is the source of truth. To add a block:

1. **Add a catalog entry** to `BLOCK_CATALOG` in `modelanvil/hammerhead.py`:

   ```python
   'mytype': {'label': 'My block', 'kinds': {
       'mykind': {'label': 'My kind', 'fields': ('width', 'depth')},
   }},
   ```

2. **Map its fields in `shape_from_blocks`.** `groups` is built from
   `BLOCK_CATALOG`, so blocks of the new type are collected automatically. Read
   each field with `_block_number(block, 'width', ...)` and pass the result into
   the `planner.Shape(...)` constructor. If the block changes the layer count,
   update the `layers = repeat * len(attention)` logic (or add an equivalent
   term). If it is a second table or lane block, decide deliberately whether it
   should sum or use only the first occurrence.
3. **Add a planner field if it changes parameters or memory.** Extend
   `planner.Shape` in `modelanvil/runners/training/scale/planner.py` and use the
   field in `parameter_counts` (stored and active) and/or `kv_cache`
   (itemized cache), plus `layer_mix` if it changes the dense/sparse/linear
   split. Activations follow from the shape through `fit`/`estimate`.
4. **Add a preset** to `BLOCK_PRESETS`, with a `name`, so the block can be
   exercised end to end.
5. **Add a test** to `BlockStackTests` in `modelanvil/test_hammerhead.py`:
   assert the resulting `planner.Shape` fields and, where it matters, the
   parameter or cache delta against a stack without the block.
6. **Mirror it in the UI if the UI has a catalog.** The design brief points at
   `web/src/api/architecture-blocks.ts`, but this checkout has no such module
   (`web/src/api/` holds the other API clients). When that catalog lands, add
   the same type, kind and field names there.

## 6. How the planner uses it

`shape_from_blocks(spec)` returns a `planner.Shape`. From there:

- `planner.parameter_counts(shape)` returns `total`, `active`,
  `linear`, `embedding`, `head`, `per_layer`, `other`, `ngram`, `engram` and
  `mtp`. `total` counts stored weights once; `active` counts what runs per token
  (active experts, no Engram or MTP).
- `planner.kv_cache(shape, sequence)` returns bytes itemized as
  `full_attention`, `sliding_window`, `linear_state`, `indexer` and `total`,
  with `tokens`, `batch` and `element_bytes`.
- `planner.fit(shape, backend=..., memory_bytes=..., sequence=...)` searches
  training settings for the fastest plan that fits a device. `hammerhead.plan(name)`
  wraps it for the `FAMILIES` sizes.

Short example:

```sh
python -c "from modelanvil.hammerhead import BLOCK_PRESETS, describe_blocks; d = describe_blocks(BLOCK_PRESETS['astra-looped']); print(d['parameters'], d['applications'], d['cache']['total'])"
# 7241732096 64 536870912
```

For a cache at a real sequence length, call the planner directly (the `cache`
inside `describe_blocks` is clamped to 2048 tokens):

```sh
python -c "from modelanvil.hammerhead import BLOCK_PRESETS, shape_from_blocks; from modelanvil.runners.training.scale import planner; s = shape_from_blocks(BLOCK_PRESETS['qwen4-hybrid']); print(planner.kv_cache(s, 1_048_576)['total'])"
# 22879928320
```

These are planning numbers. As `planner.py` notes, they are typically within
10-20% of measured peaks, and launch still checks live device headroom.

## 7. Limits

This system **plans** architectures; it does not execute hybrid layers yet.
`shape_from_blocks` validates a stack and produces a `Shape`, and the planner
does arithmetic on it, but there is no runtime for linear attention, sparse
indexers, gated residual lanes, Engram, MTP or looped execution.

The executable local path is Hammerhead's own trainer, and only for the nano
size: `hammerhead.build_model` builds dense GQA plus SwiGLU from
`FAMILIES['nano']`, and `hammerhead.train` refuses `1b` and `5b` with their
token and GPU-day estimate. The `qwen4-hybrid`, `deepseek-v4-hybrid` and
`astra-looped` presets are for planning and comparison, not for training or
inference in this checkout.
