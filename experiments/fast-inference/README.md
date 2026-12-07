# Fast inference experiments (experimental, opt-in)

Hand-tuned CPU kernels and decoding tricks aimed at a 3x faster token generation
for ModelAnvil's local GGUF runtime (llama.cpp / ggml). Every idea is measured
against the same benchmark. It ships only if it wins, behind
`MODELANVIL_EXPERIMENTAL_KERNELS=1` (off by default), with a fallback to stock ggml.

## Reproduce

```bash
experiments/fast-inference/scripts/setup.sh           # builds pinned llama.cpp (+patch), makes models in /tmp/k
experiments/fast-inference/scripts/ab.sh /tmp/k/models/llama1b-Q4_K_M.gguf 4 8   # flag off vs on, 8 alternating rounds
```

Kernel microbenchmarks (single thread; `stream` = weights larger than cache, read from RAM):

```bash
L=/tmp/k/llama.cpp; cd experiments/fast-inference/kernels
gcc -O3 -march=native -I$L/ggml/include bench_q4k.c anvil_ref.c anvil_q4k_avx512.c repack_q4k.c \
  -L$L/build/bin -lggml-base -lggml-cpu -lggml -Wl,-rpath,$L/build/bin -lm -o /tmp/bench_q4k && /tmp/bench_q4k stream
gcc -O3 -march=native bench_amx.c anvil_amx_q4k.c anvil_amx_q6k.c -lm -o /tmp/bench_amx && /tmp/bench_amx q4 stream   # AMX-layout decode
BENCH=$L/build/bin/llama-bench ../scripts/ab.sh /tmp/k/models/llama1b-Q4_K_M.gguf 4 6   # native (AMX) build A/B
```

ARM (Apple Silicon or ARM Linux): `scripts/ci_arm_bench.sh` builds, checks and benchmarks everything.
Pick the fastest verified configuration for this machine: `scripts/autotune.py MODEL.gguf` (cached).

Hugging Face is blocked in the cloud sandbox, so speed tests use random-weight
GGUFs with real model shapes (`scripts/make_model.py`). Speed doesn't depend on
weight values. Quality checks (Sieve) need a real model.

## Test machine

Cloud Intel Xeon, 4 vCPU, AVX-512 (VNNI, VBMI, BF16) + AMX, 504 MB L3,
measured read bandwidth 13.7 GB/s on 1 thread and 42.9 GB/s on 4. It's a shared VM,
so runs are noisy: every end-to-end number is a median of alternating on/off rounds.

## Results so far

Model: llama-architecture 1.1B (Llama-3.2-1B shapes, 32k vocab), Q4_K_M, decode (tg64).

| Build | 1 thread | 4 threads |
|---|---|---|
| llama.cpp native (ggml AMX path), default on this Xeon | 11.2 t/s | 35.8 t/s |
| llama.cpp Zen 4 class AVX-512 build, stock kernels | 12.6 t/s | 42.3 t/s |
| Zen 4 build + anvil Q4_K kernel (flag on) | **17.2 to 17.9 t/s** | **54.3 to 55.4 t/s** |
| Speedup vs default native build | **1.6x** | **1.5x** |

### Headline: default native build on this Xeon, everything merged

Native build (`build/`, AMX available), 1.1B Q4_K_M, 5 alternating rounds, medians.
"anvil" includes the AMX-layout decode kernels (idea 29, see "Platforms" below).
Sieve covers Q4_K and Q6_K weights; lm_head stays dense.

| Config | decode 1 thread | decode 4 threads | prompt pp256, 4 threads |
|---|---|---|---|
| stock llama.cpp (flag off) | 10.1 t/s | 33.7 t/s | 466 t/s |
| anvil kernels | 15.5 t/s (1.54x) | 58.6 t/s (1.74x) | 467 to 501 t/s |
| + Sieve density 0.5 | 23.2 t/s (2.30x) | 56.4 t/s (1.67x) | |
| + Sieve density 0.3 | **29.1 t/s (2.89x)** | **75.8 t/s (2.25x)** | 229 t/s |

With Sieve on, prompts run through the dense batched Sieve kernel (each weight read
once per 4 tokens) instead of AMX. That's 229 t/s, down from 89 t/s with
per-token GEMV, but below AMX's ~470. Quality at density < 1 is still unmeasured.

### Sieve end to end on the Zen 4 class build (first version: Q4_K tensors only)

`MODELANVIL_EXPERIMENTAL_KERNELS=1 MODELANVIL_SIEVE_DENSITY=<d>`: each Q4_K matmul
reads only the input quads in the top `d` fraction by magnitude. Sieve needs
AVX-512 F/BW/VL/VNNI at build time; other x86 builds (plain AVX2, AVX-VNNI
laptops) compile it as stubs and fall back to stock ggml. `MODELANVIL_SIEVE_EVAL=1`
sparsifies every token of a batch too, so `llama-perplexity` can measure the
quality cost of a density. 6 alternating
rounds, medians, Zen 4 class build:

| Config | 1 thread | 4 threads |
|---|---|---|
| stock ggml (flag off) | 12.95 t/s | 39.6 t/s |
| anvil Q4_K kernel | 18.8 t/s (1.45x) | 51.3 t/s (1.30x) |
| + Sieve, density 0.5 | 20.8 t/s (1.60x) | 55.3 t/s (1.40x) |
| + Sieve, density 0.3 | **29.0 t/s (2.24x)** | **66.9 t/s (1.69x)** |

Against the default native build on this Xeon (AMX path, 11.2 / 35.8 t/s), density 0.3
gives 2.6x on 1 thread and 1.9x on 4. **Quality at these densities is not
measured yet**: that needs a real model. Prompts (more than one token) always run dense.

Prompt processing is unchanged by the kernel (pp256 at 4 threads: about 300 t/s
with the flag on or off). ggml's AMX path is still best for prompts at about 490 t/s.

Correctness: kernel outputs match a scalar reference to float rounding. End-to-end,
logits with the flag on differ from stock ggml by as much as ggml's own AVX2 and AMX
backends differ from each other (max abs 0.25 vs 0.20 on a 4.8-scale logit range).

### Iteration log

| # | Experiment | Result | Kept? |
|---|---|---|---|
| 1 | Q4_K x Q8_K GEMV, AVX-512 VNNI: VPDPBUSD on raw nibbles, 64-bit activation broadcast, PACKSSDW+VPDPWSSD scaling, VPERMB scale unpack | 1.35x to 2.4x kernel in cache, 1.2x to 1.3x from RAM; decode +31 to 36% | yes |
| 1b | + software prefetch distance 1/2/4/8 super-blocks | within noise (bandwidth-bound) | dist 4 |
| 2 | Q6_K single-row dot, AVX-512BW (2x wider than ggml AVX2) | 0.97x to 1.18x in cache, 1.01x to 1.05x from RAM | no |
| 3 | Sieve v1: column-quad layout, int32 accumulators in L1 | dense 0.81x, 50% density 1.25x, 30% 1.75x | superseded |
| 4 | Sieve v2: tile-major layout, register accumulators | dense 0.93x, 50% 1.00x (skipped lines still fetched by prefetcher) | no |
| 5 | Sieve v3: quad-major layout (whole 4 KB runs skipped) + register accumulators per 128-output tile | dense 0.97x to 1.01x, **70%: 1.28x to 1.35x, 50%: 1.64x to 1.76x, 30%: 2.30x to 2.51x** | yes (quality TBD) |

| 6 | Sieve-K: Sieve on ggml's own Q4_K data (lossless re-layout, keeps 6-bit scales/mins as bytes; 148 vs 144 bytes per 256 weights), tile-major loop | exact vs ggml at density 1, but dense only 0.45x | superseded |
| 7 | Sieve-K, 64-output sub-tiles / L1 partial sums | dense 0.39x to 0.58x: not register pressure, not VPMULLD | no |
| 8 | Sieve-K, block-major / tile-minor loop (stream one block's <=8 quads at a time instead of 64 concurrent streams) | **dense 0.92x to 0.96x, 50%: 1.41x to 1.68x, 30%: 1.53x to 2.26x** | yes |
| 9 | Sieve-K inside llama.cpp (CPU_REPACK extra buffer, per-token threshold by quickselect) | see "Sieve end to end" | yes (quality TBD) |

| 10 | Sieve-Q6K: 6-bit as 4-bit plane + 2-bit plane (VPMULTISHIFTQB expands the high bits), 16-input int8 scales folded with one VPMULLD | exact vs ggml; dense 1.11x to 1.33x faster than ggml's Q6_K, 30%: 1.9x to 3.2x | yes |
| 11 | AMX buffer steps aside for Sieve tensors (native build) | Sieve now works on AMX Xeons | yes |
| 12 | Batched dense Sieve GEMM for prompts (4 tokens per weight read) | pp256 89 -> 229 t/s with Sieve on; exact vs per-token | yes |

Lesson from 4, 7 and 8: skipping only pays when the skipped bytes are whole long
runs **and** the number of concurrent read streams stays small. Otherwise the
hardware prefetcher either fetches the skipped lines anyway or loses track.

Sieve numbers are single-thread GEMV from RAM vs the anvil dense Q4_K kernel
on the same matrix (2048x8192 and 8192x2048).

### Results reported by other threads

From "Make local inference faster" (pip xllamacpp server, synthetic GGUFs, 4 vCPU):
- Idea 26, batching concurrent chats (n_parallel 1 -> 4, cont_batching, kv_unified, 4 chats x 128 tokens, aggregate t/s): SmolLM2-135M Q8_0 120 -> 145 (1.2x); SmolLM2-360M Q8_0 29 -> 61 (2.1x); Llama-1B-shape Q8_0 15 -> 25 (1.7x). Worst-case time to first token for the 4th chat: 3.6 -> 1.4 s, 14.3 -> 3.4 s, 27.8 -> 9.4 s. Kept as an engine option.
- Ideas 23 to 25 (prompt lookup, self-speculative layer skip, lookahead): blocked on real weights (random weights give meaningless acceptance rates).
- Shipped there: PR 199 (benchmark), 200 (all-core threads, decode 37 -> 129 t/s), 201 (keep-alive + prompt cache, TTFT 6.6 -> 0.33 s), 208 (evals load each model once, 2.5x), 209 (GGUF metadata read 1.21 -> 0.025 s).

Ideas 27 to 30 (formats, platforms, auto-tuning) have their own section below.

## Platforms, formats and auto-tuning (ideas 27 to 30)

Same model and method as above (1.1B Q4_K_M, tg64, alternating rounds, medians).

### Idea 29: Intel hybrid, AMX for prompts and anvil kernels for decode

On Intel CPUs with AMX, ggml stores Q4_K/Q6_K weights in AMX tiles. Prompts use AMX
(fast), but single-token decode runs an AVX-512 VNNI kernel on the same tiles, and that
kernel is the bottleneck. `anvil_amx_q4k.c` and `anvil_amx_q6k.c` replace only that
decode kernel, so prompts keep AMX speed. Hooked into `amx/mmq.cpp` behind the same flag.

What changed vs ggml's kernel: activation groups are broadcast once per super-block and
shared by all column tiles (ggml re-permutes them for each tile: 64 VPERMD per tile, all
on one port), Q4_K low/high-nibble partial sums are packed into int16 pairs and scaled
with one VPDPWSSD instead of VPMULLD, and a software prefetch one super-block ahead.

| Kernel, 1 thread from RAM (`bench_amx.c stream`) | ggml | anvil |
|---|---|---|
| Q4_K, 5 shapes | 7.3 to 8.6 GB/s | 12.0 to 16.7 GB/s (**1.6x to 2.0x**) |
| Q6_K, 5 shapes | 5.5 to 7.4 GB/s | 10.3 to 12.4 GB/s (**1.7x to 1.9x**) |

End to end on the native build: decode **33.8 -> 58.2 t/s at 4 threads (1.73x)** and
9.9 -> 17.4 t/s at 1 thread (1.76x). Prompts pp256 stay on AMX (440 to 485 t/s either
way, vs about 292 on the Zen 4 class build). Logits are **bit-identical** to stock ggml
(max abs diff 0.0), because the integer sums and the float order are the same.

### Idea 27: speed-aware quantization mix

Decode speed per quantization, 4 threads, flag off and on, both builds (3 alternating rounds):

| Quant | MB | native | native + anvil | zen4 | zen4 + anvil | best vs stock Q4_K_M |
|---|---|---|---|---|---|---|
| Q4_K_M (default) | 675 | 35.8 | 59.0 | 38.0 | 50.2 | 1.65x |
| Q4_K_S | 643 | 37.8 | 60.4 | 36.9 | 53.1 | 1.69x |
| **Q4_K + Q6_K output ("speed mix")** | 638 | 37.6 | **64.5** | 38.8 | 56.6 | **1.80x** |
| Q4_K pure (lm_head Q4_K too) | 621 | 38.4 | 66.2 | 40.2 | 58.8 | 1.85x |
| IQ4_XS | 614 | 33.0 | 34.4 | 20.9 | 20.8 | 0.96x |
| Q4_0 | 638 | 58.3 | 65.4 | 32.2 | 33.1 | 1.82x |
| Q3_K_M | 549 | 34.3 | 35.9 | 28.1 | 32.1 | 1.00x |
| Q5_K_M | 787 | 24.2 | 27.3 | 22.7 | 22.4 | 0.76x |
| Q8_0 | 1173 | 36.6 | 36.2 | 22.6 | 22.4 | 1.02x |

Lesson: **smaller is not faster.** IQ4_XS and Q3_K_M are smaller than Q4_K_M but decode
no faster, because their kernels are compute-bound. The fastest mix uses only types with
fast kernels: Q4_K everywhere, Q6_K for the output layer:

```bash
llama-quantize --pure --output-tensor-type q6_K model-f16.gguf model-speed.gguf Q4_K_M
```

That's 9% faster than Q4_K_M with the kernels on and 5% smaller. It drops the Q6_K that
Q4_K_M keeps for half of `ffn_down` and `attn_v`, so expect a quality cost close to
Q4_K_S. **Quality is not measured yet** (needs a real model). Q4_0 is also fast on AMX
machines, but it's the least accurate 4-bit format.

### Idea 28: ARM NEON kernels (Apple Silicon, ARM servers)

`anvil_q4k_neon.c` has NEON dotprod GEMVs for both layouts ggml uses on ARM: 8x8
interleave on CPUs with i8mm (Apple M2 and later, Graviton 3/4, Neoverse N2) and 8x4 on
dotprod-only CPUs (Apple M1). They accumulate in integers across the super-block and
convert to float once (ggml converts each sub-block). Correct vs the scalar reference
under qemu and on real hardware.

Real-hardware runs go through GitHub's ARM runners (`.github/workflows/fast-inference-arm.yml`,
script `scripts/ci_arm_bench.sh`, also runnable by hand on any ARM Mac or Linux box):
`ubuntu-24.04-arm` is Neoverse N2 and `macos-15`/`macos-26` are Apple M1 class (3 cores, virtual).

Kernel vs ggml's own NEON kernel on the same data (single thread):

| Runner | ggml layout | anvil 8x8 A, in cache | from RAM | anvil 8x4, in cache |
|---|---|---|---|---|
| Neoverse N2 (`ubuntu-24.04-arm`, i8mm) | 8x8 | **1.07x** (14.1 -> 15.1 GB/s) | **1.06x to 1.13x** | 0.89x |
| Apple M1 (`macos-15`, no i8mm) | 8x4 | 1.11x to 1.14x | noisy (0.8x to 1.35x) | 1.03x to 1.07x |

End to end (llama-bench tg64, flag off vs on, 5 alternating rounds):

| Runner | 1 thread | all cores |
|---|---|---|
| Neoverse N2, 4 cores, run 1 | 17.41 -> 18.15 t/s (1.04x) | 56.85 -> 60.40 t/s (1.06x) |
| Neoverse N2, 4 cores, run 2 (other host) | 14.76 -> 14.76 t/s (1.00x) | 52.60 -> 53.00 t/s (1.01x) |
| Apple M1 (virtual), 3 cores, run 1 | 36.6 -> 36.8 t/s (1.00x) | 56.5 -> 54.7 t/s (0.97x, within noise) |
| Apple M1 (virtual), 3 cores, run 2 | 40.1 -> 43.0 t/s (1.07x, noisy) | 82.4 -> 82.9 t/s (1.01x) |

Honest summary: **0 to 6% on ARM servers and nothing reliable on M1.** ggml's ARM
kernels are already close to what the memory system gives a core, so this idea doesn't
get anywhere near 3x on ARM. The kernels stay behind the flag and the auto-tuner only
turns them on where they measure faster. Two findings matter more than the kernels:
- On Neoverse N2, ggml's **8x4** GEMV (16.7 GB/s) beats its own 8x8 GEMV (14.1 GB/s), but
  ggml picks 8x8 whenever the CPU has i8mm (for faster prompt GEMMs). Decode-heavy use
  on i8mm CPUs could gain about 18% from the 8x4 layout.
- Software prefetch with a streaming hint halves bandwidth on N2 (0.5x to 0.6x), so it's off on ARM.
- Logits with the flag on differ from stock by 0.22 (N2) and 0.27 (M1) on a 4.8 range,
  the same size as the x86 kernels. On random weights the top token flips on 6% (N2)
  and 19% (M1) of steps because the test model's logits are nearly tied.
- The auto-tuner picked anvil on N2 (61.1 vs 57.4 and 54.0 vs 52.8 t/s) and **stock ggml on M1** both times, which is right.

Not covered yet: M2 and later (i8mm, so the 8x8 path) and M4/M5 SME. GitHub's macOS
runners are all M1 class. Nir's Mac would answer that, with permission.

### Idea 30: first-run auto-tuner

`scripts/autotune.py MODEL.gguf` searches builds (native/zen4), kernels (stock/anvil),
NEON variant and thread counts (1, performance cores, physical cores, all), and with
`--sieve 0.5,0.3` also Sieve densities. Successive halving: a short tg16 run for every
candidate, then alternating tg64 rounds for the top 3 plus the best stock config. An
experimental config only wins if its logits match stock ggml on the same build
(`logits_check` next to `llama-bench`: max abs diff <= 0.5 and the same top token on
>= 90% of 32 decode steps). The choice is cached per CPU + model + binaries in
`~/.cache/modelanvil/kernel-tune.json`, so later starts are instant.

On this Xeon with the speed mix: 16 candidates in 69 s, picked native build + anvil
kernels, 4 threads, 61.6 t/s (1.62x the best stock config). Sieve 0.3 measured faster
(77 t/s) but was **rejected** by the logits gate (on random weights Sieve changes the top
token at every step), which is the intended behaviour until quality is measured on a
real model.

### Platforms iteration log

| # | Experiment | Result | Kept? |
|---|---|---|---|
| P1 | AMX-layout Q4_K decode kernel: shared broadcasts, int16 pair scaling | 1.23x to 1.39x from RAM | superseded by P2 |
| P2 | + software prefetch 1/2/4 super-blocks ahead | dist 1: **1.6x to 2.0x**; dist 2 and 4 worse | yes, dist 1 |
| P3 | AMX-layout Q6_K decode kernel, same tricks | **1.7x to 1.9x** from RAM; decode 1.73x end to end with P2 | yes |
| P4 | Quant sweep, 9 mixes x 2 builds x flag | Q4_K + Q6_K output fastest; smaller formats slower | yes, recipe |
| P5 | NEON 8x8 A (integer accumulation), 8x8 B (TBL scale expansion), 8x4, prefetch dist 2 | first N2 run: A 0.93x to 1.03x in cache, B and 8x4 slower; **from RAM 0.5x to 0.6x** (the streaming prefetch hint hurt) | no |
| P6 | NEON, prefetch off, error metric relative to max output | N2: 8x8 A 1.07x in cache, 1.06x to 1.13x from RAM, decode +4 to 6%; M1: no end-to-end gain | A yes (default), B no |
| P8 | NEON 8x4 with 8 accumulator chains instead of 4 | no change (N2 still 0.85x of ggml's 8x4, M1 0.97x to 1.04x): the gap isn't SDOT latency | kept, neutral |
| P7 | Auto-tuner with logits gate | 36 to 69 s per machine, picks verified configs only | yes |

## The 30-idea board

Status: done, wip, todo. Owner groups are listed under "Parallel plan".

**A. x86 kernels**
1. Q4_K AVX-512 VNNI GEMV (done)
2. Q6_K 8-row repacked AVX-512 GEMV (the other 25% of a Q4_K_M model, plus lm_head)
3. Q8_0 multi-row VNNI GEMV (unsigned-offset trick, shared activation sums)
4. Q4_0 / IQ4_NL AVX-512 GEMV (replaces ggml's AVX2 LUT path)
5. Q5_K / Q5_0 AVX-512 GEMV
6. AVX-VNNI (256-bit) variants for Intel Core 12th gen+ laptops without AVX-512
7. Quantize each activation once per layer and reuse it for Q/K/V and gate/up
8. Fused FFN: gate+up in one pass, SiLU*mul fused, result kept in L1
9. Fused QKV projection

**B. Memory system and attention**
10. Transparent huge pages for weight buffers (fewer TLB misses while streaming)
11. Prefetch distance auto-tuned per CPU
12. Core-aware thread split (P-cores vs E-cores, SMT siblings) and pinning
13. Non-temporal loads so weights don't evict activations and KV from cache
14. Quantized KV cache (q8/q4) with a matching attention kernel
15. Flash-decoding attention on CPU (split KV across threads) for long contexts
16. Keep small models fully cache-resident when they fit in L3

**C. Sparsity: Sieve (skip weights for near-zero inputs)**
17. Sieve for the FFN down projection (SwiGLU output is the sparsest input)
18. Sieve for gate/up/QKV (normed hidden state inputs)
19. Cheap predictor: 2-bit plane of W_gate ranks neurons and skips whole neurons across gate/up/down
20. Per-layer thresholds calibrated on real text to a target density
21. lm_head shortcut: Sieve plus top-k candidate rescoring for greedy and top-k sampling

**D. Multi-token decoding (several tokens per weight read)**
22. Small-batch (2 to 8) GEMM kernel that reads weights once, so a batch costs about as much as 1 token
23. Prompt-lookup / n-gram drafting from the context (free drafts)
24. Self-speculative drafting: same model with layers skipped
25. Lookahead (Jacobi) decoding
26. Batch concurrent chats through one weight pass

**E. Formats, platforms, auto-tuning**
27. Speed-aware quant mix (per-tensor bit allocation, IQ4_XS) as a user choice (done: Q4_K + Q6_K output recipe, quality TBD)
28. ARM NEON dotprod/i8mm ports for Apple Silicon and Snapdragon
29. Intel hybrid: AMX for prompt processing, anvil kernels for decode (done: 1.73x decode, bit-identical)
30. First-run auto-tuner: picks kernels, threads and Sieve density per machine and caches the choice (done: scripts/autotune.py)

### Parallel plan

- A (2 to 9) and C (17 to 21): the kernels thread, since they share the layout and kernel code.
- B (10 to 16): memory and attention.
- D: 22 is a kernel; 23 to 26 go to the "Make local inference faster" thread, which owns speculative decoding.
- E (27 to 30): formats, ARM ports (benchmarked on a real Mac) and the auto-tuner.

Every group reports into the iteration log above with the same `ab.sh` method.

## Board 2: ideas 31 to 60

Round two, aimed at the models ModelAnvil actually trains (small models, 100M to 1.5B, hidden 576 to 2048, vocab 49k to 150k) and at the fact that ModelAnvil controls training, not only inference. Same rules: fixed benchmark, alternating A/B medians, everything behind `MODELANVIL_EXPERIMENTAL_KERNELS`, keep only what wins.

**F. Small-model decode (kernels thread)**
31. Small-model profile: where a 135M/360M decode step really goes (matmul vs graph dispatch vs barriers vs lm_head vs sampling)
32. K-quants for 576/896-wide models: pad K to 256 at repack so Q4_K/Q6_K (and their fast kernels) apply instead of Q5_0/Q8_0 fallbacks
33. lm_head for big vocab, small hidden (often 30 to 50% of a 135M step): 8-row int8 lm_head kernel, threads split by vocab
34. Fused RMSNorm + quantize-to-Q8 of the activation (one pass instead of three)
35. Cheaper thread barriers for tiny ops (spin with pause, fewer syncs per layer)
36. Whole-layer fusion for cache-resident models: one parallel region per layer instead of ~15 ops

**G. Training-aware speed (ModelAnvil trains the model, so it can train it to be fast)**
37. ReLU / ReLU² FFN fine-tune so FFN activations are truly sparse and Sieve becomes nearly lossless
38. Activation-sparsity regularizer as a training recipe option
39. 2:4 structured weight sparsity with an AVX-512 VPEXPAND kernel (half the weight bytes)
40. Quantization-aware training so Q4_0 (fastest format) loses nothing
41. Ternary (1.58-bit) SLM export with an AVX-512 ternary kernel
42. Distill a tiny draft model during training and ship it with the model for speculative decoding

**H. Decode loop and system**
43. Fused softmax + top-k/top-p sampling with AVX-512 over 49k to 150k vocab
44. Weight file laid out in execution order + madvise sequential/willneed for cold start
45. Time to first token: mmap prefault and repack cost on load (repack is done once per load)
46. Prefix cache shared across chats (prefix trie of KV)
47. Server/streaming overhead per token (tokenizer, detokenize, HTTP chunking)
48. Repacked-weight cache on disk so the second load skips repacking

**I. Algorithmic decoding**
49. Early exit: stop at layer L when a cheap head is confident
50. Medusa-style extra heads trained in ModelAnvil
51. Vocabulary pruning for domain SLMs (lm_head over the tokens the domain uses, fallback on miss)
52. Adaptive Sieve density per token (dense when the model is unsure)
53. Attention sinks + sliding window KV for long chats at constant speed
54. KV cache eviction by attention score (H2O style)

**J. Hardware reach**
55. Zen 4 tuning: 256-bit vs 512-bit variants (Zen 4 double-pumps zmm)
56. Apple Accelerate/AMX BLAS for prompts on Mac
57. SME (Apple M4/M5) kernels
58. Hybrid iGPU (Vulkan) prompts + CPU decode
59. WebAssembly SIMD build for in-browser demos
60. Thread count and SMT policy per CPU family

### Board 2 parallel plan

- F (31 to 36): kernels thread.
- G (37 to 42): needs training runs; a thread with the SLM training context.
- H (43 to 48): runtime/system thread.
- I (49 to 54): the "Make local inference faster" thread (owns decoding strategies).
- J (55 to 60): platforms thread.

## Group H results: decode loop and system (ideas 43 to 48)

Same Xeon (4 vCPU). llama.cpp-side changes are in `llama.cpp-anvil.patch` and only act with
`MODELANVIL_EXPERIMENTAL_KERNELS=1`; each also has its own off switch for A/B (`MODELANVIL_FUSED_SAMPLING=0`,
`MODELANVIL_PARALLEL_REPACK=0`). App-side numbers come from the fixed benchmark (`scripts/inference_bench`,
model `smol-q8` = SmolLM2-135M shapes) or from focused alternating A/B scripts, as noted.

```bash
L=/tmp/k/llama.cpp; cd experiments/fast-inference/sampling   # after scripts/setup.sh
g++ -O3 -march=native -I$L/include -I$L/ggml/include bench_sampling.cpp anvil_topk.cpp -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o /tmp/bench_sampling && /tmp/bench_sampling 151936 0
g++ -O3 -march=native -I$L/include -I$L/common -I$L/ggml/include -I$L/vendor decode_loop.cpp -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o /tmp/decode_loop
MODELANVIL_EXPERIMENTAL_KERNELS=1 /tmp/decode_loop /tmp/k/models/smol135-Q8_0.gguf 4 0 8 128     # make_model.py smol135 / qwen05b151k
g++ -O2 -I$L/include -I$L/ggml/include load_bench.cpp -L$L/build-zen4/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build-zen4/bin -o /tmp/load_bench
MODELANVIL_EXPERIMENTAL_KERNELS=1 MODELANVIL_PARALLEL_REPACK=1 /tmp/load_bench /tmp/k/models/llama1b-Q4_K_M.gguf 4 warm auto 5
python -m scripts.inference_bench.run warm-cache-threads warm-cache-threads-ramcache   # from the repo root
```

| Idea | Result | Verdict |
|---|---|---|
| 43 fused top-k sampling | Sampler CPU per token 4 to 7x lower; end to end decode +2 to 5% (135M), +1 to 2% (0.5B, 151k vocab). Same tokens in every step checked | Keep (flagged) |
| 44 execution-order layout + madvise | Already done upstream: GGUF tensors are in execution order and the loader uses sequential + willneed + populate. Cold load runs at disk speed | Nothing to add |
| 45 load cost (repack, prefault) | Repack was 72% of a warm 1B load. Parallel repack + 2 MB pages: warm load 358 to 139 ms, cold 535 to 317 ms; logits byte-identical | Keep (flagged) |
| 46 prefix cache across chats | RAM cache of saved chat states: switching between two chats, time to first token 0.73 to 0.43 s; other workloads unchanged; +130 MB RSS | Keep (flagged, app) |
| 47 per-token server/streaming overhead | App read the token stream one byte at a time (~400 us of Python per token): +15% decode when fixed. Job callers ran a lease heartbeat per streamed line: throttled, 2x decode with a 10 ms heartbeat | Ship (lossless fixes) |
| 48 repacked-weight disk cache | Not built: a copying cache can't beat parallel repack (reading the file into RAM alone is 228 ms vs 139 ms), and a zero-copy one would save at most ~125 ms per load, once per keep-alive window | Drop for now |

### 43: fused top-k sampling

For every generated token llama.cpp's CPU sampler writes all `n_vocab` candidates as 12-byte structs and
partially sorts them for top-k (default 40), even for greedy decoding, whose chain still runs top-k first.
`sampling/anvil_topk.cpp` does one streaming pass over the raw logits: an AVX-512 compare of 64 logits at a
time against the current k-th best, with the rare hits going into a 40-entry min-heap. The output is the same
sorted top-k array, so the rest of the chain (top-p, min-p, temperature, dist/greedy) runs unchanged on it.
It is used only when every sampler before top-k is a no-op (default penalties, DRY off, top-n-sigma off, no
logit bias, no grammar, no reasoning budget, `n_probs` 0). Exact float ties at the k-th place may keep a
different equal-logit token than `std::partial_sort`, which leaves ties unordered anyway.

Microbenchmark (`sampling/bench_sampling.cpp`, Gaussian logits with a peaked head, 2,000 steps, same seed):

| Vocab | Temp | llama.cpp | Fused | Speedup | Token mismatches |
|---|---|---|---|---|---|
| 32,000 | 0 | 44 us | 12 us | 3.9x | 0 |
| 49,152 | 0 | 93 us | 18 us | 5.3x | 0 |
| 49,152 | 0.8 | 62 us | 13 us | 4.8x | 0 |
| 151,936 | 0 | 225 us | 31 us | 7.4x | 0 |
| 151,936 | 0.8 | 196 us | 28 us | 7.1x | 0 |

End to end (`sampling/decode_loop.cpp`: the common sampler + decode, as llama-server runs it; 8 alternating
rounds of 128 tokens, 4 threads, Q8_0):

| Model | Temp | Off | On | Speedup | Identical outputs |
|---|---|---|---|---|---|
| SmolLM2-135M shapes (49k vocab) | 0 | 250.8 t/s | 263.2 t/s | 1.05x | 8/8 |
| SmolLM2-135M shapes | 0.8 | 268.6 t/s | 275.2 t/s | 1.03x | 8/8 |
| Qwen2.5-0.5B shapes (151k vocab) | 0 | 73.8 t/s | 75.5 t/s | 1.02x | 8/8 |
| Qwen2.5-0.5B shapes | 0.8 | 71.4 t/s | 71.9 t/s | 1.01x | 8/8 |

Small but free. The 0.5B model's lm_head matmul (151k x 896) dwarfs sampling, so the gain there is small.

### 45: load cost

`sampling/load_bench.cpp` times load, context creation and the first 16+1 tokens, cold (file evicted with
`posix_fadvise(DONTNEED)`) or warm, and prints a fingerprint of the first logits. Llama-3.2-1B shapes, Q4_K_M:

| Build | Load path | Warm load | Cold load | Note |
|---|---|---|---|---|
| Zen 4 class AVX-512 (CPU_REPACK) | stock | 358 ms | 535 ms | repack 8x8 at load |
| Zen 4 class AVX-512 | no repack at all | 12 ms | - | upper bound for any repack cache (slower decode) |
| Zen 4 class AVX-512 | parallel repack, 1 thread per row band | 171 ms | - | tensors over 4 MB only |
| Zen 4 class AVX-512 | parallel repack, tensors over 512 KB, 2 MB pages | **139 ms** | **317 ms** | logits fingerprint identical |
| Native (AMX) | stock | 102 ms | 297 ms | AMX conversion is already parallel (OpenMP) |

Repacking interleaves groups of 8 or 16 rows, and the repacked bytes of rows [r0, r1) sit at the same offset as
the source rows, so a tensor splits into independent 64-row bands, one per thread, with a byte-identical result.
2 MB pages (`MADV_HUGEPAGE` on the repack buffer) cut page faults from 139k to 26k. Whole cold start (load +
context + first token): 476 to 262 ms warm, 660 to 440 ms cold. This helps AVX2 and AVX-512 machines without AMX
(most desktops and laptops, AMD). `mmap` stays the best load mode; reading into RAM (`none`) is slower everywhere.

### 46: prefix cache across chats (app)

New benchmark workload `switch_chats`: two chats with the same system prompt, alternating turns (A1 B1 A2 B2
A3 B3), as when a person switches conversations on a warm model. With one slot and the prompt cache, switching
keeps only the shared system prompt; each return re-reads that chat's history. llama.cpp's RAM cache of saved
prompt states (`cache_ram_mib`) restores the chat instead. New engine knob `cache_ram_mib` (default 0) and
experiment `warm-cache-threads-ramcache` (256 MiB). The warm chat model uses it only with
`MODELANVIL_EXPERIMENTAL_KERNELS=1` (`inference.warm_chat_tuning`). The warm model is per tenant and project.

| Run | switch_chats wall TTFT | chat TTFT | Decode | Peak RSS |
|---|---|---|---|---|
| warm-cache-threads (recorded) | 0.728 s | unchanged | 88.8 t/s | 327 MB |
| warm-cache-threads-ramcache (recorded) | **0.429 s** | unchanged | 85.2 t/s | 457 MB |
| two more unrecorded pairs | 0.68 / 0.66 s vs 0.43 / 0.42 s | | | |

Fidelity: outputs match for the first four turns and differ in the last two. The cause is the same one the
shipped single-chat prompt cache already has: KV computed while decoding (one token at a time) differs slightly
from KV computed by a batch prefill of the same text. Measured with `n_probs` on this random-weight model: the
plain prompt cache drifts 0.10 nats against a fresh prefill on turns 2 to 4 of `chat`; restored chat states drift
0.11 to 0.15 nats; turns that only reuse the prefilled system prompt drift 0. Random weights make near-tied logits,
so real models should flip far less often; check on a real model before turning it on by default.

### 47: per-token server and streaming overhead (app, ships without a flag)

- `GGUFSession.generate` read the SSE stream with `iter_lines(chunk_size=1)`: one Python iteration per byte,
  about 400 us of CPU per token on a core the decode threads use. `chunk_size=None` reads each HTTP chunk as it
  arrives (one event per token), still with no added latency. Focused A/B (5 alternating rounds, 256 tokens):
  client CPU 398 to 421 -> 96 to 113 us/token; decode seen by the app 105.4 / 113.8 -> 129.5 / 133.0 t/s,
  against the engine's own 130 to 144 t/s. The full benchmark is noisier on this VM: +3 to 9% decode.
- `inference.generate` now asks the caller's `cancelled()` at most every 0.2 s (`throttled_cancel`). Recipe jobs
  and single-prompt evaluation pass a lease heartbeat there (a database transaction, or an HTTP round trip for a
  remote worker), and it ran once per streamed line: 521 heartbeats per 256-token reply, now 11 to 14. With a
  simulated 10 ms heartbeat, decode goes 48.5 -> 95.8 t/s; with 1 ms, 108 -> 115 t/s. Cancellation is seen within
  0.2 s; errors raised by the callback (recipe row deadline) still propagate.
