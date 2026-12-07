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
- G (37 to 42): needs training runs; a thread with the SLM training context. Done: see "Training-aware speed" below.
- H (43 to 48): runtime/system thread.
- I (49 to 54): the "Make local inference faster" thread (owns decoding strategies).
- J (55 to 60): platforms thread.

## Training-aware speed (ideas 37 to 42)

ModelAnvil trains the models it serves, so it can train them to be fast. Every idea here
needs a quality number, not just a speed number, and Hugging Face is blocked in the cloud
sandbox. So this group trains its own small model end to end and measures quality in
llama.cpp, while speed is measured on the usual random-weight models with real shapes.

### Method

- **Model**: 7.2M-parameter llama (`training/slm.py`): hidden 256, 6 layers, 4 heads, gated
  FFN 768, tied embeddings, context 256, 8k byte-level BPE trained on WikiText-2
  (`training/prep_data.py`; the dataset comes from the PyTorch examples repo on GitHub).
  The model is written to match llama.cpp's llama graph exactly (RMSNorm, RoPE on adjacent
  pairs, so no weight permutation), and `training/export_gguf.py` writes the GGUF directly.
  Check: llama.cpp perplexity 244.9 vs PyTorch 244.5 on the same model.
- **Base**: 1500 steps x 8k tokens on CPU (~33 min), validation perplexity 38.1.
- **Every variant** fine-tunes the base for the same 500 steps (lr 1e-3), next to a
  **SiLU control** that gets the same 500 steps with nothing changed. Ternary got 1000 steps.
- **Quality** = llama.cpp perplexity on the first 300k characters of WikiText-2 test
  (`training/ppl.sh`, ctx 256, ~290 chunks, +/- ~0.6). Linear weights in the named type
  (`--pure`), the tied embedding stays Q8_0 for every variant.
- **Speed** = llama-bench tg64 on the native build, alternating rounds, medians, 1B
  (Llama-3.2-1B shapes) or 0.5B (896 hidden) random-weight models, as in the rest of this file.

Caveat: a 7M model on WikiText-2 is far from a real 135M to 1.5B SLM. These numbers show
direction and order of magnitude; each idea should be rechecked on a real model before it
becomes a default.

### Quality table (test perplexity, lower is better)

| Variant | F32 | Quantized | Notes |
|---|---|---|---|
| SiLU control | 36.60 | Q8_0 36.60, Q4_K 36.83, Q4_0 36.97, TQ2_0 422 | plain rounding |
| ReLU fine-tune (37) | 36.71 | Q4_K 36.94; + zero-skip in ffn_down 36.95 | 71% of FFN activations exactly 0 |
| ReLU² fine-tune (37) | 37.05 | Q4_K 37.23 | 62% zeros, quad density 0.82: worse than ReLU on both |
| ReLU + L1 1.0 (38) | 36.91 | Q4_K 37.14; + zero-skip 37.14 | 84% zeros, quad density 0.46 |
| ReLU + L1 4.0 (38) | 37.05 | Q4_K 37.41; + zero-skip 37.41 | 91% zeros, quad density 0.27 |
| 2:4 sparse fine-tune (39) | 36.73 | Q8_0 36.74 | right after pruning: +25%, recovered by the fine-tune |
| Q4_0 QAT (40) | 36.71 | **Q4_0 36.72** | Q4_0 loss +1.0% -> +0.3% vs control F32 |
| Ternary QAT (41) | 37.49 | **TQ2_0 37.49** (anvil kernel 37.50) | +2.4% vs control F32, vs 422 for plain rounding |
| SiLU control + Sieve 0.7 on ffn_down | | Q4_K 37.34 | lossy: +1.4% for the same skip |

### Idea 37: ReLU fine-tune, so Sieve skips exact zeros (lossless)

Replacing SiLU with ReLU in the FFN gate and fine-tuning costs +0.3% perplexity (36.71 vs
36.60) and makes 71% of FFN hidden activations exactly zero. The patch teaches llama.cpp's
llama graph to read `llama.hidden_activation` (`relu`, `relu2`), so these models run as is.
This key changes the model's math, not speed, so it is not behind the flag: stock SwiGLU
models are untouched.

Sieve already skips input quads whose 4 values are all zero, and density 1.0 skips only
those. New `MODELANVIL_SIEVE_ONLY=ffn_down` limits Sieve to the FFN down projection (the
only matmul whose input is sparse), so everything else keeps the anvil kernels.
Result: lossless (Q4_K 36.94 dense vs 36.95 with zero-skip, i.e. Sieve's 8-bit activation
rounding). The same skip on the SiLU model at density 0.7 costs +1.4%.

The catch is granularity. With 29% of neurons active, 72% of 4-neuron quads still have a
non-zero, so Sieve reads 72% of ffn_down. Sorting FFN neurons by firing rate (lossless,
`training/sparsity.py --permute`, checked 36.95) only brings that to 69%. Speed on the 1B
model as a function of ffn_down quad density:

| ffn_down density | 1 thread | 4 threads |
|---|---|---|
| stock | 9.7 t/s | 31.2 t/s |
| anvil kernels (dense) | 15.6 | 50.1 |
| 1.0 (Sieve path, nothing skipped) | 15.0 (0.96x anvil) | 45.7 (0.91x) |
| 0.5 | 18.5 (1.18x) | 49.9 (1.00x) |
| 0.3 | 20.1 (1.29x) | 56.0 (1.12x) |
| 0.15 | **21.6 (1.38x)** | **59.4 (1.19x)** |

So ReLU alone (density ~0.7) is a wash; it pays off only if training pushes quad density
to 0.3 or below. That is idea 38.

### Idea 38: activation-sparsity regularizer

`slm.py --l1 C` adds `C * mean|h|` over the FFN hidden states to the loss (ReLU gate,
same 500 steps from the base). Quad density is what Sieve has to read in ffn_down.

| Run | test ppl F32 (vs control 36.60) | FFN zeros | quad density | 1B decode with zero-skip vs anvil |
|---|---|---|---|---|
| ReLU, no L1 | 36.71 (+0.3%) | 71% | 0.72 | about 1.0x (a wash) |
| ReLU, L1 1.0 | 36.91 (+0.8%) | 84% | 0.46 | 1.18x at 1 thread, 1.03x at 4 |
| ReLU, L1 4.0 | 37.05 (+1.2%) | 91% | 0.27 | 1.11x to 1.29x at 1 thread, 1.12x at 4 |

In llama.cpp the skip stays lossless at every strength (37.14 vs 37.14, 37.41 vs 37.41,
Q4_K). Speed rows are the 1B random-weight model with `MODELANVIL_SIEVE_ONLY=ffn_down` at
that density (7 alternating rounds; the 1-thread range spans two sessions).

Verdict: it works and is lossless at inference, but the win is modest because ffn_down is
only ~26% of a 1B model's weight bytes and Sieve's 4-input quads need all 4 neurons quiet.
The bigger prize is the FFN up/gate side: with a ReLU gate, a neuron whose gate is
negative needs no `up` row at all (output sparsity), which would skip another ~26% of the
bytes at 91% zeros. That needs a gate-then-masked-up fused op (not built here). Kept as a
recipe option to expose once real-model quality is checked.

### Idea 39: 2:4 structured sparsity with VPEXPANDB

`kernels/bench_24.c`: every 4 inputs keep 2 weights; storage per 64 inputs is the 32 kept
values plus a 64-bit position mask, and decode expands them back with one
`vpexpandb` (AVX-512 VBMI2) before the usual VNNI dot product. Same kernel structure for
all four formats (4 independent accumulators, fp32 scale per 32), streaming from RAM,
8192x2048, 9 alternating rounds:

| Format | bytes / 64 weights | 1 thread | 4 threads |
|---|---|---|---|
| dense int8 | 72 | 1.48 ms | 0.64 ms |
| 2:4 int8 | 48 | 1.10 ms (**1.35x**) | 0.47 ms (**1.36x**) |
| dense int4 | 40 | 0.86 ms | 0.40 ms |
| 2:4 int4 | 32 | 1.03 ms (0.84x) | 0.41 ms (0.99x) |

Quality: magnitude pruning to 2:4 costs +25% perplexity, a 500-step fine-tune with the mask
fixed brings it back to 36.73 (+0.4% vs control). But 2:4 int8 is still slower than dense
4-bit, and 2:4 int4 is bound by `vpexpandb` throughput (port 5), so it does not beat dense
int4. Q4_0 with QAT (idea 40) is faster and loses less. **Not kept** (no llama.cpp type).

### Idea 40: quantization-aware training for Q4_0

`slm.py --qat q4_0` fake-quantizes every linear weight to exactly ggml's Q4_0 grid
(`quantize_row_q4_0_ref`, fp16 scale, straight-through gradient), and `export_gguf.py`
writes F32 values already on that grid, so `llama-quantize Q4_0` reproduces them.

- Quality: Q4_0 36.97 -> **36.72** (control F32 36.60): quantization loss +1.0% -> +0.3%,
  better than plain Q4_K (36.83).
- Speed: why Q4_0 matters for ModelAnvil's model sizes. On 896-wide (0.5B) shapes, Q4_K_M
  falls back to slower types for most tensors, and Q4_0 decodes much faster:

| 0.5B (896 hidden), tg64 | 1 thread | 4 threads |
|---|---|---|
| Q4_K_M stock | 18.5 t/s | 58.0 t/s |
| Q4_K_M anvil | 19.4 | 56.8 |
| Q4_0 stock | **50.5 (2.72x)** | **165.9 (2.86x)** |
| Q4_0 anvil | 52.1 | 150.8 |

On the 1B (2048 hidden) shape Q4_0 is 1.6x faster than Q4_K_M stock and 1.2x faster than
Q4_K_M with the anvil kernels (21.96 vs 18.31 t/s at 1 thread). **Recommended**: a "train
for speed" option that runs the last stretch of fine-tuning with Q4_0 QAT and exports Q4_0.

### Idea 41: ternary (1.58-bit) export + AVX-512 TQ2_0 kernel

`slm.py --qat ternary`: BitNet b1.58 style weights `{-1, 0, 1} * mean|W|` per tensor
(straight-through), exported on that grid, so llama.cpp's TQ2_0 (2.06 bits per weight)
stores them exactly. Plain rounding of the control to TQ2_0 gives perplexity 422; 1000
QAT steps give **37.49** (+2.4% vs control F32, +1.4% vs control Q4_0, same as the base).

Speed: ggml's TQ2_0 dot product goes one row at a time and re-reads the 8-bit activations
(4x the weight bytes) for every row, so stock TQ2_0 is no faster than Q4_0 at half the
bytes. `kernels/anvil_tq2.c` interleaves 8 rows block-major (lossless, same size) and shares
activations, pre-shuffled once per token into the weights' bit-plane order, across the 8
rows. Activation prep is split across threads with one barrier. In llama.cpp behind the
flag (TQ2_0 tensors with rows % 8 == 0 and K % 256 == 0). Perplexity 37.50 vs 37.49 stock.

| 1B, tg | 1 thread | 4 threads |
|---|---|---|
| Q4_0 stock | 17.3 t/s | 54.3 to 60.5 t/s |
| TQ2_0 stock | 17.9 to 19.4 | 56.5 to 61.2 |
| TQ2_0 anvil | **23.4 to 23.6 (1.22x to 1.30x vs TQ2_0 stock)** | 56.9 (1.01x) |

Microbenchmark (`kernels/bench_tq2.c`, 8192x2048 from RAM): 1.36x on 1 thread, 1.39x on 4.
At 4 threads end to end every format lands at 54 to 61 t/s whatever its size (640 MB Q4_0,
340 MB TQ2_0), so something other than weight reads sets the floor there; that's for the
small-model profile (idea 31) and barriers (idea 35). Kept behind the flag.

### Idea 42: distill a draft model for speculative decoding

Draft: 2 layers, hidden 128 (1.4M parameters, mostly embeddings), same tokenizer.
Trained 1000 steps from scratch on data alone (perplexity 55.2), or with logit distillation
from the target (`--kd`, alpha 0.9; perplexity 47.7). Greedy acceptance with
`llama-speculative` over 12 WikiText-2 test prompts x 96 tokens (`training/spec_accept.sh`),
target = the 7M base:

| Draft length | data-only draft: tokens per target check | distilled draft |
|---|---|---|
| 3 | 2.49 (accept 50%) | **2.72** (57%) |
| 4 | 2.63 (41%) | **2.96** (49%) |
| 8 | 3.03 (25%) | **3.65** (33%) |

Distillation is worth +9% to +20% tokens per check for free at training time.

But speculation only pays if checking k tokens costs about one decode step. On this CPU
it doesn't: 1B Q4_K_M, 4 threads, a decode step is 15.7 ms with the anvil kernels, while a
5-token batch costs 43 ms (2.7x; stock 49 ms vs 28 ms). Small batches go through the prompt
path (AMX or ggml GEMM), which is tuned for big batches. Cost model with a 135M-shaped draft
(smol135v32 Q8_0, 3.5 ms per token at 4 threads):

| | draft 4, verify cost today (2.7x) | draft 4, verify at 1.3x a decode step |
|---|---|---|
| data-only draft | 0.72x | 1.20x |
| distilled draft | 0.81x | **1.35x** |

**Next step (for the kernels thread)**: a 2 to 8 column GEMV that reads each weight once
for a handful of tokens (extend the anvil decode kernels to several activation columns).
That is the enabler for drafts, prompt lookup and lookahead (ideas 23 to 25, 50).

### Iteration log (ideas 37 to 42)

| # | Experiment | Result | Kept? |
|---|---|---|---|
| G1 | Tiny trainable SLM + exact GGUF export | llama.cpp ppl matches PyTorch (244.9 vs 244.5) | tool |
| G2 | ReLU fine-tune + `llama.hidden_activation` | +0.3% ppl, 71% exact zeros | yes (model key) |
| G3 | Sieve zero-skip on ffn_down (`MODELANVIL_SIEVE_ONLY`) | lossless; quad density 0.72 -> no speedup yet | yes (flag) |
| G4 | Sort FFN neurons by firing rate | lossless, quad density 0.72 -> 0.69 | small |
| G5 | L1 activation regularizer | C=4: 91% zeros, quad density 0.27, +1.2% ppl, lossless skip 1.11x to 1.29x (1 thread), 1.12x (4) | yes (recipe option) |
| G6 | ReLU² instead of ReLU | +1.2% ppl, fewer zeros (62%) | no |
| G7 | 2:4 int8 / int4 with vpexpandb | 1.35x vs int8, 0.84x to 0.99x vs int4; +0.4% ppl | no |
| G8 | Q4_0 QAT | Q4_0 loss +1.0% -> +0.3%; Q4_0 2.7x faster than Q4_K_M at 0.5B | yes (recommend) |
| G9 | Ternary QAT + TQ2_0 | 422 -> 37.49 ppl (+2.4%) | yes (option) |
| G10 | 8-row TQ2_0 AVX-512 kernel | 1.22x to 1.30x decode at 1 thread, 1.0x at 4 | yes (flag) |
| G11 | Distilled draft | +9% to +20% tokens per check; net speedup blocked by verify cost | needs G12 |
| G12 | Small-batch verify cost (measured) | 5 tokens = 2.7x one decode step | handed to kernels thread |

Reproduce (after `scripts/setup.sh`):

```bash
cd experiments/fast-inference/training
python -m venv /tmp/tv && /tmp/tv/bin/pip install torch numpy gguf tokenizers
mkdir -p /tmp/data && for s in train valid test; do curl -so /tmp/data/wt2-$s.txt \
  https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/$s.txt; done
/tmp/tv/bin/python -I prep_data.py /tmp/data 8192 && head -c 300000 /tmp/data/wt2-test.txt > /tmp/data/test-300k.txt
/tmp/tv/bin/python -I slm.py --out /tmp/runs/base.pt --steps 1500                 # ~33 min on 4 vCPU
/tmp/tv/bin/python -I slm.py --init /tmp/runs/base.pt --out /tmp/runs/qat_q4.pt --steps 500 --lr 1e-3 --qat q4_0
./ppl.sh /tmp/runs/qat_q4.pt Q4_0                                                   # export + quantize + perplexity
```
