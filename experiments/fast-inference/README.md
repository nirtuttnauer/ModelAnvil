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
```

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
| 6 | (10) Transparent huge pages: 2 MiB-aligned weight/KV buffers + `madvise(MADV_HUGEPAGE)` (477 MB of weights on huge pages) | 4 thr +2.5% with mmap'd file; **+7.6 to 8.6% with `-lm none`** (all weights in anonymous memory); 1 thr +7 to 9% | yes |
| 7 | (11) Prefetch tuning in the Q4_K kernel: distance 2/4/8, T0 vs T1, prefetch across column groups | dist 2: 0.98x, 8: 0.95x, T1: 1.01x, cross-group: **0.88 to 0.91x**, off: 0.87x. Distance 4 / T0 is the optimum here | no change |
| 8 | (13) Non-temporal prefetch (`PREFETCHNTA`) for weights | **0.77x** | no |
| 9 | (12) Thread placement: strict pinning (`-C 0xF --cpu-strict 1`), `--prio 2`, `--poll 100`, 3 threads | 0.94x, 0.96x, 1.00x, 0.81x (homogeneous 4 vCPU VM, no SMT/E-cores to avoid) | no |
| 10 | Baseline long context (d=3968): stock no flash-attn vs stock flash-attn | **flash-attn 0.74x**; stock 8-bit KV a further 0.77x | finding |
| 11 | (15) Grouped-query flash-decoding kernel, F16 KV: all query heads of a KV head together, 16 keys per step, vector exp, threads own KV chunks | kernel 4.4 ns per key-head (warm); decode at d=3968: **38 to 41 t/s vs 33.6 stock no-FA (1.14x), 23.8 stock FA (1.6x)** | yes |
| 12 | (14) Same kernel on a Q8_0 KV cache | first try 0.97x of F16 (latency bound: each head reads 2 lines out of every 1 KB KV row) | iterated |
| 13 | + prefetch both cache lines of each head row, 16 rows ahead | cold attention 380 → 215 us (q8), 350 us (f16); in llama.cpp attention **0.23 ms/layer (q8) vs 0.31 (f16)**, decode d=3968 **43.4 t/s** | yes |
| 14 | Position-block loop across heads (16 to 1024 positions) | within noise | no |
| 15 | (16) Small models: 135M (hidden 576) and 0.5B (hidden 896) shapes | compute and sync bound, not cache bound (scale ~linearly with threads). Hidden sizes not divisible by 256 turn Q4_K_M into mostly Q5_0/Q8_0, which ggml doesn't repack | finding |
| 16 | 135M shape: Q4_0 instead of Q4_K_M | **323 vs 168 t/s at 4 thr, 96 vs 47 at 1 thr (1.9 to 2.0x)**; quality cost needs a real model | finding (for idea 27) |
| 17 | 135M Q4_0 at d=2048: stock no-FA vs anvil FA + q8 KV | **1.51x** (102 → 154 t/s) | yes |

Sieve numbers are single-thread GEMV from RAM vs the anvil dense Q4_K kernel
on the same matrix (2048x8192 and 8192x2048).

## Memory and attention (ideas 10 to 16)

Combined, flag on (`MODELANVIL_EXPERIMENTAL_KERNELS=1`, `-lm none -fa 1 -ctk q8_0 -ctv q8_0`)
vs stock defaults, 1.1B Q4_K_M, 4 threads, alternating medians:

| Context | Stock | Flag on, all of the above | Speedup |
|---|---|---|---|
| 0 | 40.6 t/s | 51.2 t/s | 1.26x (noisy run; Q4_K kernel alone measured 1.37x) |
| 3968 tokens | 20.3 t/s | 42.2 t/s | **2.08x** |

What's in `llama.cpp-anvil-memattn.patch` (applied after `llama.cpp-anvil.patch`):

- **Huge pages** (`ggml.c`): buffers of 2 MiB or more are 2 MiB aligned and marked
  `MADV_HUGEPAGE` (Linux). Works on the repacked weights and the KV cache. Loading
  weights into RAM (`-lm none`, no mmap) puts every weight on huge pages. `ANVIL_THP=0` turns it off.
- **Decode attention** (`ops.cpp` hook, kernel in `kernels/anvil_attn_decode.c`): one
  query token, F16 or Q8_0 KV, head size 64 or 128 (any multiple of 16 up to 128),
  up to 8 query heads per KV head, no ALiBi/softcap/sinks. Anything else falls back to
  stock ggml. `ANVIL_ATTN=0` turns it off, `ANVIL_TRACE=1` prints per-call timing.

Correctness: `kernels/fa_op_check.c` + `cmp_fa.py` run GGML_OP_FLASH_ATTN_EXT on random
data and compare with a float64 reference. F16 KV: max abs error 2e-8 to 6e-8, same as
stock. Q8_0 KV: 1.5e-4 to 1.6e-3, lower than stock 8-bit in every case (stock also
rounds Q to 8 bits; this kernel keeps Q in f32). End to end (`attn_check.cpp`, 1500-token
prompt, 32 decode steps) the mean logit change from 8-bit KV is the same as stock 8-bit
KV (0.066 vs 0.068 on a 8.6-wide logit range). Random weights give flat logits, so
argmax agreement there says little; a real-model check is still to do.

Reproduce:

```bash
K=experiments/fast-inference/kernels; L=/tmp/k/llama.cpp
gcc -O3 -march=native -o /tmp/test_attn $K/test_attn.c $K/anvil_attn_decode.c -lm && /tmp/test_attn 4 64 4096
gcc -O2 -I$L/ggml/include $K/fa_op_check.c -L$L/build-zen4/bin -lggml -lggml-base -lggml-cpu -Wl,-rpath,$L/build-zen4/bin -lm -o /tmp/fa_op_check
for a in 0 1; do MODELANVIL_EXPERIMENTAL_KERNELS=1 ANVIL_ATTN=$a /tmp/fa_op_check /tmp/fa$a.bin 4096 4000 32 8 64 4 q8; python3 $K/cmp_fa.py /tmp/fa$a.bin 4096 4000 32 8 64; done
# any two llama-bench configurations, alternating rounds:
experiments/fast-inference/scripts/abx.py 6 'MODELANVIL_EXPERIMENTAL_KERNELS=0' \
  'MODELANVIL_EXPERIMENTAL_KERNELS=1 -lm none -fa 1 -ctk q8_0 -ctv q8_0' -- -m /tmp/k/models/llama1b-Q4_K_M.gguf -t 4 -p 0 -n 32 -d 3968
```

What it means for the app: with the flag on, the runtime should load weights into RAM
(no mmap), turn flash attention on and use an 8-bit KV cache. For the small models
ModelAnvil trains (hidden size 576 or 896), Q4_0 export doubles decode speed over
Q4_K_M on x86, pending a quality check on a real model.

Not tested here: core-aware thread counts on hybrid (P/E-core) CPUs and SMT hosts;
this VM has 4 identical vCPUs. ModelAnvil's runtime already defaults to llama.cpp's
`auto` threads (physical performance cores).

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
10. Transparent huge pages for weight buffers (done: +8% with weights in RAM)
11. Prefetch distance auto-tuned per CPU (done: distance 4 is best here, spread under 5%; not worth an auto-tuner on this CPU)
12. Core-aware thread split (P-cores vs E-cores, SMT siblings) and pinning (pinning tested: no gain on 4 vCPU; hybrid untested)
13. Non-temporal loads so weights don't evict activations and KV from cache (done: 0.77x, dropped)
14. Quantized KV cache (q8/q4) with a matching attention kernel (done: q8)
15. Flash-decoding attention on CPU (split KV across threads) for long contexts (done: 2.08x at 4k with 14)
16. Keep small models fully cache-resident when they fit in L3 (done: compute bound, not cache bound; Q4_0 is 2x Q4_K_M for 135M shapes)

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
27. Speed-aware quant mix (per-tensor bit allocation, IQ4_XS) as a user choice
28. ARM NEON dotprod/i8mm ports for Apple Silicon and Snapdragon
29. Intel hybrid: AMX for prompt processing, anvil kernels for decode
30. First-run auto-tuner: picks kernels, threads and Sieve density per machine and caches the choice

### Parallel plan

- A (2 to 9) and C (17 to 21): the kernels thread, since they share the layout and kernel code.
- B (10 to 16): memory and attention.
- D: 22 is a kernel; 23 to 26 go to the "Make local inference faster" thread, which owns speculative decoding.
- E (27 to 30): formats, ARM ports (benchmarked on a real Mac) and the auto-tuner.

Every group reports into the iteration log above with the same `ab.sh` method.
