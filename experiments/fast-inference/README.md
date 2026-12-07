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
F="-I$L/ggml/include -L$L/build/bin -lggml-base -lggml-cpu -lggml -Wl,-rpath,$L/build/bin -lm"
gcc -O3 -march=native bench_b32.c anvil_q4b32_avx512.c $F -o /tmp/bench_b32 && /tmp/bench_b32 q4_0   # or iq4_nl
gcc -O3 -march=native bench_x8.c anvil_x8_avx512.c $F -o /tmp/bench_x8 && /tmp/bench_x8 q8_0       # or q5_0
gcc -O3 -march=native bench_q5k.c anvil_q5k_x8_avx512.c $F -o /tmp/bench_q5k && /tmp/bench_q5k
# laptop-class kernels, built without AVX-512:
gcc -O3 -mavx2 -mfma -mf16c -mavxvnni bench_avxvnni.c anvil_avxvnni.c anvil_q4b32_avx512.c anvil_x8_avx512.c $F -o /tmp/bench_avv && /tmp/bench_avv
# prompt speed A/B and the laptop build:
AB_ARGS="-p 256 -n 0" ../scripts/ab.sh /tmp/k/models/llama1b-Q8_0.gguf 4 4
BENCH=$L/build-avxvnni/bin/llama-bench ../scripts/ab.sh /tmp/k/models/smol135-Q5_0.gguf 1 4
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

### Headline: default native build on this Xeon, everything merged

Native build (`build/`, AMX available), 1.1B Q4_K_M, 5 alternating rounds, medians.
"anvil" includes the AMX-layout decode kernels from the platforms thread (ideas 29/30).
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

### More formats: Q8_0, Q5_0, Q5_K, Q4_0, IQ4_NL, and AVX-VNNI laptops (ideas 3 to 6)

Small models are often shipped as Q8_0, Q5_0 or Q4_0, and models whose width isn't a
multiple of 256 (SmolLM2-135M is 576 wide) can't use K-quants for most tensors. Stock ggml
has no x86 repack for Q8_0, Q5_0 and Q5_K, so a token's matrix-vector product runs one
weight row at a time. These kernels interleave 8 rows so one 64-byte load feeds 8 rows,
the activation is a single 64-bit broadcast, and the 8 row sums stay in one register:

- `anvil_q4b32_avx512.c`: Q4_0 / IQ4_NL GEMV on ggml's own 8x8 repack. A 16-entry VPSHUFB
  table turns each 4-bit code into an unsigned byte (value + offset), so VPDPBUSD needs no
  sign trick; the offset is removed once per block with a shared activation sum.
- `anvil_x8_avx512.c`: new 8-row layouts for Q8_0 (stored as w + 128) and Q5_0 (nibbles plus
  the 5th bits as 64-bit masks, applied with one masked byte add), with GEMV and a GEMM for
  prompts (4 activation rows per pass, cache-blocked).
- `anvil_q5k_x8_avx512.c`: 8-row Q5_K: 6-bit scales/mins packed to the same 96 bytes, unpacked
  with two shifts; GEMV, plus a GEMM that runs 16 activation rows per pass over a weight tile.
- `anvil_avxvnni.c`: the Q4_0, IQ4_NL, Q8_0 and Q5_0 kernels at 256 bits with VEX VPDPBUSD,
  for Intel Core 12th gen+ CPUs that lack AVX-512 (built as `build-avxvnni`; tested here, since
  this Xeon also has AVX-VNNI).

All are wired through ggml's CPU_REPACK buffer with tag types (`anvil_x8_*`), only when
`MODELANVIL_EXPERIMENTAL_KERNELS=1`; otherwise stock ggml runs. Every kernel is checked
against a scalar reference in its microbenchmark (`bench_b32.c`, `bench_x8.c`, `bench_q5k.c`,
`bench_avxvnni.c`; max error about 1e-6 of the output's RMS). End to end
(`logits_check_batch.cpp`: 150-token prompt through the GEMM path, then 16 decode steps),
flag on vs off differs by max 0.03 (135M) and 0.16 to 0.26 (1B) on a 4 to 4.5 logit range,
the same as ggml's own AVX-512 vs AMX backends differ (0.03 and 0.16 to 0.25).

Decode (tg64), flag off vs on, median of 4 to 6 alternating rounds. `smol135` = SmolLM2-135M
shapes, `llama1b` = Llama-3.2-1B shapes:

| Build | Model | Format | 1 thread | 4 threads |
|---|---|---|---|---|
| Zen 4 class (AVX-512) | smol135 | Q8_0 | 51.9 -> 71.9 (1.39x) | 152.9 -> 236.0 (1.54x) |
| | smol135 | Q5_0 | 51.2 -> 100.5 (1.96x) | 187.6 -> 309.2 (1.65x) |
| | smol135 | Q4_0 | 85.2 -> 118.9 (1.40x) | 307.1 -> 413.1 (1.35x) |
| | smol135 | IQ4_NL | 83.8 -> 117.5 (1.40x) | 304.0 -> 388.9 (1.28x) |
| | llama1b | Q8_0 | 7.5 -> 9.1 (1.22x) | 24.6 -> 30.3 (1.23x) |
| | llama1b | Q5_0 | 6.4 -> 13.0 (2.03x) | 19.6 -> 39.8 (2.03x) |
| | llama1b | Q5_K_M | 7.3 -> 12.6 (1.72x) | 23.1 -> 42.2 (1.83x) |
| | llama1b | Q4_0 | 12.8 -> 15.5 (1.21x) | 28.2 -> 45.4 (1.61x) |
| | llama1b | IQ4_NL | 12.3 -> 15.1 (1.23x) | 33.8 -> 47.0 (1.39x) |
| AVX-VNNI laptop class | smol135 | Q8_0 | 55.8 -> 83.0 (1.49x) | 169.7 -> 231.2 (1.36x) |
| | smol135 | Q5_0 | 60.4 -> 117.3 (1.94x) | 241.2 -> 323.3 (1.34x) |
| | smol135 | Q4_0 | 122.8 -> 140.3 (1.14x) | 334.6 -> 389.3 (1.16x) |
| | smol135 | IQ4_NL | 122.0 -> 126.3 (1.04x) | 267.0 -> 316.2 (1.18x) |
| | llama1b | Q8_0 | 8.4 -> 11.0 (1.31x) | 23.5 -> 31.7 (1.35x) |
| | llama1b | Q5_0 | 6.0 -> 11.3 (1.89x) | 19.6 -> 30.4 (1.55x) |
| | llama1b | Q4_0 | 11.9 -> 15.5 (1.30x) | 27.9 -> 43.7 (1.56x) |
| | llama1b | IQ4_NL | 9.9 -> 12.1 (1.23x) | 28.5 -> 43.6 (1.53x) |

Smol135 Q5_K_M gains only 1.07x to 1.14x: at 576 wide most of its tensors fall back to non-K formats.

Prompt (pp256, llama1b, 4 threads; the GEMM path): Q8_0 191 -> 398 t/s (2.08x), Q5_0 168 -> 276
(1.64x, measured before the last tile-size fix, which lifted Q8_0 from 1.21x), Q4_0 unchanged
(1.01x, ggml's GEMM is kept), **Q5_K_M 462 -> 436 (0.94x)**. Laptop-class build: Q8_0 166 -> 356
(2.14x), Q5_0 110 -> 241 (2.20x). The Q5_K GEMM is the one honest
loss left: stock ggml's 16x16 tiled single-row dot is already efficient for prompts, and
VPDPBUSD at 512 bits is the bottleneck at the same 64 multiply-adds per cycle. For a chat turn
(100-token prompt, 200-token reply) Q5_K_M is still 1.7x faster overall.

Not done here: on AMX Xeons (the native build) ggml's AMX buffer claims Q4_0, Q8_0 and Q5_K
weights first, so these kernels only engage there for Q5_0 and IQ4_NL. An AMX step-aside for
decode like the Sieve one would be the next step.

Iteration log for this section:

| # | Experiment | Result | Kept? |
|---|---|---|---|
| F1 | Q4_0 / IQ4_NL 8x8 GEMV, AVX-512 VNNI, unsigned table + shared activation sums | kernel 1.3x to 2.0x; decode 1.2x to 1.6x | yes |
| F2 | Single-row AVX-512 dot for Q8_0, Q5_0, Q5_K (2 blocks per register, qh as a byte mask) | 0.8x to 1.0x vs ggml: per-row overhead (scale conversion, horizontal sums, 34-byte misaligned blocks) dominates | no (kept as `anvil_vecdot_avx512.c` for the record) |
| F3 | 8-row Q8_0 / Q5_0 repack + GEMV + 4-row GEMM | kernel 1.3x to 2.9x; decode Q8_0 1.2x to 1.5x, Q5_0 1.6x to 2.0x; prompts 2.2x / 2.5x | yes |
| F4 | 8-row Q5_K (scales and mins unpacked from 96 bytes with two shifts) | kernel 1.4x to 2.6x; decode 1.7x to 1.8x; prompts 0.81x | yes |
| F5 | Q5_K GEMM: float sub-block scales (no VPMULLD), 8 then 16 activation rows per weight decode | prompts 0.81x -> 0.88x | yes |
| F6 | Cache blocking: 64-row activation tiles x 256 KB weight tiles | Q5_K prompts 0.94x; a tile-size bug (tiles 8x too small) first cost Q8_0 half its prompt gain | yes (fixed) |
| F7 | AVX-VNNI 256-bit versions (Q4_0, IQ4_NL, Q8_0, Q5_0) | decode 1.04x to 1.94x on the laptop-class build | yes |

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

From the platforms thread (ideas 27 to 30, branch claude/project-thread-5qoznj, merged here):
- AMX-layout decode kernels for Q4_K and Q6_K on the native build: 33.8 -> 58.2 t/s at 4 threads (1.73x), 9.9 -> 17.4 at 1 thread, logits bit-identical, prompts stay on AMX (~460 t/s).
- ARM NEON Q4_K kernels and an ARM benchmark workflow.

## The 30-idea board

Status: done, wip, todo. Owner groups are listed under "Parallel plan".

**A. x86 kernels**
1. Q4_K AVX-512 VNNI GEMV (done)
2. Q6_K 8-row repacked AVX-512 GEMV (the other 25% of a Q4_K_M model, plus lm_head)
3. Q8_0 multi-row VNNI GEMV (unsigned-offset trick, shared activation sums) (done: 8-row repack, decode 1.2x to 1.5x, prompts 2.1x)
4. Q4_0 / IQ4_NL AVX-512 GEMV (replaces ggml's AVX2 LUT path) (done: decode 1.2x to 1.6x)
5. Q5_K / Q5_0 AVX-512 GEMV (done: Q5_0 decode 2x; Q5_K decode 1.8x, prompts 0.94x)
6. AVX-VNNI (256-bit) variants for Intel Core 12th gen+ laptops without AVX-512 (done for Q4_0, IQ4_NL, Q8_0, Q5_0; Q4_K and Q5_K still AVX-512 only)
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
