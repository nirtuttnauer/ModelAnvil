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
| M1 | (10) Transparent huge pages: 2 MiB-aligned weight/KV buffers + `madvise(MADV_HUGEPAGE)` (477 MB of weights on huge pages) | 4 thr +2.5% with mmap'd file; **+7.6 to 8.6% with `-lm none`** (all weights in anonymous memory); 1 thr +7 to 9% | yes |
| M2 | (11) Prefetch tuning in the Q4_K kernel: distance 2/4/8, T0 vs T1, prefetch across column groups | dist 2: 0.98x, 8: 0.95x, T1: 1.01x, cross-group: **0.88 to 0.91x**, off: 0.87x. Distance 4 / T0 is the optimum here | no change |
| M3 | (13) Non-temporal prefetch (`PREFETCHNTA`) for weights | **0.77x** | no |
| M4 | (12) Thread placement: strict pinning (`-C 0xF --cpu-strict 1`), `--prio 2`, `--poll 100`, 3 threads | 0.94x, 0.96x, 1.00x, 0.81x (homogeneous 4 vCPU VM, no SMT/E-cores to avoid) | no |
| M5 | Baseline long context (d=3968): stock no flash-attn vs stock flash-attn | **flash-attn 0.74x**; stock 8-bit KV a further 0.77x | finding |
| M6 | (15) Grouped-query flash-decoding kernel, F16 KV: all query heads of a KV head together, 16 keys per step, vector exp, threads own KV chunks | kernel 4.4 ns per key-head (warm); decode at d=3968: **38 to 41 t/s vs 33.6 stock no-FA (1.14x), 23.8 stock FA (1.6x)** | yes |
| M7 | (14) Same kernel on a Q8_0 KV cache | first try 0.97x of F16 (latency bound: each head reads 2 lines out of every 1 KB KV row) | iterated |
| M8 | + prefetch both cache lines of each head row, 16 rows ahead | cold attention 380 → 215 us (q8), 350 us (f16); in llama.cpp attention **0.23 ms/layer (q8) vs 0.31 (f16)**, decode d=3968 **43.4 t/s** | yes |
| M9 | Position-block loop across heads (16 to 1024 positions) | within noise | no |
| M10 | (16) Small models: 135M (hidden 576) and 0.5B (hidden 896) shapes | compute and sync bound, not cache bound (scale ~linearly with threads). Hidden sizes not divisible by 256 turn Q4_K_M into mostly Q5_0/Q8_0, which ggml doesn't repack | finding |
| M11 | 135M shape: Q4_0 instead of Q4_K_M | **323 vs 168 t/s at 4 thr, 96 vs 47 at 1 thr (1.9 to 2.0x)**; quality cost needs a real model | finding (for idea 27) |
| M12 | 135M Q4_0 at d=2048: stock no-FA vs anvil FA + q8 KV | **1.51x** (102 → 154 t/s) | yes |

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

## Memory and attention (ideas 10 to 16)

Iteration log rows M1 to M12 above.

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
3. Q8_0 multi-row VNNI GEMV (unsigned-offset trick, shared activation sums) (done: 8-row repack, decode 1.2x to 1.5x, prompts 2.1x)
4. Q4_0 / IQ4_NL AVX-512 GEMV (replaces ggml's AVX2 LUT path) (done: decode 1.2x to 1.6x)
5. Q5_K / Q5_0 AVX-512 GEMV (done: Q5_0 decode 2x; Q5_K decode 1.8x, prompts 0.94x)
6. AVX-VNNI (256-bit) variants for Intel Core 12th gen+ laptops without AVX-512 (done for Q4_0, IQ4_NL, Q8_0, Q5_0; Q4_K and Q5_K still AVX-512 only)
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
55. Zen 4 tuning: 256-bit vs 512-bit variants (Zen 4 double-pumps zmm). Done, see Hardware reach
56. Apple Accelerate/AMX BLAS for prompts on Mac. Done on the M1 runner, no win
57. SME (Apple M4/M5) kernels. Kernel written, needs M4/M5 hardware
58. Hybrid iGPU (Vulkan) prompts + CPU decode. Inconclusive (virtual GPU only)
59. WebAssembly SIMD build for in-browser demos. Done, 2.4 to 2.7x
60. Thread count and SMT policy per CPU family. Done: use all logical CPUs

### Board 2, group F results (small-model decode)

Shapes: random-weight GGUFs with real SmolLM2-135M (hidden 576, vocab 49k) and Qwen2.5-0.5B (hidden 896, vocab 152k) shapes (`make_model.py smol135 / qwen25_05b`). Alternating rounds, medians, 4-vCPU Xeon (noisy, so treat anything under about 5% as noise). "zen4" = the AMD Zen 4 class build, "native" = default build with AMX.

| # | Experiment | Result | Verdict |
|---|---|---|---|
| 31 | Per-op profile (`ANVIL_PROFILE=1` prints each op's share of time and its barrier wait at exit) | 135M Q4_K_M: matmuls are 85 to 96% of a step. Q5_0 fallbacks alone take 67%. The lm_head is 17 to 28% once the body is fast. Graph overhead and small ops are under 5% on 1 thread. At 4 threads thread 0 waits about 25% at barriers | Tool kept |
| 32 | Right format for 576/896-wide models | Q4_K_M silently becomes mostly Q5_0 (576 isn't a multiple of 256), which ggml doesn't repack. IQ4_NL: 1.42 to 1.85x faster than Q4_K_M on both builds. Q4_0: 1.36 to 2.64x (best on AMX) | **Keep**: recommend IQ4_NL (Q4_0 on AMX) for small models, no kernel needed. Quality needs a real model |
| 33 | Two-pass lm_head: scan the vocabulary with a 4-bit copy, recompute each thread's top 32 exactly (`MODELANVIL_FAST_LMHEAD=1`, Q8_0 or Q6_K output) | Top-10 logits identical (0.0 difference on zen4), top-1 agreement 100%. 135M IQ4_NL: +13% / +16% (zen4, 1 / 4 threads), +3% / +6% native. Qwen 0.5B shape: +9 to 14% zen4, noise on native. 1B (32k vocab): noise | **Keep, opt-in** for CPUs without AMX. Costs +4-bit copy of lm_head in RAM |
| 34 | Fused RMSNorm + quantize | Profile caps it: RMS_NORM is 0.6 to 2% of a step and quantizing the activation is under 1% | Skipped |
| 35 | Barrier-free decode GEMV (per-thread activation copy, static split, `MODELANVIL_FAST_SYNC=1`) | +2 to 4% on 135M zen4, 0% native, -4 to +3% on 1B: noise | Kept opt-in, off. The barrier wait is load imbalance from the noisy VM, not barrier cost |
| 36 | Skip barriers between independent matmuls (`MODELANVIL_SKIP_BARRIERS=1`, on top of 35) | Exact output; 2 barriers skipped per layer; +2%: noise | Kept opt-in, off. Full layer fusion is not worth building given 34 to 36 |

Combined on 135M IQ4_NL, zen4, 4 threads (35 + 36 + 33): 280 to 310 t/s (1.11x), nearly all of it from the lm_head. Against the stock Q4_K_M file, the small-model recipe (IQ4_NL + two-pass lm_head) is about 1.6x to 2x faster.

### Idea 22: few-token kernels (verify several draft tokens for about the price of one)

Speculative decoding needs the model to check 4 to 8 draft tokens at once. ggml runs a separate GEMV per token for fewer than 4 tokens, and gemm(4) plus GEMVs for the rest, so checking 4 tokens cost 1.3x to 2.1x a normal step. Two new kernels read (and decode) each weight once for up to 8 tokens:

- `anvil_gemm_q4_K_8x8_q8_K_nt_avx512vnni`: ggml's 8-row repacked Q4_K. Integer sums are identical to the GEMV; only the float accumulation order differs.
- `anvil_q6_K_nt_avx512vnni`: plain Q6_K rows (ffn_down, attn_v and lm_head in Q4_K_M files). Max abs error vs ggml's own Q6_K dot is 1e-5. It is 2.2x to 3x faster than ggml for 2 to 8 tokens.

They're on with `MODELANVIL_EXPERIMENTAL_KERNELS=1` (`MODELANVIL_FEW_TOKEN=0` turns them off) and apply to the AVX-512 VNNI + VBMI builds (repack path). Check: `kernels/bench_few.c` (kernel level), `kernels/few_token_check.cpp` (logits).

Zen 4 class build, 1.1B Q4_K_M, time for one batch relative to a single-token step (alternating runs, llama-bench `-p k -n 0`):

| Tokens checked at once | 1 thread before | 1 thread after | 4 threads before | 4 threads after |
|---|---|---|---|---|
| 2 | 1.53 to 1.64x | 0.97 to 1.19x | 1.13 to 1.31x | 0.99 to 1.12x |
| 4 | 1.72 to 2.06x | **1.19 to 1.22x** | 1.32 to 1.76x | **1.12 to 1.14x** |
| 5 | 2.22 to 2.96x | 1.33 to 1.36x | 1.75 to 2.38x | 1.28 to 1.40x |
| 8 | 3.28 to 4.33x | 2.35 to 2.41x, **1.70x** after fix | 2.53 to 3.34x | 1.94 to 2.04x, **1.50 to 1.60x** after fix |

Fix for 8 tokens: at 8 or more rows ggml's tiled K-quant matmul took the Q6_K tensors ahead of the few-token kernel and was 5x slower there; the hook now skips the tiled path for 2 to 8 token Q6_K batches. At 8 tokens Q4_K is now bound by VNNI throughput (2 VPDPBUSD per 128 weights per token), so further gains there need AMX.

What it means: the distilled draft from group G accepts about 3 tokens per check. With a 5-token check now costing about 1.3x a step instead of 2.7x, speculative decoding should come out ahead (rough estimate 1.6x to 1.8x, to be measured with a real draft). The native AMX build still sends batches to AMX, so these kernels don't apply there yet.

**AMX builds (platforms thread):** `kernels/anvil_amx_nt.c` adds the same idea on ggml's AMX weight layout, for Q4_K and Q6_K (`anvil_amx_gemm_q4_K_nt_avx512`, `anvil_amx_gemm_q6_K_nt_avx512`). Each weight group is decoded once per 16-column tile and reused for 2 to 8 tokens, one tile at a time over all of K, about 8 weight registers plus 2 accumulators per token. In `amx/mmq.cpp`, 2 to 8 token Q4_K/Q6_K batches now go to it instead of the 16-row AMX tiles. Same switches: flag on, `MODELANVIL_FEW_TOKEN=0` turns it off. Kernel check: `kernels/bench_amx_nt.c` (Q6_K matches the reference exactly, Q4_K to 3e-7 of the max). From RAM, a kernel call costs 1.3x (2 tokens), 1.5x (4) and 1.8x (8) a single-token call.

Native AMX build (Sapphire Rapids VM), 1B Q4_K_M, time for one batch relative to a single-token step, alternating runs with the switch on and off:

| Tokens checked at once | 1 thread, AMX tiles | 1 thread, anvil | 4 threads, AMX tiles | 4 threads, anvil |
|---|---|---|---|---|
| 2 | 1.86x | **1.16x** | 1.96x | **1.30x** |
| 4 | 2.0x | **1.25x** | 2.2x | **1.34x** |
| 8 | 2.55x | **1.49x** | 2.6x | **1.77x** |

Prompts (more than 8 tokens) still use AMX tiles.

### Board 2 parallel plan

- F (31 to 36): kernels thread.
- G (37 to 42): needs training runs; a thread with the SLM training context. Done: see "Training-aware speed" below.
- H (43 to 48): runtime/system thread.
- I (49 to 54): the "Make local inference faster" thread (owns decoding strategies). Results: "Board 2 group I" below.
- J (55 to 60): platforms thread. Results: "Hardware reach" below.

## Hardware reach (ideas 55 to 60)

Platforms thread, Board 2 group J. Hardware we don't have in the cloud VM is reached through GitHub-hosted runners (`.github/workflows/fast-inference-hw.yml`, script `scripts/ci_hw_reach.sh`): `ubuntu-24.04` (Intel Xeon 6975P-C, 2 cores / 4 threads, AMX), `ubuntu-22.04` (AMD EPYC 7763, Zen 3, SMT), `ubuntu-24.04-arm` (Neoverse N2) and `macos-15` (Apple M1, virtual). Kernel numbers are median microbenchmarks against ggml's own kernel on the same packed weights; end-to-end numbers are alternating A/B `llama-bench` medians on a random-weight 1B Q4_K_M model.

| Idea | Status | Result |
|---|---|---|
| 55 Zen 4 256 vs 512-bit | done, kept | Zen 5 and Intel: zmm >= ymm end to end (Zen 5 1.17x vs 1.07x at 1 thread). New 256-bit Q4_K GEMV (`kernels/anvil_q4k_avx256.c`). 512-bit stays the default on AVX-512 machines; `ANVIL_X86_WIDTH=256` picks the ymm kernel. The ymm kernel also gives AVX-VNNI (Alder Lake and later) and plain AVX2 machines a hook. |
| 56 Accelerate BLAS for prompts | done, not kept | Ties the CPU build within 3% on an M5 Pro (6, 12 and 16 threads) and on the M1 runner |
| 57 SME for M4/M5 | done, not kept | Correct on a real M5 Pro (all columns), but a plain NEON dotprod kernel is 3x faster per core (360 vs 120 GOPS) |
| 58 iGPU prompts + CPU decode | done, not kept | On an M5 Pro the hybrid adds nothing; running the whole model on Metal wins (prompts 9x, decode 1.2x vs best CPU) |
| 59 WebAssembly SIMD | done, kept | 2.4 to 2.7x decode vs the stock wasm build (stock built scalar code) |
| 60 Thread / SMT policy | done | x86/ARM servers: all logical CPUs. Apple M5 Pro: never all cores (18 threads collapses decode to 3-7 t/s); 12 is best |

### Idea 55: 256-bit vs 512-bit Q4_K decode

Zen 4 runs 512-bit ops as two 256-bit halves, so a ymm kernel could beat zmm there. We have no Zen 4 runner, so we measured what we can and kept both paths behind a switch for the auto-tuner.

Kernel only (Q4_K 8x8 GEMV, 7 shapes from 135M to 8B models, speedup vs ggml's kernel):

| Machine | zmm (AVX-512 VNNI) in cache | ymm-VNNI in cache | zmm from RAM | ymm-VNNI from RAM | plain AVX2 ymm in cache / RAM |
|---|---|---|---|---|---|
| Xeon 6975P-C (CI) | 1.37 to 2.58x | 1.32 to 1.74x | 1.14 to 1.24x | 1.00 to 1.13x | 1.21 to 1.31x / 0.80 to 0.88x |
| Sapphire Rapids (cloud VM) | | 1.2 to 1.6x | | | 0.8 to 0.9x |
| EPYC 7763, Zen 3 (CI) | n/a | n/a | n/a | n/a | 1.10 to 1.30x / 1.12 to 1.15x |

End to end on the cloud VM (Zen 4 style build, AVX-512 on, AMX off): zmm 1.34 to 1.37x decode vs stock, ymm 1.06 to 1.10x. An AVX-VNNI-only build (`-march=x86-64-v3 -mavxvnni`) gets +16% decode at 1 thread and +8% at 4.

End to end on CI (1B Q4_K_M, alternating medians of 5, decode t/s, flag off vs on):

| Machine | Threads | Stock | anvil zmm (default) | anvil ymm (`ANVIL_X86_WIDTH=256`) |
|---|---|---|---|---|
| Xeon 6975P-C | 1 | 15.6 | 23.1 (1.48x) | 22.5 (1.45x) |
| Xeon 6975P-C | 4 | 34.1 | 46.2 (1.36x) | 46.1 (1.35x) |
| AMD EPYC 9V45 (Zen 5, AVX-512) | 1 | 45.2 | 52.7 (1.17x) | 48.4 (1.07x) |
| AMD EPYC 9V45 (Zen 5, AVX-512) | 4 | 64.0 | 65.7 (1.03x) | 66.2 (1.02x) |

The `ubuntu-22.04` runner pool is mixed: one run got a Zen 3 EPYC 7763 and the next a Zen 5 EPYC 9V45. On the first AMD AVX-512 chip we could reach, zmm beats or ties ymm. Zen 5 has full 512-bit units, unlike Zen 4, so a real Zen 4 is still the open case. At 4 threads Zen 5 is bandwidth-bound, so the kernels add little.

Findings:
- On Intel, zmm wins clearly. On Zen 4, decode is memory-bound, and from RAM the zmm and ymm gap shrinks to about 10%. So the 256-bit kernel should be close to zmm there even if double pumping hurts. The auto-tuner tries both widths on AVX-512 machines and keeps the faster one.
- Plain AVX2 (no VNNI) depends on the machine. It is 12 to 15% faster than ggml on Zen 3 even from RAM, but 12 to 20% slower on the Xeon from RAM. That is why the AVX2 hook is off unless the experimental flag is on, and it is a tuner decision per machine.

Auto-tuner: on AVX-512 machines it now also tries `ANVIL_X86_WIDTH=256`. On the cloud VM (Zen 4 style build, 1B Q4_K_M, 4 threads) round 2 gave zmm 49.1, ymm 41.7, stock 37.8 t/s. The logits gate then rejected both anvil configs (max diff 0.22 to 0.25, top token agreement 0.84 to 0.88), so it kept stock. This is random-weight noise, not a kernel error. Each kernel call matches ggml's error vs the exact result (about 1e-7), and two stock ggml builds (Zen 4 style vs AMX) differ from each other by the same amount: max diff 0.25, agreement 0.78. Random weights put the top two logits only 0.13 apart (median), so tiny rounding differences change the top token. The gate needs a real model before it can judge x86 repack builds. Until then it only passes kernels that keep the same summation order, like the AMX hybrid path.

### Idea 59: WebAssembly SIMD build

Stock llama.cpp's wasm build skipped all SIMD code. Emscripten reports `CMAKE_SYSTEM_PROCESSOR=x86`, so ggml-cpu took the x86 branch, found no x86 flags and compiled generic scalar code. The patch makes `EMSCRIPTEN` take the wasm branch (`-msimd128` and ggml's wasm kernels). Benchmark: `wasm/build.sh MODEL.gguf` builds `wasm/wasm_bench.cpp` with emcc and runs it in Node (1 thread, Qwen2.5-0.5B shape):

| Model | Stock wasm pp / tg | Patched wasm pp / tg | Speedup (tg) | Native x86, 1 thread |
|---|---|---|---|---|
| Q4_K_M | 3.8 / 3.10 t/s | 18 / 7.42 t/s | 2.4x | 119 / 16.4 t/s |
| Q8_0 | 6.2 / 3.45 t/s | 25.9 / 9.35 t/s | 2.7x | |

For in-browser demos, Q8_0 is the fastest format in wasm, because ggml has no wasm repack kernels for K-quants. Multi-threaded wasm (pthreads) hangs or crashes with the Ubuntu toolchain (emcc 3.1.6, Node 22). That is blocked on a newer emsdk, which we couldn't install in the VM. The build uses wasm32 (`LLAMA_WASM_MEM64=OFF`), so models are capped at 4 GB.

### Ideas 56 and 58: Accelerate BLAS and GPU prompts on Mac (macos-15 runner, Apple M1 virtual, 3 cores)

Medians of 3 alternating rounds, 1B Q4_K_M, flag on, 3 threads:

| Build | pp64 | pp256 | pp512 | tg32 |
|---|---|---|---|---|
| CPU (default) | 197 | 196 | 199 | 63.1 |
| CPU + Accelerate BLAS (`GGML_BLAS_VENDOR=Apple`) | 202 | 230 | 176 | 54.5 |

| Metal build, pp256 / tg64 | t/s |
|---|---|
| `-ngl 0 -nopo 1` (all CPU) | 197 / 56.0 |
| `-ngl 0 -nopo 0` (weights on CPU, prompt matmuls offloaded to GPU) | 182 / 50.7 |
| `-ngl 99` (all GPU) | 164 / 13.2 |

Accelerate: ggml only sends large-batch matmuls to BLAS, and it has to dequantize Q4_K weights to F32 first. On this runner that is a wash for prompts. Decode never goes through BLAS, so its -14% is most likely runner noise. Not kept. The runner's GPU is a paravirtual device (4.7 GB, 29 s to compile shaders) that is 4x slower than the CPU at decode, so the hybrid result says nothing about a real M-series GPU. The Vulkan iGPU case on Linux and Windows has no runner with a GPU. Both need real hardware: an M4/M5 Mac would answer 56, 57 and 58 in one run (`scripts/ci_hw_reach.sh` runs as-is on macOS).

### Ideas 56, 57 and 58 on a real Apple M5 Pro (18 cores: 6 + 12, 48 GB, macOS 27.2)

Run on Nir's Mac with `scripts/ci_hw_reach.sh` plus a follow-up, 1B Q4_K_M (random weights), flag on, alternating rounds.

Threads first. `-t 18` (every core) collapsed: decode 3 to 7 t/s and prompts around 320 t/s, and the first Accelerate and Metal comparisons ran at 18 threads, so they were discarded. Rerun, `--poll 100`, pp256 / tg64:

| Threads | 6 | 12 | 16 | 17 | 18 |
|---|---|---|---|---|---|
| prompts t/s | 608 | 1077 | 1277 (noisy) | 967 (noisy) | ~320 |
| decode t/s | 210 | **256** | 214 (noisy) | 108 | 3 to 7 |

`--cpu-mask` is accepted but macOS has no hard affinity, so it changes nothing. The auto-tuner now also tries the larger core cluster and all cores minus two on Apple, and the CI script benchmarks the Mac at the larger cluster size.

Idea 56, Accelerate BLAS (`GGML_BLAS_VENDOR=Apple`) vs the CPU build: within about 3% at 6, 12 and 16 threads on pp64, pp256 and pp512 (for example at 12 threads, pp256 1023 vs 996, tg32 246 vs 250). A tie. Not kept.

Idea 58, Metal, 12 threads (medians of 3 rounds):

| Config | pp256 | pp1024 | tg64 |
|---|---|---|---|
| `-ngl 0 -nopo 1` (all CPU) | 976 | 892 | 248 |
| `-ngl 0 -nopo 0` (weights on CPU, big matmuls may go to GPU) | 969 | 900 | 251 |
| `-ngl 99` (all GPU) | 8441 | 8747 | 298 |
| `-ngl 99 -fa 1` | 8586 | 8973 | 315 |

The hybrid (weights in CPU memory, prompts offloaded) does nothing measurable here. On Apple Silicon the GPU shares memory with the CPU, so the answer is simply to run the whole model on the GPU: about 9x the CPU on prompts and 1.2x on decode. The CPU kernels matter on Macs only when the GPU is busy (training) or unavailable.

Idea 57, SME on real hardware: the tile kernel matches the reference in all 16 of 16 columns (the qemu odd-column failure was the emulator). Build with `-mcpu=apple-m4`. `-march=armv9-a+sme` compiles, but it crashes with SIGILL because it lets the compiler use SVE outside streaming mode, which Apple cores don't have. Speed, one core, Q8_0 x Q8_0 tile:

| K | scalar reference | NEON dotprod kernel | SME tile |
|---|---|---|---|
| 512 | 32 GOPS | 371 GOPS | 119 GOPS |
| 4096 | 17 GOPS | 362 GOPS | 119 GOPS |
| 32768 | 7 GOPS | 348 GOPS | 121 GOPS |

Threads (aggregate): SME 115 (1), 150 (2), 1490 (12), 1580 (18) GOPS. NEON: 344, 640, 3326, 3889. Two threads share one SME unit, but there are several units across the chip. The SME tile reads ZA back and scales it every 32-element block. One SMOPA covers only 4 bytes of K before that readback, so it runs at a flat ~120 GOPS. To beat NEON it would need to accumulate many blocks in int32 before the readback, or use all 4 ZA tiles. Not kept. Plain NEON dotprod is the better M-series CPU path, which matches the ARM results from round 1.

### Idea 57: SME kernels for Apple M4/M5

`kernels/anvil_sme_q8.c` is an SME1 Q8_0 x Q8_0 tile kernel. Each 32-element block runs 8 `SMOPA` 4-way int8 outer products into a 32-bit ZA tile, then FMAs the tile rows with the block scales. Weights and activations are packed `[block][8][n][4]`. It's written with ACLE intrinsics (`arm_sme.h`, streaming mode), so clang 18 or newer builds it for Apple.

Testing: `kernels/test_sme_q8.c` runs under `qemu-aarch64 -cpu max,sme512=on`. Even output columns match the scalar reference exactly. Odd columns are wrong, but `kernels/sme_mopa_probe.c` shows that qemu 8.2 itself drops the odd columns of 4-way `SMOPA`, so this is an emulator bug, not a kernel bug. No GitHub runner has SME (the macOS runners are M1). On a real M5 Pro it is correct in every column but 3x slower than plain NEON dotprod (results above), so it stays unwired.

### Idea 60: thread count and SMT policy

`scripts/thread_policy.py` sweeps threads (1, physical-1, physical, logical) x poll (0, 50, 100) x pinning (physical cores first) for decode (tg64) and prompts (pp256):

| Machine | Best decode | SMT effect, decode | SMT effect, prompts | Poll / pinning |
|---|---|---|---|---|
| EPYC 7763 (2 cores / 4 threads) | 4 threads, 49.7 t/s | +28% (38.9 at 2) | +8% | no effect |
| Xeon 6975P-C (2 / 4) | 4 threads, 43.9 t/s | +4% (42.3 at 2) | +31% (285 to 373) | no effect |
| Apple M1, virtual (3 cores) | 3 threads, 62 t/s | n/a | n/a | no effect (within noise) |
| Apple M5 Pro (6 + 12 cores, no SMT) | 12 threads, 256 t/s | n/a | n/a | all 18 cores collapses to 3-7 t/s |
| Neoverse N2 (4 cores, no SMT) | 4 threads, 61 t/s | n/a | n/a | no effect |
| Cloud VM Sapphire Rapids (4 vCPU) | 4 threads | n/a | n/a | no effect |

Policy: use every logical CPU for both decode and prompts. Leaving SMT siblings idle never helped here. llama.cpp's own default (physical cores) leaves 4 to 31% on the table on these 2-core SMT machines. Poll level and pinning are noise on every machine we tried, so the auto-tuner doesn't search them.

### Hardware reach iteration log

1. Wrote the 256-bit kernel with three dot-product forms (AVX512VL-VNNI, AVX-VNNI, AVX2 maddubs). In cache it beats ggml on every VNNI machine.
2. Added the CI hardware workflow. First run: end-to-end lines went to the step summary only, which the API can't read, so they now also go to the log.
3. Thread sweep on four machines: SMT helps, poll and pinning don't.
4. Wasm: found that the build skipped SIMD entirely (CMake processor check). Fixing that gave 2.4 to 2.7x.
5. Mac runner: Accelerate BLAS and Metal offload measured. Neither helps on the virtual M1.
6. Second CI run: end-to-end Xeon and AMD Zen 5 numbers. zmm stays the default.
7. Real M5 Pro run: SME correct but 3x slower than NEON dotprod; Accelerate ties; whole-model Metal wins; all-core threading collapses on Apple, so the tuner and CI now try cluster-sized counts.
8. SME: kernel and test written. Found the qemu 4-way SMOPA bug with a probe, so the emulator can only check even columns.

## Board 2 group I: algorithmic decoding (ideas 49 to 54)

Everything here is off unless `MODELANVIL_EXPERIMENTAL_KERNELS=1` is set together with the
idea's own variable. Native build (`build/`), 4 threads, tg64, alternating medians of 3 to 5
rounds (`scripts/abm_cfg.sh`). Models are random-weight GGUFs with SmolLM2-135M/360M shapes
(`make_model.py smol135` / `smol360`, plus `layers=` and `vocab=` overrides for ceilings).
Fidelity: `scripts/anvil_fidelity.cpp` feeds a fixed token-id prompt (the synthetic models
have no tokenizer), greedily decodes and dumps logits; `scripts/fidelity.py` compares two dumps.
Random weights can show whether a change is exact, not how much quality an approximation costs:
every "needs real weights" below is waiting on a real SmolLM2 checkpoint.

| Idea | Switch | Result | Fidelity |
|---|---|---|---|
| 53 sliding window + sinks | `MODELANVIL_SWA=<window>` `MODELANVIL_SINKS=<n>` | smol135 Q8_0 at 4k context: 78 to 178 t/s with a 512 window (**2.27x**), 220 t/s with 256 (2.81x); at 2k context 1.48x (512). smol135 Q4_K_M 4k: 2.31x. smol360 Q8_0 4k: 2.04x | bit-exact when window ≥ context; approximate beyond it (4 sinks lower step-0 KL from 0.169 to 0.156 on random weights). Needs real weights |
| 51 vocabulary head | `MODELANVIL_VOCAB_HEAD=<n>` (rounded down to 256) | short context: Q8_0 327 to 395 t/s (**1.21x**), Q4_K_M 238 to 330 t/s (**1.38x**) at 8,192 of 49,152 tokens; same speed as a model built with an 8k vocab | logits of kept tokens exact (max diff 0); other tokens get -inf. Needs real weights for "mass outside the head" |
| 49 early exit (static) | `MODELANVIL_EXIT_LAYER=<n>` | smol135 Q8_0: 286 to 616 t/s at 15 of 30 layers (**2.15x**), 472 t/s at 20 (1.65x) | exact when n = all layers; without a trained exit head the output is a different model, so it's mainly a self-speculative draft (idea 24) |
| 52 adaptive Sieve density | `ggml_anvil_sieve_set_density(d)` from the decode loop; `anvil_fidelity` has `ANVIL_ADAPT_P` and `ANVIL_DENSE_EVERY` | 1.1B Q4_K_M: anvil kernels 60 t/s, Sieve 0.3 70 to 80 t/s; switching costs nothing, but a dense token on the Sieve layout runs at ~40 t/s. 1 in 4 dense: 63 t/s; 1 in 2: 52 to 55 t/s | the policy only beats plain anvil kernels while under about 25% of tokens go dense. Side finding: Sieve's dense prompt path is not bit-exact with stock (step-0 KL 0.018) |
| 54 H2O eviction | not built | at the same KV budget the speed equals idea 53 (decode cost follows the number of cached cells, and new tokens refill evicted cells). It can only win on quality, which random weights can't show | needs real weights; design below |
| 50 Medusa heads | not built | verify cost of k tokens in one pass: smol135 Q8_0 1.17x (2), 1.28x (4), 1.47x (8) a single token; 1.1B Q4_K_M 1.30x / 1.73x / 1.85x | acceptance needs trained heads; see notes |

Stacking 53 and 51 at 4k context: smol135 Q4_K_M 67 to 168 t/s (2.52x). On smol360 Q8_0 the
vocab head added nothing over the window (76 vs 70 t/s, within noise), because the head is a
smaller share of a 360M step.

How 53 works: when the variables are set, plain llama models load as sliding-window models
(every layer, standard window), so llama.cpp uses its existing sliding-window KV cache. That cache holds
window + sinks + one batch of cells instead of the whole context, so decode attention stops
growing with the chat. Sink positions (the first n tokens) are never masked or evicted.
Positions stay absolute (no re-numbering), so this is the simpler "window attention with
sinks" variant, not StreamingLLM's re-positioning.

Notes for the ideas that need real weights:

- 54 (H2O): read the attention probabilities with an eval callback on the non-flash-attention
  path, keep a running score per cell, and evict the lowest-scoring cells with
  `llama_memory_seq_rm(mem, seq, p, p + 1)`. Evicted holes are reused by new tokens, so the
  cache stays at the budget. The callback forces a sync per layer, so compare it against 53
  at the same budget on a real model before building it into the runtime.
- 50 (Medusa): each head needs its own output projection. On a 135M model the output
  matrix is about a fifth of the weights (49k × 576), so three full heads cost more per step than
  the verification saves. Heads should use the idea 51 vocabulary head (8k tokens), which makes
  each head about 6x cheaper. With 3 heads and 1.5 accepted tokens per step, the verify cost
  above gives about 1.9x on smol135. Training the heads belongs in the SLM training recipes.
  Rerun with the idea 22 few-token kernels (zen4 build, flag on, 5 runs): smol135 Q4_K_M
  verifies 2 / 4 / 8 tokens for 1.00x / 1.15x / 2.14x a single step (stock zen4: 0.94x /
  1.09x / 2.13x, but each step is 1.8x slower). 1.1B Q4_K_M: 1.18x / 1.36x / 2.24x (stock
  1.43x / 1.39x / 2.78x). So keep drafts at 4 tokens or fewer; past that the cost doubles.
  With 3 heads and 1.5 accepted tokens per step, that's about 2.2x on smol135 before head cost.
- 49 (adaptive early exit): a per-token exit needs the upper layers' KV for the skipped
  tokens, which a static graph can't skip. The workable version is the static exit as a draft
  plus a full-model verify (self-speculative decoding).

### Group I iteration log

| # | Change | Result | Kept |
|---|---|---|---|
| 1 | Ceilings: models with half the layers / 8k vocab | 1.8 to 1.9x / 1.24x | measurement |
| 2 | Decode vs context depth | 294 t/s at 0, 110 at 2k, 74 at 4k: attention dominates long chats | measurement |
| 3 | Forced sliding window on llama arch | 2.3 to 2.8x at 4k | yes (flagged) |
| 4 | Attention sinks in the window mask and cache size | same speed, lower drift | yes (flagged) |
| 5 | Runtime vocabulary head (view of the output matrix, -inf fill) | 1.21x / 1.38x | yes (flagged) |
| 6 | Unaligned head size (49,151 rows) | broke repacked weights ("Unexpected n block size") | fixed: round down to 256 |
| 7 | Static early exit | 2.15x at half the layers | yes (flagged, draft use) |
| 8 | Runtime Sieve density setter | free switching, dense-on-Sieve tokens 0.65x of anvil | yes (hook only) |


### Group I on real weights (SmolLM2-135M/360M Instruct, Q8_0)

Real checkpoints, copied in from the project owner's machine (Hugging Face is blocked in the sandbox).
Text: the repo's own Markdown docs (~116k words, 6 chunks of 2,048 tokens; perplexity scores
the second half of each chunk, so every scored token sits past a 512 or 1,024 window).
Base: the zen4 build with the flag off. Script: `scripts/klrun.sh`. "Same top-1" = how often the
most likely next token matches the base.

| Config | 135M PPL (base 47.1) | 135M KLD | 135M same top-1 | 360M PPL (base 34.8) | 360M KLD | 360M same top-1 |
|---|---|---|---|---|---|---|
| flag on, nothing else (anvil kernels) | 47.2 | 0.0035 | 96.2% | 34.8 | 0.0024 | 96.2% |
| window 1,024 + 4 sinks | 65.2 | 0.34 | 75.4% | 205.9 | 1.82 | 58.3% |
| window 512 + 4 sinks | 96.3 | 0.74 | 56.8% | 1,106 | 3.48 | 24.3% |
| window 512, no sinks | 92.2 | 0.68 | | 714 | 3.06 | 27.4% |
| window 256 + 4 sinks | 117.0 | 0.94 | | | | |
| vocab head 8,192 | inf | inf | 82.8% | | | |
| vocab head 16,384 | inf | inf | 89.0% | | | |
| vocab head 32,768 | inf | inf | 93.8% | | | 93.8% |
| exit after 25 of 30 layers | 235,794 | 8.4 | | | | |
| exit after 15 of 30 layers | 1.8e10 | 19.4 | | | | |

What this means:

- **53 (sliding window) fails on models not trained for it.** The 2.3 to 2.8x long-context speedup
  costs 2x perplexity on 135M, and the 360M model collapses. Sinks don't help. Here sinks keep
  their absolute positions rather than being re-numbered into the cache, and they only change
  which cells are visible. One fix in this round: the KV row-skipping and mask-reuse shortcuts now
  keep sink cells, though results didn't move. The real route is training: fine-tune with a sliding window
  (group G, training-aware speed) so the model expects it. Then the measured speedup applies.
- **51 (vocabulary head)** changes the top token on 6 to 17% of positions, even at 32k of 49k
  tokens. It is only usable with a miss check (for example, fall back to the full head when the head's
  best renormalised probability is low), or for a model fine-tuned on a domain vocabulary.
- **49 (static early exit)** without a trained exit head is noise, as expected. It only makes
  sense with an exit head trained in ModelAnvil, or as a draft that the full model verifies.
- **Side finding for the kernels:** the flag alone (anvil kernels, no approximations) moves the top
  token on ~4% of positions, with KLD 0.002 to 0.0035 and unchanged perplexity. That is the size of
  Q8_0-vs-F16 rounding noise, but it means "flag on" isn't bit-exact for Q8_0 models.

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

**Update: with the few-token kernel (idea 22, Zen 4 class build).** The kernels thread added
Q4_K/Q6_K kernels that read each weight once for up to 4 tokens. Rerun on that build
(`build-zen4`, AMX off, flag on, 1.1B Q4_K_M target, smol135v32 Q8_0 draft, 5 alternating
rounds, medians):

| | 1 thread | 4 threads |
|---|---|---|
| decode step | 62.0 ms | 20.0 ms |
| verify 4 tokens | 66.8 ms (1.08x a step) | 24.3 ms (1.21x) |
| verify 5 tokens | 72.3 ms (1.17x) | 26.8 ms (1.34x) |
| verify 9 tokens | 228 ms (3.68x) | 67.8 ms (3.38x) |
| draft step | 7.9 ms | 4.3 ms |

Expected speedup = decode step / ((n x draft step + verify(n+1)) / tokens per check), with the
tokens-per-check measured above:

| Draft | n | 1 thread | 4 threads |
|---|---|---|---|
| data-only draft | 3 | 1.71x | 1.34x |
| data-only draft | 4 | 1.57x | 1.19x |
| **distilled draft** | **3** | **1.87x** | **1.46x** |
| distilled draft | 4 | 1.77x | 1.34x |

So speculation now wins, and distillation adds 0.12 to 0.20x on top. Best setting: draft 3
tokens (verify 4, inside the kernel's 4-token sweet spot). Past 4 tokens verify falls back to
the old path (9 tokens = 3.4x a step), so drafts longer than 3 lose. Not covered yet: AMX
builds (the native Xeon build still verifies at 2.7x). Caveat: acceptance comes from the 7M
target / 1.4M draft pair, not a real 1B / 135M pair.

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
| G13 | Rerun on the few-token kernel (idea 22, Zen 4 build) | verify 4 = 1.08x to 1.21x a step; distilled draft, n=3: **1.87x (1 thread), 1.46x (4)** | yes (with idea 22) |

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

## Group H results: decode loop and system (ideas 43 to 48)

Same Xeon (4 vCPU). llama.cpp-side changes are in `llama.cpp-anvil.patch` and only act with
`MODELANVIL_EXPERIMENTAL_KERNELS=1`; each also has its own off switch for A/B (`MODELANVIL_FUSED_SAMPLING=0`,
`MODELANVIL_PARALLEL_REPACK=0`). App-side numbers come from the fixed benchmark (`scripts/inference_bench`,
model `smol-q8` = SmolLM2-135M shapes) or from focused alternating A/B scripts, as noted.

```bash
L=/tmp/k/llama.cpp; cd experiments/fast-inference/sampling   # after scripts/setup.sh
g++ -O3 -march=native -I$L/include -I$L/ggml/include bench_sampling.cpp anvil_topk.cpp -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o /tmp/bench_sampling && /tmp/bench_sampling 151936 0
g++ -O3 -march=native -I$L/include -I$L/common -I$L/ggml/include -I$L/vendor decode_loop.cpp -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o /tmp/decode_loop
MODELANVIL_EXPERIMENTAL_KERNELS=1 /tmp/decode_loop /tmp/k/models/smol135-Q8_0.gguf 4 0 8 128     # make_model.py smol135 / qwen25_05b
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

Re-check after merging groups F, I and J into one tree (2026-12-08): 135M 222.0 -> 233.1 t/s (1.05x); 0.5B
0.99x, 1.03x and 0.98x over three runs, i.e. within noise. Outputs identical in every run.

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
| Zen 4 class, merged tree (2026-12-08) | stock vs parallel | 337 to 347 ms vs 142 to 157 ms | - | logits identical; also on Q8_0 (now repacked 8-row), 135M 58 to 75 vs 51 to 53 ms |

The int8 lm_head copy (appended after the tensor) and Sieve layouts are excluded. Repacking interleaves groups of 8 or 16 rows, and the repacked bytes of rows [r0, r1) sit at the same offset as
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

## Quality on a trained model

Speed numbers above use random weights. To check quality without downloading a
model, we trained the 7M llama from `training/` (WikiText-2, val ppl 38.1) and ran
`training/quality_matrix.sh`: llama-perplexity on the WikiText-2 test set (ctx 256)
for each format, with `MODELANVIL_EXPERIMENTAL_KERNELS` off and on, on the zen4
build (repack path) and the native build (AMX path).

| Format | zen4 off | zen4 on | native off | native on |
|---|---|---|---|---|
| Q8_0 | 37.494 | 37.489 | 37.491 | 37.491 |
| Q4_K_M | 37.674 | 37.674 | 37.678 | 37.678 |
| Q4_K (pure) | 37.926 | 37.926 | 37.929 | 37.929 |
| IQ4_NL (pure) | 37.958 | 37.958 | 37.958 | 37.958 |
| Q4_0 (pure) | 38.379 | 38.379 | 38.379 | 38.379 |

- The anvil kernels do not change quality: on/off differ by at most 0.01%.
- Few-token kernels (ubatch 4, the speculative-verify shape): off 37.683, on 37.680.
- IQ4_NL costs the same as pure Q4_K (+1.2% vs Q4_K_M) and is 1.4-1.85x faster on
  576-wide models (group F). Q4_0 costs +1.9%.
- This model ties embeddings, so the two-pass lm_head (`MODELANVIL_FAST_LMHEAD`) and
  Q6_K output rows are not exercised here.

Sieve (`MODELANVIL_SIEVE_EVAL=1`, Q4_K_M):

| Density | All layers | ffn_down only |
|---|---|---|
| 1.0 | 37.68 | 37.68 |
| 0.7 | 47.36 (+26%) | 37.97 (+0.8%) |
| 0.5 | 87.2 | 38.97 (+3.4%) |
| 0.3 | 315 | 41.95 (+11%) |

Sieve on every matmul is too lossy on a SiLU model. On `ffn_down` only
(`MODELANVIL_SIEVE_ONLY=ffn_down`) density 0.5-0.7 is cheap, and training-aware
sparsity (ReLU + L1, group G: 91% zeros, lossless zero-skip) is the way to reach low
density. The real SmolLM2-135M check (group I, PR 248) agrees: kernels on changes
top-1 on about 4% of positions with unchanged perplexity.
