#!/bin/bash
# Hardware-reach experiments (ideas 55, 56, 58, 60) on whatever machine runs this.
# Used by .github/workflows/fast-inference-hw.yml; also runnable by hand.
#   x86 Linux: 512-bit vs 256-bit Q4_K kernels (Zen 4 tuning, AVX-VNNI/AVX2 reach), thread policy
#   macOS:     Accelerate BLAS prompts, Metal prompts + CPU decode hybrid, thread policy
#   ARM Linux: thread policy
set -eo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
export WORK=${WORK:-/tmp/k}
export QUANTS=${QUANTS:-Q4_K_M}
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
LABEL=${RUNNER_LABEL:-$(uname -sm)}
md() { echo "$@" | tee -a "$SUMMARY"; }
block() { md '```'; "$@" 2>&1 | tee -a "$SUMMARY"; md '```'; }

md "## $LABEL"
if [ "$(uname)" = Darwin ]; then
  block sysctl -n machdep.cpu.brand_string hw.ncpu
else
  block bash -c 'lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core\(s\)|L3"; grep -o -w -E "avx512f|avx512_vnni|avx512vbmi|avx_vnni|amx_int8" /proc/cpuinfo | sort -u | tr "\n" " "; echo'
fi
"$HERE/scripts/setup.sh"
L=$WORK/llama.cpp
M=$WORK/models/llama1b-Q4_K_M.gguf
cd "$HERE"

if [ "$(uname -m)" = x86_64 ]; then
  md "### Q4_K GEMV kernels, 1 thread (ggml = stock kernel this CPU uses)"
  cd kernels
  for arch in native x86-64-v3; do
    cc -O3 -march=$arch -w -DHAVE_GGML -I$L/ggml/include bench_q4k_arm.c anvil_q4k_avx512.c anvil_q4k_avx256.c anvil_ref.c repack_q4k.c \
      -L$L/build/bin -lggml-base -lggml-cpu -lggml -Wl,-rpath,$L/build/bin -lm -o "$WORK/bench_$arch"
    md "-march=$arch, in cache:"; block "$WORK/bench_$arch"
    md "-march=$arch, from RAM:"; block "$WORK/bench_$arch" stream
  done
  cd "$HERE"
  md "### Decode end to end: stock vs anvil (512-bit default; ANVIL_X86_WIDTH=256 forces ymm)"
  export BENCH=$L/build/bin/llama-bench
  for t in 1 $(getconf _NPROCESSORS_ONLN); do
    md "threads=$t default: $(scripts/ab.sh "$M" $t 5)"
    if grep -q -w avx512f /proc/cpuinfo; then md "threads=$t ymm: $(ANVIL_X86_WIDTH=256 scripts/ab.sh "$M" $t 5)"; fi
  done
fi

if [ "$(uname)" = Darwin ]; then
  NP=$(getconf _NPROCESSORS_ONLN)
  ( cd "$L"
    cmake -B build-blas -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build build-blas -j"$NP" --target llama-bench >/dev/null
    cmake -B build-metal -DGGML_NATIVE=ON -DGGML_METAL=ON -DGGML_BLAS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build build-metal -j"$NP" --target llama-bench >/dev/null )
  # Benchmark threads: the larger core cluster (all cores collapses decode on M5 Pro: 18 -> 3-7 t/s).
  P0=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 0); P1=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)
  T=$(( P0 > P1 ? P0 : P1 ))
  [ "$T" -gt 0 ] || T=$NP
  md "### Idea 56: Accelerate BLAS for prompts (CPU only, kernels on, pp t/s / tg t/s)"
  export MODELANVIL_EXPERIMENTAL_KERNELS=1
  block bash -c "for r in 1 2 3; do for b in build build-blas; do echo \"\$b: \$($L/\$b/bin/llama-bench -m $M -t $T -p 64,256,512 -n 32 -r 2 -o csv 2>/dev/null | tail -4 | awk -F, '{printf \"%s \", \$(NF-1)}')\"; done; done"
  md "### Idea 58: Metal prompts + CPU decode (weights on CPU, -ngl 0; op offload sends big batches to the GPU)"
  block "$L/build-metal/bin/llama-bench" --list-devices
  block bash -c "for r in 1 2 3; do for cfg in '-ngl 0 -nopo 1' '-ngl 0 -nopo 0' '-ngl 99'; do echo \"\$cfg: \$($L/build-metal/bin/llama-bench -m $M -t $T \$cfg -p 256 -n 64 -r 2 -o csv 2>/dev/null | tail -2 | awk -F, '{printf \"%s \", \$(NF-1)}')\"; done; done"
  unset MODELANVIL_EXPERIMENTAL_KERNELS
fi

md "### Idea 60: thread count, pinning and spin policy"
block "$WORK/venv/bin/python" -I scripts/thread_policy.py "$M" --rounds 2 --bench "$L/build/bin/llama-bench"
