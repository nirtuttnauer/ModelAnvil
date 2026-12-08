#!/bin/bash
# Reproduce the fast-inference experiments in a fresh Linux box.
# Builds pinned llama.cpp twice: baseline-native (uses AMX on Intel Xeon) and a
# Zen 4 class AVX-512 build with the ModelAnvil kernels patched in, then writes
# random-weight GGUF models with real shapes (Hugging Face may be unreachable).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-/tmp/k}
LLAMA_COMMIT=56354d960f6da37d0de1d52f3cc5254b24298423
mkdir -p "$WORK/models"
if [ ! -d "$WORK/llama.cpp" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
  git -C "$WORK/llama.cpp" checkout "$LLAMA_COMMIT"
  git -C "$WORK/llama.cpp" apply "$HERE/llama.cpp-anvil.patch"
  git -C "$WORK/llama.cpp" apply "$HERE/llama.cpp-anvil-memattn.patch"   # huge pages + decode attention
  cp "$HERE"/kernels/anvil_kernels.h "$HERE"/kernels/anvil_ref.c "$HERE"/kernels/anvil_q4k_avx512.c \
     "$HERE"/kernels/anvil_amx_q4k.c "$HERE"/kernels/anvil_amx_q6k.c "$HERE"/kernels/anvil_amx_nt.c "$HERE"/kernels/anvil_q4k_avx256.c \
     "$HERE"/kernels/anvil_sieve.h "$HERE"/kernels/anvil_sieve.c \
     "$HERE"/kernels/anvil_q4b32_avx512.c "$HERE"/kernels/anvil_x8_avx512.c \
     "$HERE"/kernels/anvil_q5k_x8_avx512.c "$HERE"/kernels/anvil_avxvnni.c \
     "$HERE"/kernels/anvil_attn.h "$HERE"/kernels/anvil_attn_decode.c \
     "$HERE"/kernels/anvil_tq2.h "$HERE"/kernels/anvil_tq2.c \
     "$WORK/llama.cpp/ggml/src/ggml-cpu/arch/x86/"
  cp "$HERE"/kernels/anvil_kernels.h "$HERE"/kernels/anvil_ref.c "$HERE"/kernels/anvil_q4k_neon.c \
     "$WORK/llama.cpp/ggml/src/ggml-cpu/arch/arm/"
  cp "$HERE"/sampling/anvil_topk.h "$HERE"/sampling/anvil_topk.cpp "$WORK/llama.cpp/common/"
fi
NPROC=$(getconf _NPROCESSORS_ONLN)
cd "$WORK/llama.cpp"
cmake -B build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j"$NPROC" --target llama-bench llama-quantize llama-perplexity llama-speculative llama-common
# ARM (Apple Silicon, Graviton, Snapdragon): the native build is all we need.
if [ "$(uname -m)" = "x86_64" ]; then
cmake -B build-zen4 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON -DGGML_AMX_INT8=OFF \
  -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-zen4 -j"$NPROC" --target llama-bench
# Intel Core 12th gen+ class: AVX2 + AVX-VNNI, no AVX-512 (runs the anvil 256-bit kernels).
cmake -B build-avxvnni -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX_VNNI=ON -DGGML_AVX512=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-avxvnni -j"$NPROC" --target llama-bench
fi
python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q gguf numpy
cd "$WORK/models"
for m in ${MODELS:-llama1b smol135}; do
  [ -f $m-f16.gguf ] || "$WORK/venv/bin/python" -I "$HERE/scripts/make_model.py" $m-f16.gguf $m
  for q in ${QUANTS:-Q4_K_M Q8_0 Q4_0 Q5_0 Q5_K_M IQ4_NL}; do
    [ -f $m-$q.gguf ] || "$WORK/llama.cpp/build/bin/llama-quantize" $m-f16.gguf $m-$q.gguf $q >/dev/null
  done
done
# 135M-class small model (hidden size 576, like the SLMs ModelAnvil trains)
[ -f smol135m-f16.gguf ] || "$WORK/venv/bin/python" -I "$HERE/scripts/make_model.py" smol135m-f16.gguf smol135m
for q in Q4_K_M Q4_0; do
  [ -f smol135m-$q.gguf ] || "$WORK/llama.cpp/build/bin/llama-quantize" smol135m-f16.gguf smol135m-$q.gguf $q >/dev/null
done
echo "ready: $WORK/llama.cpp/build/bin/llama-bench (+ build-zen4, build-avxvnni on x86), models in $WORK/models"
