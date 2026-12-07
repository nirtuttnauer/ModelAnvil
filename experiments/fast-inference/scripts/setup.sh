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
     "$HERE"/kernels/anvil_amx_q4k.c "$HERE"/kernels/anvil_amx_q6k.c \
     "$HERE"/kernels/anvil_sieve.h "$HERE"/kernels/anvil_sieve.c \
     "$HERE"/kernels/anvil_attn.h "$HERE"/kernels/anvil_attn_decode.c \
     "$WORK/llama.cpp/ggml/src/ggml-cpu/arch/x86/"
  cp "$HERE"/kernels/anvil_kernels.h "$HERE"/kernels/anvil_ref.c "$HERE"/kernels/anvil_q4k_neon.c \
     "$WORK/llama.cpp/ggml/src/ggml-cpu/arch/arm/"
fi
NPROC=$(getconf _NPROCESSORS_ONLN)
cd "$WORK/llama.cpp"
cmake -B build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j"$NPROC" --target llama-bench llama-quantize
# ARM (Apple Silicon, Graviton, Snapdragon): the native build is all we need.
if [ "$(uname -m)" = "x86_64" ]; then
cmake -B build-zen4 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON -DGGML_AMX_INT8=OFF \
  -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-zen4 -j"$NPROC" --target llama-bench
fi
python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q gguf numpy
cd "$WORK/models"
[ -f llama1b-f16.gguf ] || "$WORK/venv/bin/python" -I "$HERE/scripts/make_model.py" llama1b-f16.gguf llama1b
for q in ${QUANTS:-Q4_K_M Q8_0 Q4_0}; do
  [ -f llama1b-$q.gguf ] || "$WORK/llama.cpp/build/bin/llama-quantize" llama1b-f16.gguf llama1b-$q.gguf $q >/dev/null
done
# 135M-class small model (hidden size 576, like the SLMs ModelAnvil trains)
[ -f smol135m-f16.gguf ] || "$WORK/venv/bin/python" -I "$HERE/scripts/make_model.py" smol135m-f16.gguf smol135m
for q in Q4_K_M Q4_0; do
  [ -f smol135m-$q.gguf ] || "$WORK/llama.cpp/build/bin/llama-quantize" smol135m-f16.gguf smol135m-$q.gguf $q >/dev/null
done
echo "ready: $WORK/llama.cpp/build/bin/llama-bench (+ build-zen4 on x86), models in $WORK/models"
