#!/bin/bash
# Idea 59: build the WebAssembly (SIMD128) benchmark and run it in Node.
# Needs emcc (tested with Ubuntu's emscripten 3.1.6) and a patched llama.cpp tree from setup.sh.
# usage: wasm/build.sh MODEL.gguf [n_prompt] [n_gen]
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
L=${WORK:-/tmp/k}/llama.cpp
cd "$L"
emcmake cmake -B build-wasm -DLLAMA_WASM_MEM64=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DGGML_OPENMP=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_HTML=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build-wasm -j"$(getconf _NPROCESSORS_ONLN)" --target llama >/dev/null
B=build-wasm
em++ -O3 -msimd128 -w "$HERE/wasm_bench.cpp" -Iinclude -Iggml/include \
  $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a \
  -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sENVIRONMENT=node -sWASM_ASYNC_COMPILATION=0 \
  -o "$B/wasm_bench.js"
[ -n "$1" ] && node "$B/wasm_bench.js" "$1" "${2:-64}" "${3:-32}" 1
