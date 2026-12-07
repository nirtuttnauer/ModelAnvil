#!/bin/bash
# usage: ppl.sh CKPT.pt TYPE [ENV=...]  -> llama.cpp perplexity of the checkpoint quantized to TYPE
# TYPE: F32 or any llama-quantize type; all linear weights use TYPE (--pure), the tied
# embedding/output matrix stays Q8_0 so every variant is compared on the same footing.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); L=${L:-/tmp/k/llama.cpp/build/bin}; PY=${PY:-/tmp/tv/bin/python}
ck=$1; ty=$2; shift 2
n=$(basename "$ck" .pt); d=$(dirname "$ck")
[ -f "$d/$n-F32.gguf" ] || $PY -I "$HERE/export_gguf.py" "$ck" "$d/$n-F32.gguf" > /dev/null
m="$d/$n-F32.gguf"
if [ "$ty" != F32 ]; then
  m="$d/$n-$ty.gguf"
  [ -f "$m" ] || $L/llama-quantize --pure --token-embedding-type q8_0 "$d/$n-F32.gguf" "$m" "$ty" 2 > /dev/null 2>&1
fi
env "$@" $L/llama-perplexity -m "$m" -f ${TEXT:-/tmp/data/test-300k.txt} -c 256 -b 256 -t ${T:-4} 2>&1 | grep -o "Final estimate: PPL = [0-9.]* +/- [0-9.]*" | sed "s|^|$n $ty $* |"
