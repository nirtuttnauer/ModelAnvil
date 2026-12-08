#!/bin/bash
# Quality of the experimental kernels on a trained model (perplexity, WikiText-2 test, ctx 256).
# usage: quality_matrix.sh MODEL-F32.gguf   (BZ / BN = zen4 / native build bin dirs)
set -uo pipefail
m=$1; d=$(dirname "$m"); n=$(basename "$m" -F32.gguf)
BZ=${BZ:-/tmp/mainll/build-zen4/bin}; BN=${BN:-/tmp/mainll/build/bin}; TEXT=${TEXT:-/tmp/data/test-300k.txt}
q() { [ -f "$d/$n-$1.gguf" ] || $BZ/llama-quantize $2 "$m" "$d/$n-$1.gguf" ${3:-$1} >/dev/null 2>&1; echo "$d/$n-$1.gguf"; }
ppl() { local b=$1 f=$2; shift 2; env "$@" $b/llama-perplexity -m "$f" -f "$TEXT" -c 256 -b 256 ${UB:-} -t 4 2>&1 | grep -o "PPL = [0-9.]* +/- [0-9.]*" | tail -1; }
K=MODELANVIL_EXPERIMENTAL_KERNELS=1
for spec in "Q8_0||Q8_0" "Q4_K_M||Q4_K_M" "Q4_K|--pure|Q4_K" "IQ4_NL|--pure|IQ4_NL" "Q4_0|--pure|Q4_0" "Q4_Kq6out|--pure --output-tensor-type q6_K|Q4_K"; do
  IFS='|' read -r tag flags ty <<< "$spec"; f=$(q "$tag" "$flags" "$ty")
  echo "$tag zen4 off: $(ppl $BZ $f X=1) | zen4 on: $(ppl $BZ $f $K) | native off: $(ppl $BN $f X=1) | native on: $(ppl $BN $f $K)"
done
f=$(q Q4_K_M "" Q4_K_M)
echo "few-token (ubatch 4) Q4_K_M zen4: off $(UB='-ub 4' ppl $BZ $f $K MODELANVIL_FEW_TOKEN=0) | on $(UB='-ub 4' ppl $BZ $f $K) | native on $(UB='-ub 4' ppl $BN $f $K)"
for dd in 1.0 0.7 0.5 0.4 0.3 0.2; do
  echo "sieve Q4_K_M density $dd: $(ppl $BZ $f $K MODELANVIL_SIEVE_DENSITY=$dd MODELANVIL_SIEVE_EVAL=1)"
done
