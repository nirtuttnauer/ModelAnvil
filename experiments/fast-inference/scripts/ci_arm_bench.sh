#!/bin/bash
# ARM benchmark used by .github/workflows/fast-inference-arm.yml (also runs by hand on any
# ARM Mac or Linux box): kernel correctness + microbenchmarks, logits vs stock ggml,
# end-to-end decode with MODELANVIL_EXPERIMENTAL_KERNELS off vs on.
# Writes Markdown to $GITHUB_STEP_SUMMARY when set (else stdout only).
set -eo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
export WORK=${WORK:-/tmp/k}
export QUANTS=${QUANTS:-Q4_K_M}
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
LABEL=${RUNNER_LABEL:-$(uname -sm)}
say() { echo "$@" | tee -a "$SUMMARY"; }

echo "## CPU ($LABEL)" >> "$SUMMARY"
if [ "$(uname)" = Darwin ]; then
  sysctl -n machdep.cpu.brand_string hw.ncpu | tee -a "$SUMMARY"
  sysctl hw.optional.arm.FEAT_DotProd hw.optional.arm.FEAT_I8MM hw.optional.arm.FEAT_SME 2>/dev/null | tee -a "$SUMMARY" || true
else
  lscpu | grep -E "Model name|^CPU\(s\)|Flags" | cut -c1-200 | tee -a "$SUMMARY"
fi

"$HERE/scripts/setup.sh"
L=$WORK/llama.cpp
cd "$HERE/kernels"
for pf in 0 2; do
  cc -O3 -mcpu=native -DHAVE_GGML -DANVIL_PF_DIST=$pf -I$L/ggml/include bench_q4k_arm.c anvil_q4k_neon.c anvil_ref.c repack_q4k.c \
    -L$L/build/bin -lggml-base -lggml-cpu -lggml -Wl,-rpath,$L/build/bin -lm -o "$WORK/bench_arm_pf$pf"
done
for mode in cache stream; do
  echo "### Kernel microbenchmark, $mode ($LABEL)" >> "$SUMMARY"; echo '```' >> "$SUMMARY"
  "$WORK/bench_arm_pf0" $mode | tee -a "$SUMMARY"; echo '```' >> "$SUMMARY"
done
echo "### Same with software prefetch distance 2, stream ($LABEL)" >> "$SUMMARY"; echo '```' >> "$SUMMARY"
"$WORK/bench_arm_pf2" stream | tee -a "$SUMMARY"; echo '```' >> "$SUMMARY"

c++ -O2 -w logits_check.cpp -I$L/include -I$L/ggml/include -L$L/build/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,$L/build/bin -o "$L/build/bin/logits_check"
M=$WORK/models/llama1b-Q4_K_M.gguf
MODELANVIL_EXPERIMENTAL_KERNELS=0 "$L/build/bin/logits_check" "$M" "$WORK/lg0.bin" 2>/dev/null
MODELANVIL_EXPERIMENTAL_KERNELS=1 "$L/build/bin/logits_check" "$M" "$WORK/lga.bin" 2>/dev/null
ANVIL_NEON_VARIANT=b MODELANVIL_EXPERIMENTAL_KERNELS=1 "$L/build/bin/logits_check" "$M" "$WORK/lgb.bin" 2>/dev/null
"$WORK/venv/bin/python" -I - <<'PY' | tee -a "$SUMMARY"
import numpy as np, os
w = os.environ["WORK"]
a = np.fromfile(f"{w}/lg0.bin", dtype=np.float32).reshape(32, -1)
for name in ("lgb", "lga"):
    b = np.fromfile(f"{w}/{name}.bin", dtype=np.float32).reshape(32, -1)
    print(f"logits {name}: max abs diff {abs(a - b).max():.4f} (range {a.min():.2f}..{a.max():.2f}), argmax agree {(a.argmax(1) == b.argmax(1)).mean():.2f}")
PY

cd "$HERE"
N=$(getconf _NPROCESSORS_ONLN)
export BENCH=$L/build/bin/llama-bench
echo "### Decode tg64, Q4_K_M 1.1B ($LABEL)" >> "$SUMMARY"
for t in 1 $N; do
  say "threads=$t variant A (default): $(scripts/ab.sh "$M" $t 5)"
  say "threads=$t variant B: $(ANVIL_NEON_VARIANT=b scripts/ab.sh "$M" $t 5)"
done
echo "### Auto-tuner ($LABEL)" >> "$SUMMARY"
"$WORK/venv/bin/python" -I scripts/autotune.py "$M" --cache "$WORK/tune.json" --budget 60 | tee -a "$SUMMARY"
