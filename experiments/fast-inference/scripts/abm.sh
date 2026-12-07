#!/bin/bash
# usage: abm.sh threads rounds model.gguf ...  -> decode medians per model, alternating rounds
# BENCH=llama-bench path; extra env (e.g. MODELANVIL_EXPERIMENTAL_KERNELS=1) passes through.
B=${BENCH:-/tmp/k/llama.cpp/build-zen4/bin/llama-bench}; t=$1; R=$2; shift 2
for i in $(seq $R); do for m in "$@"; do
  v=$($B -m $m -t $t -p 0 -n ${N:-64} -r 1 -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
  echo "$(basename $m .gguf) $v"; done; done | python3 -c "
import sys,statistics as s
d={}
for l in sys.stdin:
    k,v=l.split(); d.setdefault(k,[]).append(float(v))
base=None
for k,v in d.items():
    m=s.median(v); base=base or m
    print(f'{k:22s} median {m:7.2f} t/s  ({m/base:.2f}x first)  range {min(v):.1f}-{max(v):.1f}  n={len(v)}')"
