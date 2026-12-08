#!/bin/bash
# usage: abm_cfg.sh threads rounds "label|model.gguf|extra llama-bench args|ENV=..." ...
# Alternating medians of decode t/s (tg64 unless extra args change it) across different models or
# llama-bench arguments, e.g. a full model vs the same shapes with fewer layers or a smaller vocab.
B=${BENCH:-/tmp/k/llama.cpp/build/bin/llama-bench}; t=$1; R=$2; shift 2
for i in $(seq $R); do for cfg in "$@"; do
  IFS='|' read -r lab m args envs <<< "$cfg"
  v=$(env $envs $B -m $m -t $t -p 0 -n 64 -r 1 $args -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
  echo "$lab $v"; done; done | python3 -c "
import sys,statistics as s
d={}
for l in sys.stdin:
    k,v=l.split(); d.setdefault(k,[]).append(float(v))
base=None
for k,v in d.items():
    m=s.median(v); base=base or m
    print(f'{k:24s} median {m:7.2f} t/s  ({m/base:.2f}x first)  range {min(v):.1f}-{max(v):.1f}  n={len(v)}')"
