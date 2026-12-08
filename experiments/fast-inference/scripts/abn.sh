#!/bin/bash
# usage: abn.sh model threads rounds "label=ENV ..." ...  -> medians per config, alternating
B=${BENCH:-/tmp/k/llama.cpp/build-zen4/bin/llama-bench}; m=$1; t=$2; R=$3; shift 3
for i in $(seq $R); do for cfg in "$@"; do
  lab=${cfg%%=*}; envs=${cfg#*=}
  v=$(env $envs $B -m $m -t $t -p 0 -n 64 -r 1 -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
  echo "$lab $v"; done; done | python3 -c "
import sys,statistics as s
d={}
for l in sys.stdin:
    k,v=l.split(); d.setdefault(k,[]).append(float(v))
base=None
for k,v in d.items():
    m=s.median(v); base=base or m
    print(f'{k:10s} median {m:6.2f} t/s  ({m/base:.2f}x first)  range {min(v):.1f}-{max(v):.1f}  n={len(v)}')"
