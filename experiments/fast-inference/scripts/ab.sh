#!/bin/bash
# usage: ab.sh model threads rounds  -> median tg64 with flag off/on (alternating to cancel drift)
B=${BENCH:-${WORK:-/tmp/k}/llama.cpp/build-zen4/bin/llama-bench}
m=$1; t=$2; R=${3:-8}
for i in $(seq $R); do for e in 0 1; do
  v=$(MODELANVIL_EXPERIMENTAL_KERNELS=$e $B -m $m -t $t -p 0 -n 64 -r 2 -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
  echo "$e $v"; done; done | python3 -c "
import sys,statistics as s
d={'0':[],'1':[]}
for l in sys.stdin:
    k,v=l.split(); d[k].append(float(v))
a,b=s.median(d['0']),s.median(d['1'])
print(f'off {a:.2f} t/s  on {b:.2f} t/s  speedup {b/a:.3f}x  (n={len(d[\"0\"])}, off range {min(d[\"0\"]):.1f}-{max(d[\"0\"]):.1f}, on range {min(d[\"1\"]):.1f}-{max(d[\"1\"]):.1f})')"
