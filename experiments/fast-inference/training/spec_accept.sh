#!/bin/bash
# usage: spec_accept.sh TARGET.gguf DRAFT.gguf [n_max] -> greedy speculative acceptance over 12 WikiText-2 test prompts
L=${L:-/tmp/k/llama.cpp/build/bin}; tgt=$1; dft=$2; nmax=${3:-4}
python3 -c "
import random
lines=[l.strip() for l in open('/tmp/data/wt2-test.txt',encoding='utf-8') if len(l) > 600 and not l.strip().startswith('=')]
random.seed(0)
for l in random.sample(lines,12): print(l[:300].replace('\n',' '))" > /tmp/spec_prompts.txt
tot_d=0; tot_a=0
while IFS= read -r p; do
  out=$($L/llama-speculative -m "$tgt" -md "$dft" -p "$p" -n 96 --spec-draft-n-max $nmax --spec-draft-n-min 0 --temp 0 -t 2 -td 2 -c 512 2>&1)
  d=$(echo "$out" | grep -o "n_drafted = [0-9]*" | grep -o "[0-9]*$"); a=$(echo "$out" | grep -o "n_accept  = [0-9]*" | grep -o "[0-9]*$")
  tot_d=$((tot_d + ${d:-0})); tot_a=$((tot_a + ${a:-0}))
done < /tmp/spec_prompts.txt
python3 -c "print(f'$(basename $dft) n_max=$nmax drafted $tot_d accepted $tot_a rate {${tot_a}/max(1,${tot_d}):.3f}')"
