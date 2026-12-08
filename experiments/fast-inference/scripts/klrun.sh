#!/bin/bash
# Quality of experimental switches vs a stock run, on real weights.
# Make the base once: llama-perplexity -m MODEL -f TEXT -c CTX --chunks N --kl-divergence-base base.bin (flag off)
# usage: klrun.sh model base.bin ctx "label|ENV ..." ...  (the flag is set for every config)
P=${PERPLEXITY:-/tmp/k/llama.cpp/build-zen4/bin/llama-perplexity}; M=$1; B=$2; C=$3; shift 3
for cfg in "$@"; do IFS='|' read -r lab envs <<< "$cfg"
  out=$(env MODELANVIL_EXPERIMENTAL_KERNELS=1 $envs $P -m $M -c $C -t 4 --kl-divergence-base $B --kl-divergence 2>&1)
  ppl=$(echo "$out" | grep -m1 "Mean PPL(Q)" | awk '{print $4}')
  kld=$(echo "$out" | grep -m1 "Mean    KLD" | awk '{print $3}')
  top=$(echo "$out" | grep "^Same top p" | tail -1 | awk "{print \$4}")
  echo "$lab  PPL $ppl  KLD $kld  same-top1 $top%"
done
