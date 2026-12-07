#!/usr/bin/env python3
"""Alternating A/B for llama-bench with arbitrary env and args per side.
usage: abx.py ROUNDS 'ENV=1 -t 4 -d 4096' 'ENV=1 -t 4 -d 4096 -fa 1' [-- common llama-bench args]
Each side is a list of KEY=VAL env settings followed by llama-bench args.
Prints median t/s for each side and the B/A ratio (VM is noisy; medians of
alternating rounds cancel drift)."""
import os, shlex, statistics as st, subprocess, sys
B = os.environ.get("BENCH", os.path.expanduser(os.environ.get("WORK", "/tmp/k")) + "/llama.cpp/build-zen4/bin/llama-bench")
rounds = int(sys.argv[1]); sides = sys.argv[2:4]
common = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def parse(s):
    env, args = dict(os.environ), []
    for tok in shlex.split(s):
        if "=" in tok and not tok.startswith("-") and not args: k, v = tok.split("=", 1); env[k] = v
        else: args.append(tok)
    return env, args
cfg = [parse(s) for s in sides]; res = [[], []]
for r in range(rounds):
    for i in (0, 1) if r % 2 == 0 else (1, 0):
        env, args = cfg[i]
        out = subprocess.run([B, *common, *args, "-r", "2", "-o", "csv"], env=env, capture_output=True, text=True).stdout
        row = out.strip().splitlines()[-1].split(",")
        res[i].append(float(row[-2].strip('"')))
a, b = (st.median(x) for x in res)
print(f"A {a:.2f}  B {b:.2f}  B/A {b/a:.3f}x  n={rounds}  A[{min(res[0]):.1f}-{max(res[0]):.1f}] B[{min(res[1]):.1f}-{max(res[1]):.1f}]")
