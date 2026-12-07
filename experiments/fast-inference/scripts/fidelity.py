"""Compare two anvil_fidelity logit dumps: first-step KL and top-1, and how long greedy output agrees.

usage: python3 fidelity.py base.bin test.bin n_vocab
"""
import sys

import numpy as np

base, test, n_vocab = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = np.fromfile(base, dtype=np.float32).reshape(-1, n_vocab)
b = np.fromfile(test, dtype=np.float32).reshape(-1, n_vocab)


def logp(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


pa, pb = logp(a[0].astype(np.float64)), logp(b[0].astype(np.float64))
finite = np.isfinite(pb)
outside = float(np.exp(pa[~finite]).sum())  # base probability the test run can never pick
pa_in = pa[finite] - np.log(np.exp(pa[finite]).sum())  # base, renormalised over what the test can pick
kl = float(np.sum(np.exp(pa_in) * (pa_in - pb[finite])))
same = np.argmax(a, 1) == np.argmax(b, 1)
prefix = int(np.argmin(same)) if not same.all() else len(same)
print(f"step0 KL {kl:.5f} (+{outside:.3f} base mass outside)  top1 same {bool(same[0])}  greedy agree {prefix}/{len(same)} steps  "
      f"max|dlogit| step0 {float(np.max(np.abs(a[0] - b[0])[finite])):.4f}")
