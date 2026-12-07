"""max |a-b| over logits files, plus the logit range for scale. usage: compare_logits.py a.bin b.bin [c.bin]"""
import sys, numpy as np
f = [np.fromfile(p, dtype=np.float32) for p in sys.argv[1:]]
print(f"range {f[0].min():.3f}..{f[0].max():.3f}  max|on-off| {np.abs(f[1]-f[0]).max():.4f}  mean {np.abs(f[1]-f[0]).mean():.5f}")
if len(f) > 2: print(f"reference pair (other stock backend) max {np.abs(f[2]-f[0]).max():.4f}  mean {np.abs(f[2]-f[0]).mean():.5f}")
