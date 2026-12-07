import sys, numpy as np
a = np.fromfile(sys.argv[1], np.float32).reshape(32, -1); b = np.fromfile(sys.argv[2], np.float32).reshape(32, -1)
d = np.abs(a - b)
print(f"max abs {d.max():.4f}  mean abs {d.mean():.5f}  logit range {a.min():.2f}..{a.max():.2f}  argmax agree {np.mean(a.argmax(1)==b.argmax(1))*100:.0f}%")
