import sys, numpy as np
f, N, U, H, HK, D = sys.argv[1], *map(int, sys.argv[2:7])
raw = open(f, "rb").read(); o = 0
def take(dt, n):
    global o; a = np.frombuffer(raw, dt, n, o); o += a.nbytes; return a
q = take(np.float32, D*H).reshape(H, D).astype(np.float64)
k = take(np.float16, D*N*HK).reshape(HK, N, D).astype(np.float64)
v = take(np.float16, D*N*HK).reshape(HK, N, D).astype(np.float64)
m = take(np.float16, N).astype(np.float64)
out = take(np.float32, D*H).reshape(H, D)
G = H // HK; ref = np.zeros((H, D))
for h in range(H):
    s = k[h // G] @ q[h] / np.sqrt(D) + m; s -= s.max(); p = np.exp(s); ref[h] = p @ v[h // G] / p.sum()
print(f"max abs err vs float64 reference {np.abs(out - ref).max():.2e}")
