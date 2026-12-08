import numpy as np, sys, time
sys.path.insert(0, "/tmp/opencode")
from llmweights import Model

rng = np.random.RandomState(0)
M = Model("/tmp/opencode/models/qwen3-8b")
W = M.get("model.layers.18.mlp.gate_proj.weight")[:4096].astype(np.float32)
mx = np.abs(W).max(1, keepdims=True); mx[mx == 0] = 1
Q = (np.clip(np.round(W / (mx / 7)), -8, 7).astype(np.int8) + 8)   # 0..15
R, C = Q.shape
print(f"tensor {Q.shape}  ({R*C/1e6:.1f}M pesos)")

LAGS = list(range(1, 17)) + [32, 64, 128, 256, 512]
MAXL = max(LAGS); D = len(LAGS) * 16

def sample(rows, n):
    ri = rng.choice(rows, n)
    ci = rng.randint(MAXL, C, n)
    X = np.zeros((n, D), np.float32)
    for k, l in enumerate(LAGS):
        X[np.arange(n), k*16 + Q[ri, ci - l]] = 1.0
    return X, Q[ri, ci].astype(np.int64)

tr_rows = np.arange(0, R, 2); te_rows = np.arange(1, R, 2)
Xtr, Ytr = sample(tr_rows, 300_000)
Xte, Yte = sample(te_rows, 60_000)

def h_bits(y):
    p = np.bincount(y, minlength=16) + 0.5; p /= p.sum()
    return float(-np.mean(np.log2(p[y])))

def run(Xtr, Ytr, Xte, Yte, hidden=256, epochs=10, bs=512, lr=1e-3, tag=""):
    W1 = (rng.randn(D, hidden) * np.sqrt(2/D)).astype(np.float32); b1 = np.zeros(hidden, np.float32)
    W2 = (rng.randn(hidden, 16) * np.sqrt(2/hidden)).astype(np.float32); b2 = np.zeros(16, np.float32)
    ps = [W1, b1, W2, b2]; ms = [np.zeros_like(p) for p in ps]; vs = [np.zeros_like(p) for p in ps]
    t = 0; n = len(Ytr)
    for ep in range(epochs):
        perm = rng.permutation(n); tot = 0
        for i in range(0, n, bs):
            idx = perm[i:i+bs]; x = Xtr[idx]; y = Ytr[idx]; B = len(idx)
            h = x @ W1 + b1; h = np.maximum(h, 0); o = h @ W2 + b2
            o -= o.max(1, keepdims=True); e = np.exp(o); p = e / e.sum(1, keepdims=True)
            tot += -np.log2(p[np.arange(B), y] + 1e-12).sum()
            g = p; g[np.arange(B), y] -= 1; g /= B
            gW2 = h.T @ g; gb2 = g.sum(0); gh = (g @ W2.T) * (h > 0)
            gW1 = x.T @ gh; gb1 = gh.sum(0)
            t += 1
            for j, gr in enumerate([gW1, gb1, gW2, gb2]):
                ms[j] = 0.9*ms[j] + 0.1*gr; vs[j] = 0.999*vs[j] + 0.001*gr*gr
                ps[j] -= lr * (ms[j]/(1-0.9**t)) / (np.sqrt(vs[j]/(1-0.999**t)) + 1e-8)
        o = np.maximum(Xte @ W1 + b1, 0) @ W2 + b2
        o -= o.max(1, keepdims=True); e = np.exp(o); p = e/e.sum(1, keepdims=True)
        te = float(-np.mean(np.log2(p[np.arange(len(Yte)), Yte] + 1e-12)))
        print(f"  {tag} ep{ep+1:2d}  train={tot/n:.4f}  test={te:.4f} bits/peso", flush=True)
    return te

base = h_bits(Yte)
print(f"\nmarginal (linea base): {base:.4f} bits/peso")
print("\n=== PREDICTOR CON CONTEXTO (22 lags) ===")
best = run(Xtr, Ytr, Xte, Yte, tag="real")
print("\n=== CONTROL: etiquetas mezcladas (deberia quedar en la marginal) ===")
run(Xtr, rng.permutation(Ytr), Xte, Yte, epochs=3, tag="ctrl")
print(f"\nRESULTADO: marginal={base:.4f}  mejor={best:.4f}  ganancia={(base-best)/base*100:+.3f}%")
