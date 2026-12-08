import numpy as np, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/tmp/opencode")
from llmweights import Model

M = Model("/tmp/opencode/models/qwen3-8b")
W = M.get("model.layers.18.mlp.gate_proj.weight")[2048:3072, 1024:2048].astype(np.float32)
print("crop", W.shape, "std", W.std(), "mean", W.mean())

rowz = (W - W.mean(1, keepdims=True)) / (W.std(1, keepdims=True) + 1e-9)

fig, ax = plt.subplots(3, 2, figsize=(13, 15), facecolor="#111")
for a in ax.ravel(): a.set_facecolor("#111"); a.tick_params(colors="#888")

v = np.percentile(np.abs(W), 99)
ax[0,0].imshow(W, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
ax[0,0].set_title("W crudo (Qwen3-8B · layer18 · gate_proj)", color="#eee", fontsize=11)

ax[0,1].imshow(rowz, cmap="RdBu_r", vmin=-4, vmax=4, interpolation="nearest")
ax[0,1].set_title("normalizado por fila (z-score)", color="#eee", fontsize=11)

ax[1,0].imshow(np.sign(W), cmap="gray", interpolation="nearest", vmin=-1, vmax=1)
ax[1,0].set_title("signo — 50/50 seria ruido puro", color="#eee", fontsize=11)

P = np.abs(np.fft.fftshift(np.fft.fft2(rowz - rowz.mean())))
ax[1,1].imshow(np.log1p(P), cmap="inferno", interpolation="nearest")
ax[1,1].set_title("espectro 2D (log) — plano = ruido, picos = estructura", color="#eee", fontsize=11)

ax[2,0].hist(W.ravel(), bins=300, color="#6cf", log=True, density=True, alpha=.85)
x = np.linspace(-.06, .06, 300)
ax[2,0].plot(x, np.exp(-x**2/(2*W.std()**2))/(W.std()*np.sqrt(2*np.pi)), color="#f66", lw=1.2)
ax[2,0].set_title(f"histograma (log) · std={W.std():.4f} · rojo=gaussiana", color="#eee", fontsize=11)

lags = np.arange(0, 65)
ac_r = [np.corrcoef(W[:, :-l].ravel(), W[:, l:].ravel())[0,1] if l else 1.0 for l in lags]
ac_c = [np.corrcoef(W[:-l, :].ravel(), W[l:, :].ravel())[0,1] if l else 1.0 for l in lags]
ax[2,1].plot(lags, ac_r, color="#6cf", label="entre columnas")
ax[2,1].plot(lags, ac_c, color="#fc6", label="entre filas")
ax[2,1].axhline(0, color="#555", lw=.8); ax[2,1].axhline(0.001, color="#f66", ls=":", lw=.8)
ax[2,1].set_ylim(-0.005, 0.02); ax[2,1].legend(facecolor="#111", labelcolor="#ccc", fontsize=9)
ax[2,1].set_title("autocorrelacion (ruido = 0, banda roja = umbral)", color="#eee", fontsize=11)

plt.tight_layout()
plt.savefig("/tmp/opencode/weights.png", dpi=110, facecolor="#111")
print("OK /tmp/opencode/weights.png", 13*110, 15*110)

sig = (np.sign(W) > 0).mean()
print(f"\nsigno positivo: {sig:.4f}  (ruido perfecto = 0.5)  desvio={(sig-0.5):+.4f}")
print(f"autocorr global (fila): {np.corrcoef(W[:,:-1].ravel(), W[:,1:].ravel())[0,1]:+.6f}")
print(f"autocorr global (col):  {np.corrcoef(W[:-1,:].ravel(), W[1:,:].ravel())[0,1]:+.6f}")
P = np.abs(np.fft.fft2(rowz - rowz.mean()))
print(f"espectro: max={P.max():.1f} mediana={np.median(P):.1f} ratio={P.max()/np.median(P):.1f} (ruido ~5-10)")
