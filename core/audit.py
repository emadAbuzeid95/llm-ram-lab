"""audit.py - auditoria generica de pesos. Uso: python3 audit.py <dir_modelo>"""
import json, sys, os, re, hashlib
import numpy as np
sys.path.insert(0, "/tmp/opencode")
from llmweights import Model

RE = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight$")

def qerr(W, bits, max_rows=3584):
    if W.shape[0] > max_rows:
        W = W[::max(1, W.shape[0]//max_rows)]
    mx = np.abs(W).max(axis=1, keepdims=True); mx[mx == 0] = 1
    step = mx / (2**(bits-1) - 1)
    q = np.round(W/step)*step
    return float(np.linalg.norm(W-q)/np.linalg.norm(W))

def stable_rank(W, iters=25):
    X = W.astype(np.float32)
    v = np.random.RandomState(0).randn(X.shape[1]).astype(np.float32); v /= np.linalg.norm(v)
    for _ in range(iters):
        u = X @ v; u /= np.linalg.norm(u)+1e-12
        v = X.T @ u; v /= np.linalg.norm(v)+1e-12
    s = float(np.linalg.norm(X @ v))
    fro2 = float(np.linalg.norm(X))**2
    return fro2 / max(s*s, 1e-12)

d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json")))
M = Model(d); names = M.names()
L, H = cfg["num_hidden_layers"], cfg["hidden_size"]
print(f"MODELO {cfg.get('model_type')}  L={L} d={H} dff={cfg.get('intermediate_size')} "
      f"V={cfg.get('vocab_size')} heads={cfg.get('num_attention_heads')}/{cfg.get('num_key_value_heads')} "
      f"tied={cfg.get('tie_word_embeddings')}  tensor={cfg.get('torch_dtype')}")

tot = sum(M.bytes(n) for n in names)
by = {}
for n in names:
    m = RE.search(n)
    k = f"{m.group(2)}.{m.group(3)}" if m else ("embed" if "embed_tokens" in n else "lm_head" if "lm_head" in n else "norm")
    by[k] = by.get(k, 0) + M.bytes(n)
print(f"\n=== INVENTARIO  total {tot/1e9:.2f} GB ===")
for k, v in sorted(by.items(), key=lambda x: -x[1]):
    print(f"  {k:<22} {v/1e9:7.3f} GB  {100*v/tot:5.1f}%")
mlp = sum(v for k, v in by.items() if k.startswith("mlp"))
att = sum(v for k, v in by.items() if k.startswith("self_attn"))
print(f"\n  MLP {100*mlp/tot:.1f}%  |  Atencion {100*att/tot:.1f}%  |  lm_head {100*by.get('lm_head',0)/tot:.1f}%  |  embed {100*by.get('embed',0)/tot:.1f}%")

if "lm_head.weight" in names and "model.embed_tokens.weight" in names:
    same = hashlib.sha256(M.raw("lm_head.weight")).hexdigest() == hashlib.sha256(M.raw("model.embed_tokens.weight")).hexdigest()
    print(f"\n  lm_head == embed_tokens: {same}   ({by.get('lm_head',0)/1e9:.3f} GB)")

sample = sorted(set([0, L//4, L//2, 3*L//4, L-1]))
print(f"\n=== ERROR POR TENSOR (Q8/Q4) y rango estable — capas {sample} ===")
print(f"{'capa':>4} {'tensor':<12} {'shape':>14} {'Q8':>7} {'Q4':>7} {'srank':>7}")
rows = []
for i in sample:
    for kind in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
                 "mlp.gate_proj","mlp.up_proj","mlp.down_proj"]:
        n = f"model.layers.{i}.{kind}.weight"
        if n not in names: continue
        W = M.get(n).astype(np.float32)
        e8, e4, sr = qerr(W,8), qerr(W,4), stable_rank(W)
        rows.append((i, kind.split(".")[-1], e8, e4, sr))
        print(f"{i:>4} {kind.split('.')[-1]:<12} {str(W.shape):>14} {e8:>6.2%} {e4:>6.2%} {sr:>7.1f}", flush=True)
        del W

print("\n=== ERROR MEDIO POR TIPO (Q4) ===")
for kind in ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]:
    v = [r[3] for r in rows if r[1]==kind]
    if v: print(f"  {kind:<12} {np.mean(v):6.2%}  (min {min(v):.2%} max {max(v):.2%})")

print("\n=== PRESUPUESTO Y TECHO (48.83 GB/s medidos) ===")
for name, f in [("bf16",1.0),("Q8",0.5),("Q4",0.5625/2)]:
    gb = tot*f/1e9
    print(f"  {name:<5} {gb:6.2f} GB   {48.83/gb:6.1f} tok/s  (70%: {0.7*48.83/gb:5.1f})")
