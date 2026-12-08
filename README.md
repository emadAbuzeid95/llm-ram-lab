# llm-ram-lab

A measurement lab for the question everybody asks and nobody measures properly:

> **Why can't I run a big model in plain RAM, and what is actually possible?**

No opinions. Every number here was measured on real weights with real code, and each
hypothesis was tested to destruction. Most of them died. That is the point.

---

## The short version

On a 28 W laptop (i7-1360P, dual-channel DDR5, 62 GB) an **8B model in bf16 runs at
1.27 tok/s**, and the ceiling is 1.74. Not 3.7. The 3.7 you see quoted everywhere comes
from a **burst** bandwidth measurement; sustained is half of that.

```
Qwen3-8B, bf16, 16.38 GB/token
  measured:   1.27 tok/s   (4 P-cores, 3 runs: 1.21 - 1.37)
  ceiling:    1.74 tok/s   (28.5 GB/s sustained / 16.38 GB)
  efficiency: 73% of raw sustained bandwidth
```

## What is measured here

| Measurement | Value | Why it matters |
|---|---|---|
| Sustained read bandwidth (4 P-cores) | **28.5 GB/s** | flat over 15 × 2 GB, no decay |
| Sustained (8 threads, hyperthreading) | 52.4 GB/s | but GEMV does **not** scale here |
| Burst (STREAM, 2 GB, 16 threads) | 50.7 GB/s | this is what benchmarks report |
| 8B bf16 decode | 1.27 tok/s | 73% of raw |
| 0.6B bf16 decode | 16.8 tok/s | |
| Weight entropy at Q4 quality | **2.85 bits** | hard ceiling: 29% lossless compression |
| Activation sparsity (SwiGLU) | **1.8%**, not 90% | the 90% figure comes from ReLU-era models |
| Weight kurtosis | +1.0 | KV-cache K kurtosis: **+1040** |
| Q4 reconstruction error | 15.9% (max-scale) → **8.25%** (optimal loading + outliers) | free quality |
| SVD vs quantization at equal bytes | 50-65x worse | rank truncation is a dead end |

## What was tested and failed

Each of these was a real hypothesis, measured, and closed:

```
exact zeros in weights ................ 0.00%
low-rank per matrix ................... SVD is 50-65x worse than quantization
shared subspace across a layer ........ stacked SVD: 0.94x compression at 8% error
redundancy across layers .............. cosine 0.000
predicting a weight from its neighbour  H(X|prev) = H(X), gain 0.08%
MLP predictor (22 lags, 300k samples) . overfits; test loss worse than marginal
mixed precision by per-tensor error ... error is uniform (1.4x spread)
```

## What actually works

1. **bf16-native GEMV with 4 independent accumulators.** The bottleneck at low thread
   counts is FMA latency, not memory. Naive single-accumulator: 34 GB/s. Four
   accumulators: **65 GB/s**.
2. **4 threads, one per P-core.** On a 28 W hybrid chip, 16 threads is 25% *slower*.
   Hyperthreading shares the FMA ports and kills this kernel.
3. **Optimal quantization loading + separated outliers.** Scale from ~2.6σ instead of
   `max`, store the top ~1% separately: Q4 error drops from 15.93% to **8.25%** at the
   same bits.
4. **Entropy coding** gives a hard 29% (2.85 bits/weight). Real, exact, but decoder
   speed (~1 GB/s) makes it useless for runtime; it is a storage/transport win only.

## What is *not* possible

- Reducing weights below their entropy bound without losing the function.
- Predicting weights from any distribution. The weights are a **realisation**, not a
  sample; a distribution carries no information about *which* realisation.
- A shared basis across projections. They are orthogonal, which is exactly why there
  is nothing to share.

---

## Layout

```
core/llmweights.py   safetensors reader: BF16, mmap, sharded models, no torch
core/audit.py        inventory + per-tensor quantization error + stable rank
core/viz.py          weight heatmaps + 2D FFT spectrum (structure detector)
core/predict.py      falsifiability test: can an MLP predict the next weight?

engine/engine.c      bf16 inference engine, AVX2 + OpenMP, zero dependencies
engine/mkmanifest.py model dir -> manifest.txt

bench/bw.c           burst bandwidth + GEMV
bench/sus.c          SUSTAINED bandwidth (the one that matters)
```

## Usage

```bash
# audit any safetensors model, no torch required
python3 core/audit.py /path/to/model

# measure sustained bandwidth (run this before trusting any tok/s claim)
gcc -O3 -march=native -fopenmp bench/sus.c -o sus && OMP_NUM_THREADS=4 ./sus

# build and run the engine
python3 engine/mkmanifest.py /path/to/model
gcc -O3 -march=native -fopenmp engine/engine.c -o engine -lm
OMP_NUM_THREADS=4 OMP_PROC_BIND=close ./engine /path/to/model 16
```

The engine takes `<model_dir> <n_tokens> [bench|sweep|all]` and expects
`<model_dir>/prompt.txt` with token ids, one per line. It writes `/tmp/opencode/out.txt`.

Models are **not** included (16 GB). Use any Qwen3-architecture safetensors checkpoint.

## Requirements

`numpy` (and `tokenizers` for the optional tokenization helper). `gcc` with AVX2.
No torch, no CUDA, no transformers.

## License

MIT.
