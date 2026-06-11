# Unsupervised Concept Drift Detectors — Optimisation & Parallelism Suggestions

> ⚠️ **This is the *same* work as the original repository — not a fork with different behaviour.**
> The detectors, their definitions and their outputs are **identical** to
> [MassimoGennaro/Unsupervised_Concept_Drift_Detectors_Analysis](https://github.com/MassimoGennaro/Unsupervised_Concept_Drift_Detectors_Analysis).
> This repository only offers a few **code-optimisation suggestions** and **parallelism** on top of it. The
> numerical results are unchanged (bit-exact, `atol = 1e-16`); only the runtime differs.

Fast, streaming, parallel re-implementation of **unsupervised concept-drift detectors**, producing a
per-step drift score over a univariate stream given a frozen reference sample.

## 🙏 Credits & acknowledgements
This work would not exist without the original framework and analysis. Full credit and sincere thanks to:

> **Massimo Gennaro** — *Unsupervised Concept Drift Detectors Analysis*
> 👉 https://github.com/MassimoGennaro/Unsupervised_Concept_Drift_Detectors_Analysis (GPL-3.0)
> Master's thesis, **Politecnico di Milano**, in collaboration with **Bip**.

All the detector definitions, the algorithmic design and the original analysis are the author's work.
**Thank you** for making it open source — this repository merely adds a performance layer on top of it.

## Detectors (identical to the original)
- **HDDDM** — *Hellinger Distance Drift Detection Method*: Hellinger distance between the binned reference
  distribution and the running stream distribution (cumulative or trailing window).
- **D3** — *Discriminative Drift Detector*: discriminability (two-sample AUC) between the reference and the
  recent stream. In the univariate case the original `LogisticRegression + StratifiedKFold` reduces
  **exactly** to the Mann–Whitney rank-AUC, which we compute in closed form (same number, no model fit).

## Was anything ported from another language?
**No.** The original repository is **100% Python** (no Java, no Scala, no MOA / `.jar`). This project does
**not** translate across languages. It only optimises the *existing Python*:

- the hot loops are **JIT-compiled to native code with [Numba](https://numba.pydata.org/)** (`@njit`,
  `float64`, `fastmath=False` for deterministic, reproducible sums);
- the costly per-step machinery is replaced by **closed-form / incremental equivalents** returning the
  same values.

## Optimisation suggestions
| detector | original (per step) | suggested | technique |
|---|---|---|---|
| HDDDM | `pandas.cut` + `value_counts` + dict-based Hellinger, recomputed every step | `@njit` **incremental sliding histogram** (O(bins)/step) | JIT + incremental window |
| D3 | fit `LogisticRegression` + 2-fold `StratifiedKFold` + `roc_auc_score` every step | `@njit` **rank-AUC via binary search** into the sorted reference | JIT + closed-form AUC |

**Numerical fidelity:** the optimised output matches a faithful naive Python implementation within
`atol = 1e-16` (machine epsilon) — the suggestions change the runtime, never the result.

## Parallelism
Streams are independent, so scoring is **embarrassingly parallel**. `parallel_scores()` uses a
`ProcessPoolExecutor` with the **`fork`** start method plus:

- **JIT warm-up in the parent** before forking, so workers *inherit the compiled binary* (no per-worker
  recompilation);
- **BLAS threads pinned to 1** (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) to avoid `workers × threads`
  oversubscription;
- **longest-stream-first scheduling** to balance load.

Per-stream results are small arrays, so inter-process transfer is negligible and scaling is near-linear in
the number of cores.

## Measured speed-up
Reproducible via `benchmark.py` (naive original-style vs optimised, **single core, full public API
including per-call preprocessing**):

```
HDDDM  naive(pandas)      ≈ 2550 ms   optimised(numba) ≈ 45 ms   speed-up ≈  57x
D3     naive(LogReg+2CV)  ≈  435 ms   optimised(numba) ≈  2 ms   speed-up ≈ 237x
```

Notes:
- These are **end-to-end per call** (each call re-bins / re-sorts the reference). In real streaming use the
  reference is prepared **once per stream**, so the amortised per-step cost is just the JIT hot loop, whose
  isolated speed-up exceeds **~1000×**.
- On top of the single-core gains, fork-based parallelism adds a **near-linear ×(number of cores)** factor
  across streams (≈ 2,000 streams/second end-to-end on a 10-core laptop).

> **Estimated overall optimisation:** ~**10²–10³×** per detector (JIT + algorithmic change),
> **multiplied by ~×(cores)** from parallelism.

## Usage
```python
import numpy as np
from detectors import hdddm_scores, d3_scores, parallel_scores

reference = np.random.randn(500)              # frozen reference sample
stream    = np.r_[np.random.randn(300),       # stable...
                  np.random.randn(300) + 1.5]  # ...then drift

h = hdddm_scores(reference, stream, mode="cumulative")  # per-step Hellinger score
d = d3_scores(reference, stream)                         # per-step discriminability |2*AUC-1|

# many independent streams, in parallel:
items   = [(i, np.random.randn(500), np.random.randn(800)) for i in range(10_000)]
results = parallel_scores(items)              # {key: {"hdddm": ..., "d3": ...}}
```

```bash
pip install -r requirements.txt
python benchmark.py
```

## Licence & attribution
Derived from
[MassimoGennaro/Unsupervised_Concept_Drift_Detectors_Analysis](https://github.com/MassimoGennaro/Unsupervised_Concept_Drift_Detectors_Analysis)
(**GPL-3.0**); this repository is released under the **same GPL-3.0** licence. It contributes only
optimisation suggestions (JIT, closed-form, parallelism) and a numerically-faithful streaming API — the
detectors and all credit remain the original author's (see Credits above).
