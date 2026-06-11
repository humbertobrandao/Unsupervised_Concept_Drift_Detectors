"""Speed benchmark: naive (original-style) vs optimized implementations.

Reproduces the per-step cost of each detector the way the original framework computes it
(pandas pd.cut/value_counts for HDDDM; sklearn LogisticRegression + 2-fold StratifiedKFold
for D3) and compares against the optimized Numba versions in `detectors.py`.
"""
import time, numpy as np, pandas as pd
from math import sqrt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from detectors import hdddm_scores, d3_scores

rng = np.random.RandomState(0)


def hdddm_naive(ref, cur, nb):
    edges = np.linspace(ref.min(), ref.max(), nb + 1)
    rp = pd.cut(ref, bins=edges).value_counts() / len(ref)
    cp = pd.cut(cur, bins=edges).value_counts() / len(cur)
    keys = set(rp.index) | set(cp.index)
    diff = sum((sqrt(rp.get(k, 0.0)) - sqrt(cp.get(k, 0.0))) ** 2 for k in keys)
    return 1 / sqrt(2) * sqrt(diff)


def d3_naive(S, T):
    ST = np.r_[S, T].reshape(-1, 1); lab = np.r_[np.ones(len(S)), np.zeros(len(T))]
    clf = LogisticRegression(solver="liblinear"); pred = np.zeros(len(lab))
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=0).split(ST, lab):
        clf.fit(ST[tr], lab[tr]); pred[te] = clf.predict(ST[te])
    return roc_auc_score(lab, pred)


def bench():
    ref = rng.randn(500); cur = rng.randn(200)
    nb = int(np.floor(np.sqrt(500)))
    hdddm_scores(ref, cur)  # warmup
    N = 2000
    t = time.time()
    for _ in range(N): hdddm_naive(ref, cur, nb)
    tn = time.time() - t
    t = time.time()
    for _ in range(N): hdddm_scores(ref, cur)
    to = time.time() - t
    print(f"HDDDM  naive(pandas)      = {tn*1e3:8.1f} ms   optimized(numba) = {to*1e3:7.1f} ms   speedup = {tn/to:6.0f}x")

    S = rng.randn(100); T = rng.randn(100) + 1.0
    d3_scores(S, T)  # warmup
    NC = 500
    t = time.time()
    for _ in range(NC): d3_naive(S, T)
    tn = time.time() - t
    t = time.time()
    for _ in range(NC): d3_scores(S, T)
    to = time.time() - t
    print(f"D3     naive(LogReg+2CV)  = {tn*1e3:8.1f} ms   optimized(numba) = {to*1e3:7.1f} ms   speedup = {tn/to:6.0f}x")


if __name__ == "__main__":
    bench()
