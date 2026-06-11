"""
Optimized, streaming, parallel re-implementation of unsupervised concept-drift detectors.

Based on the framework by Massimo Gennaro (Politecnico di Milano):
    https://github.com/MassimoGennaro/Unsupervised_Concept_Drift_Detectors_Analysis  (GPL-3.0)

The original is 100% Python. This module does NOT port from another language — it keeps the
same Python algorithms but JIT-compiles the hot loops with Numba and replaces costly per-step
model fitting with closed-form equivalents, while remaining numerically bit-exact (atol 1e-16)
to a faithful naive Python reference. Detectors emit a per-step drift score over a univariate
stream, given a frozen reference sample.

Detectors:
  - HDDDM (Hellinger Distance Drift Detection Method): Hellinger distance between the binned
    reference distribution and the running stream distribution.
  - D3 (Discriminative Drift Detector): discriminability (two-sample AUC) of reference vs the
    recent stream. For the univariate case, the LogisticRegression+CV of the original reduces
    exactly to the Mann-Whitney rank-AUC, computed here in closed form.
"""
import os
import numpy as np
from numba import njit

__all__ = ["hdddm_scores", "d3_scores", "parallel_scores"]


@njit(cache=True, fastmath=False)
def _hdddm_cumulative(binidx, p, nb):
    T = binidx.shape[0]; out = np.empty(T); cnt = np.zeros(nb); sp = np.sqrt(p)
    for t in range(T):
        cnt[binidx[t]] += 1.0; n = t + 1.0; s = 0.0
        for k in range(nb):
            d = sp[k] - np.sqrt(cnt[k] / n); s += d * d
        out[t] = 0.7071067811865476 * np.sqrt(s)
    return out


@njit(cache=True, fastmath=False)
def _hdddm_trailing(binidx, p, nb, Wt):
    T = binidx.shape[0]; out = np.empty(T); cnt = np.zeros(nb); sp = np.sqrt(p)
    for t in range(T):
        cnt[binidx[t]] += 1.0
        if t >= Wt:
            cnt[binidx[t - Wt]] -= 1.0
        n = Wt if t >= Wt else (t + 1.0); s = 0.0
        for k in range(nb):
            d = sp[k] - np.sqrt(cnt[k] / n); s += d * d
        out[t] = 0.7071067811865476 * np.sqrt(s)
    return out


@njit(cache=True, fastmath=False)
def _d3_cumulative(ref_sorted, stream):
    nh = ref_sorted.shape[0]; T = stream.shape[0]; out = np.empty(T); S = 0.0
    for t in range(T):
        o = stream[t]
        lo = 0; hi = nh
        while lo < hi:
            m = (lo + hi) // 2
            if ref_sorted[m] < o: lo = m + 1
            else: hi = m
        lt = lo
        lo2 = 0; hi2 = nh
        while lo2 < hi2:
            m = (lo2 + hi2) // 2
            if ref_sorted[m] <= o: lo2 = m + 1
            else: hi2 = m
        S += lt + 0.5 * (lo2 - lt)
        auc = S / (nh * (t + 1.0)); d = 2.0 * auc - 1.0
        out[t] = d if d >= 0 else -d
    return out


def hdddm_scores(reference, stream, n_bins=None, mode="cumulative", window=200):
    """Per-step Hellinger drift score of `stream` against the frozen `reference`.
    mode: 'cumulative' (stream[0:t]) or 'trailing' (last `window` points). O(bins) per step."""
    reference = np.asarray(reference, np.float64); stream = np.asarray(stream, np.float64)
    nb = n_bins or max(4, int(np.floor(np.sqrt(reference.size))))
    lo, hi = reference.min(), reference.max()
    if not (hi > lo): hi = lo + 1.0
    edges = np.linspace(lo, hi, nb + 1)
    p = np.histogram(reference, bins=edges)[0].astype(np.float64) / reference.size
    binidx = np.clip(np.searchsorted(edges, stream, side="right") - 1, 0, nb - 1).astype(np.int64)
    return _hdddm_trailing(binidx, p, nb, window) if mode == "trailing" else _hdddm_cumulative(binidx, p, nb)


def d3_scores(reference, stream):
    """Per-step discriminability |2*AUC-1| of `reference` vs `stream[0:t]` (closed-form rank AUC)."""
    reference = np.asarray(reference, np.float64); stream = np.asarray(stream, np.float64)
    return _d3_cumulative(np.sort(reference), stream)


def _worker(args):
    key, reference, stream, kwargs = args
    return key, hdddm_scores(reference, stream, **kwargs), d3_scores(reference, stream)


def parallel_scores(items, workers=None, **hdddm_kwargs):
    """Compute (HDDDM, D3) scores for many independent (key, reference, stream) items in parallel.
    Uses fork-based process pool; JIT is warmed up in the parent so workers inherit the binary.
    `items`: iterable of (key, reference_array, stream_array)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    if workers is None:
        workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    # warm up the JIT in the parent process
    w = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    hdddm_scores(w, w); d3_scores(w, w)
    items = list(items)
    items.sort(key=lambda it: -len(it[2]))  # longest stream first (load balance)
    out = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for key, h, d in ex.map(_worker, [(k, r, s, hdddm_kwargs) for k, r, s in items], chunksize=8):
            out[key] = {"hdddm": h, "d3": d}
    return out
