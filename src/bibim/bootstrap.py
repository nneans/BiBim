"""Micro P/R/F1 with a cluster (product) bootstrap 95% interval. Items of one product are resampled together,
because reviews of one product are not independent."""
import numpy as np

SEED = 20261209


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": p, "recall": r, "f1": f, "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def _weights(n, clusters, n_boot, seed):
    """(n_boot, n) multiplicity of each item; without clusters every item is its own cluster."""
    clusters = [str(c) for c in clusters] if clusters is not None else [str(i) for i in range(n)]
    uniq = sorted(set(clusters))
    index = {c: i for i, c in enumerate(uniq)}
    item_cluster = np.array([index[c] for c in clusters])
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    w = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(float)
    return w[:, item_cluster]


def _interval(samples):
    samples = samples[~np.isnan(samples)]
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))] if len(samples) else None


def f1_with_ci(counts, clusters=None, n_boot=1000, seed=SEED):
    """counts: (n_items, 3) tp/fp/fn per item -> prf of the totals + 'f1_ci95'."""
    counts = np.asarray(counts, dtype=float).reshape(-1, 3)
    out = prf(*counts.sum(0)) if len(counts) else prf(0, 0, 0)
    out["f1_ci95"] = None
    if len(counts) and n_boot > 0:
        tot = _weights(len(counts), clusters, n_boot, seed) @ counts
        den = 2 * tot[:, 0] + tot[:, 1] + tot[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            out["f1_ci95"] = _interval(np.where(den > 0, 2 * tot[:, 0] / np.maximum(den, 1), np.nan))
    return out


def mean_with_ci(values, clusters=None, n_boot=1000, seed=SEED):
    values = np.asarray(values, dtype=float)
    out = {"value": float(values.mean()) if len(values) else None, "ci95": None}
    if len(values) and n_boot > 0:
        w = _weights(len(values), clusters, n_boot, seed)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["ci95"] = _interval((w @ values) / w.sum(1))
    return out
