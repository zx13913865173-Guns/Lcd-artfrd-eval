

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def paired_bootstrap_ci(diffs: np.ndarray, B: int = 2000, ci: float = 0.95,
                        rng: np.random.Generator = None
                        ) -> Tuple[float, float, float]:
  
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    rng = np.random.default_rng(0) if rng is None else rng
    boots = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, n, size=n)
        boots[k] = d[idx].mean()
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(d.mean()), float(lo), float(hi)


def cluster_bootstrap_ci(values: np.ndarray, clusters: Sequence,
                         B: int = 2000, ci: float = 0.95,
                         stat=np.mean, rng: np.random.Generator = None
                         ) -> Tuple[float, float, float]:
 

   
    """
    v = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    rng = np.random.default_rng(0) if rng is None else rng
    boots = np.empty(B)
    for k in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(clusters == c)[0] for c in pick])
        boots[k] = stat(v[idx])
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(stat(v)), float(lo), float(hi)
