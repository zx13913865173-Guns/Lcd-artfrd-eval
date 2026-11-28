
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np

from ..artfrd import ArtFRDScorer


def cv_curve(images_features: np.ndarray, probe_features: np.ndarray,
             sizes: Sequence[int], n_components: int = 4, seed: int = 0,
             n_repeats: int = 10, rng: np.random.Generator = None
             ) -> Dict[int, float]:

    rng = np.random.default_rng(seed) if rng is None else rng
    probe = np.asarray(probe_features, float)
    pool = np.asarray(images_features, float)
    curve: Dict[int, float] = {}
    for size in sizes:
        size = min(int(size), len(pool))
        estimates = []
        for _ in range(n_repeats):
            idx = rng.choice(len(pool), size=size, replace=False)
            scorer = ArtFRDScorer(pool[idx], n_components=n_components, seed=seed)
            d = np.array([scorer.score_feature(f) for f in probe])
            estimates.append(float(d.mean()))
        est = np.asarray(estimates, float)
        curve[int(size)] = float(est.std(ddof=1) / est.mean()) if est.mean() else float("nan")
    return curve


def stabilized_size(curve: Dict[int, float], threshold: float = 0.04
                    ) -> int:

    for size in sorted(curve):
        if curve[size] < threshold:
            return int(size)
    return -1
