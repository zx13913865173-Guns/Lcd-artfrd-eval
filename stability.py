"""参考集稳定性分析（对应论文 Section 5 与 Figure 6 的 inset）。

对参考子集大小递增，计算 ArtFRD 距离估计的**变异系数（CV）**，据此判断
估计在多少张参考图处稳定。论文报告：主参考在 400 张处 CV 低于 0.04；
次级参考在 250 张处 CV 为 0.052。
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np

from ..artfrd import ArtFRDScorer


def cv_curve(images_features: np.ndarray, probe_features: np.ndarray,
             sizes: Sequence[int], n_components: int = 4, seed: int = 0,
             n_repeats: int = 10, rng: np.random.Generator = None
             ) -> Dict[int, float]:
    """计算不同参考子集大小下 ArtFRD 距离估计的 CV。

    images_features : (M, D) 参考池特征
    probe_features  : (K, D) 用于探测距离稳定性的待评特征
    sizes           : 参考子集大小序列
    """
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
    """返回 CV 首次低于阈值的参考子集大小（若始终高于阈值则返回 -1）。"""
    for size in sorted(curve):
        if curve[size] < threshold:
            return int(size)
    return -1
