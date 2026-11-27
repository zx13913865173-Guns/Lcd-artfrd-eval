"""Spearman 秩相关（对应论文 Section 5 的收敛效度）。"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import stats


def spearman_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Spearman 秩相关，返回 (rho, p)。"""
    rho, p = stats.spearmanr(np.asarray(x, float), np.asarray(y, float))
    return float(rho), float(p)


def spearman_with_ci(x: np.ndarray, y: np.ndarray, B: int = 2000,
                     ci: float = 0.95, rng: np.random.Generator = None
                     ) -> Tuple[float, float, float]:
    """Spearman 秩相关 + bootstrap CI。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rho, _ = spearman_corr(x, y)
    n = len(x)
    rng = np.random.default_rng(0) if rng is None else rng
    boots = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, n, size=n)
        boots[k] = stats.spearmanr(x[idx], y[idx])[0]
    lo, hi = np.nanpercentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(rho), float(lo), float(hi)


def direction_consistency(pairs: np.ndarray) -> int:
    """统计方向一致的 (rho, 期望符号) 对数：pairs 为 (rho, expected_sign) 数组。"""
    p = np.asarray(pairs, float)
    return int(np.sum(np.sign(p[:, 0]) == np.sign(p[:, 1])))
