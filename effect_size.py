"""效应量：Cohen's d_z 与 Cliff's δ（对应论文 Section 5）。"""

from __future__ import annotations

import numpy as np
from scipy import stats


def cohens_dz(diffs: np.ndarray) -> float:
    """配对样本的 Cohen's d_z = 配对差均值 / 配对差标准差。"""
    d = np.asarray(diffs, dtype=float)
    sd = d.std(ddof=1)
    if sd == 0:
        return float("inf") if d.mean() != 0 else 0.0
    return float(d.mean() / sd)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's δ 优效统计量（成对方向一致性比例，范围 [-1, 1]）。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    m = len(y)
    gt = sum(1 for xi in x for yj in y if xi > yj)
    lt = sum(1 for xi in x for yj in y if xi < yj)
    return float((gt - lt) / (n * m))


def cliffs_delta_from_paired(diffs: np.ndarray) -> float:
    """配对设计下用配对差符号估计 Cliff's δ（去并列后取多数方向）。"""
    d = np.asarray(diffs, dtype=float)
    pos = int((d > 0).sum())
    neg = int((d < 0).sum())
    tot = pos + neg
    return float((pos - neg) / tot) if tot else 0.0
