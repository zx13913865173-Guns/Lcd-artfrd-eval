"""配对正态近似 CI（对应论文 Section 5 的文本 CI）。"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats


def paired_normal_ci(diffs: np.ndarray, ci: float = 0.95
                     ) -> Tuple[float, float, float]:
    """配对差的正态近似 CI。

    返回 (gap, lo, hi)，其中 gap 为配对差均值。
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("配对差样本不足")
    gap = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    return gap, gap - z * se, gap + z * se


def paired_diff_stats(diffs: np.ndarray, ci: float = 0.95) -> Dict[str, float]:
    """返回配对差的完整统计量（均值、SD、SE、CI、n）。"""
    d = np.asarray(diffs, dtype=float)
    gap, lo, hi = paired_normal_ci(d, ci)
    return {
        "n": int(len(d)),
        "gap": gap,
        "paired_diff_sd": float(d.std(ddof=1)),
        "paired_diff_se": float(d.std(ddof=1) / np.sqrt(len(d))),
        "ci_lo": lo,
        "ci_hi": hi,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }
