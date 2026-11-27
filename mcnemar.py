"""McNemar 检验与 Newcombe 配对比例差 CI（对应论文 Section 4.1 的 C3–C4 检验）。"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats


def mcnemar_test(b: int, c: int, continuity: bool = False
                 ) -> Dict[str, float]:
    """配对二值结果的 McNemar 检验。

    b : 仅条件 1 成功（feasible only under condition 1）
    c : 仅条件 2 成功
    返回卡方统计量与 p 值。默认不启用连续性校正（与论文 χ² = 0.07 口径一致）。
    """
    if b + c == 0:
        return {"chi2": 0.0, "p_value": 1.0, "b": b, "c": c}
    if continuity:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    else:
        chi2 = (b - c) ** 2 / (b + c)
    p = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": float(chi2), "p_value": p, "b": b, "c": c}


def _wilson(k: int, n: int, z: float) -> Tuple[float, float]:
    """Wilson 得分的单比例区间。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))) / denom
    return center - half, center + half


def newcombe_paired_ci(b: int, c: int, n: int, ci: float = 0.95
                       ) -> Tuple[float, float]:
    """配对比例差的 Newcombe 置信区间（method 10）。

    b, c : 不一致对计数；n : 总对数。
    """
    z = stats.norm.ppf(1 - (1 - ci) / 2)
    p12, p21 = b / n, c / n
    delta = p12 - p21
    l_b, u_b = _wilson(b, n, z)
    l_c, u_c = _wilson(c, n, z)
    lo = delta - np.sqrt((p12 - l_b) ** 2 + (u_c - p21) ** 2)
    hi = delta + np.sqrt((u_b - p12) ** 2 + (p21 - l_c) ** 2)
    return float(lo), float(hi)
