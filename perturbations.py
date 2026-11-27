"""3×3 负样本扰动（对应论文 Section 4.1 的 negative-control sensitivity）。

设计：3 种扰动类型 × 3 个严重度，共 9 个单元；150 个负样本由 150 张 Full
输出各随机指派到 9 个单元（每格 16 或 17 张，每严重度 50 张、每类型 50 张）。

严重度阈值（论文 Section 4.1）：
    displacement      : 元素中心相对画布宽的位移    <2% / 2–5% / >5%
    size_jitter       : 相对原元素尺寸的缩放变化    <10% / 10–25% / >25%
    margin_violation  : 相对所需边距的越界幅度      <10% / 10–30% / >30%
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

PERTURB_TYPES = ["displacement", "size_jitter", "margin_violation"]
SEVERITIES = ["mild", "moderate", "severe"]
THRESHOLDS = {
    "displacement_pct_of_width": [2.0, 5.0],
    "size_jitter_pct": [10.0, 25.0],
    "margin_breach_pct": [10.0, 30.0],
}


def _draw_severity(rng: np.random.Generator, kind: str) -> str:
    lo, hi = {
        "displacement_pct_of_width": THRESHOLDS["displacement_pct_of_width"],
        "size_jitter_pct": THRESHOLDS["size_jitter_pct"],
        "margin_breach_pct": THRESHOLDS["margin_breach_pct"],
    }[kind]
    level = rng.integers(0, 3)
    if level == 0:
        return "mild", (0.0, lo)
    if level == 1:
        return "moderate", (lo, hi)
    return "severe", (hi, hi * 2.0)


def apply_perturbation(boxes: np.ndarray, perturb_type: str, severity: str,
                       rng: np.random.Generator) -> np.ndarray:
    """对布局施加指定类型与严重度的扰动，返回新布局。"""
    b = np.asarray(boxes, dtype=float).copy()
    if len(b) == 0:
        return b
    if perturb_type == "displacement":
        lo, hi = {"mild": (0.0, 0.02), "moderate": (0.02, 0.05),
                  "severe": (0.05, 0.10)}[severity]
        shift = rng.uniform(lo, hi, size=2)
        b[:, 0] += shift[0]
        b[:, 1] += shift[1]
    elif perturb_type == "size_jitter":
        lo, hi = {"mild": (0.0, 0.10), "moderate": (0.10, 0.25),
                  "severe": (0.25, 0.50)}[severity]
        scale = 1.0 + rng.uniform(-hi, hi, size=len(b))
        scale = np.clip(scale, 0.1, None)
        b[:, 2] *= scale
        b[:, 3] *= scale
    elif perturb_type == "margin_violation":
        lo, hi = {"mild": (0.0, 0.10), "moderate": (0.10, 0.30),
                  "severe": (0.30, 0.60)}[severity]
        idx = rng.integers(0, len(b))
        breach = rng.uniform(lo, hi) * 0.05
        b[idx, 0] -= breach
        b[idx, 1] -= breach
    else:
        raise ValueError(f"未知扰动类型 {perturb_type}")
    return b


def build_negative_controls(boxes: np.ndarray, n: int,
                            rng: np.random.Generator
                            ) -> Tuple[List[np.ndarray], List[Tuple[str, str]]]:
    """为 n 张 Full 输出各生成一个负样本，随机指派到 9 个单元。

    返回 (扰动布局列表, (type, severity) 标签列表)。
    """
    cells = [(t, s) for t in PERTURB_TYPES for s in SEVERITIES]
    assign = rng.integers(0, len(cells), size=n)
    layouts, tags = [], []
    for i in range(n):
        t, s = cells[assign[i]]
        layouts.append(apply_perturbation(boxes, t, s, rng))
        tags.append((t, s))
    return layouts, tags


def cell_counts(tags: Sequence[Tuple[str, str]]) -> Dict[str, Dict[str, int]]:
    """统计 9 个单元的样本数（应约为每格 16–17）。"""
    grid = {t: {s: 0 for s in SEVERITIES} for t in PERTURB_TYPES}
    for t, s in tags:
        grid[t][s] += 1
    return grid
