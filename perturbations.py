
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
