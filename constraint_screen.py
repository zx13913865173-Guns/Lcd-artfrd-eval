"""FP-LCD 约束筛选（对应论文 Section 3 的合规筛选对照参考）。

FP-LCD 针对专业版面中的四类硬约束：页边距（margins）、基线共线
（baseline collinearity）、元素不重叠（non-overlap）、留白（whitespace）。
本模块用于：①构建合规筛选对照参考；②计算合规指标的基础判定。
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _xyxy(boxes: np.ndarray) -> np.ndarray:
    """(x, y, w, h) -> (x0, y0, x1, y1)。"""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], axis=1)


def check_margins(boxes: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """返回每个框是否满足页边距约束（均在 [margin, 1-margin] 内）。"""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return ((b[:, 0] >= margin - 1e-9) & (b[:, 1] >= margin - 1e-9) &
            (b[:, 0] + b[:, 2] <= 1 - margin + 1e-9) &
            (b[:, 1] + b[:, 3] <= 1 - margin + 1e-9))


def check_non_overlap(boxes: np.ndarray, tol: float = 0.0) -> bool:
    """所有元素两两不重叠（允许 tol 的重叠容差）。"""
    xy = _xyxy(boxes)
    n = len(xy)
    for i in range(n):
        for j in range(i + 1, n):
            ix = min(xy[i, 2], xy[j, 2]) - max(xy[i, 0], xy[j, 0])
            iy = min(xy[i, 3], xy[j, 3]) - max(xy[i, 1], xy[j, 1])
            if ix > tol and iy > tol:
                return False
    return True


def check_baseline_collinearity(boxes: np.ndarray, tol: float = 0.02) -> bool:
    """同一行内的元素顶边应大致共线（容差 tol）。"""
    b = np.asarray(boxes, dtype=float)
    if len(b) < 2:
        return True
    ys = np.sort(b[:, 1])
    # 以相邻 y 差聚成行，检查行内 y 的极差
    rows, cur = [], [ys[0]]
    for v in ys[1:]:
        if v - cur[-1] <= tol:
            cur.append(v)
        else:
            rows.append(cur)
            cur = [v]
    rows.append(cur)
    return all((max(r) - min(r)) <= tol for r in rows)


def check_whitespace(boxes: np.ndarray, max_fill: float = 0.9) -> bool:
    """元素覆盖面积不超过画布比例 max_fill（保证有留白）。"""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    area = float(np.sum(np.clip(b[:, 2], 0, 1) * np.clip(b[:, 3], 0, 1)))
    return area <= max_fill


def passes_screen(boxes: np.ndarray, margin: float = 0.05) -> bool:
    """四类约束全过则通过筛选。"""
    return bool(
        check_margins(boxes, margin).all()
        and check_non_overlap(boxes)
        and check_baseline_collinearity(boxes)
        and check_whitespace(boxes)
    )


def screen_batch(layouts: Sequence[np.ndarray], margin: float = 0.05) -> np.ndarray:
    """对一批布局做筛选，返回布尔掩码。"""
    return np.array([passes_screen(b, margin) for b in layouts], dtype=bool)


def screen_from_features(features: np.ndarray, canvas_ids: Sequence[int],
                         layout_lookup: Dict[int, np.ndarray],
                         margin: float = 0.05) -> np.ndarray:
    """基于画布 id 回查布局并筛选（用于参考池仅存特征时回退到布局）。"""
    return np.array([passes_screen(layout_lookup[cid], margin) for cid in canvas_ids],
                    dtype=bool)
