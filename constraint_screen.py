

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _xyxy(boxes: np.ndarray) -> np.ndarray:
    """(x, y, w, h) -> (x0, y0, x1, y1)。"""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], axis=1)


def check_margins(boxes: np.ndarray, margin: float = 0.05) -> np.ndarray:
    
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return ((b[:, 0] >= margin - 1e-9) & (b[:, 1] >= margin - 1e-9) &
            (b[:, 0] + b[:, 2] <= 1 - margin + 1e-9) &
            (b[:, 1] + b[:, 3] <= 1 - margin + 1e-9))


def check_non_overlap(boxes: np.ndarray, tol: float = 0.0) -> bool:
    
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
 
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    area = float(np.sum(np.clip(b[:, 2], 0, 1) * np.clip(b[:, 3], 0, 1)))
    return area <= max_fill


def passes_screen(boxes: np.ndarray, margin: float = 0.05) -> bool:
 
    return bool(
        check_margins(boxes, margin).all()
        and check_non_overlap(boxes)
        and check_baseline_collinearity(boxes)
        and check_whitespace(boxes)
    )


def screen_batch(layouts: Sequence[np.ndarray], margin: float = 0.05) -> np.ndarray:
 
    return np.array([passes_screen(b, margin) for b in layouts], dtype=bool)


def screen_from_features(features: np.ndarray, canvas_ids: Sequence[int],
                         layout_lookup: Dict[int, np.ndarray],
                         margin: float = 0.05) -> np.ndarray:
   
    return np.array([passes_screen(layout_lookup[cid], margin) for cid in canvas_ids],
                    dtype=bool)
