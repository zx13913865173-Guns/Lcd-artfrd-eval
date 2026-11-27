"""合规四指标（对应论文 Section 5 的合规层）。

- feasibility rate : 满足全部约束的布局占比（二值，配对报告 SE）
- overlap rate     : 元素两两重叠面积占比
- alignment error  : 对齐误差（像素）
- OCR confidence   : 渲染后文本的 OCR 置信度（真实模式用 pytesseract）
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .constraint_screen import _xyxy, passes_screen


def feasibility(layouts: Sequence[np.ndarray], margin: float = 0.05) -> np.ndarray:
    """逐布局的可行性指示（bool 数组）。"""
    return np.array([passes_screen(b, margin) for b in layouts], dtype=bool)


def feasibility_rate(layouts: Sequence[np.ndarray], margin: float = 0.05) -> float:
    return float(feasibility(layouts, margin).mean())


def overlap_rate(layouts: Sequence[np.ndarray]) -> np.ndarray:
    """逐布局的重叠占比（两两重叠面积之和 / 画布面积）。"""
    out = []
    for boxes in layouts:
        xy = _xyxy(boxes)
        n = len(xy)
        total = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                ix = max(0.0, min(xy[i, 2], xy[j, 2]) - max(xy[i, 0], xy[j, 0]))
                iy = max(0.0, min(xy[i, 3], xy[j, 3]) - max(xy[i, 1], xy[j, 1]))
                total += ix * iy
        out.append(total)
    return np.array(out, dtype=float)


def alignment_error(layouts: Sequence[np.ndarray], canvas_size: tuple = (1024, 768)
                    ) -> np.ndarray:
    """对齐误差（像素）：同列元素左边的中位偏差 + 同行元素顶边的中位偏差。"""
    W, H = canvas_size
    out = []
    for boxes in layouts:
        b = np.asarray(boxes, dtype=float)
        if len(b) < 2:
            out.append(0.0)
            continue
        xs = np.sort(b[:, 0] * W)
        col_gaps = np.abs(np.diff(xs))
        near_cols = col_gaps[col_gaps < 0.1 * W]
        col_err = float(np.median(near_cols)) if near_cols.size else 0.0
        ys = np.sort(b[:, 1] * H)
        row_gaps = np.abs(np.diff(ys))
        near_rows = row_gaps[row_gaps < 0.1 * H]
        row_err = float(np.median(near_rows)) if near_rows.size else 0.0
        out.append((col_err + row_err) / 2.0)
    return np.array(out, dtype=float)


def ocr_confidence(images: Sequence, lang: str = "eng") -> np.ndarray:
    """渲染图像的 OCR 置信度（0–1）。

    真实模式需安装 pytesseract；未安装时回退到基于图像对比度的代理，
    仅保证流程可跑通，不代表真实 OCR 置信度。
    """
    try:
        import pytesseract
        out = []
        for img in images:
            data = pytesseract.image_to_data(img, lang=lang,
                                             output_type=pytesseract.Output.DICT)
            confs = [int(c) for c in data["conf"] if str(c).lstrip("-").isdigit()
                     and int(c) >= 0]
            out.append(float(np.mean(confs)) / 100.0 if confs else 0.0)
        return np.array(out)
    except Exception:
        out = []
        for img in images:
            arr = np.asarray(img.convert("L"), dtype=float)
            out.append(float(arr.std()) / 128.0)
        return np.clip(np.array(out), 0, 1)


def summarize_compliance(layouts: Sequence[np.ndarray]) -> Dict[str, float]:
    """汇总一个配置的合规指标（均值口径）。"""
    lay = list(layouts)
    return {
        "feasibility_rate": feasibility_rate(lay),
        "overlap_rate": float(overlap_rate(lay).mean()),
        "alignment_error_px": float(alignment_error(lay).mean()),
    }
