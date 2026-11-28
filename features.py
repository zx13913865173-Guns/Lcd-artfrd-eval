

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

DIMENSIONS = ["brushstroke", "composition", "lighting", "color"]
_PER_DIM = 4
DIM_SLICES = {d: slice(i * _PER_DIM, (i + 1) * _PER_DIM)
              for i, d in enumerate(DIMENSIONS)}


def _gray(image_rgb: np.ndarray) -> np.ndarray:
    return (0.299 * image_rgb[..., 0] + 0.587 * image_rgb[..., 1]
            + 0.114 * image_rgb[..., 2])


def _brushstroke(img: np.ndarray) -> np.ndarray:
    """笔触维度：边缘密度与梯度统计（纹理性）。"""
    g = _gray(img)
    gx = np.abs(np.diff(g, axis=1)).mean() if g.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(g, axis=0)).mean() if g.shape[0] > 1 else 0.0
    lap = np.abs(np.diff(g, 2, axis=0)).mean() if g.shape[0] > 2 else 0.0
    edge_density = float((np.abs(np.diff(g, axis=1)) > 0.1).mean()) \
        if g.shape[1] > 1 else 0.0
    return np.array([gx, gy, lap, edge_density], dtype=float)


def _composition(boxes: Optional[np.ndarray]) -> np.ndarray:
    """构图维度：元素密度、对齐规整度、留白、长宽比分散度。"""
    if boxes is None or len(boxes) == 0:
        return np.zeros(_PER_DIM, dtype=float)
    b = np.asarray(boxes, dtype=float)
    n = len(b)
    density = float(np.sum(np.clip(b[:, 2], 0, 1) * np.clip(b[:, 3], 0, 1)))
    x_align = float(np.std(b[:, 0]))
    y_align = float(np.std(b[:, 1]))
    aspect = float(np.std(b[:, 2] / np.clip(b[:, 3], 1e-6, None)))
    return np.array([min(n / 10.0, 1.0), 1.0 - min(x_align + y_align, 1.0),
                     max(0.0, 1.0 - density), aspect], dtype=float)


def _lighting(img: np.ndarray) -> np.ndarray:
    """光照维度：亮度均值、对比度、偏度、过曝比例。"""
    g = _gray(img)
    mean = float(g.mean())
    std = float(g.std())
    m3 = float(((g - mean) ** 3).mean())
    skew = m3 / (std ** 3 + 1e-8)
    over = float((g > 0.95).mean())
    return np.array([mean, std, skew, over], dtype=float)


def _color(img: np.ndarray) -> np.ndarray:
    """色彩维度：各通道均值与饱和度均值。"""
    r, gg, b = img[..., 0], img[..., 1], img[..., 2]
    mx = np.max(img, axis=2)
    mn = np.min(img, axis=2)
    sat = (mx - mn) / (mx + 1e-8)
    return np.array([float(r.mean()), float(gg.mean()), float(b.mean()),
                     float(sat.mean())], dtype=float)


def extract_feature_vector(image, boxes: Optional[np.ndarray] = None,
                           dims: Sequence[str] = DIMENSIONS,
                           suppress: Optional[str] = None,
                           suppress_value: Optional[np.ndarray] = None
                           ) -> np.ndarray:
 
    """
    from PIL import Image
    arr = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image,
                     dtype=float) / 255.0
    vec = np.zeros(len(DIMENSIONS) * _PER_DIM, dtype=float)
    if "brushstroke" in dims:
        vec[DIM_SLICES["brushstroke"]] = _brushstroke(arr)
    if "composition" in dims:
        vec[DIM_SLICES["composition"]] = _composition(boxes)
    if "lighting" in dims:
        vec[DIM_SLICES["lighting"]] = _lighting(arr)
    if "color" in dims:
        vec[DIM_SLICES["color"]] = _color(arr)
    if suppress is not None:
        sl = DIM_SLICES[suppress]
        vec[sl] = (np.zeros(_PER_DIM) if suppress_value is None
                   else np.asarray(suppress_value, dtype=float))
    return vec


def extract_batch(images: Sequence, boxes_list: Sequence[Optional[np.ndarray]],
                  suppress: Optional[str] = None,
                  suppress_value: Optional[np.ndarray] = None) -> np.ndarray:
    """批量提取特征，返回 (N, 16) 矩阵。"""
    return np.stack([
        extract_feature_vector(img, bx, suppress=suppress,
                               suppress_value=suppress_value)
        for img, bx in zip(images, boxes_list)
    ])
