"""合成数据生成（无真实数据集时跑通评估链路与统计管线）。

重要说明：合成模式用**论文 Section 4–5 报告的统计量**（均值、SD、配对缺口）
生成数据，用于验证本仓库的评估管线与统计逻辑是否正确，**不构成独立复现**。
独立复现需要真实 CGL/PKU 数据、FP-LCD 权重与专业海报参考池。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .fplcd_interface import CONFIGS, Layout

# 各配置的 ArtFRD 距离基准与 SD，直接取自论文（Figure 2 / Section 4.1）
ARTFRD_BASELINE = {
    "C1_Full": (0.418, 0.061),
    "C2_wo_Projection": (0.552, 0.074),
    "C3_HardOnly": (0.446, 0.066),
    "C4_wo_Adaptive": (0.394, 0.059),
}

# 各配置的合规指标基准（论文 Section 4.1）
COMPLIANCE_BASELINE = {
    "C1_Full":          dict(feasibility=0.897, overlap=0.029, alignment=5.2, ocr=0.91),
    "C2_wo_Projection": dict(feasibility=0.789, overlap=0.051, alignment=7.8, ocr=0.86),
    "C3_HardOnly":      dict(feasibility=0.887, overlap=0.032, alignment=5.6, ocr=0.90),
    "C4_wo_Adaptive":   dict(feasibility=0.880, overlap=0.033, alignment=5.8, ocr=0.89),
}

# 各配置相对 Full 的“合规劣化强度”，用于合成布局（越大越不合规）
DEGRADATION = {
    "C1_Full": 0.0,
    "C2_wo_Projection": 1.0,
    "C3_HardOnly": 0.25,
    "C4_wo_Adaptive": 0.30,
}


def synthetic_layout(config: str, canvas_id: int, num_elements: int,
                     rng: np.random.Generator) -> Layout:
    """生成某配置在一张画布上的合成布局。

    元素数越多、配置劣化越强，布局越容易出现越界、重叠与错位。
    """
    deg = DEGRADATION[config]
    n = num_elements
    # 基线网格排布 + 与配置相关的抖动量
    cols = int(np.ceil(np.sqrt(n)))
    boxes = np.zeros((n, 4), dtype=float)
    for i in range(n):
        r, c = divmod(i, cols)
        w = 0.8 / cols
        h = 0.8 / max(1, int(np.ceil(n / cols)))
        x = 0.1 + c * w + rng.normal(0, 0.01 + 0.02 * deg)
        y = 0.1 + r * h + rng.normal(0, 0.01 + 0.02 * deg)
        boxes[i] = [x, y, w, h]
    # 越界 / 重叠随劣化增强
    if deg > 0:
        k = int(np.round(deg * 1.5))
        for i in rng.choice(n, size=min(k, n), replace=False):
            boxes[i, 0] += rng.normal(0, 0.05 * deg)
            boxes[i, 1] += rng.normal(0, 0.05 * deg)
        # 制造轻微重叠
        j = rng.integers(0, n)
        if n > 1:
            boxes[(j + 1) % n, :2] = boxes[j, :2] + np.array([0.01, 0.01]) * deg
    boxes = np.clip(boxes, -0.1, 1.05)
    return Layout(canvas_id=canvas_id, config=config, boxes=boxes,
                  labels=["text"] * n)


def synthetic_canvases(n: int, rng: np.random.Generator
                       ) -> List[np.ndarray]:
    """生成 n 张合成画布（尺寸 1024×768）。"""
    return [rng.integers(0, 255, size=(768, 1024, 3), dtype=np.uint8)
            for _ in range(n)]


def synthetic_artfrd_distances(config: str, n: int,
                               rng: np.random.Generator) -> np.ndarray:
    """按论文基准与 SD 生成某配置的 ArtFRD 距离样本（配对共享画布）。"""
    base, sd = ARTFRD_BASELINE[config]
    return rng.normal(base, sd, size=n)


def synthetic_compliance(config: str, n: int,
                         rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """按论文基准生成某配置的合规指标样本。"""
    b = COMPLIANCE_BASELINE[config]
    feas = rng.random(n) < b["feasibility"]
    overlap = np.clip(rng.normal(b["overlap"], 0.012, n), 0, None)
    alignment = np.clip(rng.normal(b["alignment"], 1.4, n), 0, None)
    ocr = np.clip(rng.normal(b["ocr"], 0.03, n), 0, 1)
    return dict(feasibility=feas, overlap=overlap,
                alignment=alignment, ocr=ocr)


def paired_artfrd_matrix(n_canvases: int, rng: np.random.Generator
                         ) -> Dict[str, np.ndarray]:
    """生成四配置在 n_canvases 张画布上的**配对** ArtFRD 距离矩阵。

    配对做法：先为每张画布抽一个共享的画布效应，再叠加各配置基准，
    使配置间差异落在论文报告的缺口量级上。
    """
    canvas_effect = rng.normal(0, 0.03, size=n_canvases)
    out: Dict[str, np.ndarray] = {}
    for cfg in CONFIGS:
        base, sd = ARTFRD_BASELINE[cfg]
        out[cfg] = base + canvas_effect + rng.normal(0, sd * 0.5, size=n_canvases)
    return out


def synthetic_paired_block(n_canvases: int, rng: np.random.Generator
                           ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    """生成四配置配对的 ArtFRD 距离与合规指标。

    引入一个**共享的画布质量 latent z**（高 z = 该画布本身质量好）：
      - ArtFRD 距离 = 基准 − 0.03·z + 噪声    （高 z → 距离小）
      - feasibility = 基准 + 0.08·z （越大越容易可行）
      - overlap     = 基准 − 0.008·z + 噪声
      - alignment   = 基准 − 1.2·z + 噪声
      - ocr         = 基准 + 0.015·z + 噪声
    如此，ArtFRD 距离与 feasibility、ocr 负相关，与 overlap、alignment 正相关，
    与论文 Section 4.1 报告的 16/16 方向一致模式吻合。

    各配置的均值与 SD 仍锚定论文报告值；配对差的 SD 由两配置独立噪声合成，
    C1–C2 约为 0.091，对应 Cohen's d_z ≈ 1.4。
    """
    z = rng.normal(0, 1, size=n_canvases)
    artfrd: Dict[str, np.ndarray] = {}
    compliance: Dict[str, Dict[str, np.ndarray]] = {}
    for cfg in CONFIGS:
        base, sd = ARTFRD_BASELINE[cfg]
        artfrd[cfg] = base - 0.03 * z + rng.normal(0, sd * 1.0, size=n_canvases)
        b = COMPLIANCE_BASELINE[cfg]
        compliance[cfg] = dict(
            feasibility=rng.random(n_canvases) < np.clip(b["feasibility"] + 0.08 * z, 0, 1),
            overlap=np.clip(rng.normal(b["overlap"] - 0.008 * z, 0.010, n_canvases), 0, None),
            alignment=np.clip(rng.normal(b["alignment"] - 1.2 * z, 1.2, n_canvases), 0, None),
            ocr=np.clip(rng.normal(b["ocr"] + 0.015 * z, 0.022, n_canvases), 0, 1),
        )
    return artfrd, compliance



def reference_pool(n_images: int, dimension: int, rng: np.random.Generator
                   ) -> np.ndarray:
    """生成专业海报参考池的特征（用于 GMM 与 Fisher–Rao 流程跑通）。"""
    mean = np.zeros(dimension)
    cov = np.eye(dimension) * 0.5
    return rng.multivariate_normal(mean, cov, size=n_images)
