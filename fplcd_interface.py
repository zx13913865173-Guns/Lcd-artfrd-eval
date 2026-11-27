"""FP-LCD 生成器接口（对应论文 Section 3 的四个配置）。

本模块只提供**调用接口与配置开关**；真正的生成器实现来自参考文献 [1]
(Feasibility-projection-guided layout-constrained diffusion)。复现评估链时，
把本地 FP-LCD 实现与权重接入 ``FPLCDInterface.generate()`` 即可；若只验证评估
链路，可用 ``synthetic=True`` 走合成分支。

四个配置（论文 Section 3）：
    C1_Full            : 投影 + 硬约束 + 软约束 + 自适应权重 + OCR 引导（完整管线）
    C2_wo_Projection   : 去掉投影，其余保留（约束仅靠可微惩罚）
    C3_HardOnly        : 保留投影与硬约束，去掉软约束（自适应权重随之失效）
    C4_wo_Adaptive     : 保留投影、硬约束与软约束（固定权重），去掉自适应权重
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

CONFIGS = ["C1_Full", "C2_wo_Projection", "C3_HardOnly", "C4_wo_Adaptive"]

# 每个配置的开关组合，与 configs/default.yaml 的 configs 段保持一致
CONFIG_FLAGS = {
    "C1_Full": dict(projection=True, hard_constraints=True,
                    soft_constraints=True, adaptive_weighting=True),
    "C2_wo_Projection": dict(projection=False, hard_constraints=True,
                             soft_constraints=True, adaptive_weighting=True),
    "C3_HardOnly": dict(projection=True, hard_constraints=True,
                        soft_constraints=False, adaptive_weighting=False),
    "C4_wo_Adaptive": dict(projection=True, hard_constraints=True,
                           soft_constraints=True, adaptive_weighting=False),
}


@dataclass
class Layout:
    """一张海报的布局：元素框以归一化 (x, y, w, h) 表示，左上角为原点。"""

    canvas_id: int
    config: str
    boxes: np.ndarray                      # (N, 4), 归一化到 [0, 1]
    labels: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=float)
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
            raise ValueError("boxes 必须为 (N, 4) 的归一化框")


class FPLCDInterface:
    """FP-LCD 生成器调用封装。

    真实模式下 ``generate`` 应调用本地 FP-LCD 实现；当前预留 ``self._impl`` 钩子，
    未接入时抛错提示。合成模式（``synthetic=True``）由 ``src.synthetic`` 提供布局。
    """

    def __init__(self, config: str, projection_interval: int = 3, seed: int = 0):
        if config not in CONFIG_FLAGS:
            raise ValueError(f"未知配置 {config}，可选 {CONFIGS}")
        self.config = config
        self.flags = CONFIG_FLAGS[config]
        self.projection_interval = projection_interval
        self.rng = np.random.default_rng(seed)
        self._impl = None            # 接入本地 FP-LCD 实现的钩子

    def attach_implementation(self, impl) -> None:
        """接入本地 FP-LCD 实现（需实现 generate(canvas, flags, s) -> boxes）。"""
        self._impl = impl

    def generate(self, canvas: np.ndarray, num_elements: int = 5) -> Layout:
        """在给定画布上生成布局。"""
        if self._impl is not None:
            boxes = self._impl.generate(canvas, self.flags, self.projection_interval)
            return Layout(canvas_id=int(canvas) if np.isscalar(canvas) else -1,
                          config=self.config, boxes=boxes)
        raise RuntimeError(
            "未接入 FP-LCD 实现。请在 src/fplcd_interface.py 中调用 "
            "attach_implementation()，或使用合成模式 (synthetic=True)。"
        )


def generate_all_configs(canvases: Sequence[np.ndarray],
                         num_elements: int = 5,
                         projection_interval: int = 3,
                         seed: int = 0) -> List[Layout]:
    """在同一批画布上渲染全部四个配置（配对设计使所有对比为画布内配对）。"""
    layouts: List[Layout] = []
    for ci, canvas in enumerate(canvases):
        for cfg in CONFIGS:
            gen = FPLCDInterface(cfg, projection_interval, seed + ci)
            if gen._impl is None:
                from .synthetic import synthetic_layout
                layouts.append(synthetic_layout(cfg, ci, num_elements, gen.rng))
            else:
                layouts.append(gen.generate(canvas, num_elements))
    return layouts
