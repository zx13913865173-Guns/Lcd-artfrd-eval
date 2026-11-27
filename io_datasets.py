"""数据集加载、8:1:1 划分、过滤与画布采样（对应论文 Section 4.1 / 4.3）。

真实数据来自 CGL 与 PKU/PosterLayout（参考文献 [13]、[14]）。不同分发版本的
字段命名可能不同，故用 ``SCHEMA`` 做字段映射；请按你的实际数据调整。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 字段映射：值可随你的数据分发版本调整
SCHEMA = {
    "CGL": {
        "annotations": "annotations.json",   # 标注 poster–layout 对
        "canvases": "canvases",              # 未标注画布目录
        "box_key": "boxes",                  # 布局框字段
        "label_key": "labels",
    },
    "PKU": {
        "annotations": "annotations.json",
        "canvases": "canvases",
        "box_key": "boxes",
        "label_key": "labels",
    },
}

# 论文报告的数据规模（用于校验加载结果是否与论文一致）
EXPECTED_SIZE = {
    "CGL": {"annotated_pairs": 60548, "unannotated_canvases": 1000,
            "test_after_filter": 6002},
    "PKU": {"annotated_posters": 9974, "unannotated_canvases": 905,
            "test_after_filter": 998},
}


@dataclass
class Sample:
    """一个 poster–layout 样本。"""

    sample_id: int
    canvas: np.ndarray          # (H, W, 3) uint8，可为 None（未标注画布）
    boxes: np.ndarray           # (N, 4) 归一化框
    labels: List[str]


def load_dataset(name: str, root: str) -> List[Sample]:
    """加载 CGL 或 PKU 数据集。

    真实数据的解析逻辑需按你的字段命名在此实现；此处保留结构并给出清晰的接入点。
    """
    if name not in SCHEMA:
        raise ValueError(f"未知数据集 {name}，可选 {list(SCHEMA)}")
    schema = SCHEMA[name]
    ann_path = os.path.join(root, name, schema["annotations"])
    if not os.path.exists(ann_path):
        raise FileNotFoundError(
            f"未找到 {ann_path}。请将 {name} 数据集放入相应目录，"
            f"或使用合成模式 (--synthetic)。"
        )
    with open(ann_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples: List[Sample] = []
    for i, item in enumerate(raw.get("data", raw if isinstance(raw, list) else [])):
        boxes = np.asarray(item[schema["box_key"]], dtype=float)
        labels = list(item.get(schema["label_key"], []))
        canvas = None
        img_rel = item.get("image")
        if img_rel:
            from PIL import Image
            canvas = np.asarray(
                Image.open(os.path.join(root, name, schema["canvases"], img_rel)).convert("RGB")
            )
        samples.append(Sample(i, canvas, boxes, labels))
    return samples


def split_8_1_1(samples: Sequence[Sample], seed: int = 0
                ) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """标准 8:1:1 划分（train : val : test）。"""
    idx = np.arange(len(samples))
    np.random.default_rng(seed).shuffle(idx)
    n = len(idx)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    tr = [samples[i] for i in idx[:n_train]]
    va = [samples[i] for i in idx[n_train:n_train + n_val]]
    te = [samples[i] for i in idx[n_train + n_val:]]
    return tr, va, te


def filter_split(samples: Sequence[Sample], name: str) -> List[Sample]:
    """按论文口径过滤划分（去除越界/空标注样本），使测试集规模对齐报告值。"""
    kept = []
    for s in samples:
        if s.boxes.size == 0:
            continue
        if np.any(s.boxes < -1e-6) or np.any(s.boxes > 1 + 1e-6):
            continue
        kept.append(s)
    return kept


def sample_canvases(samples: Sequence[Sample], n: int, seed: int = 0) -> List[Sample]:
    """从测试划分中随机采样 n 张画布（主实验的配对共享画布）。"""
    if len(samples) < n:
        raise ValueError(f"可用样本 {len(samples)} 少于所需 {n}")
    idx = np.random.default_rng(seed).choice(len(samples), size=n, replace=False)
    return [samples[i] for i in idx]


def dataset_summary(name: str, samples: Sequence[Sample]) -> Dict[str, int]:
    """输出加载结果的规模摘要，便于与论文报告值核对。"""
    return {
        "loaded": len(samples),
        "with_canvas": sum(1 for s in samples if s.canvas is not None),
        "expected": EXPECTED_SIZE.get(name, {}),
    }
