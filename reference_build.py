

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .constraint_screen import screen_batch


@dataclass
class ReferenceSet:
    name: str
    features: np.ndarray          # (M, D) 参考图像特征
    canvas_ids: np.ndarray        # (M,) 原始池中的 id
    meta: Dict[str, object]


def build_primary(pool_features: np.ndarray, pool_ids: Sequence[int],
                  aesthetic_scores: Optional[np.ndarray] = None,
                  size: int = 500) -> ReferenceSet:
    """构建主参考：仅按美学质量筛选 size 张。"""
    order = np.argsort(-np.asarray(aesthetic_scores)) if aesthetic_scores is not None \
        else np.arange(len(pool_ids))
    sel = order[:size]
    return ReferenceSet("primary", pool_features[sel],
                        np.asarray(pool_ids)[sel],
                        {"screened_for": "aesthetics_only", "size": len(sel)})


def build_compliance_screened(pool_layouts: Dict[int, np.ndarray],
                              primary: ReferenceSet,
                              margin: float = 0.05) -> ReferenceSet:

    mask = screen_batch([pool_layouts[int(c)] for c in primary.canvas_ids], margin)
    passed = int(mask.sum())
    return ReferenceSet("compliance_screened", primary.features[mask],
                        primary.canvas_ids[mask],
                        {"parent": "primary", "passed": passed,
                         "excluded": int(len(mask) - passed),
                         "excluded_rate": float(1 - mask.mean())})


def build_secondary(pool_features: np.ndarray, pool_ids: Sequence[int],
                    primary: ReferenceSet, size: int = 250) -> ReferenceSet:
 
    remaining = [i for i, cid in enumerate(pool_ids)
                 if cid not in set(primary.canvas_ids.tolist())]
    sel = np.asarray(remaining)[:size]
    ids = np.asarray(pool_ids)[sel]
    if set(ids.tolist()) & set(primary.canvas_ids.tolist()):
        raise ValueError("次级参考与主参考存在交集，违反不相交约束")
    return ReferenceSet("secondary", pool_features[sel], ids,
                        {"disjoint_from_primary": True, "size": len(sel)})


def build_all(pool_features: np.ndarray, pool_ids: Sequence[int],
              pool_layouts: Dict[int, np.ndarray],
              aesthetic_scores: Optional[np.ndarray] = None,
              primary_size: int = 500,
              secondary_size: int = 250) -> Tuple[ReferenceSet, ReferenceSet, ReferenceSet]:
  
    primary = build_primary(pool_features, pool_ids, aesthetic_scores, primary_size)
    control = build_compliance_screened(pool_layouts, primary)
    secondary = build_secondary(pool_features, pool_ids, primary, secondary_size)
    return primary, control, secondary
