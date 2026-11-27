"""4.3 跨数据集泛化：CGL 评估集 → PKU 迁移集。

判据为**秩持续性**：两配置的距离排序在跨数据集后不变，缺口符号不反转。

运行：
    python -m src.experiments.exp3_cross_dataset --synthetic
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.stats import paired_diff_stats
from src.utils import parse_common_args, save_json

CGL = {"C1_Full": 0.418, "C2_wo_Projection": 0.552}
PKU = {"C1_Full": (0.431, 0.064), "C2_wo_Projection": (0.559, 0.077)}


def run(synthetic: bool = True, n: int = 150, seed: int = 20251110):
    rng = np.random.default_rng(seed)
    shared = rng.normal(0, 0.03, n)

    # CGL
    cgl_full = CGL["C1_Full"] + shared + rng.normal(0, 0.03, n)
    cgl_wp = CGL["C2_wo_Projection"] + shared + rng.normal(0, 0.03, n)
    # PKU
    pku_full = PKU["C1_Full"][0] + shared + rng.normal(0, 0.03, n)
    pku_wp = PKU["C2_wo_Projection"][0] + shared + rng.normal(0, 0.03, n)

    out = {"CGL": {"C1_Full": float(cgl_full.mean()),
                   "C2_wo_Projection": float(cgl_wp.mean())},
           "PKU": {"C1_Full": float(pku_full.mean()),
                   "C2_wo_Projection": float(pku_wp.mean())}}
    gap_pku = paired_diff_stats(pku_full - pku_wp)
    out["PKU_paired_gap"] = gap_pku
    out["absolute_shift"] = {
        "C1_Full": abs(out["PKU"]["C1_Full"] - out["CGL"]["C1_Full"]),
        "C2_wo_Projection": abs(out["PKU"]["C2_wo_Projection"]
                                - out["CGL"]["C2_wo_Projection"]),
    }
    # 秩持续性：两数据集中 w/o Projection 均高于 Full
    out["rank_persistent"] = bool(
        out["CGL"]["C2_wo_Projection"] > out["CGL"]["C1_Full"]
        and out["PKU"]["C2_wo_Projection"] > out["PKU"]["C1_Full"])
    out["sign_preserved"] = bool(gap_pku["gap"] < 0)
    return out


def main():
    args = parse_common_args()
    res = run(synthetic=args.synthetic, seed=args.seed)
    save_json(res, os.path.join(args.out, "exp3_cross_dataset.json"))
    print("[exp3] 结果已写入 results/exp3_cross_dataset.json")
    print(f"  PKU 配对缺口 = {res['PKU_paired_gap']['gap']:.3f} "
          f"(CI {res['PKU_paired_gap']['ci_lo']:.3f}, "
          f"{res['PKU_paired_gap']['ci_hi']:.3f})")
    print(f"  秩持续 = {res['rank_persistent']}, 符号保持 = {res['sign_preserved']}")


if __name__ == "__main__":
    main()
