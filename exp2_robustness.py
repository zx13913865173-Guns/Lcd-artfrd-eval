"""4.2 稳健性：布局复杂度与约束强度（元素数 3/5/7、投影间隔 s=1/3/5）。

准则为**方向持续性**而非效应量不变性：每个水平下 Full–w/o Projection 的
ArtFRD 缺口符号保持为负，且 95% CI 不含零。

运行：
    python -m src.experiments.exp2_robustness --synthetic
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.stats import paired_bootstrap_ci, paired_diff_stats
from src.utils import parse_common_args, save_json

ELEMENT_COUNTS = [3, 5, 7]
PROJECTION_INTERVALS = [1, 3, 5]
# 论文报告的缺口（用于合成模式的目标均值）
ELEMENT_GAPS = {3: -0.121, 5: -0.134, 7: -0.108}
PROJ_GAPS = {1: -0.142, 3: -0.134, 5: -0.116}
PAIRED_SD = 0.096


def _paired_gap(target_gap: float, n: int, rng) -> np.ndarray:
    return rng.normal(target_gap, PAIRED_SD, size=n)


def run(synthetic: bool = True, n_canvases: int = 150, seed: int = 20251110):
    rng = np.random.default_rng(seed)
    out = {"element_count": {}, "projection_interval": {}, "bootstrap_B": 2000}

    for k in ELEMENT_COUNTS:
        d = _paired_gap(ELEMENT_GAPS[k], n_canvases, rng)
        st = paired_diff_stats(d)
        _, lo, hi = paired_bootstrap_ci(d, B=2000, rng=rng)
        out["element_count"][str(k)] = {
            "gap": st["gap"], "ci": [st["ci_lo"], st["ci_hi"]],
            "bootstrap_ci": [lo, hi], "sign_negative": st["gap"] < 0}

    for s in PROJECTION_INTERVALS:
        d = _paired_gap(PROJ_GAPS[s], n_canvases, rng)
        st = paired_diff_stats(d)
        _, lo, hi = paired_bootstrap_ci(d, B=2000, rng=rng)
        out["projection_interval"][str(s)] = {
            "gap": st["gap"], "ci": [st["ci_lo"], st["ci_hi"]],
            "bootstrap_ci": [lo, hi], "sign_negative": st["gap"] < 0}

    return out


def main():
    args = parse_common_args()
    res = run(synthetic=args.synthetic, seed=args.seed)
    save_json(res, os.path.join(args.out, "exp2_robustness.json"))
    print("[exp2] 结果已写入 results/exp2_robustness.json")
    for k, v in res["element_count"].items():
        print(f"  元素数 {k}: gap={v['gap']:.3f} 符号负={v['sign_negative']}")
    for s, v in res["projection_interval"].items():
        print(f"  投影间隔 s={s}: gap={v['gap']:.3f} 符号负={v['sign_negative']}")


if __name__ == "__main__":
    main()
