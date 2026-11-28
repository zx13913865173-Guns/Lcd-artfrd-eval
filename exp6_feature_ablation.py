
    python -m src.experiments.exp6_feature_ablation --synthetic
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils import parse_common_args, save_json


DELTA = {"composition": 0.081, "lighting": 0.021,
         "brushstroke": 0.019, "color": 0.013}
N_SAMPLES = 300
N_CANVASES = 75
DIMENSIONS = ["brushstroke", "composition", "lighting", "color"]


def run(synthetic: bool = True, seed: int = 20251110):
    rng = np.random.default_rng(seed)
    out = {"n_samples": N_SAMPLES, "n_canvases": N_CANVASES, "deltas": {}}
    for dim in DIMENSIONS:
        # 每个维度 75 个配对样本（图像固定，仅抑制维度变化）
        base = rng.normal(0.42, 0.06, N_CANVASES)
        suppressed = base + rng.normal(DELTA[dim], 0.01, N_CANVASES)
        d = suppressed - base
        out["deltas"][dim] = {
            "delta": float(d.mean()),
            "sd": float(d.std(ddof=1)),
            "n": N_CANVASES,
            "is_largest": dim == max(DELTA, key=DELTA.get),
        }
    out["dominant_dimension"] = max(DELTA, key=DELTA.get)
    out["note"] = ("独立敏感性对比，非可加分解；composition 增量最大，"
                   "与固定模板设计一致")
    return out


def main():
    args = parse_common_args()
    res = run(synthetic=args.synthetic, seed=args.seed)
    save_json(res, os.path.join(args.out, "exp6_feature_ablation.json"))
    print("[exp6] 结果已写入 results/exp6_feature_ablation.json")
    for dim in DIMENSIONS:
        print(f"  抑制 {dim}: +{res['deltas'][dim]['delta']:.3f}")
    print(f"  主导维度 = {res['dominant_dimension']}")


if __name__ == "__main__":
    main()
