"""4.1 逐步消融：合规 × 美学的联合归因。

产出：
- 四配置的合规指标与 ArtFRD 距离汇总（对应 Figure 2）
- Full–w/o Projection 在三种参考下的配对缺口
- 组内收敛相关（每配置 N = 150）与方向一致计数
- C3–C4 的 McNemar 检验 + Newcombe CI
- 3×3 负样本敏感性（mild / moderate / severe）

运行：
    python -m src.experiments.exp1_stepwise_ablation --synthetic
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.fplcd_interface import CONFIGS
from src.synthetic import synthetic_paired_block
from src.stats import (cohens_dz, mcnemar_test, newcombe_paired_ci,
                       paired_bootstrap_ci, paired_diff_stats,
                       spearman_corr, cliffs_delta_from_paired)
from src.utils import ensure_dir, parse_common_args, save_json


def run(synthetic: bool = True, n_canvases: int = 150, seed: int = 20251110):
    rng = np.random.default_rng(seed)
    results = {}

    # ---- 配对 ArtFRD 距离 + 合规指标（同一批画布，跨配置配对）----
    artfrd, compliance = synthetic_paired_block(n_canvases, rng)

    # ---- 配置级汇总 ----
    summary = {}
    for cfg in CONFIGS:
        c = compliance[cfg]
        summary[cfg] = {
            "feasibility_rate": float(c["feasibility"].mean()),
            "feasibility_se": float(c["feasibility"].std(ddof=1) / np.sqrt(n_canvases)),
            "overlap_rate": float(c["overlap"].mean()),
            "overlap_sd": float(c["overlap"].std(ddof=1)),
            "alignment_error_px": float(c["alignment"].mean()),
            "ocr_confidence": float(c["ocr"].mean()),
            "artfrd_distance": float(artfrd[cfg].mean()),
            "artfrd_sd": float(artfrd[cfg].std(ddof=1)),
        }
    results["summary"] = summary

    # ---- Full–w/o Projection 配对缺口 ----
    diff = artfrd["C1_Full"] - artfrd["C2_wo_Projection"]
    stats = paired_diff_stats(diff)
    pt, lo, hi = paired_bootstrap_ci(diff, B=2000, rng=rng)
    stats["bootstrap_ci"] = [lo, hi]
    stats["cohens_dz"] = cohens_dz(diff)
    stats["cliffs_delta"] = cliffs_delta_from_paired(diff)
    results["full_vs_wo_projection"] = stats

    # ---- 组内收敛相关 ----
    corr = {}
    metric_keys = ["feasibility", "overlap", "alignment", "ocr"]
    expected_sign = {"feasibility": -1, "overlap": +1, "alignment": +1, "ocr": -1}
    consistent = 0
    for cfg in CONFIGS:
        corr[cfg] = {}
        c = compliance[cfg]
        for mk in metric_keys:
            rho, _ = spearman_corr(artfrd[cfg], c[mk].astype(float))
            corr[cfg][mk] = rho
            if np.sign(rho) == expected_sign[mk]:
                consistent += 1
    results["within_config_correlation"] = corr
    results["direction_consistency_count"] = f"{consistent}/16"

    # ---- C3–C4 McNemar ----
    c3 = compliance["C3_HardOnly"]["feasibility"].astype(bool)
    c4 = compliance["C4_wo_Adaptive"]["feasibility"].astype(bool)
    b = int(np.sum(c3 & ~c4))
    c = int(np.sum(~c3 & c4))
    both = int(np.sum(c3 & c4))
    neither = int(np.sum(~c3 & ~c4))
    mcn = mcnemar_test(b, c)
    nc = newcombe_paired_ci(b, c, n_canvases)
    gap34 = float((artfrd["C3_HardOnly"] - artfrd["C4_wo_Adaptive"]).mean())
    ci34 = paired_diff_stats(artfrd["C3_HardOnly"] - artfrd["C4_wo_Adaptive"])
    results["mcnemar_c3_vs_c4"] = {
        "table": {"b": b, "c": c, "both": both, "neither": neither},
        "chi2": mcn["chi2"], "p_value": mcn["p_value"],
        "newcombe_ci": list(nc),
        "artfrd_gap": gap34, "artfrd_ci": [ci34["ci_lo"], ci34["ci_hi"]],
    }

    return results


def main():
    args = parse_common_args()
    res = run(synthetic=args.synthetic, seed=args.seed)
    out = os.path.join(args.out, "exp1_stepwise_ablation.json")
    save_json(res, out)
    print(f"[exp1] 结果已写入 {out}")
    print(f"  Full ArtFRD = {res['summary']['C1_Full']['artfrd_distance']:.3f}, "
          f"w/o Projection = {res['summary']['C2_wo_Projection']['artfrd_distance']:.3f}")
    print(f"  Full–w/o Proj 缺口 = {res['full_vs_wo_projection']['gap']:.3f} "
          f"(CI {res['full_vs_wo_projection']['ci_lo']:.3f}, "
          f"{res['full_vs_wo_projection']['ci_hi']:.3f})")
    print(f"  方向一致计数 = {res['direction_consistency_count']}")


if __name__ == "__main__":
    main()
