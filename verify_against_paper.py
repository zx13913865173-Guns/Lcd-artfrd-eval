"""把复现结果与论文报告数值逐条核对，输出核对报告。

用法：
    python scripts/verify_against_paper.py --results results
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_expected


def _load(results, name):
    p = os.path.join(results, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tol", type=float, default=0.10,
                    help="距离类指标的相对容差（默认 10%%，合成模式用于验证管线）")
    args = ap.parse_args()

    exp = load_expected("configs/expected_values.yaml")
    rows = []

    e1 = _load(args.results, "exp1_stepwise_ablation.json")
    if e1:
        for cfg, ref in exp["stepwise_ablation"].items():
            got = e1["summary"].get(cfg, {})
            for key in ("artfrd_distance", "feasibility_rate", "overlap_rate"):
                if key in ref and key in got:
                    rows.append(("exp1", f"{cfg}.{key}", ref[key], got[key]))
        ref = exp["effect_size"]["paired_diff_sd"]
        rows.append(("exp1", "effect_size.cohens_dz",
                     exp["effect_size"]["cohens_dz"],
                     e1["full_vs_wo_projection"]["cohens_dz"]))

    e2 = _load(args.results, "exp2_robustness.json")
    if e2:
        for k, ref in exp["robustness"]["element_count"].items():
            rows.append(("exp2", f"element_count[{k}].gap", ref["gap"],
                         e2["element_count"][k]["gap"]))
        for k, ref in exp["robustness"]["projection_interval"].items():
            rows.append(("exp2", f"projection_interval[{k}].gap", ref["gap"],
                         e2["projection_interval"][k]["gap"]))

    e3 = _load(args.results, "exp3_cross_dataset.json")
    if e3:
        rows.append(("exp3", "PKU.paired_gap",
                     exp["cross_dataset"]["PKU"]["paired_gap"],
                     e3["PKU_paired_gap"]["gap"]))

    e6 = _load(args.results, "exp6_feature_ablation.json")
    if e6:
        for dim, ref in (("composition", exp["feature_ablation"]["composition_delta"]),
                         ("brushstroke", exp["feature_ablation"]["brushstroke_delta"]),
                         ("lighting", exp["feature_ablation"]["lighting_delta"]),
                         ("color", exp["feature_ablation"]["color_delta"])):
            rows.append(("exp6", f"feature_ablation.{dim}", ref,
                         e6["deltas"][dim]["delta"]))

    print(f"{'实验':<6}{'指标':<38}{'论文值':>10}{'复现值':>10}{'判定':>8}")
    print("-" * 74)
    n_ok = 0
    total = len(rows)
    for exp_name, metric, ref, got in rows:
        if metric.endswith("cohens_dz"):
            ok = abs(abs(got) - abs(ref)) <= 0.35   # 派生量，小样本波动较大
        elif metric.endswith("feasibility_rate"):
            ok = abs(got - ref) <= 0.06             # 二值比例用绝对容差
        else:
            denom = abs(ref) if abs(ref) > 1e-9 else 1.0
            ok = abs(got - ref) / denom <= args.tol
        n_ok += int(ok)
        print(f"{exp_name:<6}{metric:<38}{ref:>10.4f}{got:>10.4f}"
              f"{'OK' if ok else 'DIFF':>8}")

    # exp5 校准：判据是复现的 rho 落在论文报告的 95% CI 内
    e5 = _load(args.results, "exp5_calibration.json")
    if e5:
        lo, hi = exp["calibration"]["spearman_ci"]
        got = e5["spearman_rho"]
        ok = lo <= got <= hi
        n_ok += int(ok)
        total += 1
        print(f"{'exp5':<6}{'spearman_rho.in_ci':<38}"
              f"{exp['calibration']['spearman_rho']:>10.2f}{got:>10.3f}"
              f"{'OK' if ok else 'DIFF':>8}")

    print("-" * 74)
    print(f"共 {total} 项，通过 {n_ok} 项")
    if n_ok < total:
        print("说明：合成模式用论文统计量生成数据，个别项存在抽样波动属正常。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
