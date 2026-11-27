"""生成论文的六张图（对应论文 Section 6 的 Figure 1–6）。

图内标签沿用论文英文表述。运行：
    python figures/make_figures.py --out results/figures
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import ensure_dir, load_expected

CONFIG_ORDER = ["C1_Full", "C2_wo_Projection", "C3_HardOnly", "C4_wo_Adaptive"]


def fig1_architecture(out_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis("off")
    boxes = {
        "FP-LCD generator\n(C1–C4)": (0.02, 0.6, 0.24, 0.3),
        "Rendering control\n(fixed template)": (0.32, 0.6, 0.24, 0.3),
        "Compliance metrics\nfeas/overlap/align/OCR": (0.62, 0.65, 0.34, 0.22),
        "ArtFRD branch\n(post hoc)": (0.62, 0.28, 0.34, 0.22),
        "Fisher–Rao distance\nto reference GMM": (0.62, 0.02, 0.34, 0.2),
    }
    for label, (x, y, w, h) in boxes.items():
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=True, alpha=0.15,
                                   edgecolor="black"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)
    for (x0, y0, x1, y1) in [(0.26, 0.75, 0.32, 0.75), (0.56, 0.75, 0.62, 0.75),
                             (0.56, 0.5, 0.62, 0.5), (0.79, 0.5, 0.79, 0.28)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Figure 1. Evaluation-chain architecture")
    fig.savefig(os.path.join(out_dir, "figure1_architecture.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def fig2_ablation(out_dir, exp):
    s = exp["summary"]
    art = [s[c]["artfrd_distance"] for c in CONFIG_ORDER]
    feas = [s[c]["feasibility_rate"] for c in CONFIG_ORDER]
    ovl = [s[c]["overlap_rate"] for c in CONFIG_ORDER]
    y = np.arange(len(CONFIG_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].barh(y + 0.2, feas, height=0.35, label="feasibility", color="#4c72b0")
    axes[0].barh(y - 0.2, ovl, height=0.35, label="overlap", color="#dd8452")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(CONFIG_ORDER, fontsize=8)
    axes[0].legend(fontsize=8)
    axes[0].set_title("Compliance metrics")
    axes[1].scatter(art, y, color="#55a868", s=60)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_title("ArtFRD distance")
    fig.suptitle("Figure 2. Ablation attribution (paired dot plot)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure2_ablation.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def fig3_robustness(out_dir, exp):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ec = exp["element_count"]
    xs = list(ec.keys())
    gaps = [ec[k]["gap"] for k in xs]
    lo = [ec[k]["ci"][0] for k in xs]
    hi = [ec[k]["ci"][1] for k in xs]
    axes[0].errorbar(range(len(xs)), gaps, yerr=[np.array(gaps) - np.array(lo),
                                                 np.array(hi) - np.array(gaps)],
                     marker="o", capsize=4)
    axes[0].axhline(0, color="gray", lw=0.8)
    axes[0].set_xticks(range(len(xs)))
    axes[0].set_xticklabels(xs)
    axes[0].set_xlabel("element count")
    axes[0].set_ylabel("ArtFRD gap (Full – w/o Projection)")
    axes[0].set_title("Layout complexity")
    pi = exp["projection_interval"]
    xs = list(pi.keys())
    gaps = [pi[k]["gap"] for k in xs]
    lo = [pi[k]["ci"][0] for k in xs]
    hi = [pi[k]["ci"][1] for k in xs]
    axes[1].errorbar(range(len(xs)), gaps, yerr=[np.array(gaps) - np.array(lo),
                                                 np.array(hi) - np.array(gaps)],
                     marker="o", capsize=4, color="#c44e52")
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_xticks(range(len(xs)))
    axes[1].set_xticklabels(xs)
    axes[1].set_xlabel("projection interval s")
    axes[1].set_title("Constraint strength")
    fig.suptitle("Figure 3. Robustness (paired bootstrap bands, B=2000)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure3_robustness.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def fig4_generalization(out_dir, exp):
    fig, ax = plt.subplots(figsize=(5, 4))
    for cfg, marker in [("C1_Full", "o"), ("C2_wo_Projection", "s")]:
        ax.plot([0, 1], [exp["CGL"][cfg], exp["PKU"][cfg]], marker=marker,
                label=cfg)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["CGL", "PKU"])
    ax.set_ylabel("ArtFRD distance")
    ax.legend(fontsize=8)
    ax.set_title("Figure 4. Cross-dataset rank persistence")
    fig.savefig(os.path.join(out_dir, "figure4_generalization.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def fig5_cross_method(out_dir, exp):
    fig, ax = plt.subplots(figsize=(6, 4))
    methods = exp["ordered_by_overlap"]
    ovl = [exp["overlap"][m].get("CGL", exp["overlap"][m].get("PKU"))
           for m in methods]
    ax.barh(methods, ovl, color="#8172b3")
    for i, m in enumerate(methods):
        ax.text(ovl[i], i, f"  ArtFRD#{exp['artfrd_rank'][m]}", va="center",
                fontsize=8)
    ax.set_xlabel("overlap rate (CGL)")
    ax.set_title("Figure 5. Cross-method compliance convergence")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure5_cross_method.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def fig6_validity(out_dir, exp1, exp6):
    corr = exp1["within_config_correlation"]
    metrics = ["feasibility", "overlap", "alignment", "ocr"]
    M = np.array([[corr[c][m] for m in metrics] for c in CONFIG_ORDER])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    im = axes[0].imshow(M, cmap="coolwarm", vmin=-0.5, vmax=0.5)
    axes[0].set_xticks(range(len(metrics)))
    axes[0].set_xticklabels(metrics, rotation=30, fontsize=8)
    axes[0].set_yticks(range(len(CONFIG_ORDER)))
    axes[0].set_yticklabels(CONFIG_ORDER, fontsize=8)
    axes[0].set_title("Spearman correlations")
    fig.colorbar(im, ax=axes[0])
    st = exp1["full_vs_wo_projection"]
    axes[1].errorbar([0], [st["gap"]],
                     yerr=[[st["gap"] - st["ci_lo"]], [st["ci_hi"] - st["gap"]]],
                     marker="o", capsize=5)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_xticks([])
    axes[1].set_title(f"Full–w/o Proj\nd_z={st['cohens_dz']:.2f}")
    m34 = exp1["mcnemar_c3_vs_c4"]
    axes[2].errorbar([0], [m34["artfrd_gap"]],
                     yerr=[[m34["artfrd_gap"] - m34["artfrd_ci"][0]],
                           [m34["artfrd_ci"][1] - m34["artfrd_gap"]]],
                     marker="o", capsize=5, color="#55a868")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[2].set_xticks([])
    axes[2].set_title("C3–C4 ArtFRD separation")
    fig.suptitle("Figure 6. Calibration and validity summary")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "figure6_validity.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    ensure_dir(args.out)
    import json

    def _load(name, default=None):
        p = os.path.join(args.results, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return default

    exp1 = _load("exp1_stepwise_ablation.json")
    exp2 = _load("exp2_robustness.json")
    exp3 = _load("exp3_cross_dataset.json")
    exp4 = _load("exp4_cross_method.json")
    exp6 = _load("exp6_feature_ablation.json")
    if exp1 is None:
        raise SystemExit("缺少 exp1 结果，请先运行 scripts/run_all.sh")

    fig1_architecture(args.out)
    fig2_ablation(args.out, exp1)
    fig3_robustness(args.out, exp2)
    fig4_generalization(args.out, exp3)
    fig5_cross_method(args.out, exp4)
    fig6_validity(args.out, exp1, exp6)
    print(f"[figures] 六张图已写入 {args.out}")


if __name__ == "__main__":
    main()
