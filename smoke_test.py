"""冒烟测试：验证各模块在真实实现路径下可正常调用。

运行：
    python tests/smoke_test.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.artfrd import (ArtFRDScorer, extract_feature_vector, fit_gmm,
                        fisher_rao_gaussian, fisher_rao_gmm)
from src.artfrd.gmm import gmm_params
from src.compliance_metrics import (alignment_error, feasibility_rate,
                                    overlap_rate, summarize_compliance)
from src.constraint_screen import passes_screen, screen_batch
from src.perturbations import build_negative_controls, cell_counts
from src.reference_build import build_all
from src.render_template import TEMPLATE, render_layout
from src.stats import (cliffs_delta, cohens_dz, mcnemar_test,
                       newcombe_paired_ci, paired_bootstrap_ci,
                       paired_diff_stats, spearman_corr)


def main():
    rng = np.random.default_rng(0)

    # 1. 渲染 + 约束筛选 + 合规指标
    boxes = np.array([[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.3, 0.3]])
    img = render_layout(boxes, (256, 192), TEMPLATE, content_seed=1)
    assert isinstance(img, Image.Image), "render_layout 未返回 PIL 图像"
    assert passes_screen(boxes), "合法布局应通过约束筛选"
    bad = np.array([[0.0, 0.0, 0.5, 0.5], [0.2, 0.2, 0.5, 0.5]])
    assert not passes_screen(bad), "越界+重叠布局不应通过筛选"
    sm = summarize_compliance([boxes, bad])
    assert 0 <= sm["feasibility_rate"] <= 1
    _ = screen_batch([boxes, bad])
    print("[ok] render / constraint_screen / compliance_metrics")

    # 2. ArtFRD 特征 + GMM + Fisher-Rao
    imgs, bl = [], []
    for i in range(30):
        b = np.array([[0.1 + 0.02 * i % 0.6, 0.2, 0.2, 0.2],
                      [0.5, 0.5, 0.25, 0.25]])
        imgs.append(render_layout(b, (128, 96), TEMPLATE, content_seed=i))
        bl.append(b)
    feats = np.stack([extract_feature_vector(im, bx) for im, bx in zip(imgs, bl)])
    assert feats.shape[1] == 16, f"特征维度应为 16，得到 {feats.shape[1]}"
    gmm = fit_gmm(feats, n_components=3, seed=0)
    w, mu, cov = gmm_params(gmm)
    assert cov.ndim == 3, "full 协方差应为 (K, D, D)"
    d_self = fisher_rao_gaussian(mu[0], cov[0], mu[0], cov[0])
    assert abs(d_self) < 1e-6, "同一高斯的 Fisher-Rao 距离应为 0"
    d_mix = fisher_rao_gmm(w, mu, cov, w, mu, cov)
    assert d_mix >= 0
    scorer = ArtFRDScorer(feats, n_components=3, seed=0)
    d_img = scorer.score_image(imgs[0], bl[0])
    assert d_img >= 0
    print(f"[ok] artfrd features/gmm/fisher_rao/score (示例距离={d_img:.4f})")

    # 3. 参考分布
    n_pool = len(feats)
    pool_ids = list(range(n_pool))
    pool_layouts = {i: bl[i % len(bl)] for i in pool_ids}
    primary, control, secondary = build_all(feats, pool_ids, pool_layouts,
                                            primary_size=20, secondary_size=8)
    assert len(set(primary.canvas_ids) & set(secondary.canvas_ids)) == 0
    print(f"[ok] reference_build primary={len(primary.features)} "
          f"control={len(control.features)} secondary={len(secondary.features)}")

    # 4. 扰动
    neg, tags = build_negative_controls(boxes, 150, rng)
    grid = cell_counts(tags)
    assert sum(sum(v.values()) for v in grid.values()) == 150
    print(f"[ok] perturbations (9 格, 共 {sum(sum(v.values()) for v in grid.values())} 负样本)")

    # 5. 统计
    a = rng.normal(1.0, 1.0, 100)
    b2 = rng.normal(0.5, 1.0, 100)
    diff = a - b2
    st = paired_diff_stats(diff)
    assert st["excludes_zero"]
    _ = paired_bootstrap_ci(diff, B=200, rng=rng)
    _ = cohens_dz(diff)
    _ = cliffs_delta(a, b2)
    _ = mcnemar_test(8, 7)
    _ = newcombe_paired_ci(8, 7, 150)
    _ = spearman_corr(a, b2)
    print("[ok] stats (paired/mcnemar/effect_size/bootstrap/correlation)")

    print("\n全部冒烟测试通过。")


if __name__ == "__main__":
    main()
