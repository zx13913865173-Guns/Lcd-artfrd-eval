"""统计子包（对应论文 Section 5 的效度层）。"""

from .paired import paired_normal_ci, paired_diff_stats
from .mcnemar import mcnemar_test, newcombe_paired_ci
from .effect_size import cohens_dz, cliffs_delta, cliffs_delta_from_paired
from .bootstrap import paired_bootstrap_ci, cluster_bootstrap_ci
from .correlation import spearman_corr, spearman_with_ci
from .stability import cv_curve, stabilized_size

__all__ = [
    "paired_normal_ci", "paired_diff_stats", "mcnemar_test",
    "newcombe_paired_ci", "cohens_dz", "cliffs_delta", "cliffs_delta_from_paired",
    "paired_bootstrap_ci",
    "cluster_bootstrap_ci", "spearman_corr", "spearman_with_ci", "cv_curve",
    "stabilized_size",
]
