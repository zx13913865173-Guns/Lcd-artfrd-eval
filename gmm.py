"""高斯混合建模（对应论文 Section 3 的“以高斯混合假设建模艺术风格分布”）。"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.mixture import GaussianMixture


def fit_gmm(features: np.ndarray, n_components: int = 4, seed: int = 0,
            covariance_type: str = "full") -> GaussianMixture:
   
    """
    X = np.asarray(features, dtype=float)
    if X.ndim != 2:
        raise ValueError("features 必须为 (N, D) 矩阵")
    n_components = int(min(n_components, max(1, len(X))))
    gmm = GaussianMixture(n_components=n_components,
                          covariance_type=covariance_type,
                          random_state=seed, reg_covar=1e-6, max_iter=200)
    gmm.fit(X)
    return gmm


def gmm_params(gmm: GaussianMixture):

    cov = gmm.covariances_
    if cov.ndim == 2:  # diag -> 展开为对角矩阵
        cov = np.array([np.diag(c) for c in cov])
    return gmm.weights_.copy(), gmm.means_.copy(), cov.copy()
