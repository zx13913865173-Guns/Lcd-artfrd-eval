"""Fisher–Rao 距离（对应论文 Section 5 的美学代理层）。

- 两个高斯分布之间的 Fisher–Rao 距离有闭式解（``fisher_rao_gaussian``）。
- 高斯混合模型（GMM）之间的 Fisher–Rao 距离**无闭式解**；论文采用参考文献 [2]
  的**分量近似（component-wise approximation）**。本模块给出该近似的参考实现：
  对两个 GMM 的分量按混合权重加权求和。分量近似的具体实现细节以 [2] 的发布代码为准。
"""

from __future__ import annotations

import numpy as np


def fisher_rao_gaussian(mu1: np.ndarray, cov1: np.ndarray,
                        mu2: np.ndarray, cov2: np.ndarray) -> float:
    """两个多元高斯之间的 Fisher–Rao 距离（闭式）。

    d^2 = 1/2 * ln( det(Σ) / sqrt(det(Σ1) det(Σ2)) )
          + 1/2 * (μ1-μ2)^T Σ^{-1} (μ1-μ2),   其中 Σ = (Σ1 + Σ2) / 2
    """
    mu1, mu2 = np.asarray(mu1, float), np.asarray(mu2, float)
    cov1, cov2 = np.asarray(cov1, float), np.asarray(cov2, float)
    d = mu1.shape[0]
    cov1 = cov1 + np.eye(d) * 1e-8
    cov2 = cov2 + np.eye(d) * 1e-8
    mean_cov = 0.5 * (cov1 + cov2)
    sign1, logdet1 = np.linalg.slogdet(cov1)
    sign2, logdet2 = np.linalg.slogdet(cov2)
    signc, logdetc = np.linalg.slogdet(mean_cov)
    if min(sign1, sign2, signc) <= 0:
        raise ValueError("协方差矩阵非正定，无法计算 Fisher–Rao 距离")
    term1 = 0.5 * (logdetc - 0.5 * (logdet1 + logdet2))
    diff = mu1 - mu2
    term2 = 0.5 * float(diff @ np.linalg.solve(mean_cov, diff))
    return float(np.sqrt(max(term1 + term2, 0.0)))


def fisher_rao_gmm(weights1: np.ndarray, means1: np.ndarray, covs1: np.ndarray,
                   weights2: np.ndarray, means2: np.ndarray, covs2: np.ndarray,
                   mode: str = "component_wise") -> float:
    """两个 GMM 之间的 Fisher–Rao 距离（分量近似）。

    mode
    ----
    "component_wise" : 对 GMM1 的每个分量，取其到 GMM2 各分量的加权最近距离，
                       再按 GMM1 的混合权重汇总（默认，对应论文的“分量近似”）。
    "all_pairs"      : 所有分量对的两两 Fisher–Rao 距离按权重乘积加权求和。
    """
    w1 = np.asarray(weights1, float)
    w2 = np.asarray(weights2, float)
    if mode == "all_pairs":
        total = 0.0
        for i in range(len(w1)):
            for j in range(len(w2)):
                d = fisher_rao_gaussian(means1[i], covs1[i], means2[j], covs2[j])
                total += w1[i] * w2[j] * d
        return float(total)
    if mode == "component_wise":
        total = 0.0
        for i in range(len(w1)):
            pair = [fisher_rao_gaussian(means1[i], covs1[i], means2[j], covs2[j])
                    for j in range(len(w2))]
            # 以 GMM2 权重作加权平均，刻画该分量到整个参考分布的距离
            total += w1[i] * float(np.dot(w2, pair))
        return float(total)
    raise ValueError(f"未知 mode: {mode}")
