"""ArtFRD 评分入口：把 ArtFRD 作为**后验**插入 FP-LCD 评估链
（对应论文 Section 3 的 “inserted post hoc, does not enter the generation loop”）。

用法：
    scorer = ArtFRDScorer(reference_features)
    d = scorer.score_image(rendered_image, boxes)
距离越低表示越接近指定的高美学参考分布。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .features import DIMENSIONS, extract_feature_vector, extract_batch
from .fisher_rao import fisher_rao_gmm
from .gmm import fit_gmm, gmm_params


class ArtFRDScorer:
    """基于参考分布 GMM 的 ArtFRD 评分器。"""

    def __init__(self, reference_features: np.ndarray, n_components: int = 4,
                 seed: int = 0, mode: str = "component_wise"):
        self.mode = mode
        self.reference_features = np.asarray(reference_features, float)
        self._gmm = fit_gmm(self.reference_features, n_components, seed)
        self._w, self._mu, self._cov = gmm_params(self._gmm)

    # ---- 特征级评分 ----
    def score_feature(self, feature: np.ndarray, eps: float = 1e-3) -> float:
        """单个 16 维特征到参考分布 GMM 的 Fisher–Rao 距离。

        将单张图像的特征视为退化高斯（均值 = 特征，协方差 = eps·I），
        与参考 GMM 做分量近似。
        """
        feat = np.asarray(feature, float).reshape(-1)
        d = feat.shape[0]
        w_q = np.array([1.0])
        mu_q = feat.reshape(1, d)
        cov_q = (np.eye(d) * eps).reshape(1, d, d)
        return fisher_rao_gmm(w_q, mu_q, cov_q, self._w, self._mu, self._cov,
                              mode=self.mode)

    # ---- 图像级评分（论文主用法）----
    def score_image(self, image, boxes: Optional[np.ndarray] = None,
                    suppress: Optional[str] = None) -> float:
        feat = extract_feature_vector(image, boxes, suppress=suppress)
        return self.score_feature(feat)

    def score_images(self, images: Sequence, boxes_list: Sequence
                     ) -> np.ndarray:
        feats = extract_batch(images, boxes_list)
        return np.array([self.score_feature(f) for f in feats])
