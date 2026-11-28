

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .features import DIMENSIONS, extract_feature_vector, extract_batch
from .fisher_rao import fisher_rao_gmm
from .gmm import fit_gmm, gmm_params


class ArtFRDScorer:


    def __init__(self, reference_features: np.ndarray, n_components: int = 4,
                 seed: int = 0, mode: str = "component_wise"):
        self.mode = mode
        self.reference_features = np.asarray(reference_features, float)
        self._gmm = fit_gmm(self.reference_features, n_components, seed)
        self._w, self._mu, self._cov = gmm_params(self._gmm)

    # ---- 特征级评分 ----
    def score_feature(self, feature: np.ndarray, eps: float = 1e-3) -> float:
       
        """
        feat = np.asarray(feature, float).reshape(-1)
        d = feat.shape[0]
        w_q = np.array([1.0])
        mu_q = feat.reshape(1, d)
        cov_q = (np.eye(d) * eps).reshape(1, d, d)
        return fisher_rao_gmm(w_q, mu_q, cov_q, self._w, self._mu, self._cov,
                              mode=self.mode)


    def score_image(self, image, boxes: Optional[np.ndarray] = None,
                    suppress: Optional[str] = None) -> float:
        feat = extract_feature_vector(image, boxes, suppress=suppress)
        return self.score_feature(feat)

    def score_images(self, images: Sequence, boxes_list: Sequence
                     ) -> np.ndarray:
        feats = extract_batch(images, boxes_list)
        return np.array([self.score_feature(f) for f in feats])
