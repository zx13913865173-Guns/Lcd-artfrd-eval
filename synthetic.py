
# 各配置的 ArtFRD 距离基准与 SD，直接取自论文（Figure 2 / Section 4.1）
ARTFRD_BASELINE = {
    "C1_Full": (0.418, 0.061),
    "C2_wo_Projection": (0.552, 0.074),
    "C3_HardOnly": (0.446, 0.066),
    "C4_wo_Adaptive": (0.394, 0.059),
}

# 各配置的合规指标基准（论文 Section 4.1）
COMPLIANCE_BASELINE = {
    "C1_Full":          dict(feasibility=0.897, overlap=0.029, alignment=5.2, ocr=0.91),
    "C2_wo_Projection": dict(feasibility=0.789, overlap=0.051, alignment=7.8, ocr=0.86),
    "C3_HardOnly":      dict(feasibility=0.887, overlap=0.032, alignment=5.6, ocr=0.90),
    "C4_wo_Adaptive":   dict(feasibility=0.880, overlap=0.033, alignment=5.8, ocr=0.89),
}

# 各配置相对 Full 的“合规劣化强度”，用于合成布局（越大越不合规）
DEGRADATION = {
    "C1_Full": 0.0,
    "C2_wo_Projection": 1.0,
    "C3_HardOnly": 0.25,
    "C4_wo_Adaptive": 0.30,
}


def synthetic_layout(config: str, canvas_id: int, num_elements: int,
                     rng: np.random.Generator) -> Layout:

    deg = DEGRADATION[config]
    n = num_elements
    # 基线网格排布 + 与配置相关的抖动量
    cols = int(np.ceil(np.sqrt(n)))
    boxes = np.zeros((n, 4), dtype=float)
    for i in range(n):
        r, c = divmod(i, cols)
        w = 0.8 / cols
        h = 0.8 / max(1, int(np.ceil(n / cols)))
        x = 0.1 + c * w + rng.normal(0, 0.01 + 0.02 * deg)
        y = 0.1 + r * h + rng.normal(0, 0.01 + 0.02 * deg)
        boxes[i] = [x, y, w, h]
    # 越界 / 重叠随劣化增强
    if deg > 0:
        k = int(np.round(deg * 1.5))
        for i in rng.choice(n, size=min(k, n), replace=False):
            boxes[i, 0] += rng.normal(0, 0.05 * deg)
            boxes[i, 1] += rng.normal(0, 0.05 * deg)
        # 制造轻微重叠
        j = rng.integers(0, n)
        if n > 1:
            boxes[(j + 1) % n, :2] = boxes[j, :2] + np.array([0.01, 0.01]) * deg
    boxes = np.clip(boxes, -0.1, 1.05)
    return Layout(canvas_id=canvas_id, config=config, boxes=boxes,
                  labels=["text"] * n)


def synthetic_canvases(n: int, rng: np.random.Generator
                       ) -> List[np.ndarray]:
 
    return [rng.integers(0, 255, size=(768, 1024, 3), dtype=np.uint8)
            for _ in range(n)]


def synthetic_artfrd_distances(config: str, n: int,
                               rng: np.random.Generator) -> np.ndarray:
    
    base, sd = ARTFRD_BASELINE[config]
    return rng.normal(base, sd, size=n)


def synthetic_compliance(config: str, n: int,
                         rng: np.random.Generator) -> Dict[str, np.ndarray]:

    b = COMPLIANCE_BASELINE[config]
    feas = rng.random(n) < b["feasibility"]
    overlap = np.clip(rng.normal(b["overlap"], 0.012, n), 0, None)
    alignment = np.clip(rng.normal(b["alignment"], 1.4, n), 0, None)
    ocr = np.clip(rng.normal(b["ocr"], 0.03, n), 0, 1)
    return dict(feasibility=feas, overlap=overlap,
                alignment=alignment, ocr=ocr)


def paired_artfrd_matrix(n_canvases: int, rng: np.random.Generator
                         ) -> Dict[str, np.ndarray]:



    canvas_effect = rng.normal(0, 0.03, size=n_canvases)
    out: Dict[str, np.ndarray] = {}
    for cfg in CONFIGS:
        base, sd = ARTFRD_BASELINE[cfg]
        out[cfg] = base + canvas_effect + rng.normal(0, sd * 0.5, size=n_canvases)
    return out


def synthetic_paired_block(n_canvases: int, rng: np.random.Generator
                           ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:

    z = rng.normal(0, 1, size=n_canvases)
    artfrd: Dict[str, np.ndarray] = {}
    compliance: Dict[str, Dict[str, np.ndarray]] = {}
    for cfg in CONFIGS:
        base, sd = ARTFRD_BASELINE[cfg]
        artfrd[cfg] = base - 0.03 * z + rng.normal(0, sd * 1.0, size=n_canvases)
        b = COMPLIANCE_BASELINE[cfg]
        compliance[cfg] = dict(
            feasibility=rng.random(n_canvases) < np.clip(b["feasibility"] + 0.08 * z, 0, 1),
            overlap=np.clip(rng.normal(b["overlap"] - 0.008 * z, 0.010, n_canvases), 0, None),
            alignment=np.clip(rng.normal(b["alignment"] - 1.2 * z, 1.2, n_canvases), 0, None),
            ocr=np.clip(rng.normal(b["ocr"] + 0.015 * z, 0.022, n_canvases), 0, 1),
        )
    return artfrd, compliance



def reference_pool(n_images: int, dimension: int, rng: np.random.Generator
                   ) -> np.ndarray:

    mean = np.zeros(dimension)
    cov = np.eye(dimension) * 0.5
    return rng.multivariate_normal(mean, cov, size=n_images)
