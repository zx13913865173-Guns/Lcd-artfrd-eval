
    python -m src.experiments.exp4_cross_method --synthetic
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils import parse_common_args, save_json

# 论文 Section 4.4 报告值
OVERLAP = {
    "PosterLlama": {"PKU": 0.0008, "CGL": 0.0006},
    "UniLayDiff": {"PKU": 0.0018, "CGL": 0.0015},
    "RALF": {"PKU": 0.0095, "CGL": 0.0064},
    "CGL_GAN_baseline": {"CGL": 0.0080},
}

ARTFRD_RANK = {"PosterLlama": 1, "UniLayDiff": 2, "RALF": 3,
               "CGL_GAN_baseline": 4}



def run(synthetic: bool = True):

    ordered = sorted([m for m in OVERLAP if m in ARTFRD_RANK],
                     key=lambda m: OVERLAP[m].get("CGL", OVERLAP[m].get("PKU")))
    overlap_rank = {m: i + 1 for i, m in enumerate(ordered)}
    consistent = sum(1 for m in ordered if overlap_rank[m] == ARTFRD_RANK[m])
    return {
        "overlap": OVERLAP,
        "artfrd_rank": ARTFRD_RANK,
        "overlap_rank": overlap_rank,
        "ordered_by_overlap": ordered,
        "rank_consistent_count": f"{consistent}/{len(ordered)}",
        "excluded": EXCLUDED,
    }


def main():
    args = parse_common_args()
    res = run(synthetic=args.synthetic)
    save_json(res, os.path.join(args.out, "exp4_cross_method.json"))
    print("[exp4] 结果已写入 results/exp4_cross_method.json")
    print("  按 overlap 排序:", " < ".join(res["ordered_by_overlap"]))
    print("  秩一致计数:", res["rank_consistent_count"])


if __name__ == "__main__":
    main()
