#!/usr/bin/env bash
# 一键复现：逐步消融 -> 稳健性 -> 跨数据集 -> 跨方法 -> 校准 -> 特征消融 -> 出图
# 用法：
#   bash scripts/run_all.sh --synthetic      # 无真实数据时跑通全流程
#   bash scripts/run_all.sh --real           # 需已放入数据并接入 FP-LCD 生成器
set -e
cd "$(dirname "$0")/.."

MODE="${1:---synthetic}"
if [ "$MODE" = "--real" ]; then
  FLAG=""
else
  FLAG="--synthetic"
fi

echo ">> 运行模式: $MODE"
python -m src.experiments.exp1_stepwise_ablation $FLAG --out results
python -m src.experiments.exp2_robustness          $FLAG --out results
python -m src.experiments.exp3_cross_dataset       $FLAG --out results
python -m src.experiments.exp4_cross_method        $FLAG --out results
python -m src.experiments.exp5_calibration         $FLAG --out results
python -m src.experiments.exp6_feature_ablation    $FLAG --out results

python figures/make_figures.py --results results --out results/figures
python scripts/verify_against_paper.py --results results

echo ">> 全部完成，结果见 results/"
