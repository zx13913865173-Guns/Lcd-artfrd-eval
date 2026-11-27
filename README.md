# FP-LCD × ArtFRD 评估链复现工程

本仓库复现论文 *"A Fisher–Rao Aesthetic Proxy for Rebuilding the Evaluation Chain of
Constraint-Projected Poster Layout Generation"* 中提出的**评估链路**。核心思想是：不修改
生成器（FP-LCD），把 ArtFRD（Fisher–Rao 混合度量）作为**后验**插入的客观美学代理，
重建原评估链中唯一的人为主观环节（双盲偏好率）。

> 说明：FP-LCD 生成器与 ArtFRD 的完整实现来自其原始工作（论文参考文献 [1]、[2]）。
> 本仓库实现的是论文自身贡献的部分——**评估管线**：ArtFRD 的插入脚本、渲染控制模板、
> 参考分布构建、合规指标、负样本扰动与统计分析。生成器通过 `src/fplcd_interface.py`
> 的接口接入，可用论文报告的数值以合成模式端到端跑通。

---

## 一、复现流程（总览）

整个评估流程分为 12 步，对应论文 Section 3–5：

1. **数据准备**：加载 CGL / PKU 标注数据，按标准 8:1:1 划分并过滤，得到
   CGL 测试集 6002 张、PKU 迁移集 998 张画布。
2. **画布采样**：从测试划分中随机采样 150 张画布（全流程配对共享同一批画布）。
3. **多配置生成**：在**同一批 150 张画布**上分别运行四个配置
   C1 Full / C2 w/o Projection / C3 HardOnly / C4 w/o Adaptive weighting，
   得到 600 张配对渲染海报。C1–C3 继承 FP-LCD 变体集，C4 取自其消融。
4. **固定模板渲染**：全部配置使用**同一模板**（相同调色板、字体族、纹理、渲染引擎），
   使配置间唯一变化因素是元素位置与尺寸。
5. **参考分布构建**：主参考 = 500 张仅按美学筛选的专业海报；合规筛选对照 =
   对主 500 施加 FP-LCD 约束筛选后的 412 张子集；次级参考 = 与主 500 不相交的 250 张。
6. **ArtFRD 特征提取**：沿 brushstroke / composition / lighting / color 四维提取特征，
   对每张海报形成四维特征表示。
7. **GMM 建模 + Fisher–Rao 距离**：以高斯混合建模风格分布，用**分量近似**计算
   Fisher–Rao 距离，得到每张海报相对指定参考的 ArtFRD 距离（越低越接近高美学参考）。
8. **合规指标计算**：feasibility rate、overlap rate、alignment error、OCR confidence。
9. **逐步消融（Section 4.1）**：在四配置上同时计算合规指标与 ArtFRD，做
   合规 × 美学的联合归因；含 150 个合成负样本与 300 个特征消融样本。
10. **稳健性与泛化（Section 4.2–4.3）**：元素数 3/5/7、投影间隔 s=1/3/5 的成对稳健性；
    CGL → PKU 跨数据集检验。
11. **跨方法合规收敛（Section 4.4）**：PosterLlama / UniLayDiff / RALF / CGL-GAN 对照。
12. **校准与效度统计（Section 4.5、Section 5）**：配对 CI、McNemar/Newcombe、效应量
    （Cohen's d_z、Cliff's δ）、bootstrap、Spearman、参考集稳定性 CV；生成 6 张图。

流程中 ArtFRD **不进入生成循环**，仅在渲染后的图像上后验作用。

---

## 二、目录结构

```
fplcd-artfrd-eval/
├── README.md                     # 本文件：复现流程与目录说明
├── requirements.txt              # Python 依赖
├── configs/
│   ├── default.yaml              # 全局配置（路径、采样、统计参数）
│   └── expected_values.yaml      # 论文报告数值（用于结果核对）
├── data/                         # 数据集放置目录（见 data/README.md）
├── src/
│   ├── fplcd_interface.py        # FP-LCD 生成器接口（四配置）
│   ├── io_datasets.py            # 数据加载 / 8:1:1 划分 / 过滤 / 采样
│   ├── render_template.py        # 固定渲染模板 + 四配置渲染
│   ├── constraint_screen.py      # FP-LCD 约束筛选
│   ├── reference_build.py        # 主参考 / 合规对照 / 次级参考
│   ├── compliance_metrics.py     # 合规四指标
│   ├── perturbations.py          # 3×3 负样本扰动
│   ├── artfrd/
│   │   ├── features.py           # 四维特征提取
│   │   ├── gmm.py                # 高斯混合建模
│   │   ├── fisher_rao.py         # Fisher–Rao 分量近似
│   │   └── score.py              # ArtFRD 评分入口
│   ├── stats/
│   │   ├── paired.py             # 配对正态近似 CI
│   │   ├── mcnemar.py            # McNemar + Newcombe CI
│   │   ├── effect_size.py        # Cohen's d_z / Cliff's δ
│   │   ├── bootstrap.py          # 配对 bootstrap / 聚类 bootstrap
│   │   ├── correlation.py        # Spearman 秩相关
│   │   └── stability.py          # 参考集稳定性 CV
│   └── experiments/
│       ├── exp1_stepwise_ablation.py
│       ├── exp2_robustness.py
│       ├── exp3_cross_dataset.py
│       ├── exp4_cross_method.py
│       ├── exp5_calibration.py
│       └── exp6_feature_ablation.py
├── figures/
│   └── make_figures.py           # 生成 Figure 1–6
├── scripts/
│   ├── run_all.sh                # 一键复现
│   └── verify_against_paper.py   # 与论文数值核对
└── results/                      # 输出目录
```

---

## 三、安装与运行

```bash
pip install -r requirements.txt

# 合成模式（无真实数据集时跑通全流程，用论文数值生成合成数据）
bash scripts/run_all.sh --synthetic

# 真实模式（需将 CGL / PKU 数据放入 data/，并接入 FP-LCD 生成器）
bash scripts/run_all.sh --real
```

单独运行某个实验：

```bash
python -m src.experiments.exp1_stepwise_ablation --synthetic
python scripts/verify_against_paper.py
```

---

## 四、复现要点与边界

- **统计单位**：配置级对比为画布内配对；相关分析在 layout 样本级（每配置 N=150）。
- **不设聚合总分**：结论是跨条件的“方向一致 + 稳定分离”模式，而非单一复合指数。
- **参考分布不可跨尺度比较**：合规筛选对照是主参考的子集，只解释符号与缺口方向，
  不比较缺口幅度。
- **文本 CI 为配对正态近似**；图中的带为配对 bootstrap（B=2000）。
- ArtFRD 的 GMM + Fisher–Rao 分量近似细节以参考文献 [2] 的发布实现为准，本仓库按
  论文描述给出参考实现，并在相关函数处标注。
