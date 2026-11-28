FP-LCD × ArtFRD Evaluation Chain Reproduction Project

This repository reproduces the evaluation chain proposed in the paper "A Fisher–Rao Aesthetic Proxy for Rebuilding the Evaluation Chain of Constraint-Projected Poster Layout Generation." The core idea is: without modifying the generator (FP-LCD), use ArtFRD (a Fisher–Rao hybrid metric) as an objective aesthetic proxy inserted a posteriori to rebuild the only human-subjective step in the original evaluation chain (the double-blind preference rate).

Note: The complete implementations of the FP-LCD generator and ArtFRD come from their original work (paper references [1], [2]). This repository implements the part contributed by the paper itself—the evaluation pipeline: the ArtFRD insertion script, rendering control templates, reference distribution construction, compliance metrics, negative-sample perturbations, and statistical analysis. The generator is connected through the interface in src/fplcd_interface.py, and the pipeline can be run end-to-end in synthetic mode using the values reported in the paper.

Reproduction Workflow (Overview)
The entire evaluation workflow is divided into 12 steps, corresponding to Sections 3–5 of the paper:

Data preparation: Load the CGL / PKU annotation data, split according to the standard 8:1:1 ratio and filter, yielding 6,002 canvases for the CGL test set and 998 canvases for the PKU transfer set.
Canvas sampling: Randomly sample 150 canvases from the test split (the same set of canvases is shared for pairing throughout the pipeline).
Multi-configuration generation: Run four configurations—C1 Full / C2 w/o Projection / C3 HardOnly / C4 w/o Adaptive weighting—on the same 150 canvases, yielding 600 paired rendered posters. C1–C3 inherit from the FP-LCD variant set, and C4 is taken from its ablation.
Fixed-template rendering: All configurations use the same template (same palette, font family, texture, and rendering engine), so that the only variable between configurations is element position and size.
Reference distribution construction: Primary reference = 500 professional posters selected only by aesthetics; compliance-screened control = the 412-poster subset obtained by applying FP-LCD constraint screening to the primary 500; secondary reference = 250 posters disjoint from the primary 500.
ArtFRD feature extraction: Extract features along the four dimensions of brushstroke / composition / lighting / color, forming a four-dimensional feature representation for each poster.
GMM modeling + Fisher–Rao distance: Model the style distribution with a Gaussian mixture and compute the Fisher–Rao distance using a component approximation, obtaining the ArtFRD distance of each poster relative to a specified reference (lower means closer to the high-aesthetic reference).
Compliance metric calculation: feasibility rate, overlap rate, alignment error, OCR confidence.
Stepwise ablation (Section 4.1): Compute both compliance metrics and ArtFRD on the four configurations, performing joint attribution of compliance × aesthetics; includes 150 synthetic negative samples and 300 feature-ablation samples.
Robustness and generalization (Sections 4.2–4.3): Paired robustness for element counts 3/5/7 and projection interval s=1/3/5; CGL → PKU cross-dataset testing.
Cross-method compliance convergence (Section 4.4): Comparisons with PosterLlama / UniLayDiff / RALF / CGL-GAN.
Calibration and validity statistics (Section 4.5 and Section 5): Paired CI, McNemar/Newcombe, effect sizes (Cohen's d_z, Cliff's δ), bootstrap, Spearman, and reference-set stability CV; generate 6 figures.
In the pipeline, ArtFRD does not enter the generation loop and acts a posteriori only on rendered images.

Directory Structure
fplcd-artfrd-eval/
├── README.md # This file: reproduction workflow and directory description
├── requirements.txt # Python dependencies
├── configs/
│ ├── default.yaml # Global configuration (paths, sampling, statistical parameters)
│ └── expected_values.yaml # Paper-reported values (for result verification)
├── data/ # Dataset placement directory (see data/README.md)
├── src/
│ ├── fplcd_interface.py # FP-LCD generator interface (four configurations)
│ ├── io_datasets.py # Data loading / 8:1:1 split / filtering / sampling
│ ├── render_template.py # Fixed rendering template + four-configuration rendering
│ ├── constraint_screen.py # FP-LCD constraint screening
│ ├── reference_build.py # Primary reference / compliance control / secondary reference
│ ├── compliance_metrics.py # Four compliance metrics
│ ├── perturbations.py # 3×3 negative-sample perturbations
│ ├── artfrd/
│ │ ├── features.py # Four-dimensional feature extraction
│ │ ├── gmm.py # Gaussian mixture modeling
│ │ ├── fisher_rao.py # Fisher–Rao component approximation
│ │ └── score.py # ArtFRD scoring entry point
│ ├── stats/
│ │ ├── paired.py # Paired normal-approximation CI
│ │ ├── mcnemar.py # McNemar + Newcombe CI
│ │ ├── effect_size.py # Cohen's d_z / Cliff's δ
│ │ ├── bootstrap.py # Paired bootstrap / cluster bootstrap
│ │ ├── correlation.py # Spearman rank correlation
│ │ └── stability.py # Reference-set stability CV
│ └── experiments/
│ ├── exp1_stepwise_ablation.py
│ ├── exp2_robustness.py
│ ├── exp3_cross_dataset.py
│ ├── exp4_cross_method.py
│ ├── exp5_calibration.py
│ └── exp6_feature_ablation.py
├── figures/
│ └── make_figures.py # Generate Figures 1–6
├── scripts/
│ ├── run_all.sh # One-click reproduction
│ └── verify_against_paper.py # Verify against paper values
└── results/ # Output directory

Installation and Running
pip install -r requirements.txt

Synthetic mode (run the full pipeline without real datasets, using paper-reported values to generate synthetic data)
bash scripts/run_all.sh --synthetic

Real mode (requires placing CGL / PKU data in data/ and connecting the FP-LCD generator)
bash scripts/run_all.sh --real

Run a single experiment:

python -m src.experiments.exp1_stepwise_ablation --synthetic
python scripts/verify_against_paper.py

Key Reproduction Points and Boundaries
Statistical unit: configuration-level comparisons are paired within canvases; correlation analyses are at the layout-sample level (N=150 per configuration).
No aggregate total score: the conclusion is a cross-condition pattern of “directionally consistent + stably separated,” rather than a single composite index.
Reference distributions cannot be compared across scales: the compliance-screened control is a subset of the primary reference, so only the sign and direction of the gap are interpreted, not the gap magnitude.
Text CIs are paired normal approximations; the bands in figures are paired bootstrap (B=2000).
The details of ArtFRD's GMM + Fisher–Rao component approximation follow the released implementation in reference [2]; this repository provides a reference implementation according to the paper description and annotates it at the relevant functions.


