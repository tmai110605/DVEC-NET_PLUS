# DVEC-Net+: A Decision-Support Framework for Dual-View Diabetic Retinopathy Screening with Ordinal Evidential Grading and Cause-Specific Triage

## Abstract

Automated diabetic retinopathy (DR) screening must decide not only which grade an examination receives but also what happens when that grade cannot be accepted. We present **DVEC-Net+**, a single-pass dual-view decision-support framework that returns a DR grade, uncertainty scores and one of four triage actions. On the official DeepDRiD test set (200 dual-view examinations, five seeds), it reached the highest quadratic weighted kappa on three backbones (0.908–0.919) and the lowest temperature-scaled calibration error and Brier score among the compared methods. For deferred examinations, it flagged expert-rated inadequate captures for retake with 84.8% precision, against 66.9–76.8% for three single-score alternatives, the best being a single optical threshold (55.0% base rate). Screening knowledge is encoded in the model: the ordered ICDR grades and the referable boundary (Grade 2) define an ordinal evidential thresholding (OET) head whose Beta evidence is monotone by construction; expert gradability ratings supervise a pixel-based quality estimator that needs no human quality labels at test time; and a two-stage policy approves confident examinations (Stage 1) and routes each deferred one to camera retake, specialist tele-referral or priority in-person review (Stage 2), by cause (optical inadequacy or clinical boundary ambiguity). Stage 1, a validation-calibrated approval gate, approved 53.6% of examinations at a bootstrap-median missed-referable rate of 0.72% (1% target). The evaluation is retrospective, uses one public benchmark and has no recapture data.

---

## 1. Environment Setup

Python 3.9+ and a CUDA-capable GPU are recommended (PyTorch AMP is enabled automatically when CUDA is available).

```bash
pip install -r requirements.txt
pip install opencv-python openpyxl
```

---

## 2. Dataset Preparation

Place the datasets into the corresponding placeholder folders at the repository root:

```text
DiabeticRetinopathy/
├── DeepDRiD/
│   └── regular_fundus_images/
│       ├── regular-fundus-training/
│       │   ├── regular-fundus-training.csv
│       │   └── Images/
│       ├── regular-fundus-validation/
│       │   ├── regular-fundus-validation.csv
│       │   └── Images/
│       └── Online-Challenge1&2-Evaluation/      # Official held-out test set
│           ├── Challenge1_labels.xlsx
│           ├── Challenge2_labels.xlsx
│           └── Images/
├── Aptos/                                       # Optional external zero-shot cohort
│   ├── train.csv
│   └── train_images/
├── IDRiD/                                       # Optional external zero-shot cohort
│   └── B. Disease Grading/
└── DDR/                                         # Optional external zero-shot cohort
    └── DR_grading/
```

> **Protocol:** Training uses only `regular-fundus-training`; triage and temperature-scaling thresholds are calibrated strictly on `regular-fundus-validation`; `Online-Challenge1&2-Evaluation` is evaluated once as the untouched official held-out test set using pixel-predicted quality scores ($\hat{q}_1$, $\hat{q}_2$, $u_{\text{opt}}$) with zero human quality labels at test time.

---

## 3. Training the Main Model (DVEC-Net+)

### Step 1 — Train the Dual-View DVEC-Net+ Grading Network
Trains the default EfficientNet-B4 (`448×448`) DVEC-Net+ architecture across five seeds (`42..46`) and saves checkpoints to `checkpoints/dvec_plus_seed{seed}_best.pt`:

```bash
python train_deepdrid_dvec.py --seeds 42 43 44 45 46 --accum_steps 4
```

*Single-seed quick run (or lower VRAM):*
```bash
python train_deepdrid_dvec.py --seeds 42 --batch_size 8 --accum_steps 4
```

### Step 2 — Train the Pixel-Based Quality Estimator ($g_\phi$)
Trains the standalone ResNet-18 (`224×224`) fundus quality estimator on `regular-fundus-training` and saves `checkpoints/quality_regressor_best.pt` so test-time inference requires no human quality annotations:

```bash
python train_quality_and_coral.py --stage qreg --skip_existing
```

*(To also train the B7 Dual-View CORAL baseline alongside $g_\phi$, use `--stage all`.)*

---

## 4. Key Experiments for DVEC-Net+

### 4.1 Official Held-Out Test Benchmark & Calibration
Evaluates DVEC-Net+ (with pixel-predicted $\hat{q}$ and oracle-$q$ reference) on `Online-Challenge1&2-Evaluation` for QWK, Accuracy, AUC, ECE, Brier score, and error-detection AUROC with patient-cluster bootstrap 95% CIs:

```bash
python evaluate_official_test.py --seeds 42 43 44 45 46 --skip_ablation --skip_backbone
```

For the full unified evaluation (including temperature scaling, statistical tests, triage breakdown, and figure export across all trained models):

```bash
python evaluate_benchmark.py --seeds 42 43 44 45 46
```

### 4.2 Two-Stage Cause-Specific Clinical Triage (Stage 1 Gate & Stage 2 Routing)
Calibrates Stage 1 safety thresholds ($\tau_{\text{total}}$, $\tau_{\text{floor}}$ at target missed-referable rates $\varepsilon$ of 1%, 2%, 3%) and Stage 2 routing thresholds ($\tau_{\text{opt}}$, $\tau_{\text{clin}}$) strictly on `regular-fundus-validation`, then evaluates Pathways I–IV and external-reference validity on the official test set:

```bash
python evaluate_triage.py --seeds 42 43 44 45 46 --q_mode learned
```

### 4.3 End-to-End Pixel-Level Optical & Pathological Intervention
Applies progressive Gaussian defocus blur directly to View-2 test images, re-estimates ($\hat{q}_2$, $u_{\text{opt}}$) from degraded pixels, and verifies orthogonality between optical inadequacy ($u_{\text{opt}}$) and clinical boundary ambiguity ($u_{\text{clinical}}$):

```bash
python evaluate_intervention.py --seeds 42 43 44 --split test
```

### 4.4 Zero-Shot Cross-Dataset Generalization & Computational Efficiency
Evaluates DVEC-Net+ zero-shot on external cohorts (APTOS 2019, IDRiD, DDR) and benchmarks single-pass inference latency and GPU memory:

```bash
python evaluate_all.py --tables 2 4 --seeds 42 43 44 45 46
```

### 4.5 Component & Loss Ablation Study
Trains and evaluates the DVEC-Net+ component ablations (`wo_gating`, `wo_oet`, `wo_qaes`, `wo_ortho`, `wo_qwk`, and `wo_clin_sup`):

```bash
# Main component & loss ablations
python train_module_ablation.py --variants all --seeds 42 43 44 45 46 --accum_steps 4

# Clinical-supervision prior ablation (wo_clin_sup)
python train_extended_baselines.py --stages ablation_sup --seeds 42 43 44 45 46

# Evaluate all ablations on the official held-out test set
python evaluate_official_test.py --seeds 42 43 44 45 46 --only_ablation
```

### 4.6 Multi-Backbone Generalization (ConvNeXt-Tiny & Swin-Tiny)
Trains DVEC-Net+ on alternative backbone families and evaluates them on the official test set:

```bash
python train_backbone_ablation.py --backbones convnext_tiny swin_tiny --models dvec --seeds 42 43 44 45 46 --accum_steps 4 --skip_eval
python evaluate_official_test.py --seeds 42 43 44 45 46 --skip_ablation
```

### 4.7 End-to-End Reproducibility Pipeline
Runs the full sequence of evaluation, triage, intervention, figure generation, and summary export steps via one orchestrator script:

```bash
python run_pipeline.py --all --seeds 42 43 44 45 46
```

---

## 5. Repository Layout

```text
├── configs/
│   ├── default_config.py               # Default model, loss, and dataset configuration
│   └── config_t4.py                    # Memory-conscious configuration for 16 GB GPUs
├── data/                               # DeepDRiD dual-view & external dataset loaders, LAB-CLAHE transforms
├── models/
│   ├── dvec_net.py                     # DVEC-Net+ architecture (encoder, adapter, consensus, OET+QAES, CAB)
│   ├── quality_regressor.py            # Pixel-based ResNet-18 fundus quality estimator (g_phi)
│   ├── cross_view_attention.py         # Quality-gated bottleneck adapter & consensus fusion
│   ├── ordinal_head.py                 # Ordinal Evidential Thresholding (OET) head & QAES
│   ├── disentangle_net.py              # Clinical-Ambiguity Branch (CAB)
│   └── baselines/                      # Comparison baselines (Softmax, EDL, MC-Dropout, CORAL/CORAL+/CORN/WKappa)
├── losses/                             # Evidential, ordinal QWK, and orthogonality losses
├── utils/                              # Metrics, selective prediction, and statistical tests
├── train_deepdrid_dvec.py              # Train main DVEC-Net+ model
├── train_quality_and_coral.py          # Train ResNet-18 quality estimator & B7 CORAL baseline
├── train_deepdrid_baselines.py         # Train single/dual-view baselines (B1–B6)
├── train_extended_baselines.py         # Train extended ordinal baselines (B8–B10), dual backbones & wo_clin_sup
├── train_module_ablation.py            # Component & loss ablation study
├── train_backbone_ablation.py          # Multi-backbone ablation (ConvNeXt-Tiny, Swin-Tiny)
├── eval_common.py                      # Shared loaders, inference utilities, and cluster bootstrap
├── evaluate_official_test.py           # Official held-out test benchmark, ablation & backbone eval
├── evaluate_triage.py                  # Two-stage hierarchical clinical triage evaluation
├── evaluate_intervention.py            # End-to-end pixel-level optical & pathological intervention
├── evaluate_benchmark.py               # Unified preloaded-RAM evaluation suite
├── evaluate_all.py                     # Cross-dataset zero-shot generalization & latency benchmarks
└── run_pipeline.py                     # End-to-end pipeline orchestrator
```
