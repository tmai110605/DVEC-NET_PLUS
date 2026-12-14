import os
import torch

class Config:
    # =========================================================================
    # Dataset Paths
    # =========================================================================
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # DeepDRiD — Primary training dataset (dual-view pairs, l1/l2, r1/r2)
    DEEPDRID_DIR        = os.path.join(BASE_DIR, "DeepDRiD", "regular_fundus_images")
    DEEPDRID_TRAIN_CSV  = os.path.join(DEEPDRID_DIR, "regular-fundus-training",   "regular-fundus-training.csv")
    DEEPDRID_TRAIN_IMGS = os.path.join(DEEPDRID_DIR, "regular-fundus-training",   "Images")
    DEEPDRID_VAL_CSV    = os.path.join(DEEPDRID_DIR, "regular-fundus-validation", "regular-fundus-validation.csv")
    DEEPDRID_VAL_IMGS   = os.path.join(DEEPDRID_DIR, "regular-fundus-validation", "Images")

    # APTOS 2019 — External zero-shot evaluation (single-view, 3,662 images)
    APTOS_DIR      = os.path.join(BASE_DIR, "Aptos")
    APTOS_CSV      = os.path.join(APTOS_DIR, "train.csv")
    APTOS_IMG_DIR  = os.path.join(APTOS_DIR, "train_images")

    # IDRiD — External zero-shot evaluation (516 images, 5-class grading)
    IDRID_DIR      = os.path.join(BASE_DIR, "IDRiD", "B. Disease Grading")

    # DDR — External evaluation (DR grading, 5-class)
    DDR_DIR        = os.path.join(BASE_DIR, "DDR", "DR_grading")

    # =========================================================================
    # Output Directories
    # =========================================================================
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
    OUTPUT_DIR     = os.path.join(BASE_DIR, "outputs")

    # =========================================================================
    # Model Architecture
    # =========================================================================
    # ── BACKBONE: Thay EfficientNet-B0 → EfficientNet-B4 ──────────────────
    # EfficientNet-B4: feature_dim=1792, ~19M params
    # Đã chứng minh QWK ~0.93 trên APTOS trong nhiều paper DR (2021-2024).
    # So với B0 (1280-dim): +512 dims, +40% feature richness với ít params thêm.
    # Options: "efficientnet_b0" | "efficientnet_b3" | "efficientnet_b4" (RECOMMENDED)
    #          "convnext_tiny"   | "convnext_small"  | "swin_tiny"
    BACKBONE       = "efficientnet_b4"   # ← CHANGED: b0 → b4
    NUM_CLASSES    = 5                   # ICDR DR grades: 0 (No DR) to 4 (Proliferative)

    # ── IMAGE SIZE: 384 → 448 ────────────────────────────────────────────
    # EfficientNet-B4 được thiết kế cho input 380px, 448 gần hơn với optimal.
    # Tăng 36% pixels → cải thiện lesion detection (microaneurysms nhỏ, NVE).
    # Nếu VRAM thiếu, dùng 384 với accum_steps=4.
    IMAGE_SIZE     = 448                 # ← CHANGED: 384 → 448
    CROP_CIRCLE    = False               # Whether to crop fundus circle before resize

    # FEATURE_DIM tương ứng backbone (tự động từ backbone_name)
    # efficientnet_b4 → 1792 | efficientnet_b0 → 1280 | convnext_tiny → 768
    FEATURE_DIM    = 1792                # ← CHANGED: 1280 → 1792 (cho B4)

    # --- QC-CrossAttn: Quality-Conditioned Cross-View Attention ---
    BOTTLENECK_DIM     = 64             # 64: richer cross-view attention capacity
    NUM_HEADS          = 4              # Attention heads

    # --- QAES: Quality-Adaptive Evidence Scaling ---
    QAES_HIDDEN_DIM    = 16
    QAES_MIN_SCALE     = 3.0
    QAES_MAX_SCALE     = 8.0
    EVIDENCE_SCALE     = 5.0

    # --- LED: Learned Evidential Disentanglement ---
    LED_HIDDEN_DIM      = 64
    LED_DROPOUT         = 0.1
    LAMBDA_ORTHO        = 0.10          # ← REDUCED: 0.20 → 0.10 (ít interfere với QWK loss)
    LAMBDA_QUALITY_REG  = 0.20          # ← REDUCED: 0.30 → 0.20
    LAMBDA_ORDINAL      = 0.50          # Weight of QWK quadratic surrogate loss
    LAMBDA_VAR          = 0.08          # ← INCREASED: 0.05 → 0.08 (force variance > 0.04 for Spearman)
    LAMBDA_CLINICAL_SUP = 0.08          # ← ACTIVATED: 0.00 → 0.08 (L_clin_sup fix for Claim A)
    LAMBDA_WEIGHT_ALIGN = 0.00
    # ── THÊM: CE supervision weight (trước đây hard-code trong dvec_loss.py) ──
    LAMBDA_CE           = 0.20          # ← NEW: khai báo rõ ràng (cũ: 0.30 hard-code)
    LAMBDA_AUX          = 0.15          # ← NEW: auxiliary single-view weight (cũ: 0.20)

    # --- QRF: Quality-Weighted Riemannian Fusion ---
    QRF_TEMP           = 0.3
    QRF_EPS            = 1e-6
    EDL_SMOOTHING      = 0.0

    # =========================================================================
    # Hardware
    # =========================================================================
    DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP     = torch.cuda.is_available()
    NUM_WORKERS = 0 if os.name == "nt" else 4

    # =========================================================================
    # Training Hyperparameters
    # =========================================================================
    # ── BATCH SIZE: 16 → 8 (IMAGE_SIZE 448 tốn nhiều VRAM hơn) ──────────────
    # Compensate bằng accum_steps=4 → effective batch = 32 (lớn hơn cũ)
    # Effective batch lớn → Pearson correlation trong LED loss ổn định hơn!
    BATCH_SIZE      = 8                  # ← CHANGED: 16 → 8 (dùng accum_steps=4)
    LR              = 3e-4               # AdamW initial LR
    WEIGHT_DECAY    = 1e-4
    EPOCHS          = 60
    WARMUP_EPOCHS   = 5
    SEED            = 42
    N_SEEDS         = 5
    PATIENCE        = 25
    GRAD_CLIP       = 1.0

    # ── THÊM: Gradient accumulation default ──────────────────────────────────
    ACCUM_STEPS     = 4                  # ← NEW: effective batch = 8 × 4 = 32

    # =========================================================================
    # SWA Settings
    # =========================================================================
    SWA_START_EPOCH = 25
    SWA_LR          = 5e-6

    # =========================================================================
    # DVEC-Net+ Combined Loss Weights
    # =========================================================================
    LAMBDA_EDL          = 1.0
    LAMBDA_CONSISTENCY  = 0.0
    KL_ANNEAL_EPOCHS    = 15            # ← CHANGED: 20 → 15 (annealing faster)

    # =========================================================================
    # Pre-training Stage (APTOS pre-train — Stage 1)
    # =========================================================================
    PRETRAIN_EPOCHS     = 40
    PRETRAIN_LR         = 3e-4
    PRETRAIN_BATCH_SIZE = 8             # ← CHANGED: 16 → 8 (for larger image)

    # =========================================================================
    # Augmentation Settings
    # =========================================================================
    # CLAHE preprocessing (Contrast Limited AHE) — chuẩn cho DR imaging
    USE_CLAHE          = True            # ← NEW: CLAHE cho contrast enhancement
    CLAHE_CLIP_LIMIT   = 2.0            # Clip limit (2.0 = cân bằng contrast)
    CLAHE_GRID_SIZE    = 8              # Tile grid size

    # Quality augmentation (trong dataset_deepdrid_pairs.py)
    QUALITY_AUG_PROB   = 0.25           # ← REDUCED: 0.35 → 0.25 (ít noise hơn)
    QUALITY_AUG_MAX    = 0.30           # ← REDUCED: 0.40 → 0.30 (noise nhẹ hơn)
