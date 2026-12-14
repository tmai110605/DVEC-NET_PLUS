"""
config_t4.py
============
Config tối ưu cho Tesla T4 (16GB VRAM, Google Colab Pro / cloud GPU).

Thay đổi so với default_config.py:
    - IMAGE_SIZE: 384 (thay 512)  → giảm 2× thời gian/batch
    - BATCH_SIZE: 16 pairs        → T4 16GB xử lý tốt với AMP
    - EPOCHS: 50 (thay 60)        → early stopping thường dừng ở ~30-40
    - NUM_WORKERS: 4 (auto Linux) → overlap I/O với GPU
    - USE_AMP: True (FP16)        → gần 2× nhanh hơn FP32 trên T4
    - GRAD_CLIP: 1.0              → giữ nguyên

Ước tính thời gian trên T4:
    DVEC-Net+ × 5 seeds  : ~2.5 giờ
    Baselines B1-B4 × 5s : ~4.5 giờ
    Evaluate + Figures   : ~0.5 giờ
    ────────────────────────────────
    Tổng:                  ~7-8 giờ
"""

import os
import torch


class ConfigT4:
    """Config tối ưu cho Tesla T4."""

    # === Paths (copy từ default_config.py) ===
    BASE_DIR            = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DEEPDRID_DIR        = os.path.join(BASE_DIR, "DeepDRiD", "regular_fundus_images")
    DEEPDRID_TRAIN_CSV  = os.path.join(DEEPDRID_DIR, "regular-fundus-training",   "regular-fundus-training.csv")
    DEEPDRID_TRAIN_IMGS = os.path.join(DEEPDRID_DIR, "regular-fundus-training",   "Images")
    DEEPDRID_VAL_CSV    = os.path.join(DEEPDRID_DIR, "regular-fundus-validation", "regular-fundus-validation.csv")
    DEEPDRID_VAL_IMGS   = os.path.join(DEEPDRID_DIR, "regular-fundus-validation", "Images")
    APTOS_DIR           = os.path.join(BASE_DIR, "Aptos")
    APTOS_CSV           = os.path.join(APTOS_DIR, "train.csv")
    APTOS_IMG_DIR       = os.path.join(APTOS_DIR, "train_images")
    IDRID_DIR           = os.path.join(BASE_DIR, "IDRiD", "B. Disease Grading")
    DDR_DIR             = os.path.join(BASE_DIR, "DDR", "DR_grading")
    CHECKPOINT_DIR      = os.path.join(BASE_DIR, "checkpoints")
    OUTPUT_DIR          = os.path.join(BASE_DIR, "outputs")

    # === Model ===
    BACKBONE        = "efficientnet_b0"
    NUM_CLASSES     = 5
    CROP_CIRCLE     = False
    FEATURE_DIM     = 1280

    # ─── T4 KEY OPTIMIZATIONS ──────────────────────────────────────────
    IMAGE_SIZE      = 384   # ↓ từ 512 → 384: giảm ~2.3× compute
                            #   384² / 512² = 0.562 → batch nhanh hơn nhiều
                            #   Chất lượng ảnh y tế vẫn đủ ở 384

    BATCH_SIZE      = 16    # 16 pairs/batch = 32 images (fit T4 16GB với AMP)
                            # Nếu OOM: giảm xuống 8

    EPOCHS          = 50    # Early stopping thường dừng ở 30-40 trên T4

    USE_AMP         = True  # FP16 → ~1.8× faster trên T4 Tensor Cores

    NUM_WORKERS     = 4     # Linux server: 4 workers tối ưu
                            # Colab: thử 2 nếu bị timeout

    # ─── Các params giữ nguyên ─────────────────────────────────────────
    LR              = 3e-4
    WEIGHT_DECAY    = 1e-4
    WARMUP_EPOCHS   = 5
    SEED            = 42
    N_SEEDS         = 5
    PATIENCE        = 25    # Tăng lên 25 để mô hình hội tụ sâu qua Cosine Annealing
    GRAD_CLIP       = 1.0

    # === QAES (Thuật toán mới 1) ===
    QAES_HIDDEN_DIM    = 16
    QAES_MIN_SCALE     = 3.0
    QAES_MAX_SCALE     = 8.0
    EVIDENCE_SCALE     = 5.0

    # === LED (Thuật toán mới 2) ===
    LED_HIDDEN_DIM     = 64
    LED_DROPOUT        = 0.1
    LAMBDA_ORTHO       = 0.15
    LAMBDA_QUALITY_REG = 0.10
    LAMBDA_ORDINAL     = 0.30
    LAMBDA_VAR         = 0.10
    LAMBDA_CLINICAL_SUP= 0.10
    LAMBDA_WEIGHT_ALIGN= 0.00

    # === QRF (Thuật toán mới 3: QGEA) ===
    QRF_TEMP           = 0.3
    QRF_EPS            = 1e-6
    EDL_SMOOTHING      = 0.0

    # === Loss weights ===
    LAMBDA_EDL          = 1.0
    LAMBDA_CONSISTENCY  = 0.0
    KL_ANNEAL_EPOCHS    = 20

    # === Device ===
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # === Pre-training ===
    PRETRAIN_EPOCHS     = 30
    PRETRAIN_LR         = 3e-4
    PRETRAIN_BATCH_SIZE = 32
