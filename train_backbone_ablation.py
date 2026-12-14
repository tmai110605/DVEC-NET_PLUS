"""
train_backbone_ablation.py
==========================
Backbone generalization experiment cho DVEC-Net+ paper.

Chạy DVEC-Net+ + B1 (CNN+Softmax) + B2 (SingleViewEDL) trên nhiều backbone,
cùng config y hệt lệnh gốc:
    CUDA_VISIBLE_DEVICES=0 python train_deepdrid_dvec.py --seeds 42 43 44 45 46 --accum_steps 4
    CUDA_VISIBLE_DEVICES=0 python train_deepdrid_baselines.py --baselines B1 B2 --seeds 42 43 44 45 46

Checkpoint naming:
    checkpoints/dvec_plus_{backbone}_seed{seed}_best.pt   ← không trùng với dvec_plus_seed{seed}_best.pt
    checkpoints/b1_{backbone}_seed{seed}_best.pt
    checkpoints/b2_{backbone}_seed{seed}_best.pt

Output directory:
    outputs/backbone_ablation/                            ← tách biệt với outputs/

Cách dùng:
    # Full (3 backbones mới × 3 models × 5 seeds = 45 runs, ~15-20h trên T4)
    CUDA_VISIBLE_DEVICES=0 python train_backbone_ablation.py

    # Chỉ 1 seed để test nhanh
    CUDA_VISIBLE_DEVICES=0 python train_backbone_ablation.py --seeds 42

    # Chỉ 1 backbone cụ thể
    CUDA_VISIBLE_DEVICES=0 python train_backbone_ablation.py --backbones convnext_tiny --seeds 42

    # Chỉ chạy DVEC (bỏ baselines)
    CUDA_VISIBLE_DEVICES=0 python train_backbone_ablation.py --models dvec --seeds 42 43 44 45 46
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import json
import random
import time
import multiprocessing
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.amp import GradScaler, autocast

try:
    from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
    SWA_AVAILABLE = True
except ImportError:
    SWA_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import Config
from models.dvec_net import DVECNetPlus
from losses.dvec_loss import DVECLoss
from losses.evidential_loss import EvidentialLoss
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset
from data.transforms import get_train_transforms, get_eval_transforms
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece

from models.baselines.softmax_cnn import SoftmaxCNN
from models.baselines.single_edl import SingleViewEDL


# ============================================================
# Constants
# ============================================================

# Backbone mới cần ablate (KHÔNG bao gồm efficientnet_b4 — đã có kết quả gốc)
DEFAULT_BACKBONES = ["convnext_tiny", "swin_tiny"]

# Models cần train cho mỗi backbone
DEFAULT_MODELS = ["dvec", "b1", "b2"]

# Output directory riêng — KHÔNG ghi đè outputs/
ABLATION_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs", "backbone_ablation"
)


# ============================================================
# Utilities (mirror train_deepdrid_dvec.py)
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_num_workers():
    if os.name == "nt":
        return 0
    return min(multiprocessing.cpu_count() // 2, 8)


def get_class_weights(labels, num_classes=5):
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1)
    w = 1.0 / counts
    return torch.tensor([w[l] for l in labels], dtype=torch.float)


def get_warmup_lr(epoch, warmup_epochs, base_lr):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    return base_lr


def build_loaders(cfg):
    """Tạo DataLoaders y hệt train_deepdrid_dvec.py."""
    train_tf = get_train_transforms(
        cfg.IMAGE_SIZE,
        crop_circle=cfg.CROP_CIRCLE,
        use_clahe=getattr(cfg, "USE_CLAHE", True),
        clahe_clip=getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile=getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )
    val_tf = get_eval_transforms(
        cfg.IMAGE_SIZE,
        crop_circle=cfg.CROP_CIRCLE,
        use_clahe=getattr(cfg, "USE_CLAHE", True),
        clahe_clip=getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile=getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )

    train_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="training",   transform=train_tf)
    val_ds   = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)

    if len(train_ds) == 0:
        raise RuntimeError("[ERROR] Training dataset rỗng. Kiểm tra DEEPDRID_DIR trong config.")

    labels         = train_ds.get_labels()
    sample_weights = get_class_weights(labels, cfg.NUM_CLASSES)
    sampler        = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    nw       = get_num_workers()
    use_pin  = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, sampler=sampler,
        num_workers=nw, pin_memory=use_pin, drop_last=True,
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
        num_workers=nw, pin_memory=use_pin,
        persistent_workers=(nw > 0),
    )
    print(f"  Train pairs: {len(train_ds)} | Val pairs: {len(val_ds)} | Workers: {nw}")
    return train_loader, val_loader


def save_checkpoint(model, optimizer, epoch, best_qwk, tag, cfg):
    """
    Lưu checkpoint với tag chứa backbone + model + seed.
    tag ví dụ: "dvec_plus_convnext_tiny_seed42"
                "b1_convnext_tiny_seed42"
    → không bao giờ trùng với checkpoint gốc (vd: dvec_plus_seed42_best.pt)
    """
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"{tag}_best.pt")
    torch.save({
        "epoch"           : epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state" : optimizer.state_dict(),
        "best_qwk"        : best_qwk,
        "tag"             : tag,
        "backbone"        : cfg.BACKBONE,
    }, ckpt_path)
    return ckpt_path


# ============================================================
# Single-view wrapper (dùng cho B1, B2)
# ============================================================

class SingleViewWrapper:
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for img1, img2, q1, q2, labels in self.loader:
            yield img1, labels  # chỉ dùng view 1

    def __len__(self):
        return len(self.loader)


# ============================================================
# Validate helpers
# ============================================================

@torch.no_grad()
def validate_dual(model, val_loader, device, num_classes=5):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for img1, img2, q1, q2, labels in val_loader:
        img1, img2 = img1.to(device), img2.to(device)
        q1, q2     = q1.to(device), q2.to(device)
        out   = model(img1, img2, q1, q2)
        probs = out["probs_fused"].cpu().numpy()
        preds = out["pred"].cpu().numpy() if "pred" in out else probs.argmax(axis=1)
        all_preds.append(preds)
        all_labels.append(labels.numpy())
        all_probs.append(probs)
    y_pred  = np.concatenate(all_preds)
    y_true  = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)
    return {
        "QWK": compute_qwk(y_true, y_pred),
        "Acc": compute_accuracy(y_true, y_pred),
        "AUC": compute_auc(y_true, y_probs, num_classes),
        "ECE": compute_ece(y_true, y_probs),
    }


@torch.no_grad()
def validate_single(model, val_loader, device, num_classes=5):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for img1, img2, q1, q2, labels in val_loader:
        img = img1.to(device)
        out   = model(img)
        probs = out["probs"].cpu().numpy()
        preds = probs.argmax(axis=1)
        all_preds.append(preds)
        all_labels.append(labels.numpy())
        all_probs.append(probs)
    y_pred  = np.concatenate(all_preds)
    y_true  = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)
    return {
        "QWK": compute_qwk(y_true, y_pred),
        "Acc": compute_accuracy(y_true, y_pred),
        "AUC": compute_auc(y_true, y_probs, num_classes),
        "ECE": compute_ece(y_true, y_probs),
    }


# ============================================================
# DVEC-Net+ training (mirror train_deepdrid_dvec.py)
# ============================================================

def train_one_epoch_dvec(model, loader, optimizer, loss_fn, scaler, device, epoch, cfg,
                         accum_steps: int = 4):
    model.train()
    total_loss = 0.0
    n_batches  = 0
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    optimizer.zero_grad(set_to_none=True)

    for step, (img1, img2, q1, q2, labels) in enumerate(loader):
        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        q1     = q1.to(device, non_blocking=True)
        q2     = q2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device_type, enabled=cfg.USE_AMP):
            out  = model(img1, img2, q1, q2)
            loss_dict = loss_fn(out, labels, epoch=epoch)
            raw_loss  = loss_dict.get("loss_total", loss_dict.get("loss"))
            loss      = raw_loss / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += raw_loss.item()
        n_batches  += 1

    return total_loss / max(1, n_batches)


def run_dvec(backbone: str, seed: int, cfg: Config, accum_steps: int, output_dir: str):
    """Train DVEC-Net+ với backbone và seed chỉ định."""
    cfg.BACKBONE = backbone
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)

    # Tên tag — không trùng với dvec_plus_seed42_best.pt
    backbone_short = backbone.replace("efficientnet_", "efn").replace("convnext_", "cnx").replace("swin_", "swin")
    tag = f"dvec_plus_{backbone_short}_seed{seed}"
    print(f"\n{'='*65}")
    print(f"  [DVEC] backbone={backbone} | seed={seed} | tag={tag}")
    print(f"{'='*65}")

    # Check xem checkpoint đã tồn tại chưa (resume logic)
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"{tag}_best.pt")
    if os.path.exists(ckpt_path):
        print(f"  [SKIP] Checkpoint đã tồn tại: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        return ckpt.get("best_qwk", None)

    train_loader, val_loader = build_loaders(cfg)

    model = DVECNetPlus(
        num_classes    = cfg.NUM_CLASSES,
        pretrained     = True,
        backbone_name  = backbone,
        feature_dim    = None,
        bottleneck_dim = getattr(cfg, "BOTTLENECK_DIM", 64),
        num_heads      = getattr(cfg, "NUM_HEADS", 4),
        qaes_hidden    = cfg.QAES_HIDDEN_DIM,
        qaes_min_scale = cfg.QAES_MIN_SCALE,
        qaes_max_scale = cfg.QAES_MAX_SCALE,
        led_hidden     = cfg.LED_HIDDEN_DIM,
        led_dropout    = cfg.LED_DROPOUT,
        qrf_temp       = cfg.QRF_TEMP,
        qrf_eps        = cfg.QRF_EPS,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Params: {n_params:.2f}M | backbone={backbone} | image_size={cfg.IMAGE_SIZE}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS - cfg.WARMUP_EPOCHS, eta_min=1e-6
    )
    scaler = GradScaler(device="cuda", enabled=cfg.USE_AMP) \
             if device == "cuda" else GradScaler(device="cpu", enabled=False)

    loss_fn = DVECLoss(
        num_classes        = cfg.NUM_CLASSES,
        lambda_edl         = cfg.LAMBDA_EDL,
        lambda_ordinal     = getattr(cfg, "LAMBDA_ORDINAL", 0.50),
        lambda_ce          = getattr(cfg, "LAMBDA_CE", 0.20),
        lambda_aux         = getattr(cfg, "LAMBDA_AUX", 0.15),
        lambda_cons        = cfg.LAMBDA_CONSISTENCY,
        lambda_ortho       = getattr(cfg, "LAMBDA_ORTHO", 0.10),
        lambda_qual        = getattr(cfg, "LAMBDA_QUALITY_REG", 0.20),
        lambda_var         = getattr(cfg, "LAMBDA_VAR", 0.05),
        lambda_clin_sup    = getattr(cfg, "LAMBDA_CLINICAL_SUP", 0.00),
        lambda_weight_align= getattr(cfg, "LAMBDA_WEIGHT_ALIGN", 0.00),
        kl_anneal          = cfg.KL_ANNEAL_EPOCHS,
        smoothing          = getattr(cfg, "EDL_SMOOTHING", 0.0),
    )

    best_qwk       = -1.0
    patience_count = 0
    history        = []

    for epoch in range(cfg.EPOCHS):
        if epoch < cfg.WARMUP_EPOCHS:
            for pg in optimizer.param_groups:
                pg["lr"] = get_warmup_lr(epoch, cfg.WARMUP_EPOCHS, cfg.LR)

        t0 = time.time()
        avg_loss   = train_one_epoch_dvec(model, train_loader, optimizer, loss_fn,
                                          scaler, device, epoch, cfg, accum_steps)
        val_m      = validate_dual(model, val_loader, device, cfg.NUM_CLASSES)
        dt         = time.time() - t0

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()

        qwk_val = val_m["QWK"]
        history.append({"epoch": epoch + 1, "loss": avg_loss, **val_m,
                         "lr": optimizer.param_groups[0]["lr"]})

        print(f"  Ep {epoch+1:3d}/{cfg.EPOCHS} | Loss={avg_loss:.4f} | "
              f"QWK={qwk_val:.4f} Acc={val_m['Acc']:.4f} ECE={val_m['ECE']:.4f} | {dt:.1f}s")

        if qwk_val > best_qwk:
            best_qwk       = qwk_val
            patience_count = 0
            ckpt = save_checkpoint(model, optimizer, epoch, best_qwk, tag, cfg)
            print(f"  ✓ New best QWK={best_qwk:.4f} → {ckpt}")
        else:
            patience_count += 1
            if patience_count >= cfg.PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Lưu history vào output_dir riêng
    os.makedirs(output_dir, exist_ok=True)
    hist_path = os.path.join(output_dir, f"{tag}_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  History saved: {hist_path}")

    return best_qwk


# ============================================================
# Baseline training (B1, B2)
# ============================================================

def train_one_epoch_single(model, loader, optimizer, loss_fn, scaler, device, epoch, cfg):
    """Train loop cho B1, B2 (single-view)."""
    model.train()
    total_loss = 0.0
    n = 0
    for img1, img2, q1, q2, labels in loader:
        img    = img1.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        device_type = "cuda" if str(device).startswith("cuda") else "cpu"
        with autocast(device_type=device_type, enabled=cfg.USE_AMP):
            out   = model(img)
            alpha = out.get("alpha", None)
            if alpha is not None:
                loss, _, _ = loss_fn(alpha, labels, epoch=epoch)
            else:
                loss = nn.CrossEntropyLoss()(out["logits"], labels)

        if cfg.USE_AMP:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()

        total_loss += loss.item()
        n          += 1

    return total_loss / max(1, n)


def run_baseline(model_key: str, backbone: str, seed: int, cfg: Config, output_dir: str):
    """
    Train baseline B1 hoặc B2 với backbone chỉ định.
    model_key: "b1" | "b2"
    """
    cfg.BACKBONE = backbone
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)

    backbone_short = backbone.replace("efficientnet_", "efn").replace("convnext_", "cnx").replace("swin_", "swin")
    tag = f"{model_key}_{backbone_short}_seed{seed}"
    print(f"\n{'='*65}")
    print(f"  [{model_key.upper()}] backbone={backbone} | seed={seed} | tag={tag}")
    print(f"{'='*65}")

    # Resume check
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"{tag}_best.pt")
    if os.path.exists(ckpt_path):
        print(f"  [SKIP] Checkpoint đã tồn tại: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        return ckpt.get("best_qwk", None)

    train_loader, val_loader = build_loaders(cfg)

    if model_key == "b1":
        model = SoftmaxCNN(num_classes=cfg.NUM_CLASSES, pretrained=True, backbone_name=backbone).to(device)
        loss_fn = None  # CE loss inline
    elif model_key == "b2":
        model = SingleViewEDL(num_classes=cfg.NUM_CLASSES, pretrained=True, backbone_name=backbone).to(device)
        loss_fn = EvidentialLoss(num_classes=cfg.NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Params: {n_params:.2f}M | backbone={backbone}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS - cfg.WARMUP_EPOCHS, eta_min=1e-6
    )
    scaler = GradScaler(device="cuda", enabled=cfg.USE_AMP) \
             if device == "cuda" else GradScaler(device="cpu", enabled=False)

    best_qwk       = -1.0
    patience_count = 0
    history        = []

    for epoch in range(cfg.EPOCHS):
        if epoch < cfg.WARMUP_EPOCHS:
            for pg in optimizer.param_groups:
                pg["lr"] = get_warmup_lr(epoch, cfg.WARMUP_EPOCHS, cfg.LR)

        t0       = time.time()
        avg_loss = train_one_epoch_single(model, train_loader, optimizer, loss_fn,
                                          scaler, device, epoch, cfg)
        val_m    = validate_single(model, val_loader, device, cfg.NUM_CLASSES)
        dt       = time.time() - t0

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()

        qwk_val = val_m["QWK"]
        history.append({"epoch": epoch + 1, "loss": avg_loss, **val_m,
                         "lr": optimizer.param_groups[0]["lr"]})

        print(f"  Ep {epoch+1:3d}/{cfg.EPOCHS} | Loss={avg_loss:.4f} | "
              f"QWK={qwk_val:.4f} Acc={val_m['Acc']:.4f} ECE={val_m['ECE']:.4f} | {dt:.1f}s")

        if qwk_val > best_qwk:
            best_qwk       = qwk_val
            patience_count = 0
            ckpt = save_checkpoint(model, optimizer, epoch, best_qwk, tag, cfg)
            print(f"  ✓ New best QWK={best_qwk:.4f} → {ckpt}")
        else:
            patience_count += 1
            if patience_count >= cfg.PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    os.makedirs(output_dir, exist_ok=True)
    hist_path = os.path.join(output_dir, f"{tag}_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  History saved: {hist_path}")

    return best_qwk


# ============================================================
# Summary table
# ============================================================

def save_summary(all_results: dict, output_dir: str):
    """
    Lưu bảng tổng kết dạng CSV + Markdown vào output_dir.
    all_results = {backbone: {model_key: {seed: qwk}}}

    Bao gồm cả kết quả gốc (efficientnet_b4, 5 seeds) nếu có.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Đọc kết quả gốc từ outputs/ nếu có ───────────────────────────────
    orig_outputs = os.path.join(os.path.dirname(output_dir), "..")
    # History files: dvec_plus_seed42_history.json, b1_seed42_history.json, b2_seed42_history.json
    # Lấy best QWK từ history (max QWK trong history)

    def load_best_from_history(hist_path):
        try:
            with open(hist_path) as f:
                hist = json.load(f)
            return max(h["QWK"] for h in hist if "QWK" in h)
        except Exception:
            return None

    # Original results (efficientnet_b4, 5 seeds)
    orig_dir    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    orig_seeds  = [42, 43, 44, 45, 46]
    orig_b4     = {"dvec": {}, "b1": {}, "b2": {}}

    for s in orig_seeds:
        dvec_hist = os.path.join(orig_dir, f"dvec_plus_seed{s}_history.json")
        b1_hist   = os.path.join(orig_dir, f"b1_seed{s}_history.json")
        b2_hist   = os.path.join(orig_dir, f"b2_seed{s}_history.json")
        for model_key, hist_path in [("dvec", dvec_hist), ("b1", b1_hist), ("b2", b2_hist)]:
            qwk = load_best_from_history(hist_path)
            if qwk is not None:
                orig_b4[model_key][s] = qwk

    # Merge vào all_results
    if any(orig_b4[m] for m in orig_b4):
        all_results["efficientnet_b4 (original)"] = orig_b4

    # ── Build summary rows ────────────────────────────────────────────────
    rows = []
    backbone_display = {
        "efficientnet_b0"           : "EfficientNet-B0",
        "efficientnet_b4 (original)": "EfficientNet-B4 ★",
        "convnext_tiny"             : "ConvNeXt-Tiny",
        "swin_tiny"                 : "Swin-Tiny",
    }

    for backbone, model_dict in all_results.items():
        display = backbone_display.get(backbone, backbone)
        row = {"Backbone": display}

        for model_key, label in [("b1", "CNN+Softmax"), ("b2", "Single EDL"), ("dvec", "DVEC-Net+")]:
            seed_results = model_dict.get(model_key, {})
            if seed_results:
                qwks = list(seed_results.values())
                mean = np.mean(qwks)
                std  = np.std(qwks)
                row[f"{label}_QWK"] = f"{mean:.4f} ± {std:.4f}"
                row[f"{label}_n"]   = len(qwks)

                # Tính gap: DVEC vs best(B1, B2)
                if model_key == "dvec":
                    row["_dvec_mean"] = mean
                elif model_key == "b1":
                    row["_b1_mean"]   = mean
                elif model_key == "b2":
                    row["_b2_mean"]   = mean
            else:
                row[f"{label}_QWK"] = "N/A"

        # Gap
        dvec_m = row.pop("_dvec_mean", None)
        b1_m   = row.pop("_b1_mean", None)
        b2_m   = row.pop("_b2_mean", None)
        if dvec_m and (b1_m or b2_m):
            best_base = max(x for x in [b1_m, b2_m] if x is not None)
            row["Gap (DVEC+ vs Best Baseline)"] = f"+{dvec_m - best_base:.4f}"

        rows.append(row)

    # ── CSV ───────────────────────────────────────────────────────────────
    import csv
    csv_path = os.path.join(output_dir, "TableB_BackboneAblation.csv")
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  [SAVED] CSV: {csv_path}")

    # ── Markdown ──────────────────────────────────────────────────────────
    md_path = os.path.join(output_dir, "TableB_BackboneAblation.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Table B: Backbone Generalization\n\n")
        f.write("*QWK on DeepDRiD validation set. Mean ± Std over seeds.*\n\n")
        f.write("*★ = original experiments (EfficientNet-B4, from Table 1/Table 2 of main paper)*\n\n")

        if rows:
            # Header
            headers = [k for k in rows[0].keys()
                       if not k.startswith("_") and k not in ("CNN+Softmax_n", "Single EDL_n", "DVEC-Net+_n")]
            f.write("| " + " | ".join(headers) + " |\n")
            f.write("|" + "|".join([":-"] * len(headers)) + "|\n")
            for row in rows:
                vals = [str(row.get(h, "")) for h in headers]
                f.write("| " + " | ".join(vals) + " |\n")

    print(f"  [SAVED] Markdown: {md_path}")
    return csv_path, md_path


# ============================================================
# Entry Point
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Backbone generalization experiment cho DVEC-Net+ paper"
    )
    parser.add_argument(
        "--backbones", nargs="+",
        default=DEFAULT_BACKBONES,
        help=(
            "Backbone để ablate (KHÔNG bao gồm efficientnet_b4 — kết quả gốc đã có). "
            f"Mặc định: {DEFAULT_BACKBONES}"
        )
    )
    parser.add_argument(
        "--models", nargs="+",
        default=DEFAULT_MODELS,
        choices=["dvec", "b1", "b2"],
        help="Models cần train. Mặc định: dvec b1 b2"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds. Mặc định: 42 43 44 45 46"
    )
    parser.add_argument(
        "--accum_steps", type=int, default=4,
        help="Gradient accumulation steps (y hệt lệnh gốc: 4). Mặc định: 4"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override số epochs (mặc định từ Config)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="Override batch size (mặc định từ Config)"
    )
    parser.add_argument(
        "--image_size", type=int, default=None,
        help="Override image size (mặc định từ Config)"
    )
    parser.add_argument(
        "--output_dir", type=str, default=ABLATION_OUTPUT_DIR,
        help=f"Thư mục output riêng. Mặc định: {ABLATION_OUTPUT_DIR}"
    )
    parser.add_argument(
        "--skip_eval", action="store_true",
        help="Bỏ qua bước evaluate sau khi train (chỉ train, không eval)"
    )
    parser.add_argument(
        "--no_cache", action="store_true",
        help="Bỏ qua cache khi evaluate (chạy eval lại từ đầu)"
    )
    parser.add_argument(
        "--gpu", type=int, default=None,
        help="Chỉ định GPU index (ví dụ: --gpu 1). Tương đương CUDA_VISIBLE_DEVICES"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"  [DEVICE] Đã cấu hình chạy trên GPU {args.gpu} (CUDA_VISIBLE_DEVICES={args.gpu})")

    cfg = Config()
    if args.epochs:     cfg.EPOCHS     = args.epochs
    if args.batch_size: cfg.BATCH_SIZE = args.batch_size
    if args.image_size: cfg.IMAGE_SIZE = args.image_size
    cfg.USE_AMP = torch.cuda.is_available()

    os.makedirs(cfg.CHECKPOINT_DIR,  exist_ok=True)
    os.makedirs(args.output_dir,     exist_ok=True)

    print(f"""
╔═══════════════════════════════════════════════════════════════╗
║         Backbone Ablation — DVEC-Net+ Paper                  ║
║  Backbones : {', '.join(args.backbones):<47}║
║  Models    : {', '.join(args.models):<47}║
║  Seeds     : {str(args.seeds):<47}║
║  Accum     : {args.accum_steps:<47}║
║  Output    : {args.output_dir:<47}║
╚═══════════════════════════════════════════════════════════════╝
""")

    # Kiểm tra GPU
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("  [WARN] Không tìm thấy GPU — chạy trên CPU (rất chậm)")

    # ── Main experiment loop ────────────────────────────────────────────
    # all_results[backbone][model_key][seed] = best_qwk
    all_results = {}
    t_start     = time.time()

    for backbone in args.backbones:
        all_results[backbone] = {"dvec": {}, "b1": {}, "b2": {}}

        for seed in args.seeds:
            # ── DVEC-Net+ ────────────────────────────────────────────
            if "dvec" in args.models:
                cfg_dvec = Config()
                if args.epochs:     cfg_dvec.EPOCHS     = args.epochs
                if args.batch_size: cfg_dvec.BATCH_SIZE = args.batch_size
                if args.image_size: cfg_dvec.IMAGE_SIZE = args.image_size
                cfg_dvec.USE_AMP = torch.cuda.is_available()

                qwk = run_dvec(backbone, seed, cfg_dvec, args.accum_steps, args.output_dir)
                if qwk is not None:
                    all_results[backbone]["dvec"][seed] = qwk

            # ── B1: CNN+Softmax ──────────────────────────────────────
            if "b1" in args.models:
                cfg_b1 = Config()
                if args.epochs:     cfg_b1.EPOCHS     = args.epochs
                if args.batch_size: cfg_b1.BATCH_SIZE = args.batch_size
                if args.image_size: cfg_b1.IMAGE_SIZE = args.image_size
                cfg_b1.USE_AMP = torch.cuda.is_available()

                qwk = run_baseline("b1", backbone, seed, cfg_b1, args.output_dir)
                if qwk is not None:
                    all_results[backbone]["b1"][seed] = qwk

            # ── B2: Single EDL ───────────────────────────────────────
            if "b2" in args.models:
                cfg_b2 = Config()
                if args.epochs:     cfg_b2.EPOCHS     = args.epochs
                if args.batch_size: cfg_b2.BATCH_SIZE = args.batch_size
                if args.image_size: cfg_b2.IMAGE_SIZE = args.image_size
                cfg_b2.USE_AMP = torch.cuda.is_available()

                qwk = run_baseline("b2", backbone, seed, cfg_b2, args.output_dir)
                if qwk is not None:
                    all_results[backbone]["b2"][seed] = qwk

    # ── Save JSON kết quả thô ────────────────────────────────────────────
    raw_path = os.path.join(args.output_dir, "backbone_ablation_raw.json")
    with open(raw_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  [SAVED] Raw results: {raw_path}")

    # ── Tạo summary table (tự merge với kết quả gốc B4) ────────────────
    csv_path, md_path = save_summary(all_results, args.output_dir)

    # ── Bước Evaluate (chạy ngay sau train) ────────────────────────────
    if not args.skip_eval:
        import subprocess
        PY = sys.executable
        print(f"\n{'='*65}")
        print("  BẮT ĐẦU EVALUATE backbone ablation checkpoints...")
        print(f"{'='*65}")

        eval_cmd = [
            PY, "evaluate_backbone_ablation.py",
            "--backbones"] + args.backbones + [
            "--models"]    + args.models + [
            "--seeds"]     + [str(s) for s in args.seeds] + [
            "--output_dir", args.output_dir,
        ]
        if args.image_size:
            eval_cmd += ["--image_size", str(args.image_size)]
        if args.batch_size:
            eval_cmd += ["--batch_size", str(args.batch_size)]
        if args.no_cache:
            eval_cmd += ["--no_cache"]
        if args.gpu is not None:
            eval_cmd += ["--gpu", str(args.gpu)]

        print(f"  Lệnh: {' '.join(eval_cmd)}")
        ret = subprocess.run(eval_cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
        if ret.returncode != 0:
            print("\n  [WARN] Evaluate bị lỗi. Bạn có thể chạy lại thủ công:")
            print(f"  {' '.join(eval_cmd)}")
        else:
            print("  ✓ Evaluate hoàn thành!")
    else:
        print("\n  [SKIP] Bỏ qua evaluate (--skip_eval). Chạy thủ công:")
        print(f"  python evaluate_backbone_ablation.py --backbones {' '.join(args.backbones)} --seeds {' '.join(str(s) for s in args.seeds)}")

    # ── Final summary in terminal ────────────────────────────────────────
    elapsed = time.time() - t_start
    h, r = divmod(int(elapsed), 3600)
    m, s = divmod(r, 60)

    print(f"""
{'='*65}
  BACKBONE ABLATION HOÀN THÀNH!
  Tổng thời gian: {h:02d}:{m:02d}:{s:02d}

  📊 Training summary:
     {csv_path}
     {md_path}

  📊 Evaluation results:
     {args.output_dir}/TableB_BackboneEval.csv
     {args.output_dir}/TableB_BackboneEval.md

  💾 Checkpoints (KHÔNG trùng với checkpoint gốc):
     checkpoints/dvec_plus_{{backbone}}_seed{{seed}}_best.pt
     checkpoints/b1_{{backbone}}_seed{{seed}}_best.pt
     checkpoints/b2_{{backbone}}_seed{{seed}}_best.pt

  📁 Output dir:
     {args.output_dir}/
{'='*65}
""")
