"""
train_deepdrid_baselines.py
===========================
Train tất cả baselines (B1-B6) trên DeepDRiD với 5 seeds.

Baselines:
    B1: SoftmaxCNN         — CNN + Softmax entropy
    B2: SingleViewEDL      — EDL (Sensoy 2018)
    B3: DualViewAvgFusion  — Dual-view + Average fusion
    B4: DualViewDSnoDisent — DVEC-Net v1 (DS + heuristic disentangle)
    B5: MCDropoutModel     — MC-Dropout × 20 (existing)
    B6: DeepEnsemble × 5  — (load 5 checkpoints của B2 với 5 seeds)

Baselines B1-B4 dùng single image input (trừ B3, B4 dùng pairs).
MC-Dropout được train như B1 nhưng evaluate với stochastic forward passes.

Chạy:
    python train_deepdrid_baselines.py --baselines B1 B2 B3 B4 --seeds 42 43 44 45 46
    python train_deepdrid_baselines.py --baselines all --seeds 42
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
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import Config
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset
from data.dataset_deepdrid import DeepDRiDDataset
from data.transforms import get_train_transforms, get_eval_transforms
from losses.evidential_loss import EvidentialLoss
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece

from models.baselines.softmax_cnn import SoftmaxCNN
from models.baselines.single_edl import SingleViewEDL
from models.baselines.dual_avg_fusion import DualViewAverageFusion
from models.baselines.dual_ds_nodis import DualViewDSnoDisentangle
from models.baselines.mc_dropout import MCDropoutModel


# ============================================================
# Utilities (shared với train_deepdrid_dvec.py)
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_class_weights(labels, num_classes=5):
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1)
    w = 1.0 / counts
    return torch.tensor([w[l] for l in labels], dtype=torch.float)


def get_warmup_lr(epoch, warmup_epochs, base_lr):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    return base_lr


# ============================================================
# Wrapper classes để thống nhất interface
# ============================================================

class SingleViewWrapper:
    """
    Chuyển từng batch (img1, img2, q1, q2, label) thành single-view (img, label).
    B1, B2, B5 chỉ cần 1 ảnh — dùng view 1.
    """
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for img1, img2, q1, q2, labels in self.loader:
            yield img1, labels  # chỉ dùng view 1

    def __len__(self):
        return len(self.loader)


class DualViewWrapper:
    """Pass-through cho B3, B4 cần cả 2 views."""
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for img1, img2, q1, q2, labels in self.loader:
            yield img1, img2, q1, q2, labels

    def __len__(self):
        return len(self.loader)


# ============================================================
# Generic training functions
# ============================================================

def train_single_view(model, loader_wrap, optimizer, loss_fn, scaler, device, epoch, cfg):
    """Train loop cho B1, B2, B5 (single-view input)."""
    model.train()
    total_loss = 0.0
    n = 0
    for img, labels in loader_wrap:
        img, labels = img.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=cfg.USE_AMP):
            out  = model(img)
            probs = out.get("probs", None)
            alpha = out.get("alpha", None)

            if alpha is not None:
                # EDL loss cho B2, B5
                loss, _, _ = loss_fn(alpha, labels, epoch=epoch)
            else:
                # CE loss cho B1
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
        n += 1

    return total_loss / max(1, n)


def train_dual_view_simple(model, loader_wrap, optimizer, device, epoch, cfg):
    """Train loop cho B3, B4 (dual-view input, simple EDL loss)."""
    from losses.evidential_loss import EvidentialLoss
    evid_loss = EvidentialLoss(num_classes=cfg.NUM_CLASSES)
    scaler    = GradScaler(enabled=cfg.USE_AMP)

    model.train()
    total_loss = 0.0
    n = 0
    for img1, img2, q1, q2, labels in loader_wrap:
        img1, img2   = img1.to(device), img2.to(device)
        q1, q2       = q1.to(device), q2.to(device)
        labels       = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=cfg.USE_AMP):
            out = model(img1, img2, q1, q2)
            # Train với fused alpha
            loss, _, _ = evid_loss(out["alpha_fused"], labels, epoch=epoch)
            # + consistency (symmetric KL)
            # Simple implementation: also supervise view1 and view2
            l1, _, _ = evid_loss(out["alpha1"], labels, epoch=epoch)
            l2, _, _ = evid_loss(out["alpha2"], labels, epoch=epoch)
            loss = loss + 0.3 * (l1 + l2)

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
        n += 1

    return total_loss / max(1, n)


@torch.no_grad()
def validate_single_view(model, loader_wrap, device, num_classes=5):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for img, labels in loader_wrap:
        img = img.to(device)
        out = model(img)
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


@torch.no_grad()
def validate_dual_view(model, loader_wrap, device, num_classes=5):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for img1, img2, q1, q2, labels in loader_wrap:
        img1, img2 = img1.to(device), img2.to(device)
        q1, q2 = q1.to(device), q2.to(device)
        out = model(img1, img2, q1, q2)
        probs = out["probs_fused"].cpu().numpy()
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
# Baseline registry
# ============================================================

BASELINE_REGISTRY = {
    "B1": ("SoftmaxCNN",       "single"),
    "B2": ("SingleViewEDL",    "single"),
    "B3": ("DualAvgFusion",    "dual"),
    "B4": ("DualDSnoDisent",   "dual"),
    "B5": ("MCDropout",        "single"),
}


def build_model(name, cfg):
    backbone_name = getattr(cfg, "BACKBONE", "efficientnet_b4")
    if name == "SoftmaxCNN":
        return SoftmaxCNN(num_classes=cfg.NUM_CLASSES, pretrained=True, backbone_name=backbone_name)
    elif name == "SingleViewEDL":
        return SingleViewEDL(num_classes=cfg.NUM_CLASSES, pretrained=True, backbone_name=backbone_name)
    elif name == "DualAvgFusion":
        return DualViewAverageFusion(num_classes=cfg.NUM_CLASSES, pretrained=True, backbone_name=backbone_name)
    elif name == "DualDSnoDisent":
        return DualViewDSnoDisentangle(num_classes=cfg.NUM_CLASSES, pretrained=True, backbone_name=backbone_name)
    elif name == "MCDropout":
        return MCDropoutModel(num_classes=cfg.NUM_CLASSES, num_samples=20, pretrained=True, backbone_name=backbone_name)
    else:
        raise ValueError(f"Unknown model: {name}")


# ============================================================
# Main training
# ============================================================

def train_baseline(baseline_key: str, seed: int, cfg=Config):
    model_name, view_mode = BASELINE_REGISTRY[baseline_key]
    print(f"\n{'='*60}")
    print(f"  Training {baseline_key}: {model_name} | Seed={seed}")
    print(f"{'='*60}")
    set_seed(seed)

    # ── Data ────────────────────────────────────────────────────────────
    train_tf = get_train_transforms(
        cfg.IMAGE_SIZE,
        crop_circle = cfg.CROP_CIRCLE,
        use_clahe   = getattr(cfg, "USE_CLAHE", True),
        clahe_clip  = getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile  = getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )
    val_tf = get_eval_transforms(
        cfg.IMAGE_SIZE,
        crop_circle = cfg.CROP_CIRCLE,
        use_clahe   = getattr(cfg, "USE_CLAHE", True),
        clahe_clip  = getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile  = getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )

    train_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="training",   transform=train_tf)
    val_ds   = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)

    if len(train_ds) == 0:
        print("[ERROR] Training dataset rỗng. Kiểm tra DEEPDRID_DIR.")
        return None

    labels = train_ds.get_labels()
    sample_weights = get_class_weights(labels, cfg.NUM_CLASSES)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    pair_train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, sampler=sampler,
        num_workers=cfg.NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    pair_val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True,
    )

    # Wrap theo view mode
    if view_mode == "single":
        train_wrap = SingleViewWrapper(pair_train_loader)
        val_wrap   = SingleViewWrapper(pair_val_loader)
    else:
        train_wrap = DualViewWrapper(pair_train_loader)
        val_wrap   = DualViewWrapper(pair_val_loader)

    # ── Model ────────────────────────────────────────────────────────────
    model = build_model(model_name, cfg).to(cfg.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS - cfg.WARMUP_EPOCHS, eta_min=1e-6
    )
    scaler    = GradScaler(enabled=cfg.USE_AMP)
    edl_loss  = EvidentialLoss(num_classes=cfg.NUM_CLASSES)

    best_qwk, patience_count = -1.0, 0
    history = []

    for epoch in range(cfg.EPOCHS):
        if epoch < cfg.WARMUP_EPOCHS:
            for pg in optimizer.param_groups:
                pg["lr"] = get_warmup_lr(epoch, cfg.WARMUP_EPOCHS, cfg.LR)

        t0 = time.time()

        if view_mode == "single":
            train_loss = train_single_view(model, train_wrap, optimizer, edl_loss, scaler, cfg.DEVICE, epoch, cfg)
            val_metrics = validate_single_view(model, val_wrap, cfg.DEVICE, cfg.NUM_CLASSES)
        else:
            train_loss = train_dual_view_simple(model, train_wrap, optimizer, cfg.DEVICE, epoch, cfg)
            val_metrics = validate_dual_view(model, val_wrap, cfg.DEVICE, cfg.NUM_CLASSES)

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()

        qwk_val = val_metrics["QWK"]
        history.append({"epoch": epoch+1, "loss": train_loss, **val_metrics})

        print(
            f"  Ep {epoch+1:3d}/{cfg.EPOCHS} | "
            f"Loss={train_loss:.4f} | "
            f"QWK={qwk_val:.4f} Acc={val_metrics['Acc']:.4f} | "
            f"{time.time()-t0:.1f}s"
        )

        if qwk_val > best_qwk:
            best_qwk = qwk_val
            patience_count = 0
            os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
            ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"{baseline_key.lower()}_seed{seed}_best.pt")
            try:
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "best_qwk": best_qwk}, ckpt_path)
                print(f"  ✓ Best QWK={best_qwk:.4f} → {ckpt_path}")
            except Exception as e:
                print(f"\n[ERROR] Không thể lưu checkpoint baseline vào: {ckpt_path}")
                print(f"Chi tiết lỗi: {e}")
                print("Gợi ý khắc phục:")
                print(f"  1. Kiểm tra dung lượng ổ đĩa: df -h {cfg.CHECKPOINT_DIR}")
                print(f"  2. Cấp quyền ghi: chmod -R 777 {cfg.CHECKPOINT_DIR}\n")
                raise
        else:
            patience_count += 1
            if patience_count >= cfg.PATIENCE:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    import json
    hist_path = os.path.join(cfg.OUTPUT_DIR, f"{baseline_key.lower()}_seed{seed}_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    return best_qwk


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DVEC-Net+ Baselines")
    parser.add_argument("--baselines", nargs="+",
                        default=["B1", "B2", "B3", "B4"],
                        help="Baselines to train. Use 'all' for all.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.epochs:     cfg.EPOCHS     = args.epochs
    if args.batch_size: cfg.BATCH_SIZE = args.batch_size
    if args.image_size: cfg.IMAGE_SIZE = args.image_size

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    baselines = list(BASELINE_REGISTRY.keys()) if "all" in args.baselines else args.baselines

    all_results = {}
    for bl in baselines:
        all_results[bl] = {}
        for seed in args.seeds:
            qwk = train_baseline(bl, seed, cfg)
            if qwk is not None:
                all_results[bl][seed] = qwk

    print(f"\n{'='*60}")
    print("  TỔNG KẾT TẤT CẢ BASELINES:")
    for bl, seed_results in all_results.items():
        if seed_results:
            qwks = list(seed_results.values())
            print(f"  {bl}: Mean QWK = {np.mean(qwks):.4f} ± {np.std(qwks):.4f}")
    print(f"{'='*60}")
