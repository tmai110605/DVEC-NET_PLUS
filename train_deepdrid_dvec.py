"""
train_deepdrid_dvec.py
======================
Stage 2: Train DVEC-Net+ trên DeepDRiD dual-view pairs.

Quy trình:
    1. Load backbone weights (từ APTOS pretrain hoặc ImageNet)
    2. Train DVEC-Net+ với DVECLoss trên DeepDRiD training split
    3. Validate trên DeepDRiD validation split (QWK là metric chính)
    4. Early stopping dựa trên QWK val
    5. Lưu best checkpoint

CUDA optimizations (tự động kích hoạt khi có GPU):
    - Automatic Mixed Precision (AMP) với GradScaler
    - cudnn.benchmark = True  (tăng tốc convolutions)
    - non_blocking=True tensor transfer
    - pin_memory DataLoader
    - NUM_WORKERS tự động theo CPU cores
    - Gradient accumulation (--accum_steps)
    - torch.compile() option (PyTorch 2.0+)

Chạy trên GPU server:
    python train_deepdrid_dvec.py --seeds 42 43 44 45 46
    python train_deepdrid_dvec.py --seeds 42 --batch_size 32 --accum_steps 2
    python train_deepdrid_dvec.py --seeds 42 --compile  # PyTorch 2.0 compile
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
    print("[WARN] torch.optim.swa_utils not available (PyTorch < 1.8). SWA disabled.")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import Config
from models.dvec_net import DVECNetPlus
from losses.dvec_loss import DVECLoss
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset
from data.transforms import get_train_transforms, get_eval_transforms
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece


# ============================================================
# Utilities
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # deterministic=True đảm bảo reproducibility
        # benchmark=False khi seed cố định (tránh non-determinism)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_gpu():
    """
    Kiểm tra và in thông tin GPU, kích hoạt các tối ưu CUDA.
    Gọi một lần trước khi train.
    """
    if not torch.cuda.is_available():
        print("  [INFO] CUDA không khả dụng — chạy trên CPU")
        return "cpu"

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB")
    print(f"  CUDA: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()}")

    # benchmark=True sau set_seed: tăng tốc khi input size cố định
    # (được bật lại sau set_seed vì set_seed đặt False)
    torch.backends.cudnn.benchmark = True
    # Allow TF32 trên Ampere+ GPUs (A100, RTX 3090...) — nhanh hơn FP32, gần như FP32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    return "cuda"


def get_num_workers():
    """Số DataLoader workers tối ưu: min(CPU_cores/2, 8)."""
    cpu_count = multiprocessing.cpu_count()
    # Windows cần 0 workers (multiprocessing issue với spawn)
    if os.name == "nt":
        return 0
    return min(cpu_count // 2, 8)


def get_class_weights(labels, num_classes=5):
    """Tính sample weights cho WeightedRandomSampler (class imbalance)."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1)
    weight_per_class = 1.0 / counts
    return torch.tensor([weight_per_class[l] for l in labels], dtype=torch.float)


def get_warmup_lr(epoch, warmup_epochs, base_lr):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    return base_lr


def save_checkpoint(model, optimizer, epoch, best_qwk, seed, cfg, suffix="best"):
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"dvec_plus_seed{seed}_{suffix}.pt")
    try:
        torch.save({
            "epoch"            : epoch,
            "model_state_dict" : model.state_dict(),
            "optimizer_state"  : optimizer.state_dict(),
            "best_qwk"         : best_qwk,
            "seed"             : seed,
            "config"           : {k: v for k, v in vars(cfg).items() if not k.startswith("__")},
        }, ckpt_path)
    except Exception as e:
        print(f"\n[ERROR] Không thể lưu checkpoint vào: {ckpt_path}")
        print(f"Chi tiết lỗi: {e}")
        print("Gợi ý khắc phục:")
        print(f"  1. Kiểm tra dung lượng ổ đĩa: df -h {cfg.CHECKPOINT_DIR}")
        print(f"  2. Kiểm tra quyền sở hữu & ghi: ls -ld {cfg.CHECKPOINT_DIR}")
        print(f"  3. Cấp quyền ghi đầy đủ: chmod -R 777 {cfg.CHECKPOINT_DIR}")
        print(f"  4. Nếu bị root chiếm quyền: sudo chown -R $USER:$USER {cfg.CHECKPOINT_DIR}\n")
        raise
    return ckpt_path


# ============================================================
# Train one epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, loss_fn, scaler, device, epoch, cfg,
                    accum_steps: int = 1):
    """
    Train một epoch với gradient accumulation và AMP.

    Args:
        accum_steps: Gradient accumulation steps (mặc định 1 = không accumulate).
                     Tăng khi VRAM không đủ cho batch_size lớn.
                     Effective batch size = batch_size × accum_steps
    """
    model.train()
    total_loss = total_edl = total_cons = total_ortho = total_qual = total_var = total_ordinal = total_clin_sup = total_align = 0.0
    n_batches = 0
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"

    optimizer.zero_grad(set_to_none=True)

    for step, (img1, img2, q1, q2, labels) in enumerate(loader):
        # non_blocking=True: overlap data transfer với GPU computation
        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        q1     = q1.to(device, non_blocking=True)
        q2     = q2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # AMP autocast — device_type thay vì enabled (API mới hơn)
        with autocast(device_type=device_type, enabled=cfg.USE_AMP):
            out       = model(img1, img2, q1, q2)
            loss_dict = loss_fn(out, labels, epoch=epoch)
            # Scale loss theo accum_steps để gradient tương đương
            loss = loss_dict["loss_total"] / accum_steps

        scaler.scale(loss).backward()

        # Chỉ step optimizer sau mỗi accum_steps batches
        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        # Tracking (dùng loss gốc không scale)
        raw_loss = loss_dict["loss_total"].item()
        total_loss     += raw_loss
        total_edl      += (loss_dict["loss_edl1"] + loss_dict["loss_edl2"] + loss_dict["loss_edl_fus"]).item()
        total_cons     += loss_dict["loss_cons"].item()
        total_ortho    += loss_dict["loss_ortho"].item()
        total_qual     += loss_dict["loss_qual_reg"].item()
        total_var      += loss_dict.get("loss_var", torch.tensor(0.0)).item()
        total_ordinal  += loss_dict.get("loss_ordinal", torch.tensor(0.0)).item()
        total_clin_sup += loss_dict.get("loss_clin_sup", torch.tensor(0.0)).item()
        total_align    += loss_dict.get("loss_weight_align", torch.tensor(0.0)).item()
        n_batches      += 1

    n = max(1, n_batches)
    return {
        "loss"         : total_loss     / n,
        "loss_edl"     : total_edl      / n,
        "loss_cons"    : total_cons     / n,
        "loss_ortho"   : total_ortho    / n,
        "loss_qual"    : total_qual     / n,
        "loss_var"     : total_var      / n,
        "loss_ordinal" : total_ordinal  / n,
        "loss_clin_sup": total_clin_sup / n,
        "loss_align"   : total_align    / n,
    }


# ============================================================
# Validate
# ============================================================

@torch.no_grad()
def validate(model, loader, device, num_classes=5):
    model.eval()
    all_preds   = []
    all_labels  = []
    all_probs   = []
    all_u_model = []

    for img1, img2, q1, q2, labels in loader:
        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)
        q1   = q1.to(device, non_blocking=True)
        q2   = q2.to(device, non_blocking=True)

        out    = model(img1, img2, q1, q2)
        preds  = out["pred"].cpu().numpy()
        probs  = out["probs_fused"].cpu().numpy()
        u_mod  = out["u_model"].cpu().numpy()
        lbls   = labels.numpy()

        all_preds.append(preds)
        all_labels.append(lbls)
        all_probs.append(probs)
        all_u_model.append(u_mod)

    y_pred  = np.concatenate(all_preds)
    y_true  = np.concatenate(all_labels)
    y_probs = np.concatenate(all_probs)

    qwk = compute_qwk(y_true, y_pred)
    acc = compute_accuracy(y_true, y_pred)
    auc = compute_auc(y_true, y_probs, num_classes)
    ece = compute_ece(y_true, y_probs)

    return {"QWK": qwk, "Acc": acc, "AUC": auc, "ECE": ece}


# ============================================================
# Main training loop
# ============================================================

def train(seed: int, cfg=Config, accum_steps: int = 1, use_compile: bool = False):
    print(f"\n{'='*60}")
    print(f"  DVEC-Net+ Training | Seed={seed}")
    device = setup_gpu()  # Print GPU info + setup CUDA optimizations
    print(f"  AMP={cfg.USE_AMP} | AccumSteps={accum_steps} | Workers={get_num_workers()}")
    print(f"{'='*60}")
    set_seed(seed)
    # Re-enable benchmark sau set_seed (set_seed đặt False)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # Pre-flight check: Kiểm tra quyền ghi vào CHECKPOINT_DIR ngay từ đầu
    test_file = os.path.join(cfg.CHECKPOINT_DIR, f".write_test_seed{seed}.tmp")
    try:
        with open(test_file, "w") as f:
            f.write("ok")
        if os.path.exists(test_file):
            os.remove(test_file)
    except Exception as e:
        print(f"\n[ERROR] Không thể tạo file trong {cfg.CHECKPOINT_DIR}!")
        print(f"Chi tiết lỗi: {e}")
        print("Gợi ý khắc phục:")
        print(f"  1. Kiểm tra dung lượng đĩa: df -h {cfg.CHECKPOINT_DIR}")
        print(f"  2. Cấp quyền ghi thư mục:   chmod -R 777 {cfg.CHECKPOINT_DIR}")
        print(f"  3. Đổi owner nếu bị root:   sudo chown -R $USER:$USER {cfg.CHECKPOINT_DIR}\n")
        raise

    # ── Data ──────────────────────────────────────────────────────────────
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
        print("[ERROR] Training dataset rỗng. Kiểm tra DEEPDRID_DIR trong config.")
        return None

    # WeightedRandomSampler để handle class imbalance
    labels = train_ds.get_labels()
    sample_weights = get_class_weights(labels, cfg.NUM_CLASSES)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    nw = get_num_workers()
    use_pin = (device == "cuda")
    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, sampler=sampler,
        num_workers=nw, pin_memory=use_pin, drop_last=True,
        persistent_workers=(nw > 0),  # Giữ worker processes giữa các epochs
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,  # 2x batch cho val (no grad)
        num_workers=nw, pin_memory=use_pin,
        persistent_workers=(nw > 0),
    )
    print(f"  Train pairs: {len(train_ds)} | Val pairs: {len(val_ds)} | Workers: {nw}")

    # ── Model ──────────────────────────────────────────────────────────────
    model = DVECNetPlus(
        num_classes    = cfg.NUM_CLASSES,
        pretrained     = True,
        backbone_name  = getattr(cfg, "BACKBONE", "efficientnet_b4"),  # ← NEW
        feature_dim    = None,           # auto-derive from backbone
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

    # torch.compile() — PyTorch 2.0+, tăng tốc ~20-30% trên A100/H100
    if use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  [INFO] torch.compile() enabled (reduce-overhead mode)")
        except Exception as e:
            print(f"  [WARN] torch.compile() failed: {e}")

    param_counts = model.count_parameters()
    print(f"  Parameters: {param_counts['total']/1e6:.2f}M total (backbone: {param_counts['backbone']/1e6:.2f}M, heads: {(param_counts['total']-param_counts['backbone'])/1e6:.4f}M)")

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    # Full uniform LR (3e-4) across the entire model (restored for fast QWK convergence)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS - cfg.WARMUP_EPOCHS, eta_min=1e-6
    )
    # GradScaler cho AMP
    scaler = GradScaler(device="cuda", enabled=cfg.USE_AMP) \
             if device == "cuda" else GradScaler(device="cpu", enabled=False)

    # ── SWA Setup (Disabled by default: pure ERM ensures maximum peak QWK) ──
    use_swa = getattr(cfg, "USE_SWA", False)
    if use_swa and SWA_AVAILABLE:
        SWA_START = getattr(cfg, "SWA_START_EPOCH", 25)
        SWA_LR    = getattr(cfg, "SWA_LR", 5e-6)
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR, anneal_epochs=5, anneal_strategy="cos")
        print(f"  SWA: enabled (start_epoch={SWA_START}, swa_lr={SWA_LR:.2e})")
    else:
        swa_model = None
        swa_scheduler = None

    # ── Loss ──────────────────────────────────────────────────────────────
    loss_fn = DVECLoss(
        num_classes        = cfg.NUM_CLASSES,
        lambda_edl         = cfg.LAMBDA_EDL,
        lambda_ordinal     = getattr(cfg, "LAMBDA_ORDINAL", 0.50),
        lambda_ce          = getattr(cfg, "LAMBDA_CE", 0.20),     # ← FIX: từ config thay vì hard-code
        lambda_aux         = getattr(cfg, "LAMBDA_AUX", 0.15),    # ← FIX: từ config
        lambda_cons        = cfg.LAMBDA_CONSISTENCY,
        lambda_ortho       = getattr(cfg, "LAMBDA_ORTHO", 0.10),
        lambda_qual        = getattr(cfg, "LAMBDA_QUALITY_REG", 0.20),
        lambda_var         = getattr(cfg, "LAMBDA_VAR", 0.05),
        lambda_clin_sup    = getattr(cfg, "LAMBDA_CLINICAL_SUP", 0.00),
        lambda_weight_align= getattr(cfg, "LAMBDA_WEIGHT_ALIGN", 0.00),
        kl_anneal          = cfg.KL_ANNEAL_EPOCHS,
        smoothing          = getattr(cfg, "EDL_SMOOTHING", 0.0),
    )

    # ── Training Loop ─────────────────────────────────────────────────────
    best_qwk       = -1.0
    patience_count = 0
    history        = []

    for epoch in range(cfg.EPOCHS):
        # Warmup LR — full uniform warmup
        if epoch < cfg.WARMUP_EPOCHS:
            for pg in optimizer.param_groups:
                pg["lr"] = get_warmup_lr(epoch, cfg.WARMUP_EPOCHS, cfg.LR)

        t0 = time.time()
        train_losses = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler,
            device, epoch, cfg, accum_steps=accum_steps
        )
        val_metrics  = validate(model, val_loader, device, cfg.NUM_CLASSES)
        dt = time.time() - t0

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        qwk_val    = val_metrics["QWK"]

        log = {
            "epoch": epoch + 1,
            **train_losses,
            **val_metrics,
            "lr": current_lr,
        }
        history.append(log)

        print(
            f"  Ep {epoch+1:3d}/{cfg.EPOCHS} | "
            f"L={train_losses['loss']:.4f} "
            f"(edl={train_losses['loss_edl']:.3f} "
            f"ord={train_losses['loss_ordinal']:.3f} "
            f"ortho={train_losses['loss_ortho']:.3f} "
            f"qreg={train_losses['loss_qual']:.3f}) | "
            f"QWK={qwk_val:.4f} Acc={val_metrics['Acc']:.4f} "
            f"ECE={val_metrics['ECE']:.4f} | "
            f"lr={current_lr:.6f} | {dt:.1f}s"
        )

        # ── SWA update ─────────────────────────────────────────────
        if use_swa and epoch >= SWA_START:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        elif epoch >= cfg.WARMUP_EPOCHS:
            # ── FIX: scheduler.step() chỉ gọi 1 lần/epoch (bở lần 2 ← đây là bug) ──
            # Dòng này là TRÙNG LỎP với line 416-417 phía trên, gây LR giảm 2x nhanh!
            # Bỏ dòng scheduler.step() ở đây — chỉ giữ lại SWA update.
            pass  # ← FIX: xóa scheduler.step() thừ 2

        if qwk_val > best_qwk:
            best_qwk = qwk_val
            patience_count = 0
            # Lưu state_dict gốc (không phải compiled model)
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            ckpt = save_checkpoint(raw_model, optimizer, epoch, best_qwk, seed, cfg, "best")
            print(f"  ✓ New best QWK={best_qwk:.4f} → saved: {ckpt}")
        else:
            patience_count += 1
            if patience_count >= cfg.PATIENCE:
                print(f"  Early stopping at epoch {epoch+1} (patience={cfg.PATIENCE})")
                break

    print(f"\n  Training complete. Best Val QWK = {best_qwk:.4f}")

    # ── SWA Final: Update BN stats and evaluate SWA model ─────────────────
    swa_best_qwk = best_qwk  # initialize with ERM best
    if use_swa and swa_model is not None:
        print("  Running SWA BN update...")
        try:
            update_bn(train_loader, swa_model, device=device)
            swa_metrics = validate(swa_model, val_loader, device, cfg.NUM_CLASSES)
            swa_qwk = swa_metrics["QWK"]
            print(f"  SWA Val QWK={swa_qwk:.4f} Acc={swa_metrics['Acc']:.4f} "
                  f"ECE={swa_metrics['ECE']:.4f}")
            # Save SWA model if better than ERM best
            if swa_qwk >= best_qwk - 0.005:  # Use SWA if within 0.005 QWK (stability preferred)
                swa_raw = swa_model.module if hasattr(swa_model, "module") else swa_model
                swa_ckpt = save_checkpoint(swa_raw, optimizer, cfg.EPOCHS, swa_qwk, seed, cfg, "swa")
                print(f"  ✓ SWA model saved: {swa_ckpt}")
                swa_best_qwk = swa_qwk
        except Exception as e:
            print(f"  [WARN] SWA BN update failed: {e}")

    # Lưu history
    import json
    hist_path = os.path.join(cfg.OUTPUT_DIR, f"dvec_plus_seed{seed}_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    return max(best_qwk, swa_best_qwk)


# ============================================================
# Entry Point
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train DVEC-Net+")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42],
                        help="Random seeds (e.g. --seeds 42 43 44 45 46)")
    parser.add_argument("--epochs",      type=int,   default=None)
    parser.add_argument("--batch_size",  type=int,   default=None)
    parser.add_argument("--lr",          type=float, default=None)
    parser.add_argument("--accum_steps", type=int,   default=1,
                        help="Gradient accumulation steps (tăng nếu VRAM thiếu)")
    parser.add_argument("--compile",     action="store_true",
                        help="Dùng torch.compile() — PyTorch 2.0+, ~20-30%% nhanh hơn")
    parser.add_argument("--image_size",  type=int,   default=None,
                        help="Override image size (mặc định 384)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    cfg = Config()
    if args.epochs:     cfg.EPOCHS     = args.epochs
    if args.batch_size: cfg.BATCH_SIZE = args.batch_size
    if args.lr:         cfg.LR         = args.lr
    if args.image_size: cfg.IMAGE_SIZE = args.image_size

    # Tự động enable AMP nếu GPU có
    cfg.USE_AMP = torch.cuda.is_available()

    print(f"\nCHẠY TRÊN: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"AMP: {cfg.USE_AMP} | Accum steps: {args.accum_steps} | Seeds: {args.seeds}")
    if args.compile:
        print("torch.compile(): ENABLED")

    results = {}
    for seed in args.seeds:
        qwk = train(seed, cfg, accum_steps=args.accum_steps, use_compile=args.compile)
        if qwk is not None:
            results[seed] = qwk

    if results:
        qwks = list(results.values())
        print(f"\n{'='*60}")
        print(f"  TỔNG KẾT ({len(qwks)} seeds):")
        for s, q in results.items():
            print(f"    Seed {s}: QWK = {q:.4f}")
        print(f"  Mean QWK = {np.mean(qwks):.4f} ± {np.std(qwks):.4f}")
        print(f"{'='*60}")
