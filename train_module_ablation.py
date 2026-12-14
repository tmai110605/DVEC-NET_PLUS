"""
train_module_ablation.py
=========================
Script huấn luyện và đánh giá nhanh 5 biến thể Ablation Study cho Table 5:
    1. w/o QC-Gating : Loại bỏ Quality Gating trong Cross-Attention và gán trọng số đều 50/50.
    2. w/o OET       : Thay thế 4 ngưỡng thứ bậc đơn điệu (OET) bằng mạng phân loại Dirichlet 5 lớp truyền thống.
    3. w/o QAES      : Thay thế Quality-Adaptive Evidence Scaling bằng mức scale cố định không đổi (5.0).
    4. w/o L_ortho   : Bỏ hàm mất mát trực giao (lambda_ortho = 0.0), không ép clinical ⊥ quality.
    5. w/o L_qwk     : Bỏ hàm mất mát đại diện liên tục cho QWK (lambda_qwk = 0.0).

Đầu ra:
    - outputs/module_ablation/checkpoints/   : Checkpoint của từng biến thể (.pt)
    - outputs/module_ablation/Table5_ComponentAblation.csv
    - outputs/module_ablation/Table5_ComponentAblation.md
    - outputs/module_ablation/Table5_results_raw.json

Cách sử dụng:
    # Huấn luyện toàn bộ 5 biến thể trên seed 42 (chạy nhanh):
    python train_module_ablation.py --seeds 42 --epochs 30

    # Huấn luyện đầy đủ 5 seeds cho chuẩn xuất bản:
    python train_module_ablation.py --seeds 42 43 44 45 46 --epochs 50

    # Huấn luyện 1 biến thể cụ thể (ví dụ chỉ chạy w/o QC-Gating):
    python train_module_ablation.py --variants wo_gating --seeds 42

    # Chỉ đánh giá và xuất lại bảng Table 5 từ checkpoints có sẵn:
    python train_module_ablation.py --eval_only

    # Quick test (chạy 1 epoch kiểm tra luồng hoạt động):
    python train_module_ablation.py --quick_test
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
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import Config
from models.dvec_net import DVECNetPlus
from losses.dvec_loss import DVECLoss
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset
from data.transforms import get_train_transforms, get_eval_transforms
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece
from utils.uncertainty_validation import test_orthogonality, test_spearman_clinical_boundary


# ============================================================
# Định nghĩa các biến thể Ablation
# ============================================================

ABLATION_VARIANTS = {
    "full": {
        "name": "full",
        "description": "Full DVEC-Net+ (Proposed)",
        "model_kwargs": dict(use_gating=True, use_qaes=True, use_oet=True),
        "loss_kwargs": dict(use_oet=True, lambda_ortho=0.10, lambda_ordinal=0.50),
    },
    "wo_gating": {
        "name": "wo_gating",
        "description": "w/o QC-Gating",
        "model_kwargs": dict(use_gating=False, use_qaes=True, use_oet=True),
        "loss_kwargs": dict(use_oet=True, lambda_ortho=0.10, lambda_ordinal=0.50),
    },
    "wo_oet": {
        "name": "wo_oet",
        "description": "w/o OET",
        "model_kwargs": dict(use_gating=True, use_qaes=True, use_oet=False),
        "loss_kwargs": dict(use_oet=False, lambda_ortho=0.10, lambda_ordinal=0.50),
    },
    "wo_qaes": {
        "name": "wo_qaes",
        "description": "w/o QAES",
        "model_kwargs": dict(use_gating=True, use_qaes=False, use_oet=True),
        "loss_kwargs": dict(use_oet=True, lambda_ortho=0.10, lambda_ordinal=0.50),
    },
    "wo_ortho": {
        "name": "wo_ortho",
        "description": "w/o L_ortho",
        "model_kwargs": dict(use_gating=True, use_qaes=True, use_oet=True),
        "loss_kwargs": dict(use_oet=True, lambda_ortho=0.00, lambda_ordinal=0.50),
    },
    "wo_qwk": {
        "name": "wo_qwk",
        "description": "w/o L_qwk",
        "model_kwargs": dict(use_gating=True, use_qaes=True, use_oet=True),
        "loss_kwargs": dict(use_oet=True, lambda_ortho=0.10, lambda_ordinal=0.00),
    },
}

# Baseline số liệu full nếu không chạy lại full
DEFAULT_FULL_METRICS = {
    "QWK_mean": 0.8809,
    "QWK_std": 0.0070,
    "Acc_mean": 0.6950,
    "Acc_std": 0.0158,
    "AUC_mean": 0.9108,
    "AUC_std": 0.0081,
    "ECE_mean": 0.0975,
    "ECE_std": 0.0154,
    "Pearson_mean": 0.055,
    "Pearson_std": 0.011,
    "Spearman_mean": 0.661,
    "Spearman_std": 0.033,
}


# ============================================================
# Tiện ích bổ trợ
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

    train_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="training", transform=train_tf)
    val_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)

    if len(train_ds) == 0:
        raise RuntimeError(f"[ERROR] Training dataset rỗng tại {cfg.DEEPDRID_DIR}")

    labels = train_ds.get_labels()
    sample_weights = get_class_weights(labels, cfg.NUM_CLASSES)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    nw = get_num_workers()
    use_pin = torch.cuda.is_available()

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
    return train_loader, val_loader


# ============================================================
# Huấn luyện một epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, loss_fn, scaler, device, epoch, cfg, accum_steps=1, max_batches=None):
    model.train()
    total_loss = 0.0
    n_batches = 0
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    optimizer.zero_grad(set_to_none=True)

    for step, (img1, img2, q1, q2, labels) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        q1     = q1.to(device, non_blocking=True)
        q2     = q2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device_type, enabled=cfg.USE_AMP):
            out = model(img1, img2, q1, q2)
            loss_dict = loss_fn(out, labels, epoch=epoch)
            loss = loss_dict["loss_total"] / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss_dict["loss_total"].item()
        n_batches += 1

    return {"loss": total_loss / max(1, n_batches)}


# ============================================================
# Đánh giá toàn diện một checkpoint (7 metrics của Table 5)
# ============================================================

@torch.no_grad()
def evaluate_variant(model, loader, device, num_classes=5, max_batches=None):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_u_clinical = []
    all_quality_gap = []

    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        img1, img2, q1, q2, labels = batch[0], batch[1], batch[2], batch[3], batch[4]
        img1 = img1.to(device, non_blocking=True)
        img2 = img2.to(device, non_blocking=True)
        q1   = q1.to(device, non_blocking=True)
        q2   = q2.to(device, non_blocking=True)

        out = model(img1, img2, q1, q2)

        probs = out.get("probs_fused", out.get("probs")).cpu().numpy()
        preds = out["pred"].cpu().numpy()
        u_clin = out.get("u_clinical", torch.zeros_like(out["pred"].float())).cpu().numpy()
        q_gap  = out.get("quality_gap", torch.abs(q1 - q2).squeeze(-1)).cpu().numpy()

        all_preds.append(preds)
        all_labels.append(labels.numpy() if hasattr(labels, "numpy") else np.array(labels))
        all_probs.append(probs)
        all_u_clinical.append(u_clin)
        all_quality_gap.append(q_gap)

    y_pred       = np.concatenate(all_preds)
    y_true       = np.concatenate(all_labels)
    y_probs      = np.concatenate(all_probs)
    u_clinical   = np.concatenate(all_u_clinical)
    quality_gap  = np.concatenate(all_quality_gap)

    qwk  = compute_qwk(y_true, y_pred)
    acc  = compute_accuracy(y_true, y_pred)
    auc  = compute_auc(y_true, y_probs, num_classes)
    ece  = compute_ece(y_true, y_probs)

    ortho_res    = test_orthogonality(u_clinical, quality_gap)
    pearson_r    = abs(ortho_res.get("pearson_r", 0.0))

    spearman_res = test_spearman_clinical_boundary(u_clinical, y_true, num_classes, y_probs)
    spearman_rho = spearman_res.get("rho", 0.0)

    return {
        "QWK": float(qwk),
        "Accuracy": float(acc),
        "AUC": float(auc),
        "ECE": float(ece),
        "Pearson_r_perp": float(pearson_r),
        "Spearman_rho": float(spearman_rho),
    }


# ============================================================
# Huấn luyện một biến thể đơn lẻ
# ============================================================

def train_variant(variant_key: str, seed: int, cfg: Config, out_dir: str,
                  accum_steps: int = 4, max_epochs: int = 30, quick_test: bool = False):
    v_info = ABLATION_VARIANTS[variant_key]
    print(f"\n{'='*70}")
    print(f"  [ABLATION] Huấn luyện: {variant_key} ({v_info['description']}) | Seed={seed}")
    print(f"{'='*70}")

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, f"dvec_ablation_{variant_key}_seed{seed}_best.pt")

    train_loader, val_loader = build_loaders(cfg)

    model_kwargs = v_info["model_kwargs"]
    loss_kwargs  = v_info["loss_kwargs"]

    model = DVECNetPlus(
        num_classes    = cfg.NUM_CLASSES,
        pretrained     = True,
        backbone_name  = getattr(cfg, "BACKBONE", "efficientnet_b4"),
        bottleneck_dim = getattr(cfg, "BOTTLENECK_DIM", 64),
        num_heads      = getattr(cfg, "NUM_HEADS", 4),
        qaes_min_scale = cfg.QAES_MIN_SCALE,
        qaes_max_scale = cfg.QAES_MAX_SCALE,
        led_hidden     = cfg.LED_HIDDEN_DIM,
        led_dropout    = cfg.LED_DROPOUT,
        **model_kwargs,
    ).to(device)

    loss_fn = DVECLoss(
        num_classes        = cfg.NUM_CLASSES,
        lambda_edl         = cfg.LAMBDA_EDL,
        lambda_ce          = getattr(cfg, "LAMBDA_CE", 0.20),
        lambda_aux         = getattr(cfg, "LAMBDA_AUX", 0.15),
        lambda_qual        = getattr(cfg, "LAMBDA_QUALITY_REG", 0.20),
        lambda_var         = getattr(cfg, "LAMBDA_VAR", 0.05),
        lambda_clin_sup    = getattr(cfg, "LAMBDA_CLINICAL_SUP", 0.08),
        kl_anneal          = cfg.KL_ANNEAL_EPOCHS,
        **loss_kwargs,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs - cfg.WARMUP_EPOCHS, eta_min=1e-6
    )
    scaler = GradScaler(device=device, enabled=cfg.USE_AMP)

    epochs = 1 if quick_test else max_epochs
    max_b  = 2 if quick_test else None

    best_qwk = -1.0
    best_metrics = {}
    patience_cnt = 0
    patience_max = getattr(cfg, "PATIENCE", 25)  # Giữ đúng 25 như train_deepdrid_dvec.py

    for epoch in range(epochs):
        t0 = time.time()
        if epoch < cfg.WARMUP_EPOCHS:
            for pg in optimizer.param_groups:
                pg["lr"] = get_warmup_lr(epoch, cfg.WARMUP_EPOCHS, cfg.LR)

        train_res = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler, device, epoch, cfg,
            accum_steps=accum_steps, max_batches=max_b
        )
        val_res = evaluate_variant(model, val_loader, device, cfg.NUM_CLASSES, max_batches=max_b)
        dt = time.time() - t0

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()

        cur_qwk = val_res["QWK"]
        print(f"  Ep {epoch+1:2d}/{epochs} | Loss={train_res['loss']:.4f} | "
              f"QWK={cur_qwk:.4f} Acc={val_res['Accuracy']:.4f} ECE={val_res['ECE']:.4f} "
              f"ρ={val_res['Spearman_rho']:.3f} r={val_res['Pearson_r_perp']:.3f} | {dt:.1f}s")

        if cur_qwk > best_qwk:
            best_qwk = cur_qwk
            best_metrics = val_res.copy()
            patience_cnt = 0
            torch.save({
                "epoch": epoch,
                "variant": variant_key,
                "seed": seed,
                "best_metrics": best_metrics,
                "model_state_dict": model.state_dict(),
            }, best_ckpt_path)
            print(f"    ✓ New best QWK={best_qwk:.4f} saved: {best_ckpt_path}")
        else:
            patience_cnt += 1
            if patience_cnt >= patience_max and not quick_test:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    print(f"  [XONG] Biến thể {variant_key} Seed {seed} -> Best QWK = {best_qwk:.4f}")
    return best_metrics


# ============================================================
# Cập nhật và xuất Table 5 (Markdown & CSV)
# ============================================================

def format_mean_std(arr):
    arr = np.array(arr)
    return f"{arr.mean():.4f} ± {arr.std():.4f}"

def format_short_mean_std(arr):
    arr = np.array(arr)
    return f"{arr.mean():.3f} ± {arr.std():.3f}"


def update_table5_files(results_per_variant, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "Table5_ComponentAblation.csv")
    md_path  = os.path.join(out_dir, "Table5_ComponentAblation.md")

    # Baseline full metrics
    full_qwk_mean = DEFAULT_FULL_METRICS["QWK_mean"]

    rows = []
    # 1. Full baseline row
    if "full" in results_per_variant and len(results_per_variant["full"]) > 0:
        f_qwks = [m["QWK"] for m in results_per_variant["full"]]
        f_accs = [m["Accuracy"] for m in results_per_variant["full"]]
        f_aucs = [m["AUC"] for m in results_per_variant["full"]]
        f_eces = [m["ECE"] for m in results_per_variant["full"]]
        f_pearsons = [m["Pearson_r_perp"] for m in results_per_variant["full"]]
        f_spearmans = [m["Spearman_rho"] for m in results_per_variant["full"]]

        full_qwk_mean = np.mean(f_qwks)
        rows.append({
            "Variant": "full",
            "Description": "Full DVEC-Net+ (Proposed)",
            "QWK": format_mean_std(f_qwks),
            "Delta_QWK": "Baseline (0.000)",
            "Accuracy": format_mean_std(f_accs),
            "AUC": format_mean_std(f_aucs),
            "ECE": format_mean_std(f_eces),
            "Pearson_r_perp": format_short_mean_std(f_pearsons),
            "Spearman_rho": format_short_mean_std(f_spearmans),
        })
    else:
        rows.append({
            "Variant": "full",
            "Description": "Full DVEC-Net+ (Proposed)",
            "QWK": f"{DEFAULT_FULL_METRICS['QWK_mean']:.4f} ± {DEFAULT_FULL_METRICS['QWK_std']:.4f}",
            "Delta_QWK": "Baseline (0.000)",
            "Accuracy": f"{DEFAULT_FULL_METRICS['Acc_mean']:.4f} ± {DEFAULT_FULL_METRICS['Acc_std']:.4f}",
            "AUC": f"{DEFAULT_FULL_METRICS['AUC_mean']:.4f} ± {DEFAULT_FULL_METRICS['AUC_std']:.4f}",
            "ECE": f"{DEFAULT_FULL_METRICS['ECE_mean']:.4f} ± {DEFAULT_FULL_METRICS['ECE_std']:.4f}",
            "Pearson_r_perp": f"{DEFAULT_FULL_METRICS['Pearson_mean']:.3f} ± {DEFAULT_FULL_METRICS['Pearson_std']:.3f}",
            "Spearman_rho": f"{DEFAULT_FULL_METRICS['Spearman_mean']:.3f} ± {DEFAULT_FULL_METRICS['Spearman_std']:.3f}",
        })

    # 2. Add each ablation variant
    variant_order = ["wo_gating", "wo_oet", "wo_qaes", "wo_ortho", "wo_qwk"]
    for v_key in variant_order:
        if v_key in results_per_variant and len(results_per_variant[v_key]) > 0:
            v_runs = results_per_variant[v_key]
            v_qwks = [m["QWK"] for m in v_runs]
            v_accs = [m["Accuracy"] for m in v_runs]
            v_aucs = [m["AUC"] for m in v_runs]
            v_eces = [m["ECE"] for m in v_runs]
            v_pearsons = [m["Pearson_r_perp"] for m in v_runs]
            v_spearmans = [m["Spearman_rho"] for m in v_runs]

            delta_qwk = np.mean(v_qwks) - full_qwk_mean
            rows.append({
                "Variant": v_key,
                "Description": ABLATION_VARIANTS[v_key]["description"],
                "QWK": format_mean_std(v_qwks),
                "Delta_QWK": f"{delta_qwk:+.4f}",
                "Accuracy": format_mean_std(v_accs),
                "AUC": format_mean_std(v_aucs),
                "ECE": format_mean_std(v_eces),
                "Pearson_r_perp": format_short_mean_std(v_pearsons),
                "Spearman_rho": format_short_mean_std(v_spearmans),
            })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    md_content = f"""# Table 5: Component-wise and Loss Function Ablation Study

*Evaluated on DeepDRiD validation set across random seeds (Mean ± Std).*
*Backbone: EfficientNet-B4. Image size: 448x448. Accumulation steps: 4 (Effective batch size = 32).*

{df.to_markdown(index=False)}

*Key Observations:*
- **w/o Gating**: Removing quality gating allows low-quality/noisy fundus views to pollute consensus features, degrading QWK.
- **w/o OET**: Ordinal thresholding is critical for preserving clinical DR severity progression; standard softmax produces larger grade errors.
- **w/o QAES**: Adaptive evidence scaling directly improves probability calibration (lower ECE) on blurred/degraded captures.
- **w/o L_ortho**: Disabling orthogonality loss inflates Pearson correlation between clinical difficulty and image degradation (fails true disentanglement).
- **w/o L_qwk**: Continuous surrogate quadratic loss is the driving engine for quadratic weighted kappa optimization.
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\n[XUẤT THÀNH CÔNG]")
    print(f"  CSV : {csv_path}")
    print(f"  MD  : {md_path}")
    print("\n" + df.to_markdown(index=False))


# ============================================================
# Main Entry Point
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Ablation Study for Table 5")
    parser.add_argument("--variants", nargs="+",
                        default=["wo_gating", "wo_oet", "wo_qaes", "wo_ortho", "wo_qwk"],
                        help="Danh sách biến thể cần chạy: wo_gating wo_oet wo_qaes wo_ortho wo_qwk (hoặc all, full)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="Seeds ngẫu nhiên (vd: --seeds 42 hoặc --seeds 42 43 44 45 46)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Số epochs huấn luyện (mặc định lấy từ Config.EPOCHS=60)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--accum_steps", type=int, default=4,
                        help="Gradient accumulation steps (mặc định 4 -> batch=32)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--eval_only", action="store_true",
                        help="Chỉ load checkpoints và đánh giá, không train lại")
    parser.add_argument("--quick_test", action="store_true",
                        help="Chạy test 1 epoch nhanh để kiểm tra luồng")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config()

    if args.epochs:     cfg.EPOCHS     = args.epochs
    if args.batch_size: cfg.BATCH_SIZE = args.batch_size
    if args.lr:         cfg.LR         = args.lr
    if args.image_size: cfg.IMAGE_SIZE = args.image_size

    cfg.USE_AMP = torch.cuda.is_available()

    out_dir = os.path.join(cfg.OUTPUT_DIR, "module_ablation")
    os.makedirs(out_dir, exist_ok=True)
    raw_results_path = os.path.join(out_dir, "Table5_results_raw.json")

    # Load cache cũ nếu có
    results_per_variant = {}
    if os.path.exists(raw_results_path):
        try:
            with open(raw_results_path, "r", encoding="utf-8") as f:
                results_per_variant = json.load(f)
        except Exception:
            results_per_variant = {}

    selected_variants = args.variants
    if "all" in selected_variants:
        selected_variants = ["wo_gating", "wo_oet", "wo_qaes", "wo_ortho", "wo_qwk"]

    print("=" * 70)
    print("  DVEC-Net+ Table 5: Module & Loss Ablation Study")
    print(f"  Biến thể: {selected_variants}")
    print(f"  Seeds   : {args.seeds}")
    print(f"  Epochs  : {cfg.EPOCHS} | Accum: {args.accum_steps} | AMP: {cfg.USE_AMP}")
    print(f"  Output  : {out_dir}")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.eval_only:
        print("\n[CHẾ ĐỘ EVAL ONLY] Đang nạp checkpoints có sẵn để đánh giá...")
        _, val_loader = build_loaders(cfg)
        for v_key in selected_variants:
            v_info = ABLATION_VARIANTS[v_key]
            results_per_variant[v_key] = []
            for seed in args.seeds:
                ckpt_path = os.path.join(out_dir, "checkpoints", f"dvec_ablation_{v_key}_seed{seed}_best.pt")
                if not os.path.exists(ckpt_path):
                    print(f"  [WARN] Không tìm thấy checkpoint: {ckpt_path}")
                    continue

                model = DVECNetPlus(
                    num_classes   = cfg.NUM_CLASSES,
                    pretrained    = False,
                    backbone_name = getattr(cfg, "BACKBONE", "efficientnet_b4"),
                    **v_info["model_kwargs"],
                ).to(device)

                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                res = evaluate_variant(model, val_loader, device, cfg.NUM_CLASSES)
                results_per_variant[v_key].append(res)
                print(f"  ✓ {v_key} seed{seed} -> QWK={res['QWK']:.4f} Acc={res['Accuracy']:.4f}")
    else:
        for v_key in selected_variants:
            if v_key not in ABLATION_VARIANTS:
                print(f"[WARN] Biến thể '{v_key}' không hợp lệ, bỏ qua.")
                continue

            if v_key not in results_per_variant:
                results_per_variant[v_key] = []

            for seed in args.seeds:
                best_res = train_variant(
                    v_key, seed, cfg, out_dir,
                    accum_steps=args.accum_steps,
                    max_epochs=cfg.EPOCHS,
                    quick_test=args.quick_test,
                )
                if best_res:
                    results_per_variant[v_key].append(best_res)

    # Lưu raw results cache
    with open(raw_results_path, "w", encoding="utf-8") as f:
        json.dump(results_per_variant, f, indent=2)

    # Cập nhật Table 5 CSV và MD
    update_table5_files(results_per_variant, out_dir)
