"""
train_extended_baselines.py
===========================
Extended GPU Training Suite for DVEC-Net+ Ablations, Dual-View Ordinal Baselines, and Backbones:

  Stage 1 (`ablation_sup`):
      Trains the `wo_clin_sup` ablation (lambda_clin_sup = 0.0, removing the
      grade-proximity training prior pi(y) completely) across 5 seeds (42..46).
      -> outputs/module_ablation/checkpoints/dvec_ablation_wo_clin_sup_seed{s}_best.pt

  Stage 2 (`fair_baselines`):
      Trains three dual-view ordinal/kappa baselines on EfficientNet-B4 (5 seeds):
      - B8: DualViewCORALPlus  (CORAL + fair L_QWK + L_CE + L_aux)
      - B9: DualViewCORN       (Conditional Ordinal Regression + fair L_QWK + L_CE + L_aux)
      - B10: DualViewWKappa    (Differentiable Weighted Kappa + Expected-Grade MSE + L_CE + L_aux)
      -> checkpoints/{b8,b9,b10}_seed{s}_best.pt

  Stage 3 (`backbone_dual`):
      Trains dual-view baselines on ConvNeXt-Tiny and Swin-Tiny (5 seeds each) so Table 2 compares
      Dual-View vs. Dual-View fairly across all three backbone families:
      - B3: DualViewAverageFusion ({cnxtiny, swintiny})
      - B8: DualViewCORALPlus     ({cnxtiny, swintiny})
      -> checkpoints/{b3,b8}_{cnxtiny,swintiny}_seed{s}_best.pt

Usage on GPU server:
    # Full extended training (resumable: skips already-trained checkpoints automatically):
    python train_extended_baselines.py --stages ablation_sup fair_baselines backbone_dual

    # Quick CPU/GPU smoke test (1 epoch, 12 samples):
    python train_extended_baselines.py --quick_test
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import contextlib
import shutil
import random
import time
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from configs.default_config import Config
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset, extract_quality_score
from data.transforms import get_train_transforms, get_eval_transforms
from models.dvec_net import DVECNetPlus
from models.quality_regressor import FundusQualityRegressor, QUALITY_IMG_SIZE, QUALITY_EVAL_TRANSFORM
from models.baselines.softmax_cnn import SoftmaxCNN
from models.baselines.single_edl import SingleViewEDL
from models.baselines.dual_avg_fusion import DualViewAverageFusion
from models.baselines.dual_ordinal_baselines import (
    DualViewCORALPlus, compute_coral_plus_loss,
    DualViewCORN, compute_corn_fair_loss,
    DualViewWKappa, compute_wkappa_fair_loss,
)
from losses.dvec_loss import DVECLoss
from losses.evidential_loss import EvidentialLoss
from utils.metrics import compute_qwk, compute_accuracy, compute_auc


# ===========================================================================
# Shared Training Utilities
# ===========================================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def amp_ctx(device: str, enabled: bool = True):
    if str(device).startswith("cuda") and enabled:
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return contextlib.nullcontext()


def make_scaler(device: str, enabled: bool = True):
    is_cuda = str(device).startswith("cuda") and enabled
    try:
        return torch.amp.GradScaler("cuda", enabled=is_cuda)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=is_cuda)


def get_num_workers(cfg: Config) -> int:
    return 0 if os.name == "nt" else min(4, getattr(cfg, "NUM_WORKERS", 4))


def class_sample_weights(labels: List[int], num_classes: int = 5) -> torch.Tensor:
    counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(float), 1.0)
    w = 1.0 / counts
    return torch.tensor([w[int(l)] for l in labels], dtype=torch.float)


def build_standard_pair_loaders(cfg: Config, max_pairs: Optional[int] = None):
    train_tf = get_train_transforms(
        cfg.IMAGE_SIZE, crop_circle=cfg.CROP_CIRCLE,
        use_clahe=getattr(cfg, "USE_CLAHE", True),
        clahe_clip=getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile=getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )
    val_tf = get_eval_transforms(
        cfg.IMAGE_SIZE, crop_circle=cfg.CROP_CIRCLE,
        use_clahe=getattr(cfg, "USE_CLAHE", True),
        clahe_clip=getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile=getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )
    train_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="training", transform=train_tf)
    val_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)
    if max_pairs is not None:
        train_ds.pairs = train_ds.pairs[:max_pairs]
        val_ds.pairs = val_ds.pairs[:max_pairs]

    labels = train_ds.get_labels()
    sampler = WeightedRandomSampler(class_sample_weights(labels, cfg.NUM_CLASSES), len(labels), replacement=True)
    nw = get_num_workers(cfg)
    use_pin = str(cfg.DEVICE).startswith("cuda")
    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, sampler=sampler,
        num_workers=nw, pin_memory=use_pin, drop_last=len(train_ds) > cfg.BATCH_SIZE,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE * 2, shuffle=False,
        num_workers=nw, pin_memory=use_pin,
    )
    return train_loader, val_loader


@torch.no_grad()
def eval_dual_qwk(model, loader, device: str, is_single_view: bool = False) -> Dict[str, float]:
    model.eval()
    preds, probs, trues = [], [], []
    for batch in loader:
        img1, img2, q1, q2, y = batch[0], batch[1], batch[2], batch[3], batch[4]
        if is_single_view:
            out = model(img1.to(device))
        else:
            out = model(img1.to(device), img2.to(device), q1.to(device), q2.to(device))
        p = out.get("probs_fused", out.get("probs")).float().cpu().numpy()
        pr = out["pred"].cpu().numpy() if "pred" in out else p.argmax(axis=1)
        preds.append(pr)
        probs.append(p)
        trues.append(y.numpy())
    yp = np.concatenate(preds)
    ypr = np.concatenate(probs)
    yt = np.concatenate(trues)
    return {
        "QWK": compute_qwk(yt, yp),
        "Acc": compute_accuracy(yt, yp),
        "AUC": compute_auc(yt, ypr, ypr.shape[1]),
    }


def generic_train_loop(
    model: nn.Module,
    loss_step_fn,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    ckpt_path: str,
    desc: str,
    epochs: int,
    patience: int,
    is_single_view: bool = False,
) -> float:
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    warmup = min(cfg.WARMUP_EPOCHS, max(1, epochs // 5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup), eta_min=1e-6
    )
    scaler = make_scaler(cfg.DEVICE, cfg.USE_AMP)
    accum_steps = max(1, getattr(cfg, "ACCUM_STEPS", 4))

    best_qwk = -1.0
    patience_cnt = 0

    for epoch in range(epochs):
        if epoch < warmup:
            lr_now = cfg.LR * (epoch + 1) / max(1, warmup)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tot_loss, n_steps = 0.0, 0

        for step, batch in enumerate(train_loader):
            img1 = batch[0].to(cfg.DEVICE, non_blocking=True)
            img2 = batch[1].to(cfg.DEVICE, non_blocking=True)
            q1 = batch[2].to(cfg.DEVICE, non_blocking=True)
            q2 = batch[3].to(cfg.DEVICE, non_blocking=True)
            y = batch[4].to(cfg.DEVICE, non_blocking=True)

            with amp_ctx(cfg.DEVICE, cfg.USE_AMP):
                raw_loss = loss_step_fn(model, img1, img2, q1, q2, y, epoch)
                loss = raw_loss / accum_steps

            scaler.scale(loss).backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tot_loss += raw_loss.item()
            n_steps += 1

        if epoch >= warmup:
            scheduler.step()

        vm = eval_dual_qwk(model, val_loader, cfg.DEVICE, is_single_view=is_single_view)
        print(
            f"  [{desc}] Ep {epoch+1:2d}/{epochs} | loss={tot_loss/max(1,n_steps):.4f} "
            f"| val_QWK={vm['QWK']:.4f} Acc={vm['Acc']:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )

        if vm["QWK"] > best_qwk or epoch == 0:
            if vm["QWK"] > best_qwk:
                best_qwk = vm["QWK"]
            patience_cnt = 0
            torch.save(
                {"epoch": epoch + 1, "model_state_dict": model.state_dict(), "best_qwk": best_qwk},
                ckpt_path,
            )
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"  [{desc}] Early stopping at epoch {epoch+1} (best val QWK={best_qwk:.4f})", flush=True)
                break

    return best_qwk


# ===========================================================================
# Stage 1: Clinical-Supervision Ablation — `wo_clin_sup` (lambda_clin_sup = 0.0)
# ===========================================================================
def run_stage_ablation_sup(cfg: Config, seeds: List[int], epochs: int, skip_existing: bool,
                           max_pairs: Optional[int], pretrained: bool):
    print("\n" + "=" * 75)
    print("  STAGE 1: TRAINING ABLATION `wo_clin_sup` (lambda_clin_sup = 0.0)")
    print("=" * 75, flush=True)

    out_ckpt_dir = os.path.join(cfg.OUTPUT_DIR, "module_ablation", "checkpoints")
    alt_ckpt_dir = os.path.join(ROOT, "module_ablation", "checkpoints")
    os.makedirs(out_ckpt_dir, exist_ok=True)
    os.makedirs(alt_ckpt_dir, exist_ok=True)

    for seed in seeds:
        ckpt_primary = os.path.join(out_ckpt_dir, f"dvec_ablation_wo_clin_sup_seed{seed}_best.pt")
        ckpt_mirror = os.path.join(alt_ckpt_dir, f"dvec_ablation_wo_clin_sup_seed{seed}_best.pt")
        if skip_existing and (os.path.exists(ckpt_primary) or os.path.exists(ckpt_mirror)):
            print(f"  [SKIP] wo_clin_sup seed {seed} already exists.")
            if os.path.exists(ckpt_primary) and not os.path.exists(ckpt_mirror):
                shutil.copy2(ckpt_primary, ckpt_mirror)
            elif os.path.exists(ckpt_mirror) and not os.path.exists(ckpt_primary):
                shutil.copy2(ckpt_mirror, ckpt_primary)
            continue

        set_seed(seed)
        train_loader, val_loader = build_standard_pair_loaders(cfg, max_pairs=max_pairs)
        model = DVECNetPlus(
            num_classes=cfg.NUM_CLASSES, pretrained=pretrained,
            backbone_name="efficientnet_b4",
            bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
            num_heads=getattr(cfg, "NUM_HEADS", 4),
            qaes_min_scale=cfg.QAES_MIN_SCALE, qaes_max_scale=cfg.QAES_MAX_SCALE,
            led_hidden=cfg.LED_HIDDEN_DIM, led_dropout=cfg.LED_DROPOUT,
            use_gating=True, use_qaes=True, use_oet=True,
        ).to(cfg.DEVICE)

        loss_fn = DVECLoss(
            num_classes=cfg.NUM_CLASSES,
            lambda_edl=cfg.LAMBDA_EDL,
            lambda_ordinal=getattr(cfg, "LAMBDA_ORDINAL", 0.50),
            lambda_ce=getattr(cfg, "LAMBDA_CE", 0.20),
            lambda_aux=getattr(cfg, "LAMBDA_AUX", 0.15),
            lambda_ortho=getattr(cfg, "LAMBDA_ORTHO", 0.10),
            lambda_qual=getattr(cfg, "LAMBDA_QUALITY_REG", 0.20),
            lambda_var=getattr(cfg, "LAMBDA_VAR", 0.08),
            lambda_clin_sup=0.0,  # <--- CRITICAL: zero clinical proximity prior!
            kl_anneal=cfg.KL_ANNEAL_EPOCHS,
            use_oet=True,
        )

        def step_fn(m, i1, i2, q1, q2, y, ep):
            return loss_fn(m(i1, i2, q1, q2), y, epoch=ep)["loss_total"]

        generic_train_loop(
            model, step_fn, train_loader, val_loader, cfg,
            ckpt_primary, f"wo_clin_sup|s{seed}", epochs=epochs, patience=cfg.PATIENCE,
        )
        if os.path.abspath(ckpt_primary) != os.path.abspath(ckpt_mirror):
            try:
                shutil.copy2(ckpt_primary, ckpt_mirror)
            except Exception:
                pass
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ===========================================================================
# Stage 2: Fair Ordinal & Kappa Baselines (B8 CORAL+, B9 CORN, B10 WKappa)
# ===========================================================================
def run_stage_fair_baselines(cfg: Config, seeds: List[int], epochs: int, skip_existing: bool,
                             max_pairs: Optional[int], pretrained: bool):
    print("\n" + "=" * 75)
    print("  STAGE 2: TRAINING FAIR DUAL-VIEW BASELINES (B8 CORAL+, B9 CORN, B10 WKappa)")
    print("=" * 75, flush=True)

    specs = [
        ("b8", "B8_CORALPlus", DualViewCORALPlus, compute_coral_plus_loss),
        ("b9", "B9_CORN", DualViewCORN, compute_corn_fair_loss),
        ("b10", "B10_WKappa", DualViewWKappa, compute_wkappa_fair_loss),
    ]

    for key, label, cls, loss_fn in specs:
        for seed in seeds:
            ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"{key}_seed{seed}_best.pt")
            if skip_existing and os.path.exists(ckpt_path):
                print(f"  [SKIP] {label} seed {seed} exists: {ckpt_path}")
                continue

            set_seed(seed)
            train_loader, val_loader = build_standard_pair_loaders(cfg, max_pairs=max_pairs)
            model = cls(
                num_classes=cfg.NUM_CLASSES, pretrained=pretrained,
                backbone_name="efficientnet_b4",
                bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
                num_heads=getattr(cfg, "NUM_HEADS", 4),
            ).to(cfg.DEVICE)

            def step_fn(m, i1, i2, q1, q2, y, ep, _lf=loss_fn):
                return _lf(m(i1, i2, q1, q2), y, num_classes=cfg.NUM_CLASSES)

            generic_train_loop(
                model, step_fn, train_loader, val_loader, cfg,
                ckpt_path, f"{label}|s{seed}", epochs=epochs, patience=cfg.PATIENCE,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ===========================================================================
# Stage 3: Dual-View Baselines on ConvNeXt-Tiny & Swin-Tiny (Fair Table 2)
# ===========================================================================
def run_stage_backbone_dual(cfg: Config, seeds: List[int], epochs: int, skip_existing: bool,
                            max_pairs: Optional[int], pretrained: bool):
    print("\n" + "=" * 75)
    print("  STAGE 3: TRAINING DUAL-VIEW BASELINES ON CONVNEXT-TINY & SWIN-TINY")
    print("=" * 75, flush=True)

    backbones = [
        ("convnext_tiny", "_cnxtiny"),
        ("swin_tiny", "_swintiny"),
    ]
    edl_criterion = EvidentialLoss(num_classes=cfg.NUM_CLASSES, smoothing=0.05)

    for bb_name, tag in backbones:
        for seed in seeds:
            # 3A: Dual-View Average Fusion (B3)
            b3_ckpt = os.path.join(cfg.CHECKPOINT_DIR, f"b3{tag}_seed{seed}_best.pt")
            if not (skip_existing and os.path.exists(b3_ckpt)):
                set_seed(seed)
                train_loader, val_loader = build_standard_pair_loaders(cfg, max_pairs=max_pairs)
                m_b3 = DualViewAverageFusion(
                    num_classes=cfg.NUM_CLASSES, pretrained=pretrained, backbone_name=bb_name
                ).to(cfg.DEVICE)

                def b3_step(m, i1, i2, q1, q2, y, ep):
                    out = m(i1, i2, q1, q2)
                    l_f, _, _ = edl_criterion(out["alpha_fused"], y, epoch=ep, anneal_epochs=15)
                    l_1, _, _ = edl_criterion(out["alpha1"], y, epoch=ep, anneal_epochs=15)
                    l_2, _, _ = edl_criterion(out["alpha2"], y, epoch=ep, anneal_epochs=15)
                    return l_f + 0.15 * (l_1 + l_2)

                generic_train_loop(
                    m_b3, b3_step, train_loader, val_loader, cfg,
                    b3_ckpt, f"B3{tag}|s{seed}", epochs=epochs, patience=cfg.PATIENCE,
                )
                del m_b3
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                print(f"  [SKIP] B3{tag} seed {seed} exists.")

            # 3B: Fair Dual-View CORAL+ (B8)
            b8_ckpt = os.path.join(cfg.CHECKPOINT_DIR, f"b8{tag}_seed{seed}_best.pt")
            if not (skip_existing and os.path.exists(b8_ckpt)):
                set_seed(seed)
                train_loader, val_loader = build_standard_pair_loaders(cfg, max_pairs=max_pairs)
                m_b8 = DualViewCORALPlus(
                    num_classes=cfg.NUM_CLASSES, pretrained=pretrained, backbone_name=bb_name,
                    bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
                    num_heads=getattr(cfg, "NUM_HEADS", 4),
                ).to(cfg.DEVICE)

                def b8_step(m, i1, i2, q1, q2, y, ep):
                    return compute_coral_plus_loss(m(i1, i2, q1, q2), y, num_classes=cfg.NUM_CLASSES)

                generic_train_loop(
                    m_b8, b8_step, train_loader, val_loader, cfg,
                    b8_ckpt, f"B8_CORAL+{tag}|s{seed}", epochs=epochs, patience=cfg.PATIENCE,
                )
                del m_b8
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                print(f"  [SKIP] B8_CORAL+{tag} seed {seed} exists.")


# ===========================================================================
# CLI Entrypoint
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="Extended Training Suite (Ablation, Dual-View Ordinal Baselines, Backbones)")
    ap.add_argument(
        "--stages", nargs="+",
        choices=["ablation_sup", "fair_baselines", "backbone_dual"],
        default=["ablation_sup", "fair_baselines", "backbone_dual"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default=None)
    ap.add_argument("--force_retrain", action="store_true", help="Disable skip_existing")
    ap.add_argument("--quick_test", action="store_true", help="1-epoch CPU/GPU smoke test on 12 pairs")
    ap.add_argument("--checkpoint_dir", default=None)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()

    cfg = Config()
    if args.checkpoint_dir:
        cfg.CHECKPOINT_DIR = args.checkpoint_dir
    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir
    if args.device:
        cfg.DEVICE = args.device
        cfg.USE_AMP = str(args.device).startswith("cuda")

    skip_existing = not args.force_retrain
    pretrained = not args.quick_test
    max_pairs = 12 if args.quick_test else None
    ep_main = 1 if args.quick_test else args.epochs
    seeds = [42] if args.quick_test else args.seeds
    if args.quick_test:
        cfg.IMAGE_SIZE = 128
        cfg.BATCH_SIZE = 4
        cfg.ACCUM_STEPS = 1

    if "ablation_sup" in args.stages:
        run_stage_ablation_sup(cfg, seeds, ep_main, skip_existing, max_pairs, pretrained)
    if "fair_baselines" in args.stages:
        run_stage_fair_baselines(cfg, seeds, ep_main, skip_existing, max_pairs, pretrained)
    if "backbone_dual" in args.stages:
        run_stage_backbone_dual(cfg, seeds, ep_main, skip_existing, max_pairs, pretrained)

    print("\n" + "=" * 75)
    print("  ALL EXTENDED TRAINING STAGES COMPLETED SUCCESSFULLY!")
    print("  Next step: run `python evaluate_benchmark.py` to generate all tables & figures.")
    print("=" * 75, flush=True)


if __name__ == "__main__":
    main()
