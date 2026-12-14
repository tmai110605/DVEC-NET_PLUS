"""
train_quality_and_coral.py
==========================
Trains two lightweight, self-contained components on DeepDRiD regular-fundus-training:
  1. FundusQualityRegressor (ResNet-18, 224x224)
     -> checkpoints/quality_regressor_best.pt  (~2-3 min on GPU)
  2. Baseline B7: DualViewCORAL across seeds 42..46
     -> checkpoints/b7_seed{seed}_best.pt      (~20-25 min on GPU)

Neither stage ever touches Online-Challenge1&2-Evaluation (the official held-out test set).

Usage on GPU server:
    python train_quality_and_coral.py --stage all --seeds 42 43 44 45 46 --skip_existing
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import contextlib
import json
import random
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from configs.default_config import Config
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset, extract_quality_score
from data.transforms import get_train_transforms, get_eval_transforms
from models.quality_regressor import FundusQualityRegressor, QUALITY_IMG_SIZE, QUALITY_EVAL_TRANSFORM
from models.baselines.dual_coral import DualViewCORAL, coral_binary_loss
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece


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


def make_grad_scaler(device: str, enabled: bool = True):
    is_cuda = str(device).startswith("cuda") and enabled
    try:
        return torch.amp.GradScaler("cuda", enabled=is_cuda)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=is_cuda)


# ===========================================================================
# Stage 1: Image-based Quality Regressor (ResNet-18)
# ===========================================================================
class SingleFundusQualityDataset(Dataset):
    """Single-image dataset reading regular-fundus-{training,validation}.csv."""

    def __init__(self, deepdrid_dir: str, split: str = "training", is_train: bool = True,
                 max_samples: int = None):
        folder = f"regular-fundus-{split}"
        csv_path = os.path.join(deepdrid_dir, folder, f"regular-fundus-{split}.csv")
        img_root = os.path.join(deepdrid_dir, folder, "Images")
        df = pd.read_csv(csv_path)

        self.items = []
        for _, row in df.iterrows():
            pid = str(row["patient_id"]).strip()
            iid = str(row["image_id"]).strip()
            path = os.path.join(img_root, pid, f"{iid}.jpg")
            if not os.path.exists(path):
                continue
            q_score = extract_quality_score(row)
            oq = row.get("Overall quality", 1)
            gradable = 1.0 if int(float(oq)) == 1 else 0.0  # DeepDRiD: 1 = good, 0 = inadequate
            self.items.append((path, float(q_score), float(gradable)))

        if max_samples is not None and max_samples < len(self.items):
            self.items = self.items[:max_samples]

        self.is_train = is_train
        self.train_tf = transforms.Compose([
            transforms.Resize((QUALITY_IMG_SIZE, QUALITY_IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, q_score, gradable = self.items[idx]
        img = Image.open(path).convert("RGB").resize((448, 448), Image.BILINEAR)

        # Resolution-normalized optical degradation at 448x448 reference scale
        if self.is_train and random.random() < 0.40:
            radius = random.uniform(1.0, 8.0)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
            drop = 0.08 + (radius - 1.0) * (0.55 / 7.0)
            q_score = max(0.05, q_score - drop)
            if radius >= 2.5:
                gradable = 0.0

        x = self.train_tf(img) if self.is_train else QUALITY_EVAL_TRANSFORM(img)
        return (
            x,
            torch.tensor([q_score], dtype=torch.float32),
            torch.tensor([gradable], dtype=torch.float32),
        )


def train_quality_regressor(cfg: Config, epochs: int = 20, batch_size: int = 32,
                            lr: float = 3e-4, seed: int = 42, skip_existing: bool = False,
                            max_samples: int = None, pretrained: bool = True):
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, "quality_regressor_best.pt")
    if skip_existing and os.path.exists(ckpt_path):
        print(f"  [SKIP] Quality regressor checkpoint exists: {ckpt_path}")
        return ckpt_path

    print("\n" + "=" * 70)
    print(f"  STAGE 1: TRAINING FUNDUS QUALITY REGRESSOR (ResNet-18, epochs={epochs})")
    print("=" * 70, flush=True)
    set_seed(seed)

    train_ds = SingleFundusQualityDataset(cfg.DEEPDRID_DIR, "training", is_train=True, max_samples=max_samples)
    val_ds = SingleFundusQualityDataset(cfg.DEEPDRID_DIR, "validation", is_train=False, max_samples=max_samples)
    nw = 0 if os.name == "nt" else min(4, cfg.NUM_WORKERS)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=True)

    model = FundusQualityRegressor(pretrained=pretrained).to(cfg.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = make_grad_scaler(cfg.DEVICE, cfg.USE_AMP)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    best_score = -1e9
    best_metrics = {}
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for x, q_tgt, g_tgt in train_loader:
            x, q_tgt, g_tgt = x.to(cfg.DEVICE), q_tgt.to(cfg.DEVICE), g_tgt.to(cfg.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx(cfg.DEVICE, cfg.USE_AMP):
                out = model(x)
                loss = mse(out["q_hat"].float(), q_tgt) + 0.5 * bce(out["logit_grad"].float(), g_tgt)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * len(x)
        scheduler.step()
        tr_loss /= max(1, len(train_ds))

        model.eval()
        q_preds, q_trues, u_opts, bad_trues = [], [], [], []
        with torch.no_grad():
            for x, q_tgt, g_tgt in val_loader:
                out = model(x.to(cfg.DEVICE))
                q_preds.append(out["q_hat"].cpu().numpy().ravel())
                q_trues.append(q_tgt.numpy().ravel())
                u_opts.append(out["u_opt"].cpu().numpy().ravel())
                bad_trues.append((1.0 - g_tgt.numpy().ravel()).astype(int))
        q_preds = np.concatenate(q_preds)
        q_trues = np.concatenate(q_trues)
        u_opts = np.concatenate(u_opts)
        bad_trues = np.concatenate(bad_trues)

        mae = float(np.mean(np.abs(q_preds - q_trues)))
        auroc = float(roc_auc_score(bad_trues, u_opts)) if len(np.unique(bad_trues)) == 2 else 0.5
        score = auroc - mae
        print(f"  Ep {ep+1:2d}/{epochs} | loss={tr_loss:.4f} | val_MAE(q)={mae:.4f} | "
              f"val_AUROC(ungradable)={auroc:.4f} | {time.time()-t0:.1f}s", flush=True)

        if score > best_score:
            best_score = score
            best_metrics = {"epoch": ep + 1, "val_mae_q": mae, "val_auroc_ungradable": auroc}
            torch.save({
                "epoch": ep + 1,
                "model_state_dict": model.state_dict(),
                **best_metrics,
            }, ckpt_path)

    with open(os.path.join(cfg.OUTPUT_DIR, "quality_regressor_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)
    print(f"  [SAVED] {ckpt_path} | {best_metrics}", flush=True)
    return ckpt_path


# ===========================================================================
# Stage 2: Baseline B7 — Dual-View CORAL (5 seeds)
# ===========================================================================
def get_class_weights(labels, num_classes=5):
    counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(float), 1.0)
    w = 1.0 / counts
    return torch.tensor([w[l] for l in labels], dtype=torch.float)


def train_coral_seed(seed: int, cfg: Config, skip_existing: bool = False,
                     max_pairs: int = None, pretrained: bool = True):
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"b7_seed{seed}_best.pt")
    if skip_existing and os.path.exists(ckpt_path):
        print(f"  [SKIP] B7 CORAL seed {seed} exists: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return float(ck.get("best_qwk", 0.0))

    print("\n" + "=" * 70)
    print(f"  STAGE 2: TRAINING B7 DUAL-VIEW CORAL | Seed={seed}")
    print("=" * 70, flush=True)
    set_seed(seed)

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
    sampler = WeightedRandomSampler(get_class_weights(labels, cfg.NUM_CLASSES), len(labels), replacement=True)
    nw = 0 if os.name == "nt" else min(4, cfg.NUM_WORKERS)
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, sampler=sampler,
                              num_workers=nw, pin_memory=True, drop_last=len(train_ds) > cfg.BATCH_SIZE)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=nw, pin_memory=True)

    model = DualViewCORAL(
        num_classes=cfg.NUM_CLASSES,
        pretrained=pretrained,
        backbone_name=getattr(cfg, "BACKBONE", "efficientnet_b4"),
        feature_dim=cfg.FEATURE_DIM,
        bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
        num_heads=getattr(cfg, "NUM_HEADS", 4),
    ).to(cfg.DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.EPOCHS - cfg.WARMUP_EPOCHS), eta_min=1e-6
    )
    scaler = make_grad_scaler(cfg.DEVICE, cfg.USE_AMP)
    accum_steps = max(1, getattr(cfg, "ACCUM_STEPS", 4))
    lambda_aux = getattr(cfg, "LAMBDA_AUX", 0.15)

    best_qwk, patience_cnt = -1.0, 0
    history = []
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    for epoch in range(cfg.EPOCHS):
        if epoch < cfg.WARMUP_EPOCHS:
            lr_now = cfg.LR * (epoch + 1) / max(1, cfg.WARMUP_EPOCHS)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, n_steps = 0.0, 0

        for step, (img1, img2, q1, q2, y) in enumerate(train_loader):
            img1, img2 = img1.to(cfg.DEVICE, non_blocking=True), img2.to(cfg.DEVICE, non_blocking=True)
            q1, q2 = q1.to(cfg.DEVICE, non_blocking=True), q2.to(cfg.DEVICE, non_blocking=True)
            y = y.to(cfg.DEVICE, non_blocking=True)

            with amp_ctx(cfg.DEVICE, cfg.USE_AMP):
                out = model(img1, img2, q1, q2)
                loss_main = coral_binary_loss(out["logits_fused"], y, cfg.NUM_CLASSES)
                loss_aux = 0.5 * (
                    coral_binary_loss(out["logits1"], y, cfg.NUM_CLASSES)
                    + coral_binary_loss(out["logits2"], y, cfg.NUM_CLASSES)
                )
                loss = (loss_main + lambda_aux * loss_aux) / accum_steps

            scaler.scale(loss).backward()
            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * accum_steps
            n_steps += 1

        if epoch >= cfg.WARMUP_EPOCHS:
            scheduler.step()

        model.eval()
        preds, probs, trues = [], [], []
        with torch.no_grad():
            for img1, img2, q1, q2, y in val_loader:
                out = model(img1.to(cfg.DEVICE), img2.to(cfg.DEVICE), q1.to(cfg.DEVICE), q2.to(cfg.DEVICE))
                probs.append(out["probs_fused"].cpu().numpy())
                preds.append(out["pred"].cpu().numpy())
                trues.append(y.numpy())
        y_pred = np.concatenate(preds)
        y_prob = np.concatenate(probs)
        y_true = np.concatenate(trues)

        val_metrics = {
            "QWK": compute_qwk(y_true, y_pred),
            "Acc": compute_accuracy(y_true, y_pred),
            "AUC": compute_auc(y_true, y_prob, cfg.NUM_CLASSES),
            "ECE": compute_ece(y_true, y_prob),
        }
        tr_loss = total_loss / max(1, n_steps)
        history.append({"epoch": epoch + 1, "loss": tr_loss, **val_metrics})
        print(f"  Ep {epoch+1:2d}/{cfg.EPOCHS} | loss={tr_loss:.4f} | val_QWK={val_metrics['QWK']:.4f} "
              f"Acc={val_metrics['Acc']:.4f} ECE={val_metrics['ECE']:.4f} | {time.time()-t0:.1f}s", flush=True)

        if val_metrics["QWK"] > best_qwk:
            best_qwk = val_metrics["QWK"]
            patience_cnt = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "best_qwk": best_qwk,
                "seed": seed,
            }, ckpt_path)
            print(f"  -> Saved best B7 CORAL (val QWK={best_qwk:.4f}): {ckpt_path}", flush=True)
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.PATIENCE:
                print(f"  Early stopping at epoch {epoch + 1}", flush=True)
                break

    with open(os.path.join(cfg.OUTPUT_DIR, f"b7_seed{seed}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return best_qwk


def main():
    ap = argparse.ArgumentParser(description="Train fundus quality regressor (ResNet-18) and B7 Dual-View CORAL")
    ap.add_argument("--stage", choices=["all", "qreg", "coral"], default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--qreg_epochs", type=int, default=20)
    ap.add_argument("--coral_epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--max_samples", type=int, default=None, help="Smoke-test cap only")
    ap.add_argument("--no_pretrained", action="store_true", help="Smoke-test offline flag")
    ap.add_argument("--checkpoint_dir", default=None)
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()

    cfg = Config()
    if args.checkpoint_dir is not None:
        cfg.CHECKPOINT_DIR = args.checkpoint_dir
    if args.output_dir is not None:
        cfg.OUTPUT_DIR = args.output_dir
    if args.coral_epochs is not None:
        cfg.EPOCHS = args.coral_epochs
        cfg.WARMUP_EPOCHS = min(cfg.WARMUP_EPOCHS, max(1, args.coral_epochs // 4))
    if args.batch_size is not None:
        cfg.BATCH_SIZE = args.batch_size
    if args.image_size is not None:
        cfg.IMAGE_SIZE = args.image_size
    if args.device is not None:
        cfg.DEVICE = args.device
        cfg.USE_AMP = str(args.device).startswith("cuda")

    pretrained = not args.no_pretrained
    if args.stage in ("all", "qreg"):
        train_quality_regressor(
            cfg, epochs=args.qreg_epochs, seed=args.seeds[0],
            skip_existing=args.skip_existing, max_samples=args.max_samples,
            pretrained=pretrained,
        )

    if args.stage in ("all", "coral"):
        qwks = []
        for s in args.seeds:
            qwks.append(train_coral_seed(
                s, cfg, skip_existing=args.skip_existing,
                max_pairs=args.max_samples, pretrained=pretrained,
            ))
        print(f"\n  [SUMMARY] B7 Dual-View CORAL val QWK: {np.mean(qwks):.4f} ± {np.std(qwks):.4f}")


if __name__ == "__main__":
    main()
