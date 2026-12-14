"""
eval_common.py
==============
Shared data loaders, model loaders, quality-regressor inference, and patient-level
bootstrap statistics for the DVEC-Net+ evaluation suite.

Key guarantees:
  * Supports both split="validation" (100 patients, 200 pairs — threshold calibration)
    and split="test" (Online-Challenge1&2-Evaluation: 100 patients, 200 pairs — untouched
    official held-out test set).
  * At test time (q_mode="learned"), quality scores (q_hat1, q_hat2) and optical
    inadequacy probability u_opt are predicted purely from image pixels via
    checkpoints/quality_regressor_best.pt — zero human quality annotations used.
"""

import os
import sys
import contextlib
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from configs.default_config import Config
from data.transforms import get_eval_transforms
from data.dataset_deepdrid_pairs import extract_quality_score
from models.dvec_net import DVECNetPlus
from models.quality_regressor import FundusQualityRegressor, QUALITY_EVAL_TRANSFORM
from models.baselines.softmax_cnn import SoftmaxCNN
from models.baselines.single_edl import SingleViewEDL
from models.baselines.dual_avg_fusion import DualViewAverageFusion
from models.baselines.dual_ds_nodis import DualViewDSnoDisentangle
from models.baselines.mc_dropout import MCDropoutModel
from models.baselines.dual_coral import DualViewCORAL
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece

cfg = Config()


# ---------------------------------------------------------------------------
# Official Validation & Official Test Pair Loaders
# ---------------------------------------------------------------------------
def _load_validation_pairs(deepdrid_dir: str) -> List[Dict]:
    folder = os.path.join(deepdrid_dir, "regular-fundus-validation")
    csv_path = os.path.join(folder, "regular-fundus-validation.csv")
    img_root = os.path.join(folder, "Images")
    df = pd.read_csv(csv_path)
    by_id = {str(r["image_id"]).strip(): r for _, r in df.iterrows()}

    pairs = []
    for iid, row in by_id.items():
        if not iid.endswith("1"):
            continue
        iid2 = iid[:-1] + "2"
        if iid2 not in by_id:
            continue
        row2 = by_id[iid2]
        pid = str(row["patient_id"]).strip()
        p1 = os.path.join(img_root, pid, f"{iid}.jpg")
        p2 = os.path.join(img_root, pid, f"{iid2}.jpg")
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue

        dr = None
        for col in ("left_eye_DR_Level", "right_eye_DR_Level", "patient_DR_Level"):
            val = row.get(col)
            if pd.notna(val) and str(val).strip() != "":
                dr = int(float(val))
                break
        if dr is None:
            continue

        oq1 = int(float(row.get("Overall quality", 1)))
        oq2 = int(float(row2.get("Overall quality", 1)))
        pairs.append({
            "pair_id": iid[:-1],
            "patient": pid,
            "path1": p1,
            "path2": p2,
            "q1": extract_quality_score(row),
            "q2": extract_quality_score(row2),
            "oq1": oq1,  # 1 = gradable, 0 = optically inadequate
            "oq2": oq2,
            "bad_any": int(min(oq1, oq2) == 0),
            "bad_both": int(max(oq1, oq2) == 0),
            "label": dr,
        })
    return pairs


def _load_official_test_pairs(deepdrid_dir: str) -> List[Dict]:
    folder = os.path.join(deepdrid_dir, "Online-Challenge1&2-Evaluation")
    c1_path = os.path.join(folder, "Challenge1_labels.xlsx")
    c2_path = os.path.join(folder, "Challenge2_labels.xlsx")
    img_root = os.path.join(folder, "Images")
    if not (os.path.exists(c1_path) and os.path.exists(c2_path)):
        raise FileNotFoundError(f"Official test Excel labels missing in {folder}")

    df1 = pd.read_excel(c1_path)
    df2 = pd.read_excel(c2_path)
    df1["image_id"] = df1["image_id"].astype(str).str.strip()
    df2["image_id"] = df2["image_id"].astype(str).str.strip()
    df = pd.merge(df1, df2, on="image_id", how="inner")
    by_id = {r["image_id"]: r for _, r in df.iterrows()}

    pairs = []
    for iid in sorted(by_id.keys()):
        if not iid.endswith("1"):
            continue
        iid2 = iid[:-1] + "2"
        if iid2 not in by_id:
            continue
        r1, r2 = by_id[iid], by_id[iid2]
        pid = iid.split("_")[0]
        p1 = os.path.join(img_root, pid, f"{iid}.jpg")
        p2 = os.path.join(img_root, pid, f"{iid2}.jpg")
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue

        oq1 = int(float(r1.get("Overall quality", 1)))
        oq2 = int(float(r2.get("Overall quality", 1)))
        pairs.append({
            "pair_id": iid[:-1],
            "patient": pid,
            "path1": p1,
            "path2": p2,
            "q1": extract_quality_score(r1),
            "q2": extract_quality_score(r2),
            "oq1": oq1,
            "oq2": oq2,
            "bad_any": int(min(oq1, oq2) == 0),
            "bad_both": int(max(oq1, oq2) == 0),
            "label": int(float(r1["DR_Levels"])),
        })
    return pairs


class EvalPairs(Dataset):
    """Dual-view dataset yielding both main-model tensors and 224x224 quality-regressor tensors."""

    def __init__(self, split: str = "test", transform=None, max_pairs: Optional[int] = None,
                 deg_radius: float = 0.0):
        assert split in ("validation", "test"), f"Unsupported split: {split}"
        self.split = split
        self.transform = transform
        self.deg_radius = float(deg_radius)
        self.pairs = (
            _load_validation_pairs(cfg.DEEPDRID_DIR)
            if split == "validation"
            else _load_official_test_pairs(cfg.DEEPDRID_DIR)
        )
        if max_pairs is not None and max_pairs < len(self.pairs):
            step = max(1, len(self.pairs) // max_pairs)
            self.pairs = self.pairs[::step][:max_pairs]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        raw1 = Image.open(p["path1"]).convert("RGB")
        raw2 = Image.open(p["path2"]).convert("RGB")
        if self.deg_radius > 0:
            # Normalize to 448x448 reference scale before GaussianBlur so blur severity is
            # resolution-invariant and visible to both 224x224 quality and 448x448 grading nets
            raw2 = raw2.resize((448, 448), Image.BILINEAR).filter(
                ImageFilter.GaussianBlur(radius=self.deg_radius)
            )

        q_img1 = QUALITY_EVAL_TRANSFORM(raw1.resize((448, 448), Image.BILINEAR) if self.deg_radius == 0 else raw1.resize((448, 448), Image.BILINEAR))
        q_img2 = QUALITY_EVAL_TRANSFORM(raw2 if self.deg_radius > 0 else raw2.resize((448, 448), Image.BILINEAR))
        img1 = self.transform(raw1) if self.transform else q_img1
        img2 = self.transform(raw2) if self.transform else q_img2

        return (
            img1,
            img2,
            q_img1,
            q_img2,
            torch.tensor([float(p["q1"])], dtype=torch.float32),
            torch.tensor([float(p["q2"])], dtype=torch.float32),
            torch.tensor(p["label"], dtype=torch.long),
        )

    def meta(self) -> Dict[str, np.ndarray]:
        return {
            "patient": np.array([p["patient"] for p in self.pairs], dtype=str),
            "bad_any": np.array([p["bad_any"] for p in self.pairs], dtype=int),
            "bad_both": np.array([p["bad_both"] for p in self.pairs], dtype=int),
            "q1_oracle": np.array([p["q1"] for p in self.pairs], dtype=np.float32),
            "q2_oracle": np.array([p["q2"] for p in self.pairs], dtype=np.float32),
            "y": np.array([p["label"] for p in self.pairs], dtype=int),
        }


def make_loader(ds, batch_size: int):
    nw = 0 if os.name == "nt" else min(4, cfg.NUM_WORKERS)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=nw)


def default_eval_transform(image_size: Optional[int] = None):
    size = image_size or cfg.IMAGE_SIZE
    return get_eval_transforms(
        size,
        crop_circle=cfg.CROP_CIRCLE,
        use_clahe=getattr(cfg, "USE_CLAHE", True),
        clahe_clip=getattr(cfg, "CLAHE_CLIP_LIMIT", 2.0),
        clahe_tile=getattr(cfg, "CLAHE_GRID_SIZE", 8),
    )


# ---------------------------------------------------------------------------
# Model Loaders
# ---------------------------------------------------------------------------
def _load_ckpt(model, path: str, device: str):
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


def load_quality_regressor(device: str, ckpt_path: Optional[str] = None):
    extra_dir = os.environ.get("EXTRA_CKPT_DIR", cfg.CHECKPOINT_DIR)
    path = ckpt_path or os.path.join(extra_dir, "quality_regressor_best.pt")
    if not os.path.exists(path):
        path = os.path.join(cfg.CHECKPOINT_DIR, "quality_regressor_best.pt")
    m = FundusQualityRegressor(pretrained=False)
    return _load_ckpt(m, path, device)


def load_dvec(seed: int, device: str, backbone_name: str = "efficientnet_b4",
              ckpt_path: Optional[str] = None, **ablation_kwargs):
    if ckpt_path is None:
        tag = {"efficientnet_b4": "", "convnext_tiny": "_cnxtiny", "swin_tiny": "_swintiny"}[backbone_name]
        ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"dvec_plus{tag}_seed{seed}_best.pt")
    fdim = cfg.FEATURE_DIM if backbone_name == "efficientnet_b4" else None
    m = DVECNetPlus(
        num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name,
        feature_dim=fdim, bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
        num_heads=getattr(cfg, "NUM_HEADS", 4), qaes_hidden=cfg.QAES_HIDDEN_DIM,
        qaes_min_scale=cfg.QAES_MIN_SCALE, qaes_max_scale=cfg.QAES_MAX_SCALE,
        led_hidden=cfg.LED_HIDDEN_DIM, led_dropout=cfg.LED_DROPOUT,
        qrf_temp=cfg.QRF_TEMP, qrf_eps=cfg.QRF_EPS, **ablation_kwargs,
    )
    return _load_ckpt(m, ckpt_path, device)


def load_baseline(key: str, seed: int, device: str, backbone_name: str = "efficientnet_b4"):
    tag = {"efficientnet_b4": "", "convnext_tiny": "_cnxtiny", "swin_tiny": "_swintiny"}[backbone_name]
    base_dir = os.environ.get("EXTRA_CKPT_DIR", cfg.CHECKPOINT_DIR) if key == "B7" else cfg.CHECKPOINT_DIR
    path = os.path.join(base_dir, f"{key.lower()}{tag}_seed{seed}_best.pt")
    if not os.path.exists(path):
        path = os.path.join(cfg.CHECKPOINT_DIR, f"{key.lower()}{tag}_seed{seed}_best.pt")
    if key == "B1":
        m = SoftmaxCNN(num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name)
    elif key == "B2":
        m = SingleViewEDL(num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name)
    elif key == "B3":
        m = DualViewAverageFusion(num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name)
    elif key == "B4":
        m = DualViewDSnoDisentangle(num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name)
    elif key == "B5":
        m = MCDropoutModel(num_classes=cfg.NUM_CLASSES, num_samples=20, pretrained=False, backbone_name=backbone_name)
    elif key == "B7":
        fdim = cfg.FEATURE_DIM if backbone_name == "efficientnet_b4" else None
        m = DualViewCORAL(
            num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name,
            feature_dim=fdim, bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
            num_heads=getattr(cfg, "NUM_HEADS", 4),
        )
    else:
        return None
    return _load_ckpt(m, path, device)


def _amp(device: str):
    if str(device).startswith("cuda") and cfg.USE_AMP:
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# Quality & Diagnostic Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def infer_quality(q_model, loader, device: str) -> Dict[str, np.ndarray]:
    q1s, q2s, u1s, u2s = [], [], [], []
    for _, _, qi1, qi2, qo1, qo2, _ in loader:
        if q_model is not None:
            o1 = q_model(qi1.to(device))
            o2 = q_model(qi2.to(device))
            q1s.append(o1["q_hat"].float().cpu().numpy().ravel())
            q2s.append(o2["q_hat"].float().cpu().numpy().ravel())
            u1s.append(o1["u_opt"].float().cpu().numpy().ravel())
            u2s.append(o2["u_opt"].float().cpu().numpy().ravel())
        else:
            q1 = qo1.numpy().ravel()
            q2 = qo2.numpy().ravel()
            q1s.append(q1)
            q2s.append(q2)
            u1s.append(1.0 - q1)
            u2s.append(1.0 - q2)
    q1 = np.concatenate(q1s).astype(np.float32)
    q2 = np.concatenate(q2s).astype(np.float32)
    u1 = np.concatenate(u1s).astype(np.float32)
    u2 = np.concatenate(u2s).astype(np.float32)
    return {
        "q1_used": q1,
        "q2_used": q2,
        "u_opt1": u1,
        "u_opt2": u2,
        "u_opt": np.maximum(u1, u2),        # worst-view optical inadequacy
        "u_opt_mean": 0.5 * (u1 + u2),
        "q_min": np.minimum(q1, q2),
        "q_gap_used": np.abs(q1 - q2),
    }


@torch.no_grad()
def infer_dvec_with_q(model, loader, q1_arr: np.ndarray, q2_arr: np.ndarray, device: str) -> Dict[str, np.ndarray]:
    keys = ["probs", "pred", "u_clinical", "u_quality", "u_model", "jsd"]
    acc = {k: [] for k in keys}
    offset = 0
    for img1, img2, *_ in loader:
        bsz = img1.shape[0]
        q1 = torch.from_numpy(q1_arr[offset: offset + bsz]).unsqueeze(1).to(device)
        q2 = torch.from_numpy(q2_arr[offset: offset + bsz]).unsqueeze(1).to(device)
        offset += bsz
        with _amp(device):
            out = model(img1.to(device), img2.to(device), q1, q2)
        acc["probs"].append(out["probs_fused"].float().cpu().numpy())
        acc["pred"].append(out["pred"].cpu().numpy())
        acc["u_clinical"].append(out["u_clinical"].float().cpu().numpy())
        acc["u_quality"].append(out["u_quality"].float().cpu().numpy())
        acc["u_model"].append(out["u_model"].float().cpu().numpy())
        acc["jsd"].append(out["jsd"].float().cpu().numpy())
    res = {k: np.concatenate(v) for k, v in acc.items()}
    res["probs"] = np.nan_to_num(res["probs"], nan=1.0 / cfg.NUM_CLASSES)
    for k in ("u_clinical", "u_quality", "u_model", "jsd"):
        res[k] = np.nan_to_num(res[k], nan=0.5)
    return res


@torch.no_grad()
def infer_baseline_loader(model, key: str, loader, q1_arr: np.ndarray, q2_arr: np.ndarray,
                          device: str) -> Dict[str, np.ndarray]:
    probs_l, preds_l, u_l = [], [], []
    offset = 0
    for img1, img2, *_ in loader:
        bsz = img1.shape[0]
        q1 = torch.from_numpy(q1_arr[offset: offset + bsz]).unsqueeze(1).to(device)
        q2 = torch.from_numpy(q2_arr[offset: offset + bsz]).unsqueeze(1).to(device)
        offset += bsz
        with _amp(device):
            if key == "B5":
                out = model.predict_with_uncertainty(img1.to(device))
            elif key in ("B1", "B2"):
                out = model(img1.to(device))
            elif key in ("B3", "B4", "B7"):
                out = model(img1.to(device), img2.to(device), q1, q2)
            else:
                raise ValueError(f"Unsupported baseline key: {key}")

        p = out.get("probs_fused", out.get("probs")).float().cpu().numpy()
        p = np.nan_to_num(p, nan=1.0 / cfg.NUM_CLASSES)
        pred = out["pred"].cpu().numpy() if "pred" in out else p.argmax(axis=1)
        if "u_model" in out and isinstance(out["u_model"], torch.Tensor):
            u = out["u_model"].float().cpu().numpy()
        elif "uncertainty" in out and isinstance(out["uncertainty"], torch.Tensor):
            u = out["uncertainty"].float().cpu().numpy()
        else:
            u = entropy_norm(p)
        probs_l.append(p)
        preds_l.append(pred)
        u_l.append(np.nan_to_num(u, nan=0.5))

    return {
        "probs": np.concatenate(probs_l),
        "pred": np.concatenate(preds_l),
        "u_model": np.concatenate(u_l),
    }


def collect_split_bundle(split: str, seed: int, device: str, out_dir: str,
                         q_mode: str = "learned", image_size: Optional[int] = None,
                         max_pairs: Optional[int] = None, batch_size: int = 8,
                         use_cache: bool = True) -> Dict[str, np.ndarray]:
    """
    Collects DVEC-Net+ + quality signals + B1/B7 baselines on `validation` or `test`,
    caching per (split, seed, q_mode, size, max_pairs, ckpt_tag).
    """
    size = image_size or cfg.IMAGE_SIZE
    extra_dir = os.environ.get("EXTRA_CKPT_DIR", cfg.CHECKPOINT_DIR)
    q_ckpt = os.path.join(extra_dir, "quality_regressor_best.pt")
    if not os.path.exists(q_ckpt):
        q_ckpt = os.path.join(cfg.CHECKPOINT_DIR, "quality_regressor_best.pt")
    b7_ckpt = os.path.join(extra_dir, f"b7_seed{seed}_best.pt")
    if not os.path.exists(b7_ckpt):
        b7_ckpt = os.path.join(cfg.CHECKPOINT_DIR, f"b7_seed{seed}_best.pt")

    actual_q_mode = q_mode
    if q_mode == "learned" and not os.path.exists(q_ckpt):
        print(f"  [WARN] {q_ckpt} not found — falling back to oracle q! Run train_quality_and_coral.py first.")
        actual_q_mode = "oracle"

    q_mtime = int(os.path.getmtime(q_ckpt)) if (actual_q_mode == "learned" and os.path.exists(q_ckpt)) else 0
    b7_mtime = int(os.path.getmtime(b7_ckpt)) if os.path.exists(b7_ckpt) else 0
    cache_dir = os.path.join(out_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(
        cache_dir,
        f"{split}_s{seed}_{actual_q_mode}_i{size}_n{max_pairs or 'all'}_q{q_mtime}_c{b7_mtime}.npz",
    )
    if use_cache and os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=False)
        return {k: z[k] for k in z.files}

    ds = EvalPairs(split=split, transform=default_eval_transform(size), max_pairs=max_pairs)
    loader = make_loader(ds, batch_size)
    bundle = dict(ds.meta())
    bundle["q_is_learned"] = np.array([1 if actual_q_mode == "learned" else 0], dtype=int)

    q_model = load_quality_regressor(device, q_ckpt) if actual_q_mode == "learned" else None
    q_out = infer_quality(q_model, loader, device)
    del q_model
    bundle.update(q_out)

    dvec = load_dvec(seed, device)
    if dvec is None:
        raise FileNotFoundError(f"Missing DVEC-Net+ checkpoint for seed {seed}")
    bundle.update(infer_dvec_with_q(dvec, loader, bundle["q1_used"], bundle["q2_used"], device))
    del dvec

    for bkey, prefix in (("B1", "b1"), ("B2", "b2"), ("B7", "b7")):
        bm = load_baseline(bkey, seed, device)
        if bm is not None:
            bo = infer_baseline_loader(bm, bkey, loader, bundle["q1_used"], bundle["q2_used"], device)
            bundle[f"{prefix}_probs"] = bo["probs"]
            bundle[f"{prefix}_pred"] = bo["pred"]
            bundle[f"{prefix}_u"] = bo["u_model"]
            del bm

    np.savez_compressed(cpath, **bundle)
    return bundle


# ---------------------------------------------------------------------------
# Metrics & Patient-Cluster Bootstrap Utilities
# ---------------------------------------------------------------------------
def entropy_norm(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-8, 1.0)
    return -(p * np.log(p)).sum(1) / np.log(p.shape[1])


def compute_brier(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    oh = np.eye(y_probs.shape[1])[y_true]
    return float(np.mean(np.sum((y_probs - oh) ** 2, axis=1)))


def safe_qwk(y: np.ndarray, p: np.ndarray, min_n: int = 10) -> float:
    if len(y) < min_n or len(np.unique(np.concatenate([y, p]))) < 2:
        return np.nan
    return compute_qwk(y, p)


def patient_bootstrap_ci(patients: np.ndarray, fn, n_boot: int = 1000, seed: int = 42):
    """Patient-cluster bootstrap returning (boot_std, ci_low, ci_high)."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(patients)
    idx_map = {p: np.where(patients == p)[0] for p in uniq}
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx_map[p] for p in sampled])
        v = fn(sel)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return np.nan, np.nan, np.nan
    arr = np.asarray(vals, dtype=float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(arr.std()), float(lo), float(hi)


def paired_cluster_bootstrap_pvalue(patients: np.ndarray, fn_diff, n_boot: int = 2000, seed: int = 42) -> float:
    """Two-sided patient-cluster bootstrap p-value for H0: E[fn_diff] == 0."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(patients)
    idx_map = {p: np.where(patients == p)[0] for p in uniq}
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx_map[p] for p in sampled])
        d = fn_diff(sel)
        if not np.isnan(d):
            diffs.append(d)
    if not diffs:
        return 1.0
    arr = np.asarray(diffs)
    p_pos = np.mean(arr <= 0.0)
    p_neg = np.mean(arr >= 0.0)
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def md_table(df: pd.DataFrame, title: str, note: str = "") -> str:
    try:
        body = df.to_markdown(index=False)
    except Exception:
        body = df.to_string(index=False)
    return f"# {title}\n\n{note}\n\n{body}\n"
