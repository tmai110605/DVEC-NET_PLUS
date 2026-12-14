"""
evaluate_benchmark.py
=====================
Fast, Preloaded-RAM Unified Evaluation, Statistical Testing, Figure & Table Exporter
for DVEC-Net+ on DeepDRiD (Validation & Official Held-Out Test) and External Cohorts:

Speed & Anti-Hang Optimizations for Shared Linux Docker Servers:
  * Disables OpenCV thread contention (`cv2.setNumThreads(1)`) to prevent DataLoader/CLAHE deadlocks.
  * Preloads Validation (200 pairs) and Official Held-Out Test (200 pairs) tensors into RAM ONCE
    (~40s total) instead of re-reading and running CLAHE from disk 200+ times (~3-4 hours!).
  * Streams external datasets (APTOS, IDRiD, DDR test) in multi-model GPU chunks, cutting disk I/O 12x.
  * Uses exact vectorized 5x5 bincount QWK inside 2,000x patient-cluster bootstrap (300x faster).
  * Prints live per-model and per-batch progress (`flush=True`) so terminal progress is always visible.
"""

import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import cv2
    cv2.setNumThreads(1)
except Exception:
    pass

import argparse
import io
import shutil
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kendalltau, mannwhitneyu, rankdata, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from eval_common import (
    cfg, EvalPairs, default_eval_transform,
    load_quality_regressor, load_dvec, load_baseline, _load_ckpt, _amp,
    entropy_norm, compute_brier,
    patient_bootstrap_ci, paired_cluster_bootstrap_pvalue, holm_bonferroni, md_table,
)
from models.quality_regressor import QUALITY_EVAL_TRANSFORM
from models.baselines.dual_ordinal_baselines import (
    DualViewCORALPlus, DualViewCORN, DualViewWKappa,
    optimize_continuous_thresholds, apply_continuous_thresholds,
)
from utils.metrics import compute_qwk, compute_accuracy, compute_auc
from utils.selective_prediction import compute_risk_coverage_curve
try:
    from utils.plot_figures import (
        plot_risk_coverage, plot_reliability_diagrams,
        plot_uclinical_scatter, plot_easy_vs_borderline,
    )
    _HAS_PLOT_FIGURES = True
except ImportError:
    _HAS_PLOT_FIGURES = False


# ===========================================================================
# 0. Exact Vectorized 5-Class QWK (300x faster than sklearn inside bootstrap!)
# ===========================================================================
_W5 = ((np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2) / 16.0


def fast_qwk(y_true: np.ndarray, y_pred: np.ndarray, min_n: int = 5) -> float:
    n = len(y_true)
    if n < min_n:
        return np.nan
    yt = y_true.astype(np.int64)
    yp = y_pred.astype(np.int64)
    obs = np.bincount(yt * 5 + yp, minlength=25).reshape(5, 5).astype(np.float64)
    hy = obs.sum(axis=1)
    hp = obs.sum(axis=0)
    exp = np.outer(hy, hp) / float(n)
    den = float((_W5 * exp).sum())
    if den <= 1e-12:
        return np.nan
    return float(1.0 - float((_W5 * obs).sum()) / den)


# ===========================================================================
# 1. Preload Pair Tensors Once Into RAM (Eliminates 200x Disk/CLAHE Bottleneck!)
# ===========================================================================
def preload_split_ram(ds: EvalPairs, batch_size: int, tag: str) -> Tuple[DataLoader, Dict[str, np.ndarray]]:
    t0 = time.time()
    # Use 2 safe workers (or 0 if tiny) to read & CLAHE once
    nw = 0 if (os.name == "nt" or len(ds) <= 32) else 2
    raw_ld = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=nw)
    i1_l, i2_l, qi1_l, qi2_l, qo1_l, qo2_l, y_l = [], [], [], [], [], [], []
    done = 0
    for b_i1, b_i2, b_qi1, b_qi2, b_qo1, b_qo2, b_y in raw_ld:
        i1_l.append(b_i1)
        i2_l.append(b_i2)
        qi1_l.append(b_qi1)
        qi2_l.append(b_qi2)
        qo1_l.append(b_qo1)
        qo2_l.append(b_qo2)
        y_l.append(b_y)
        done += len(b_y)
        if done % 80 == 0 or done == len(ds):
            print(f"    Preloaded {tag}: {done}/{len(ds)} pairs ({time.time()-t0:.1f}s)", flush=True)

    ram_ds = TensorDataset(
        torch.cat(i1_l, dim=0),
        torch.cat(i2_l, dim=0),
        torch.cat(qi1_l, dim=0),
        torch.cat(qi2_l, dim=0),
        torch.cat(qo1_l, dim=0),
        torch.cat(qo2_l, dim=0),
        torch.cat(y_l, dim=0),
    )
    ram_loader = DataLoader(ram_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    return ram_loader, ds.meta()


@torch.no_grad()
def infer_quality_ram(q_model, loader: DataLoader, device: str) -> Dict[str, np.ndarray]:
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
        "q1_used": q1, "q2_used": q2,
        "u_opt1": u1, "u_opt2": u2,
        "u_opt": np.maximum(u1, u2),
        "u_opt_mean": 0.5 * (u1 + u2),
        "q_min": np.minimum(q1, q2),
        "q_gap_used": np.abs(q1 - q2),
    }


# ===========================================================================
# 2. Calibration, Temperature Scaling, Partial Correlation & dCor Utilities
# ===========================================================================
def compute_adaptive_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(float)
    edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -1e-8
    edges[-1] = 1.0 + 1e-8
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if m.any():
            ece += (m.sum() / n) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def compute_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def fit_temperature_on_val(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    log_p = np.log(np.clip(probs_val, 1e-7, 1.0))

    def obj(temp):
        scaled = log_p / max(temp, 1e-3)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        return compute_nll(y_val, exp_s / exp_s.sum(axis=1, keepdims=True))

    res = minimize_scalar(obj, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    log_p = np.log(np.clip(probs, 1e-7, 1.0)) / max(temp, 1e-3)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    exp_s = np.exp(log_p)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def apply_dirichlet_smoothing_eq14(probs: np.ndarray, q_mean: np.ndarray, num_classes: int = 5) -> np.ndarray:
    s_cal = np.clip(15.0 * (0.30 + 0.70 * q_mean), 4.0, 15.0)[:, None]
    return (probs * s_cal + 1.0) / (s_cal + float(num_classes))


def grade_controlled_partial_spearman(x: np.ndarray, z: np.ndarray, grades: np.ndarray) -> float:
    rx = rankdata(x).astype(float)
    rz = rankdata(z).astype(float)
    rx_res = np.zeros_like(rx)
    rz_res = np.zeros_like(rz)
    for g in np.unique(grades):
        m = grades == g
        if m.sum() > 0:
            rx_res[m] = rx[m] - rx[m].mean()
            rz_res[m] = rz[m] - rz[m].mean()
    denom = np.sqrt(np.sum(rx_res ** 2) * np.sum(rz_res ** 2))
    return 0.0 if denom < 1e-9 else float(np.sum(rx_res * rz_res) / denom)


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    a = squareform(pdist(x))
    b = squareform(pdist(y))
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = np.mean(A * B)
    dcov2_xx = np.mean(A * A)
    dcov2_yy = np.mean(B * B)
    if dcov2_xx <= 1e-12 or dcov2_yy <= 1e-12:
        return 0.0
    return float(np.sqrt(max(0.0, dcov2_xy) / np.sqrt(dcov2_xx * dcov2_yy)))


# ===========================================================================
# 3. Model Loaders & Fast Inference
# ===========================================================================
def load_fair_baseline(key: str, seed: int, device: str, backbone_name: str = "efficientnet_b4"):
    tag = {"efficientnet_b4": "", "convnext_tiny": "_cnxtiny", "swin_tiny": "_swintiny"}[backbone_name]
    if key in ("B1", "B2", "B3", "B4", "B5", "B7"):
        return load_baseline(key, seed, device, backbone_name=backbone_name)
    ckpt = os.path.join(cfg.CHECKPOINT_DIR, f"{key.lower()}{tag}_seed{seed}_best.pt")
    if not os.path.exists(ckpt):
        return None
    cls = {"B8": DualViewCORALPlus, "B9": DualViewCORN, "B10": DualViewWKappa}.get(key)
    if cls is None:
        return None
    m = cls(
        num_classes=cfg.NUM_CLASSES, pretrained=False, backbone_name=backbone_name,
        bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
        num_heads=getattr(cfg, "NUM_HEADS", 4),
    )
    return _load_ckpt(m, ckpt, device)


@torch.no_grad()
def infer_extended_dual(model, key: str, loader: DataLoader, q1_arr: np.ndarray, q2_arr: np.ndarray, device: str) -> Dict[str, np.ndarray]:
    probs_l, preds_l, u_l, exp_l, mc_std_l = [], [], [], [], []
    offset = 0
    grades_vec = np.arange(cfg.NUM_CLASSES, dtype=np.float32)
    for img1, img2, *_ in loader:
        bsz = img1.shape[0]
        q1 = torch.from_numpy(q1_arr[offset:offset+bsz]).unsqueeze(1).to(device)
        q2 = torch.from_numpy(q2_arr[offset:offset+bsz]).unsqueeze(1).to(device)
        offset += bsz
        with _amp(device):
            if key == "B5":
                # Fast exact MC-Dropout: backbone is in eval() (deterministic), only post-backbone dropout is stochastic!
                feat = model.backbone(img1.to(device))
                model.dropout.train()
                mc_probs = torch.stack([torch.softmax(model.classifier(model.dropout(feat)), dim=-1) for _ in range(model.num_samples)], dim=1)
                mean_p = mc_probs.mean(dim=1)
                mc_std = mc_probs.std(dim=1).mean(dim=-1)
                ent = -torch.sum(mean_p * torch.log(mean_p + 1e-8), dim=-1)
                out = {"probs": mean_p, "uncertainty": ent, "mc_std": mc_std}
            elif key in ("B1", "B2"):
                out = model(img1.to(device))
            else:
                out = model(img1.to(device), img2.to(device), q1, q2)

        p = out.get("probs_fused", out.get("probs")).float().cpu().numpy()
        p = np.nan_to_num(p, nan=1.0 / cfg.NUM_CLASSES)
        pr = out["pred"].cpu().numpy() if "pred" in out else p.argmax(axis=1)
        if "u_model" in out and isinstance(out["u_model"], torch.Tensor):
            u = out["u_model"].float().cpu().numpy()
        elif "uncertainty" in out and isinstance(out["uncertainty"], torch.Tensor):
            u = out["uncertainty"].float().cpu().numpy()
        else:
            u = entropy_norm(p)
        eg = out["expected_grade"].float().cpu().numpy() if "expected_grade" in out else (p @ grades_vec)
        probs_l.append(p)
        preds_l.append(pr)
        u_l.append(np.nan_to_num(u, nan=0.5))
        exp_l.append(eg)
        if "mc_std" in out:
            mc_std_l.append(out["mc_std"].float().cpu().numpy())
    res_d = {
        "probs": np.concatenate(probs_l),
        "pred": np.concatenate(preds_l),
        "u_model": np.concatenate(u_l),
        "expected_grade": np.concatenate(exp_l),
    }
    if mc_std_l:
        res_d["mc_std"] = np.concatenate(mc_std_l)
    return res_d


@torch.no_grad()
def infer_dvec_detailed(model, loader: DataLoader, q1_arr: np.ndarray, q2_arr: np.ndarray, device: str) -> Dict[str, np.ndarray]:
    acc = {
        k: [] for k in (
            "probs", "probs_raw", "pred",
            "u_clinical", "u_clinical_led", "u_clinical_thresh",
            "u_model", "u_vac", "u_margin", "expected_grade",
        )
    }
    offset = 0
    for img1, img2, *_ in loader:
        bsz = img1.shape[0]
        q1 = torch.from_numpy(q1_arr[offset:offset+bsz]).unsqueeze(1).to(device)
        q2 = torch.from_numpy(q2_arr[offset:offset+bsz]).unsqueeze(1).to(device)
        offset += bsz
        with _amp(device):
            out = model(img1.to(device), img2.to(device), q1, q2)
        p_cal = out["probs_fused"].float().cpu().numpy()
        p_raw = out["probs_raw"].float().cpu().numpy()
        s_fused = out["S_fused"].float().cpu().numpy().ravel()
        u_vac = float(cfg.NUM_CLASSES) / (s_fused + float(cfg.NUM_CLASSES))
        u_mar = 1.0 - np.max(p_raw, axis=1)

        acc["probs"].append(np.nan_to_num(p_cal, nan=0.2))
        acc["probs_raw"].append(np.nan_to_num(p_raw, nan=0.2))
        acc["pred"].append(out["pred"].cpu().numpy())
        acc["u_clinical"].append(np.nan_to_num(out["u_clinical"].float().cpu().numpy(), nan=0.5))
        acc["u_clinical_led"].append(np.nan_to_num(out["u_clinical_led"].float().cpu().numpy(), nan=0.5))
        acc["u_clinical_thresh"].append(np.nan_to_num(out["u_clinical_thresh"].float().cpu().numpy(), nan=0.5))
        acc["u_model"].append(np.nan_to_num(out["u_model"].float().cpu().numpy(), nan=0.5))
        acc["u_vac"].append(np.nan_to_num(u_vac, nan=0.5))
        acc["u_margin"].append(np.nan_to_num(u_mar, nan=0.5))
        acc["expected_grade"].append(out["expected_grade"].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}


@torch.no_grad()
def infer_riqa_cascade(b1_model, loader: DataLoader, u_opt1: np.ndarray, u_opt2: np.ndarray, tau_opt: float, device: str) -> Dict[str, np.ndarray]:
    p1_l, p2_l = [], []
    for img1, img2, *_ in loader:
        with _amp(device):
            p1_l.append(b1_model(img1.to(device))["probs"].float().cpu().numpy())
            p2_l.append(b1_model(img2.to(device))["probs"].float().cpu().numpy())
    p1 = np.concatenate(p1_l)
    p2 = np.concatenate(p2_l)
    ok1 = u_opt1 <= tau_opt
    ok2 = u_opt2 <= tau_opt

    probs = 0.5 * (p1 + p2)
    probs[ok1 & (~ok2)] = p1[ok1 & (~ok2)]
    probs[(~ok1) & ok2] = p2[(~ok1) & ok2]
    u = entropy_norm(probs)
    u = np.where((~ok1) & (~ok2), 1.0 + u, u)
    return {"probs": probs, "pred": probs.argmax(axis=1), "u_model": u}


def resolve_ablation_ckpt(variant: str, seed: int) -> Optional[str]:
    fname = f"dvec_ablation_{variant}_seed{seed}_best.pt"
    for p in (
        os.path.join(cfg.OUTPUT_DIR, "module_ablation", "checkpoints", fname),
        os.path.join(ROOT, "module_ablation", "checkpoints", fname),
        f"/data/thaimq/DiabeticRetinopathy/outputs/module_ablation/checkpoints/{fname}",
    ):
        if os.path.exists(p):
            return p
    return None


# ===========================================================================
# 4. Multi-Corruption Pixel Interventions (Preloads Clean PIL Images Once!)
# ===========================================================================
def apply_optical_corruption(img: Image.Image, kind: str, level: float) -> Image.Image:
    if level <= 0:
        return img
    if kind == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(level)))

    arr = np.asarray(img, dtype=np.float32)
    if kind == "motion_blur":
        k = max(3, int(round(level)))
        if k % 2 == 0:
            k += 1
        acc = np.zeros_like(arr)
        angle = np.deg2rad(25.0)
        half = k // 2
        cnt = 0
        for s in range(-half, half + 1):
            dx = int(round(s * np.cos(angle)))
            dy = int(round(s * np.sin(angle)))
            acc += np.roll(np.roll(arr, dy, axis=0), dx, axis=1)
            cnt += 1
        return Image.fromarray(np.clip(acc / max(1, cnt), 0, 255).astype(np.uint8))

    if kind == "darkening":
        gamma = float(level)
        norm = np.clip(arr / 255.0, 0.0, 1.0)
        dark = (norm ** gamma) * max(0.25, 1.0 - 0.14 * (gamma - 1.0))
        return Image.fromarray(np.clip(dark * 255.0, 0, 255).astype(np.uint8))

    if kind == "glare_halo":
        alpha = float(level)
        yy, xx = np.mgrid[0:448, 0:448]
        dist2 = ((xx - 320.0) ** 2 + (yy - 140.0) ** 2) / (155.0 ** 2)
        veil = np.exp(-dist2)[..., None] * np.array([255.0, 245.0, 225.0], dtype=np.float32)
        mixed = arr * (1.0 - 0.55 * alpha) + veil * (1.35 * alpha)
        return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))

    if kind == "jpeg":
        qual = max(3, int(round(level)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=qual)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return img


# ===========================================================================
# 5. Triage Helpers & LaTeX Exporter
# ===========================================================================
def select_safety_tau(u_cal: np.ndarray, y_cal: np.ndarray, pred_cal: np.ndarray, eps: float, min_auto: int = 10) -> float:
    missed = (y_cal >= 2) & (pred_cal < 2)
    cands = np.unique(np.quantile(u_cal, np.linspace(0.05, 1.0, 96)))
    best_tau = -np.inf
    for tau in cands:
        m = u_cal <= tau
        if int(m.sum()) >= min_auto and (missed[m].sum() / m.sum()) <= eps:
            best_tau = float(tau)
    return best_tau


def select_youden_tau(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float(np.median(scores))
    fpr, tpr, thr = roc_curve(labels, scores)
    return float(thr[int(np.argmax(tpr - fpr))])


def eval_triage_subset(mask: np.ndarray, y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    n_tot = len(y)
    n_auto = int(mask.sum())
    if n_auto == 0:
        return dict(cov=0.0, n_auto=0, n_miss=0, miss=0.0, acc=np.nan, qwk=np.nan, sens=np.nan, spec=np.nan)
    ya, pa = y[mask], pred[mask]
    n_miss = int(((ya >= 2) & (pa < 2)).sum())
    ref_pos = ya >= 2
    ref_neg = ya < 2
    sens = float((pa[ref_pos] >= 2).mean()) if ref_pos.any() else np.nan
    spec = float((pa[ref_neg] < 2).mean()) if ref_neg.any() else np.nan
    return dict(
        cov=float(n_auto / n_tot),
        n_auto=n_auto,
        n_miss=n_miss,
        miss=float(n_miss / n_auto),
        acc=float((ya == pa).mean()),
        qwk=fast_qwk(ya, pa),
        sens=sens,
        spec=spec,
    )


def iso_test_miss_coverage(u_te: np.ndarray, y_te: np.ndarray, pred_te: np.ndarray, target_miss: float) -> float:
    missed = (y_te >= 2) & (pred_te < 2)
    order = np.argsort(u_te, kind="mergesort")
    cum_miss = np.cumsum(missed[order])
    counts = np.arange(1, len(u_te) + 1)
    rates = cum_miss / counts
    valid = np.where((counts >= 10) & (rates <= target_miss))[0]
    return 0.0 if len(valid) == 0 else float(counts[valid[-1]] / len(u_te))


def write_latex_table(df: pd.DataFrame, out_path: str, caption: str, label: str, wide: bool = True):
    def esc(s: str) -> str:
        t = str(s)
        t = t.replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$")
        t = t.replace("≤", r"$\le$").replace("≥", r"$\ge$").replace("×", r"$\times$")
        t = t.replace("Δ", r"$\Delta$").replace("q̂", r"$\hat{q}$").replace("ρ", r"$\rho$")
        return t

    cols = [esc(c) for c in df.columns]
    align = "l" + "c" * (len(cols) - 1)
    env = "table*" if wide else "table"
    lines = [
        f"\\begin{{{env}}}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%" if wide else "\\small",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{c}}}" for c in cols) + r" \\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        cells = [esc(v) for v in row.values]
        if any(k in str(row.values[0]) for k in ("DVEC-Net+ (Ours", "Ours Two-Stage", "full")):
            cells[0] = f"\\textbf{{{cells[0]}}}"
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%" if wide else "\\end{tabular}",
        "}" if wide else "",
        f"\\end{{{env}}}",
    ])
    txt = "\n".join(l for l in lines if l != "") + "\n"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(txt)
    root_copy = os.path.join(ROOT, os.path.basename(out_path))
    if os.path.abspath(root_copy) != os.path.abspath(out_path):
        with open(root_copy, "w", encoding="utf-8") as f:
            f.write(txt)


# ===========================================================================
# Main End-to-End Evaluation Orchestrator
# ===========================================================================
def main():
    t_start_all = time.time()
    ap = argparse.ArgumentParser(description="Fast Preloaded-RAM Unified DVEC-Net+ Benchmark Evaluation")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--device", default=cfg.DEVICE)
    ap.add_argument("--output_dir", default=cfg.OUTPUT_DIR)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_pairs", type=int, default=None, help="Smoke-test cap only")
    ap.add_argument("--skip_cross_dataset", action="store_true")
    ap.add_argument("--fast_refresh", action="store_true", help="Fast ~60-90s refresh of main figures, 5-seed interventions, and Supplement tables (skips unchanged Step 2 & Step 3)")
    ap.add_argument("--quick_audit", action="store_true", help="Ultra-fast ~25s GPU audit of Kendall tau before/after TS, B1 vs B5 MC-Dropout diagnostics, and error breakdown")
    args = ap.parse_args()

    out_dir = args.output_dir
    fig_dir = os.path.join(out_dir, "figures")
    tex_dir = os.path.join(out_dir, "latex_tables")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)

    tf = default_eval_transform()
    val_ds = EvalPairs(split="validation", transform=tf, max_pairs=args.max_pairs)
    test_ds = EvalPairs(split="test", transform=tf, max_pairs=args.max_pairs)

    print("=" * 78)
    print(f"  UNIFIED BENCHMARK EVALUATION | Val={len(val_ds)} pairs | Official Test={len(test_ds)} pairs")
    print("=" * 78, flush=True)

    print("\n[0/6] Preloading Val & Official Test CLAHE Tensors into RAM ONCE...", flush=True)
    val_loader, val_meta = preload_split_ram(val_ds, args.batch_size, "Validation")
    test_loader, test_meta = preload_split_ram(test_ds, args.batch_size, "Official Test")
    y_val, pat_val = val_meta["y"], val_meta["patient"]
    y_test, pat_test = test_meta["y"], test_meta["patient"]

    q_reg = load_quality_regressor(args.device)
    q_val = infer_quality_ram(q_reg, val_loader, args.device)
    q_test = infer_quality_ram(q_reg, test_loader, args.device)
    tau_opt_global = select_youden_tau(q_val["u_opt"], val_meta["bad_any"])

    # -----------------------------------------------------------------------
    # STEP 1: Main Benchmark, Fair Baselines, RIQA Cascade & Temperature Scaling
    # -----------------------------------------------------------------------
    print("\n[1/6] Evaluating Main Benchmark, Fair Baselines, RIQA Cascade & Temperature Scaling...", flush=True)
    baseline_specs = [
        ("B1", "B1: CNN+Softmax"),
        ("B2", "B2: Single-view EDL"),
        ("B3", "B3: Dual-view Avg Fusion"),
        ("B4", "B4: Dual-view DS"),
        ("B5", "B5: MC-Dropout x20"),
        ("B7", "B7: Dual-view CORAL (BCE)"),
        ("B8", "B8: Dual-view CORAL+ (Fair)"),
        ("B9", "B9: Dual-view CORN (Fair)"),
        ("B10", "B10a: Dual-view WKappa"),
    ]

    val_runs: Dict[str, Dict[int, Dict]] = {}
    test_runs: Dict[str, Dict[int, Dict]] = {}

    for key, label in baseline_specs:
        t_m = time.time()
        found_s = 0
        for s in args.seeds:
            m = load_fair_baseline(key, s, args.device)
            if m is None:
                continue
            found_s += 1
            vo = infer_extended_dual(m, key, val_loader, q_val["q1_used"], q_val["q2_used"], args.device)
            to = infer_extended_dual(m, key, test_loader, q_test["q1_used"], q_test["q2_used"], args.device)
            temp_star = fit_temperature_on_val(vo["probs"], y_val)
            vo["probs_ts"] = apply_temperature(vo["probs"], temp_star)
            to["probs_ts"] = apply_temperature(to["probs"], temp_star)
            to["temp_star"] = temp_star
            val_runs.setdefault(label, {})[s] = vo
            test_runs.setdefault(label, {})[s] = to

            if key == "B1":
                riqa_lbl = "RIQA Pre-Filter -> CNN Cascade"
                rv = infer_riqa_cascade(m, val_loader, q_val["u_opt1"], q_val["u_opt2"], tau_opt_global, args.device)
                rt = infer_riqa_cascade(m, test_loader, q_test["u_opt1"], q_test["u_opt2"], tau_opt_global, args.device)
                t_riqa = fit_temperature_on_val(rv["probs"], y_val)
                rv["probs_ts"] = apply_temperature(rv["probs"], t_riqa)
                rt["probs_ts"] = apply_temperature(rt["probs"], t_riqa)
                rt["temp_star"] = t_riqa
                val_runs.setdefault(riqa_lbl, {})[s] = rv
                test_runs.setdefault(riqa_lbl, {})[s] = rt

            if key == "B10":
                opt_lbl = "B10b: Dual-view Reg + OptThresh"
                thr_opt = optimize_continuous_thresholds(vo["expected_grade"], y_val)
                val_runs.setdefault(opt_lbl, {})[s] = dict(vo, pred=apply_continuous_thresholds(vo["expected_grade"], thr_opt))
                test_runs.setdefault(opt_lbl, {})[s] = dict(to, pred=apply_continuous_thresholds(to["expected_grade"], thr_opt))
            del m
        if found_s > 0:
            mean_q = np.mean([fast_qwk(y_test, test_runs[label][s]["pred"]) for s in test_runs[label]])
            print(f"    -> {label} ({found_s} seeds): Test QWK={mean_q:.4f} ({time.time()-t_m:.1f}s)", flush=True)

    if "B2: Single-view EDL" in test_runs and len(test_runs["B2: Single-view EDL"]) >= 2:
        b2_seeds = sorted(test_runs["B2: Single-view EDL"].keys())
        rng_ens = np.random.RandomState(42)
        for idx_b, s in enumerate(b2_seeds):
            picks = rng_ens.choice(b2_seeds, size=len(b2_seeds), replace=True) if idx_b > 0 else b2_seeds
            vp = np.mean([val_runs["B2: Single-view EDL"][ps]["probs"] for ps in picks], axis=0)
            tp = np.mean([test_runs["B2: Single-view EDL"][ps]["probs"] for ps in picks], axis=0)
            t_ens = fit_temperature_on_val(vp, y_val)
            val_runs.setdefault("B6: Deep Ensemble x5 (boot.)", {})[s] = {
                "probs": vp, "probs_ts": apply_temperature(vp, t_ens), "pred": vp.argmax(axis=1), "u_model": entropy_norm(vp),
            }
            test_runs.setdefault("B6: Deep Ensemble x5 (boot.)", {})[s] = {
                "probs": tp, "probs_ts": apply_temperature(tp, t_ens), "pred": tp.argmax(axis=1), "u_model": entropy_norm(tp), "temp_star": t_ens,
            }

    ours_lbl = "DVEC-Net+ (Ours, learned q̂)"
    oracle_lbl = "DVEC-Net+ (oracle q, ref.)"
    t_m = time.time()
    for s in args.seeds:
        dm = load_dvec(s, args.device)
        if dm is None:
            continue
        vo = infer_dvec_detailed(dm, val_loader, q_val["q1_used"], q_val["q2_used"], args.device)
        to = infer_dvec_detailed(dm, test_loader, q_test["q1_used"], q_test["q2_used"], args.device)
        t_ours = fit_temperature_on_val(vo["probs_raw"], y_val)
        vo["probs_ts"] = apply_temperature(vo["probs_raw"], t_ours)
        to["probs_ts"] = apply_temperature(to["probs_raw"], t_ours)
        to["temp_star"] = t_ours
        val_runs.setdefault(ours_lbl, {})[s] = vo
        test_runs.setdefault(ours_lbl, {})[s] = to

        to_ora = infer_dvec_detailed(dm, test_loader, test_meta["q1_oracle"], test_meta["q2_oracle"], args.device)
        to_ora["probs_ts"] = apply_temperature(to_ora["probs_raw"], t_ours)
        to_ora["temp_star"] = t_ours
        test_runs.setdefault(oracle_lbl, {})[s] = to_ora
        del dm
    if ours_lbl in test_runs:
        mean_q = np.mean([fast_qwk(y_test, test_runs[ours_lbl][s]["pred"]) for s in test_runs[ours_lbl]])
        print(f"    -> {ours_lbl}: Test QWK={mean_q:.4f} ({time.time()-t_m:.1f}s)", flush=True)

    # Fast vectorized bootstrap p-values + CIs
    ours_seed_preds = {s: test_runs[ours_lbl][s]["pred"] for s in test_runs.get(ours_lbl, {})}
    raw_pvals, comp_names = [], []
    for name in test_runs:
        if name in (ours_lbl, oracle_lbl):
            continue
        common_s = sorted(set(ours_seed_preds.keys()) & set(test_runs[name].keys()))
        if not common_s:
            continue
        def fn_diff(sel, _nm=name, _cs=common_s):
            return float(np.mean([
                fast_qwk(y_test[sel], ours_seed_preds[s][sel]) - fast_qwk(y_test[sel], test_runs[_nm][s]["pred"][sel])
                for s in _cs
            ]))
        raw_pvals.append(paired_cluster_bootstrap_pvalue(pat_test, fn_diff, n_boot=2000, seed=42))
        comp_names.append(name)
    adj_pvals = dict(zip(comp_names, holm_bonferroni(raw_pvals))) if raw_pvals else {}

    t1_rows = []
    for name, sdict in test_runs.items():
        s_list = sorted(sdict.keys())
        qwks = [compute_qwk(y_test, sdict[s]["pred"]) for s in s_list]
        accs = [compute_accuracy(y_test, sdict[s]["pred"]) for s in s_list]
        aucs = [compute_auc(y_test, sdict[s]["probs"], cfg.NUM_CLASSES) for s in s_list]
        eces = [compute_adaptive_ece(y_test, sdict[s]["probs"], n_bins=10) for s in s_list]
        eces_ts = [compute_adaptive_ece(y_test, sdict[s]["probs_ts"], n_bins=10) for s in s_list]
        nlls = [compute_nll(y_test, sdict[s]["probs"]) for s in s_list]
        briers = [compute_brier(y_test, sdict[s]["probs"]) for s in s_list]
        rcs = []
        for s in s_list:
            err = (sdict[s]["pred"] != y_test).astype(int)
            rcs.append(roc_auc_score(err, sdict[s]["u_model"]) if err.min() != err.max() else 0.5)

        _, ci_lo, ci_hi = patient_bootstrap_ci(
            pat_test,
            lambda sel, _sd=sdict, _sl=s_list: float(np.mean([fast_qwk(y_test[sel], _sd[s]["pred"][sel]) for s in _sl])),
            n_boot=1000, seed=42,
        )
        pv = "-" if name in (ours_lbl, oracle_lbl) else (f"{adj_pvals[name]:.4f}" if adj_pvals.get(name, 1.0) >= 0.0001 else "<0.0001")
        is_reg_opt = name.startswith("B10b:")
        t1_rows.append({
            "Method": name,
            "QWK": f"{np.mean(qwks):.4f} ± {np.std(qwks):.4f}",
            "QWK [95% CI]": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            "Accuracy": f"{np.mean(accs):.4f} ± {np.std(accs):.4f}",
            "AUROC": "N/A" if is_reg_opt else f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}",
            "Adap-ECE": "N/A" if is_reg_opt else f"{np.mean(eces):.4f} ± {np.std(eces):.4f}",
            "TS-ECE": "N/A" if is_reg_opt else f"{np.mean(eces_ts):.4f} ± {np.std(eces_ts):.4f}",
            "Brier": "N/A" if is_reg_opt else f"{np.mean(briers):.4f} ± {np.std(briers):.4f}",
            "NLL": "N/A" if is_reg_opt else f"{np.mean(nlls):.4f} ± {np.std(nlls):.4f}",
            "RC-AUROC": "N/A" if is_reg_opt else f"{np.mean(rcs):.4f} ± {np.std(rcs):.4f}",
            "p-val (Holm)": pv,
        })
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(os.path.join(out_dir, "Table1_Ablation.csv"), index=False)
    with open(os.path.join(out_dir, "Table1_Ablation.md"), "w", encoding="utf-8") as f:
        f.write(md_table(df_t1, "Table 1: Official Test Set Main Benchmark & Calibration"))
    write_latex_table(
        df_t1, os.path.join(tex_dir, "Table1_MainBenchmark.tex"),
        "Main Diagnostic and Probability Calibration Performance on the Official DeepDRiD Held-Out Test Set (200 pairs, 100 patients; 5 seeds, Mean $\\pm$ SD). Adap-ECE denotes 10-bin equal-mass ECE; TS-ECE denotes post-hoc validation temperature-scaled ECE.",
        "tab:main_benchmark", wide=True,
    )

    # Export Supplement Table S1: Per-Seed Validation NLL Optimal Temperature T* + Kendall tau
    ts_rows = []
    audit_lines = [
        "==============================================================================",
        "  DIAGNOSTIC AUDIT DETAILS (Kendall tau, MC-Dropout B5 vs B1, Error Split)",
        "==============================================================================",
        "\n[A] Per-Seed Temperature T*, Entropy Kendall's tau (Before vs. After TS), and @<=1% Triage Swaps:",
    ]
    for name, sdict in test_runs.items():
        if name.startswith("B10b:") or name == oracle_lbl:
            continue
        t_vals = [sdict[s].get("temp_star", np.nan) for s in args.seeds if s in sdict]
        if not t_vals or all(np.isnan(t_vals)):
            continue
        row_ts = {"Method": name}
        kt_val_l, kt_te_l, sw_val_l, sw_te_l = [], [], [], []
        for s in args.seeds:
            if s in sdict and "temp_star" in sdict[s]:
                row_ts[f"Seed {s}"] = f"{sdict[s]['temp_star']:.4f}"
                vo_s = val_runs[name][s]
                to_s = sdict[s]
                p_v_base = vo_s["probs_raw"] if name == ours_lbl else vo_s["probs"]
                p_t_base = to_s["probs_raw"] if name == ours_lbl else to_s["probs"]
                u_v_raw = entropy_norm(p_v_base) if name == ours_lbl else vo_s["u_model"]
                u_t_raw = entropy_norm(p_t_base) if name == ours_lbl else to_s["u_model"]
                u_v_ts = entropy_norm(vo_s["probs_ts"])
                u_t_ts = entropy_norm(to_s["probs_ts"])
                kv = float(kendalltau(u_v_raw, u_v_ts)[0])
                kt = float(kendalltau(u_t_raw, u_t_ts)[0])
                tau_r = select_safety_tau(u_v_raw, y_val, vo_s["pred"], 0.01)
                tau_s = select_safety_tau(u_v_ts, y_val, vo_s["pred"], 0.01)
                sw_v = int(((u_v_raw <= tau_r) != (u_v_ts <= tau_s)).sum())
                sw_t = int(((u_t_raw <= tau_r) != (u_t_ts <= tau_s)).sum())
                kt_val_l.append(kv)
                kt_te_l.append(kt)
                sw_val_l.append(sw_v)
                sw_te_l.append(sw_t)
                audit_lines.append(
                    f"  {name} | s{s}: T*={to_s['temp_star']:.4f} | Val_tau={kv:.5f} | Test_tau={kt:.5f} | Swapped_Val={sw_v}/200 | Swapped_Test={sw_t}/200"
                )
            else:
                row_ts[f"Seed {s}"] = "-"
        row_ts["Mean ± SD"] = f"{np.nanmean(t_vals):.4f} ± {np.nanstd(t_vals):.4f}"
        row_ts["Test Kendall τ"] = f"{np.mean(kt_te_l):.4f} ± {np.std(kt_te_l):.4f}" if kt_te_l else "-"
        row_ts["Swapped @≤1%"] = f"{np.mean(sw_te_l):.1f} ({min(sw_te_l)}-{max(sw_te_l)})" if sw_te_l else "-"
        audit_lines.append(
            f"  ==> {name}: T*={np.nanmean(t_vals):.4f}±{np.nanstd(t_vals):.4f} | Val_tau={np.mean(kt_val_l):.4f}±{np.std(kt_val_l):.4f} | Test_tau={np.mean(kt_te_l):.4f}±{np.std(kt_te_l):.4f} | Swapped_Test={sw_te_l}"
        )
        ts_rows.append(row_ts)

    if ts_rows:
        df_ts = pd.DataFrame(ts_rows)
        df_ts.to_csv(os.path.join(out_dir, "TableS1_TemperatureScaling.csv"), index=False)
        write_latex_table(
            df_ts, os.path.join(tex_dir, "TableS1_TemperatureScaling.tex"),
            "Per-seed optimal temperature parameters $T^*$ fitted on the held-out Validation cohort ($N=200$ pairs) via NLL minimization, with Official Test entropy rank correlation (Kendall's $\\tau$ before vs.\\ after scaling) and Stage-1 triage pairs swapped at $\\epsilon \\le 1\\%$.",
            "tab:supp_temps", wide=True,
        )

    # [B] B1 vs B5 (MC-Dropout x20) Stochasticity Audit
    audit_lines.append("\n[B] B1 (Deterministic Softmax) vs. B5 (MC-Dropout x20, p=0.3 before Linear Head) on Official Test:")
    if "B1: CNN+Softmax" in test_runs and "B5: MC-Dropout x20" in test_runs:
        l1_l, max_l, std_l, p_chg_l, kt_u_l = [], [], [], [], []
        for s in args.seeds:
            if s in test_runs["B1: CNN+Softmax"] and s in test_runs["B5: MC-Dropout x20"]:
                b1s = test_runs["B1: CNN+Softmax"][s]
                b5s = test_runs["B5: MC-Dropout x20"][s]
                dp = np.abs(b5s["probs"] - b1s["probs"])
                l1_m = float(dp.mean())
                mx_m = float(dp.max())
                mc_sd = float(b5s.get("mc_std", np.zeros(1)).mean())
                pchg = int((b5s["pred"] != b1s["pred"]).sum())
                ku = float(kendalltau(b1s["u_model"], b5s["u_model"])[0])
                l1_l.append(l1_m); max_l.append(mx_m); std_l.append(mc_sd); p_chg_l.append(pchg); kt_u_l.append(ku)
                audit_lines.append(
                    f"  Seed {s}: mean|p_B5-p_B1|={l1_m:.5f}, max|p_B5-p_B1|={mx_m:.5f}, mean_MC_pass_std={mc_sd:.5f}, pred_changed={pchg}/200, Kendall_tau(u_B1,u_B5)={ku:.5f}"
                )
        if l1_l:
            audit_lines.append(
                f"  ==> 5-Seed Summary: mean|p_B5-p_B1|={np.mean(l1_l):.5f}±{np.std(l1_l):.5f}, max|p_B5-p_B1|={np.mean(max_l):.4f}, mean_MC_pass_std={np.mean(std_l):.4f}±{np.std(std_l):.4f}, pred_changed={np.mean(p_chg_l):.1f}/200 ({p_chg_l}), Kendall_tau(u)={np.mean(kt_u_l):.4f}"
            )

    # [C] Error & Ordinal Jump Breakdown (Explaining Figure 2 Unweighted 0-1 Error vs QWK & Referable Risk)
    audit_lines.append("\n[C] Official Test Error Decomposition (Seed 42 [Figure 2] and 5-Seed Mean ± SD):")
    for m_nm in [
        "B1: CNN+Softmax", "RIQA Pre-Filter -> CNN Cascade", "B7: Dual-view CORAL (BCE)",
        "B8: Dual-view CORAL+ (Fair)", "B9: Dual-view CORN (Fair)", "B10a: Dual-view WKappa", ours_lbl
    ]:
        if m_nm not in test_runs:
            continue
        tot_e, adj_e, big_e, g01_e, fn_ref_e, fp_ref_e = [], [], [], [], [], []
        for s in sorted(test_runs[m_nm].keys()):
            pr = test_runs[m_nm][s]["pred"]
            d = np.abs(pr - y_test)
            tot_e.append(float((d >= 1).mean() * 100))
            adj_e.append(float((d == 1).mean() * 100))
            big_e.append(float((d >= 2).mean() * 100))
            g01_e.append(float((((y_test == 0) & (pr == 1)) | ((y_test == 1) & (pr == 0))).mean() * 100))
            fn_ref_e.append(float(((y_test >= 2) & (pr < 2)).mean() * 100))
            fp_ref_e.append(float(((y_test < 2) & (pr >= 2)).mean() * 100))
            if s == args.seeds[0]:
                s42_str = (
                    f"Seed42: TotErr={tot_e[-1]:.1f}%, |d|=1:{adj_e[-1]:.1f}%, |d|>=2:{big_e[-1]:.1f}%, "
                    f"G0<->1:{g01_e[-1]:.1f}%, MissedRef(FN):{fn_ref_e[-1]:.1f}%, FalseRef(FP):{fp_ref_e[-1]:.1f}%"
                )
        audit_lines.append(
            f"  {m_nm}:\n    {s42_str}\n"
            f"    5-Seed: TotErr={np.mean(tot_e):.2f}±{np.std(tot_e):.2f}%, |d|=1:{np.mean(adj_e):.2f}±{np.std(adj_e):.2f}%, "
            f"|d|>=2:{np.mean(big_e):.2f}±{np.std(big_e):.2f}%, G0<->1:{np.mean(g01_e):.2f}±{np.std(g01_e):.2f}%, "
            f"MissedRef(FN):{np.mean(fn_ref_e):.2f}±{np.std(fn_ref_e):.2f}%, FalseRef(FP):{np.mean(fp_ref_e):.2f}±{np.std(fp_ref_e):.2f}%"
        )

    audit_txt = "\n".join(audit_lines) + "\n"
    for apath in (os.path.join(out_dir, "Audit_Diagnostics.txt"), os.path.join(tex_dir, "Audit_Diagnostics.txt")):
        with open(apath, "w", encoding="utf-8") as f:
            f.write(audit_txt)

    if args.quick_audit:
        print("\n" + audit_txt, flush=True)
        print(f"  QUICK AUDIT COMPLETED IN {time.time()-t_start_all:.1f}s! Saved to {tex_dir}/Audit_Diagnostics.txt & TableS1_TemperatureScaling.tex", flush=True)
        return

    s0 = args.seeds[0]
    fig_methods = {}
    for disp_nm, src_nm in [
        ("CNN+Softmax", "B1: CNN+Softmax"),
        ("RIQA->CNN", "RIQA Pre-Filter -> CNN Cascade"),
        ("Single EDL", "B2: Single-view EDL"),
        ("Dual DS", "B4: Dual-view DS"),
        ("Deep Ensemble", "B6: Deep Ensemble x5 (boot.)"),
        ("Dual CORAL", "B7: Dual-view CORAL (BCE)"),
        ("Dual CORN", "B9: Dual-view CORN (Fair)"),
        ("Dual WKappa", "B10a: Dual-view WKappa"),
        ("DVEC-Net+", ours_lbl),
    ]:
        if src_nm in test_runs and s0 in test_runs[src_nm]:
            d = test_runs[src_nm][s0]
            rc = compute_risk_coverage_curve(y_test, d["pred"], d["u_model"])
            fig_methods[disp_nm] = {
                "y_true": y_test.tolist(), "y_pred": d["pred"].tolist(),
                "y_probs": (d["probs_raw"] if src_nm == ours_lbl else d["probs"]).tolist(),
                "u_model": d["u_model"].tolist(),
                "coverages": rc["coverages"], "risks": rc["risks"],
            }
    if fig_methods and _HAS_PLOT_FIGURES:
        plot_risk_coverage(fig_methods, fig_dir)
        plot_reliability_diagrams({k: {"y_true": np.array(v["y_true"]), "y_probs": np.array(v["y_probs"])} for k, v in fig_methods.items()}, fig_dir, n_bins=10)

    # -----------------------------------------------------------------------
    # STEP 2: Fair Backbone Generalization (Uses Preloaded RAM Test Tensors!)
    # -----------------------------------------------------------------------
    if not args.fast_refresh:
        print("\n[2/6] Evaluating Fair Multi-Backbone Generalization (Single-View & Dual-View)...", flush=True)
        bb_rows = []
        for bb_key, bb_title in [("efficientnet_b4", "EfficientNet-B4"), ("convnext_tiny", "ConvNeXt-Tiny"), ("swin_tiny", "Swin-Tiny")]:
            for key, m_title, is_dvec in [
                ("B1", "CNN+Softmax (Single-View)", False),
                ("B2", "Single-view EDL", False),
                ("B3", "Dual-view Avg Fusion", False),
                ("B8", "Dual-view CORAL+ (Fair)", False),
                ("OURS", "DVEC-Net+ (Ours)", True),
            ]:
                qwks, accs, eces, briers = [], [], [], []
                for s in args.seeds:
                    m = load_dvec(s, args.device, backbone_name=bb_key) if is_dvec else load_fair_baseline(key, s, args.device, backbone_name=bb_key)
                    if m is None:
                        continue
                    to = infer_dvec_detailed(m, test_loader, q_test["q1_used"], q_test["q2_used"], args.device) if is_dvec else infer_extended_dual(m, key, test_loader, q_test["q1_used"], q_test["q2_used"], args.device)
                    qwks.append(compute_qwk(y_test, to["pred"]))
                    accs.append(compute_accuracy(y_test, to["pred"]))
                    eces.append(compute_adaptive_ece(y_test, to["probs"], n_bins=10))
                    briers.append(compute_brier(y_test, to["probs"]))
                    del m
                if qwks:
                    print(f"    -> {bb_title} | {m_title}: QWK={np.mean(qwks):.4f}", flush=True)
                    bb_rows.append({
                        "Backbone": bb_title,
                        "Method": m_title,
                        "Test QWK": f"{np.mean(qwks):.4f} ± {np.std(qwks):.4f}",
                        "Test Accuracy": f"{np.mean(accs):.4f} ± {np.std(accs):.4f}",
                        "Test Adap-ECE": f"{np.mean(eces):.4f} ± {np.std(eces):.4f}",
                        "Test Brier": f"{np.mean(briers):.4f} ± {np.std(briers):.4f}",
                    })
        df_bb = pd.DataFrame(bb_rows)
        os.makedirs(os.path.join(out_dir, "backbone_ablation"), exist_ok=True)
        df_bb.to_csv(os.path.join(out_dir, "backbone_ablation", "TableB_BackboneEval.csv"), index=False)
        write_latex_table(
            df_bb, os.path.join(tex_dir, "TableB_BackboneGeneralization.tex"),
            "Architectural Generalization across Vision Backbones on the Official DeepDRiD Held-Out Test Set comparing both Single-View and Dual-View Paradigms (5 seeds, pixel-predicted $\\hat{q}$).",
            "tab:backbone_eval", wide=False,
        )

    # -----------------------------------------------------------------------
    # STEP 3: Single-Pass Multi-Model External Cross-Dataset Zero-Shot (12x-50x Faster!)
    # -----------------------------------------------------------------------
    if (not args.skip_cross_dataset) and (not args.fast_refresh):
        print("\n[3/6] Evaluating External Cross-Dataset Zero-Shot (Single-Pass Multi-Model Streaming)...", flush=True)
        from data.dataset_aptos import APTOSDataset
        from data.dataset_idrid import IDRiDDataset
        from data.dataset_ddr import DDRDataset

        ext_sets = []
        if os.path.exists(cfg.APTOS_CSV):
            ds_a = APTOSDataset(cfg.APTOS_CSV, cfg.APTOS_IMG_DIR, transform=tf)
            if args.max_pairs:
                ds_a.df = ds_a.df.iloc[:args.max_pairs]
            ext_sets.append(("APTOS 2019", ds_a))
        if os.path.exists(cfg.IDRID_DIR):
            ds_i = IDRiDDataset(idrid_dir=cfg.IDRID_DIR, split="all", transform=tf)
            if args.max_pairs:
                ds_i.samples = ds_i.samples[:args.max_pairs]
            ext_sets.append(("IDRiD", ds_i))
        if os.path.exists(cfg.DDR_DIR):
            ds_d = DDRDataset(ddr_dir=cfg.DDR_DIR, split="test", transform=tf, filter_ungradable=True)
            if len(ds_d) == 0:
                ds_d = DDRDataset(ddr_dir=cfg.DDR_DIR, split="all", transform=tf, filter_ungradable=True)
            if args.max_pairs:
                ds_d.samples = ds_d.samples[:args.max_pairs]
            if len(ds_d) > 0:
                ext_sets.append(("DDR", ds_d))

        if ext_sets:
            # Load all available EfficientNet-B4 checkpoints ONCE in a compact list (~1.8GB FP16/FP32 on GPU or chunked!)
            model_specs = [
                ("B1", "B1: CNN+Softmax", False),
                ("B2", "B2: Single-view EDL", False),
                ("B3", "B3: Dual-view Avg Fusion", False),
                ("B4", "B4: Dual-view DS", False),
                ("B5", "B5: MC-Dropout x20", False),
                ("B7", "B7: Dual-view CORAL (BCE)", False),
                ("B8", "B8: Dual-view CORAL+ (Fair)", False),
                ("B9", "B9: Dual-view CORN (Fair)", False),
                ("B10", "B10: Dual-view WKappa", False),
                ("OURS", "DVEC-Net+ (Ours)", True),
            ]
            # Build flat list of (key, m_label, seed, is_dvec)
            flat_jobs = []
            for key, m_label, is_dvec in model_specs:
                for s in args.seeds:
                    m_test = load_dvec(s, "cpu") if is_dvec else load_fair_baseline(key, s, "cpu")
                    if m_test is not None:
                        flat_jobs.append((key, m_label, s, is_dvec, m_test))

            ext_scores: Dict[str, Dict[str, str]] = {}
            nw_ext = 0 if os.name == "nt" else 2

            for ds_name, ds_obj in ext_sets:
                t_ds = time.time()
                print(f"    Streaming {ds_name} (N={len(ds_obj)} images) ONCE across {len(flat_jobs)} checkpoints...", flush=True)
                ld_ext = DataLoader(ds_obj, batch_size=32, shuffle=False, num_workers=nw_ext)
                # Move active models to GPU in chunks of 15 (~1.1 GB VRAM) — or if <=50 and >=8GB VRAM, chunk=25!
                chunk_sz = 20
                job_preds: Dict[Tuple[str, int], List[np.ndarray]] = {}
                b2_probs_store: Dict[int, List[np.ndarray]] = {}
                y_ext_list = []

                # Stream dataset in chunks? Even better: move models onto GPU per batch or keep 25 models on GPU (2 passes total!)
                for c_start in range(0, len(flat_jobs), chunk_sz):
                    chunk = flat_jobs[c_start:c_start + chunk_sz]
                    gpu_chunk = [(k, lbl, s, is_d, m.to(args.device).eval()) for k, lbl, s, is_d, m in chunk]
                    for b_idx, (imgs, yb) in enumerate(ld_ext):
                        if c_start == 0:
                            y_ext_list.append(yb.numpy())
                        imgs_d = imgs.to(args.device, non_blocking=True)
                        q_neu = torch.full((imgs.shape[0], 1), 0.75, device=args.device)
                        with torch.no_grad(), _amp(args.device):
                            for k, lbl, s, is_d, gm in gpu_chunk:
                                if is_d or k in ("B3", "B4", "B7", "B8", "B9", "B10"):
                                    o = gm(imgs_d, imgs_d, q_neu, q_neu)
                                elif k == "B5":
                                    feat = gm.backbone(imgs_d)
                                    gm.dropout.train()
                                    mp = torch.stack([torch.softmax(gm.classifier(gm.dropout(feat)), dim=-1) for _ in range(gm.num_samples)], dim=1).mean(dim=1)
                                    o = {"probs": mp}
                                else:
                                    o = gm(imgs_d)
                                p = o.get("probs_fused", o.get("probs")).float().cpu().numpy()
                                pr = o["pred"].cpu().numpy() if "pred" in o else p.argmax(axis=1)
                                job_preds.setdefault((lbl, s), []).append(pr)
                                if k == "B2":
                                    b2_probs_store.setdefault(s, []).append(p)
                        if (b_idx + 1) % 30 == 0 or (b_idx + 1) == len(ld_ext):
                            print(f"      [{ds_name} | chunk {c_start//chunk_sz + 1}/{(len(flat_jobs)+chunk_sz-1)//chunk_sz}] batch {b_idx+1}/{len(ld_ext)} ({time.time()-t_ds:.1f}s)", flush=True)
                    for _, _, _, _, gm in gpu_chunk:
                        gm.to("cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                y_ext = np.concatenate(y_ext_list)
                for key, m_label, _ in model_specs:
                    s_qwks = [compute_qwk(y_ext, np.concatenate(job_preds[(m_label, s)])) for s in args.seeds if (m_label, s) in job_preds]
                    if s_qwks:
                        ext_scores.setdefault(m_label, {})[f"{ds_name} QWK"] = f"{np.mean(s_qwks):.4f} ± {np.std(s_qwks):.4f}"
                    if key == "B2" and len(b2_probs_store) >= 2:
                        b2_cat = {s: np.concatenate(v, axis=0) for s, v in b2_probs_store.items()}
                        sks = sorted(b2_cat.keys())
                        rng_e = np.random.RandomState(42)
                        eqs = []
                        for bi in range(len(sks)):
                            pk = rng_e.choice(sks, size=len(sks), replace=True) if bi > 0 else sks
                            pe = np.mean([b2_cat[ks] for ks in pk], axis=0)
                            eqs.append(compute_qwk(y_ext, pe.argmax(axis=1)))
                        ext_scores.setdefault("B6: Deep Ensemble x5", {})[f"{ds_name} QWK"] = f"{np.mean(eqs):.4f} ± {np.std(eqs):.4f}"

            del flat_jobs
            ordered_ext_names = [
                "B1: CNN+Softmax", "B2: Single-view EDL", "B3: Dual-view Avg Fusion", "B4: Dual-view DS",
                "B5: MC-Dropout x20", "B6: Deep Ensemble x5", "B7: Dual-view CORAL (BCE)",
                "B8: Dual-view CORAL+ (Fair)", "B9: Dual-view CORN (Fair)", "B10: Dual-view WKappa", "DVEC-Net+ (Ours)",
            ]
            t2_rows = [{"Method": nm, **ext_scores[nm]} for nm in ordered_ext_names if nm in ext_scores]
            df_t2 = pd.DataFrame(t2_rows)
            df_t2.to_csv(os.path.join(out_dir, "Table2_CrossDataset.csv"), index=False)
            write_latex_table(
                df_t2, os.path.join(tex_dir, "Table2_CrossDataset.tex"),
                "External Cross-Dataset Zero-Shot Generalization (QWK, Mean $\\pm$ Std across 5 seeds) in single-view compatibility mode without fine-tuning.",
                "tab:cross_dataset", wide=False,
            )

    # -----------------------------------------------------------------------
    # STEP 4: Component Ablation Including `wo_clin_sup` + Grade-Controlled Partial Rho
    # -----------------------------------------------------------------------
    print("\n[4/6] Evaluating Component & Loss Ablations (including `wo_clin_sup` & Partial Correlation)...", flush=True)
    ours_seeds_avail = sorted(test_runs.get(ours_lbl, {}).keys())
    ens_exp = np.stack([test_runs[ours_lbl][s]["expected_grade"] for s in ours_seeds_avail], axis=0)
    ens_disagree = ens_exp.std(axis=0) if len(ours_seeds_avail) > 1 else np.zeros(len(y_test))

    if not args.fast_refresh:
        ablation_defs = [
            ("full", "Full DVEC-Net+ (Proposed)", {}),
            ("wo_oet", "w/o OET (Categorical 5-class EDL)", dict(use_gating=True, use_qaes=True, use_oet=False)),
            ("wo_qaes", "w/o QAES (Fixed constant scale)", dict(use_gating=True, use_qaes=False, use_oet=True)),
            ("wo_gating", "w/o Quality Gating (50/50 fusion)", dict(use_gating=False, use_qaes=True, use_oet=True)),
            ("wo_ortho", "w/o L_ortho (lambda_ortho = 0)", dict(use_gating=True, use_qaes=True, use_oet=True)),
            ("wo_qwk", "w/o L_qwk (lambda_qwk = 0)", dict(use_gating=True, use_qaes=True, use_oet=True)),
            ("wo_clin_sup", "w/o L_sup (lambda_sup = 0, no grade prior)", dict(use_gating=True, use_qaes=True, use_oet=True)),
        ]
        ab_rows = []
        base_qwk_mean = None
        for vkey, vdesc, m_kw in ablation_defs:
            qwks, accs, aucs, eces, sp_gaps, sp_dis, sp_part = [], [], [], [], [], [], []
            for s in args.seeds:
                if vkey == "full":
                    if s not in test_runs.get(ours_lbl, {}):
                        continue
                    to = test_runs[ours_lbl][s]
                else:
                    ck = resolve_ablation_ckpt(vkey, s)
                    if ck is None:
                        continue
                    dm = load_dvec(s, args.device, ckpt_path=ck, **m_kw)
                    if dm is None:
                        continue
                    to = infer_dvec_detailed(dm, test_loader, q_test["q1_used"], q_test["q2_used"], args.device)
                    del dm
                qwks.append(compute_qwk(y_test, to["pred"]))
                accs.append(compute_accuracy(y_test, to["pred"]))
                aucs.append(compute_auc(y_test, to["probs"], cfg.NUM_CLASSES))
                eces.append(compute_adaptive_ece(y_test, to["probs"], n_bins=10))
                sp_gaps.append(spearmanr(to["u_clinical"], q_test["q_gap_used"])[0])
                sp_dis.append(spearmanr(to["u_clinical"], ens_disagree)[0] if len(ours_seeds_avail) > 1 else 0.0)
                sp_part.append(grade_controlled_partial_spearman(to["u_clinical"], ens_disagree, y_test) if len(ours_seeds_avail) > 1 else 0.0)

            if not qwks:
                continue
            if vkey == "full":
                base_qwk_mean = float(np.mean(qwks))
            dqwk = "Baseline" if (vkey == "full" or base_qwk_mean is None) else f"{np.mean(qwks) - base_qwk_mean:+.4f}"
            print(f"    -> Ablation `{vkey}`: QWK={np.mean(qwks):.4f} | rho_disagree={np.mean(sp_dis):.3f} | partial_rho|Grade={np.mean(sp_part):.3f}", flush=True)
            ab_rows.append({
                "Variant": vkey,
                "Description": vdesc,
                "QWK": f"{np.mean(qwks):.4f} ± {np.std(qwks):.4f}",
                "ΔQWK": dqwk,
                "Accuracy": f"{np.mean(accs):.4f} ± {np.std(accs):.4f}",
                "AUROC": f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}",
                "Adap-ECE": f"{np.mean(eces):.4f} ± {np.std(eces):.4f}",
                "ρ(u_clin, |Δq̂|)": f"{np.mean(sp_gaps):.3f} ± {np.std(sp_gaps):.3f}",
                "ρ(u_clin, disagree)": f"{np.mean(sp_dis):.3f} ± {np.std(sp_dis):.3f}",
                "Partial ρ | Grade": f"{np.mean(sp_part):.3f} ± {np.std(sp_part):.3f}",
            })
        df_ab = pd.DataFrame(ab_rows)
        os.makedirs(os.path.join(out_dir, "module_ablation"), exist_ok=True)
        df_ab.to_csv(os.path.join(out_dir, "module_ablation", "Table5_ComponentAblation.csv"), index=False)
        write_latex_table(
            df_ab, os.path.join(tex_dir, "Table5_ComponentAblation.tex"),
            "Component-Wise Architectural and Objective Ablation Study on the Official DeepDRiD Held-Out Test Set (5 seeds, pixel-predicted $\\hat{q}$), including $\\lambda_{\\text{sup}}=0$ (`wo\\_clin\\_sup`) and grade-controlled partial rank correlation.",
            "tab:component_ablation", wide=True,
        )

    if s0 in test_runs.get(ours_lbl, {}):
        uc0 = test_runs[ours_lbl][s0]["u_clinical"]
        from utils.uncertainty_validation import test_spearman_clinical_boundary, test_mannwhitney_easy_vs_borderline
        t_sp = test_spearman_clinical_boundary(uc0, y_test)
        t_mw = test_mannwhitney_easy_vs_borderline(uc0, y_test)
        if _HAS_PLOT_FIGURES:
            plot_uclinical_scatter(uc0, y_test, t_sp["rho"], t_sp["p_one_sided"], fig_dir)
            plot_easy_vs_borderline(uc0, y_test, fig_dir, t_mw.get("p_one_sided"))

    # Export Supplement Table S2: Unblended u_clin^LED vs u_clin^thresh + Cross-Family B1 Disagreement
    b1_seeds = sorted(test_runs.get("B1: CNN+Softmax", {}).keys())
    b1_disagree = (
        np.std(np.stack([test_runs["B1: CNN+Softmax"][s]["expected_grade"] for s in b1_seeds], axis=0), axis=0)
        if len(b1_seeds) > 1 else None
    )
    decomp_rows = []
    for comp_key, comp_title in [
        ("u_clinical", "Blended u_clinical (0.7 LED + 0.3 Thresh)"),
        ("u_clinical_led", "Unblended u_clin^LED only (Learned MLP)"),
        ("u_clinical_thresh", "Unblended u_clin^thresh only (Analytic OET Cusp, Zero Prior)"),
    ]:
        r_dv = [spearmanr(test_runs[ours_lbl][s][comp_key], ens_disagree)[0] for s in ours_seeds_avail]
        p_dv = [grade_controlled_partial_spearman(test_runs[ours_lbl][s][comp_key], ens_disagree, y_test) for s in ours_seeds_avail]
        r_qg = [spearmanr(test_runs[ours_lbl][s][comp_key], q_test["q_gap_used"])[0] for s in ours_seeds_avail]
        row_dc = {
            "Component": comp_title,
            "ρ vs DVEC Disagree": f"{np.mean(r_dv):.3f} ± {np.std(r_dv):.3f}",
            "Partial ρ | Grade (DVEC)": f"{np.mean(p_dv):.3f} ± {np.std(p_dv):.3f}",
            "ρ vs Indep. B1 Disagree": (
                f"{np.mean([spearmanr(test_runs[ours_lbl][s][comp_key], b1_disagree)[0] for s in ours_seeds_avail]):.3f} ± "
                f"{np.std([spearmanr(test_runs[ours_lbl][s][comp_key], b1_disagree)[0] for s in ours_seeds_avail]):.3f}"
            ) if b1_disagree is not None else "-",
            "Partial ρ | Grade (Indep. B1)": (
                f"{np.mean([grade_controlled_partial_spearman(test_runs[ours_lbl][s][comp_key], b1_disagree, y_test) for s in ours_seeds_avail]):.3f} ± "
                f"{np.std([grade_controlled_partial_spearman(test_runs[ours_lbl][s][comp_key], b1_disagree, y_test) for s in ours_seeds_avail]):.3f}"
            ) if b1_disagree is not None else "-",
            "ρ vs |Δq̂|": f"{np.mean(r_qg):.3f} ± {np.std(r_qg):.3f}",
        }
        decomp_rows.append(row_dc)
    if decomp_rows:
        df_dc = pd.DataFrame(decomp_rows)
        df_dc.to_csv(os.path.join(out_dir, "TableS2_UClinical_Decomposition.csv"), index=False)
        write_latex_table(
            df_dc, os.path.join(tex_dir, "TableS2_UClinical_Decomposition.tex"),
            "Sub-component correlation audit separating learned $u_{\\text{clin}}^{\\text{LED}}$ from prior-free analytic OET cusp $u_{\\text{clin}}^{\\text{thresh}}$ against both within-family (DVEC-Net+) and cross-architecture (independent B1 Softmax) 5-seed disagreement.",
            "tab:supp_decomp", wide=True,
        )

    # -----------------------------------------------------------------------
    # STEP 5: Fast Multi-Corruption Pixel Interventions (All 5 Seeds!)
    # -----------------------------------------------------------------------
    print("\n[5/6] Running 5-Type Unseen Pixel Corruptions (All 5 Seeds) & External Validity Audits...", flush=True)
    # View 1 is NEVER corrupted! Reuse preloaded View-1 tensors + q1_used/u_opt1 from RAM and ONLY transform View-2!
    clean_raw2_pil = [Image.open(p["path2"]).convert("RGB").resize((448, 448), Image.BILINEAR) for p in test_ds.pairs]
    img1_all = test_loader.dataset.tensors[0]

    dvec_inter_models = [(s, load_dvec(s, args.device)) for s in args.seeds]
    dvec_inter_models = [(s, m) for s, m in dvec_inter_models if m is not None]

    corruption_suite = [
        ("Gaussian Defocus (seen family)", "gaussian_blur", [0.0, 2.0, 4.0, 6.0], "r"),
        ("Directional Motion Blur (unseen)", "motion_blur", [0.0, 9.0, 17.0, 25.0], "k px"),
        ("Illumination Darkening (unseen)", "darkening", [0.0, 1.8, 2.5, 3.2], "gamma"),
        ("Specular Glare Halo (unseen)", "glare_halo", [0.0, 0.25, 0.45, 0.65], "alpha"),
        ("Severe JPEG Compression (unseen)", "jpeg", [0.0, 20.0, 10.0, 5.0], "Q"),
    ]

    inter_rows = []
    curve_data = {}
    base_uc, base_uo, clean_qwk = None, None, None

    for c_title, c_kind, levels, unit in corruption_suite:
        curve_data[c_title] = {"sev": [], "du_opt": [], "du_clin": []}
        for idx_l, lv in enumerate(levels):
            if idx_l == 0 and base_uc is not None:
                curve_data[c_title]["sev"].append(0)
                curve_data[c_title]["du_opt"].append(0.0)
                curve_data[c_title]["du_clin"].append(0.0)
                continue

            t_c = time.time()
            deg_pils = [apply_optical_corruption(im, c_kind, lv) for im in clean_raw2_pil]
            qi2_t = torch.stack([QUALITY_EVAL_TRANSFORM(im) for im in deg_pils], dim=0)
            img2_t = torch.stack([tf(im) for im in deg_pils], dim=0)

            q2_l, u2_l = [], []
            with torch.no_grad():
                for b_start in range(0, len(qi2_t), 32):
                    o2 = q_reg(qi2_t[b_start:b_start+32].to(args.device))
                    q2_l.append(o2["q_hat"].float().cpu().numpy().ravel())
                    u2_l.append(o2["u_opt"].float().cpu().numpy().ravel())
            q2_cur = np.concatenate(q2_l).astype(np.float32)
            u2_cur = np.concatenate(u2_l).astype(np.float32)
            uo_cur = np.maximum(q_test["u_opt1"], u2_cur)

            tmp_ld = DataLoader(TensorDataset(img1_all, img2_t), batch_size=32, shuffle=False)
            ucs, prs = [], []
            for _, dm in dvec_inter_models:
                od = infer_dvec_detailed(dm, tmp_ld, q_test["q1_used"], q2_cur, args.device)
                ucs.append(od["u_clinical"])
                prs.append(od["pred"])
            uc_mean = np.mean(ucs, axis=0)
            qwk_c = float(np.nanmean([fast_qwk(y_test, p) for p in prs]))

            if idx_l == 0:
                base_uc, base_uo, clean_qwk = uc_mean.copy(), uo_cur.copy(), qwk_c
                du_o = np.zeros_like(uo_cur)
                du_c = np.zeros_like(uc_mean)
                cio_lo = cio_hi = cic_lo = cic_hi = 0.0
            else:
                du_o = uo_cur - base_uo
                du_c = uc_mean - base_uc
                _, cio_lo, cio_hi = patient_bootstrap_ci(pat_test, lambda sel, _d=du_o: float(_d[sel].mean()), n_boot=500, seed=42)
                _, cic_lo, cic_hi = patient_bootstrap_ci(pat_test, lambda sel, _d=du_c: float(_d[sel].mean()), n_boot=500, seed=43)

            curve_data[c_title]["sev"].append(idx_l)
            curve_data[c_title]["du_opt"].append(float(du_o.mean()))
            curve_data[c_title]["du_clin"].append(float(du_c.mean()))

            lbl_lv = "Clean (0)" if idx_l == 0 else f"{lv:g} ({unit})"
            print(f"    -> {c_title} [{lbl_lv}]: Δu_opt={du_o.mean():+.3f} vs Δu_clin={du_c.mean():+.3f} | QWK={qwk_c:.4f} ({time.time()-t_c:.1f}s)", flush=True)
            inter_rows.append({
                "Corruption Type": "Clean Baseline" if idx_l == 0 else c_title,
                "Severity": lbl_lv,
                "Mean q̂2": f"{q2_cur.mean():.4f}",
                "Δu_opt [95% CI]": f"{du_o.mean():+.4f} [{cio_lo:+.4f}, {cio_hi:+.4f}]",
                "Δu_clinical [95% CI]": f"{du_c.mean():+.4f} [{cic_lo:+.4f}, {cic_hi:+.4f}]",
                "Test QWK": f"{qwk_c:.4f}",
            })

    for _, dm in dvec_inter_models:
        del dm

    df_inter = pd.DataFrame(inter_rows)
    df_inter.to_csv(os.path.join(out_dir, "Table7_InterventionSummary.csv"), index=False)
    write_latex_table(
        df_inter, os.path.join(tex_dir, "Table7_Intervention.tex"),
        "Multi-Corruption End-to-End Pixel-Level Optical Intervention on View 2 across Seen (Gaussian Defocus) and Unseen Corruptions (Motion Blur, Darkening, Glare Halo, JPEG) on the Official Held-Out Test Set.",
        "tab:intervention", wide=True,
    )

    if base_uc is not None:
        fig7, (ax7a, ax7b) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=250)
        palette = ["#d35400", "#8e44ad", "#2980b9", "#16a085", "#c0392b"]
        for (c_title, cd), col in zip(curve_data.items(), palette):
            short_nm = c_title.split(" (")[0]
            ax7a.plot(cd["sev"], cd["du_opt"], "-o", color=col, lw=2.1, label=f"Δu_opt: {short_nm}")
            ax7a.plot(cd["sev"], cd["du_clin"], "--s", color=col, lw=1.4, alpha=0.65, label=f"Δu_clin: {short_nm}")
        ax7a.axhline(0.0, color="gray", lw=0.8)
        ax7a.set_xticks([0, 1, 2, 3])
        ax7a.set_xticklabels(["Clean", "Mild", "Moderate", "Severe"])
        ax7a.set_ylabel("Mean Paired Shift vs. Clean Capture")
        ax7a.set_ylim(-0.07, 0.59)
        ax7a.set_title("(a) Optical Perturbations Across 5 Corruptions (4 Unseen)", fontweight="bold")
        ax7a.legend(fontsize=7.2, ncol=2, loc="upper left", framealpha=0.92)
        ax7a.grid(alpha=0.25)

        clear_m, bord_m = np.isin(y_test, [0, 4]), np.isin(y_test, [1, 2, 3])
        uc_panel_b = test_runs[ours_lbl][s0]["u_clinical"] if s0 in test_runs.get(ours_lbl, {}) else base_uc
        uo_panel_b = q_test["u_opt"]
        p_uc = mannwhitneyu(uc_panel_b[bord_m], uc_panel_b[clear_m], alternative="greater").pvalue
        p_uo = mannwhitneyu(uo_panel_b[bord_m], uo_panel_b[clear_m], alternative="two-sided").pvalue
        x_pos = np.arange(2)
        ax7b.bar(x_pos - 0.17, [uc_panel_b[clear_m].mean(), uc_panel_b[bord_m].mean()], 0.32, color="#2980b9", label=f"u_clinical (p={p_uc:.2e})")
        ax7b.bar(x_pos + 0.17, [uo_panel_b[clear_m].mean(), uo_panel_b[bord_m].mean()], 0.32, color="#e67e22", label=f"u_opt (p={p_uo:.2f})")
        ax7b.set_xticks(x_pos)
        ax7b.set_xticklabels(["Definitive Grades {0, 4}\n(n=110)", "Borderline Grades {1, 2, 3}\n(n=90)"])
        ax7b.set_ylabel("Mean Score on Clean Official Test Set")
        ax7b.set_title("(b) Pathological Boundary Contrast (Unperturbed)", fontweight="bold")
        ax7b.legend(framealpha=0.92)
        ax7b.grid(axis="y", alpha=0.25)
        fig7.tight_layout()
        for ext in ("pdf", "png"):
            fig7.savefig(os.path.join(fig_dir, f"Figure7_Intervention_Disentanglement.{ext}"))
        plt.close(fig7)

    sp_ens_l, sp_part_l, sp_gap_l, dcor_gap_l, sp_opt_l, auc_utot_l, auc_ent_l, auc_uclin_l = [], [], [], [], [], [], [], []
    for s in ours_seeds_avail:
        to = test_runs[ours_lbl][s]
        uc = to["u_clinical"]
        err = (to["pred"] != y_test).astype(int)
        sp_ens_l.append(spearmanr(uc, ens_disagree)[0])
        sp_part_l.append(grade_controlled_partial_spearman(uc, ens_disagree, y_test))
        sp_gap_l.append(spearmanr(uc, q_test["q_gap_used"])[0])
        dcor_gap_l.append(distance_correlation(uc, q_test["q_gap_used"]))
        sp_opt_l.append(spearmanr(uc, q_test["u_opt"])[0])
        auc_utot_l.append(roc_auc_score(err, to["u_model"]))
        auc_ent_l.append(roc_auc_score(err, entropy_norm(to["probs"])))
        auc_uclin_l.append(roc_auc_score(err, uc))

    auc_opt_any = roc_auc_score(test_meta["bad_any"], q_test["u_opt"])
    _, ao_lo, ao_hi = patient_bootstrap_ci(
        pat_test,
        lambda sel: roc_auc_score(test_meta["bad_any"][sel], q_test["u_opt"][sel]) if len(np.unique(test_meta["bad_any"][sel])) == 2 else np.nan,
        n_boot=1000, seed=42,
    )
    auc_opt_both = roc_auc_score(test_meta["bad_both"], q_test["u_opt_mean"])
    _, ab_lo, ab_hi = patient_bootstrap_ci(
        pat_test,
        lambda sel: roc_auc_score(test_meta["bad_both"][sel], q_test["u_opt_mean"][sel]) if len(np.unique(test_meta["bad_both"][sel])) == 2 else np.nan,
        n_boot=1000, seed=43,
    )

    ref_rows = [
        {"External Validity Metric (Official Test Set)": "Spearman(u_clinical, 5-seed ensemble disagreement)", "Estimate": f"{np.mean(sp_ens_l):.3f} ± {np.std(sp_ens_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Grade-Controlled Partial Spearman(u_clinical, disagree | Grade y)", "Estimate": f"{np.mean(sp_part_l):.3f} ± {np.std(sp_part_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Spearman(u_clinical, pixel-predicted |q̂1 - q̂2|)", "Estimate": f"{np.mean(sp_gap_l):.3f} ± {np.std(sp_gap_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Nonlinear Distance Correlation dCor(u_clinical, |q̂1 - q̂2|)", "Estimate": f"{np.mean(dcor_gap_l):.3f} ± {np.std(dcor_gap_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Spearman(u_clinical, u_opt)", "Estimate": f"{np.mean(sp_opt_l):.3f} ± {np.std(sp_opt_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Misclassification AUROC: OET u_total", "Estimate": f"{np.mean(auc_utot_l):.3f} ± {np.std(auc_utot_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Misclassification AUROC: 1D Shannon entropy", "Estimate": f"{np.mean(auc_ent_l):.3f} ± {np.std(auc_ent_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Misclassification AUROC: u_clinical alone", "Estimate": f"{np.mean(auc_uclin_l):.3f} ± {np.std(auc_uclin_l):.3f}"},
        {"External Validity Metric (Official Test Set)": "Expert inadequate AUROC (any view): u_opt [95% cluster CI]", "Estimate": f"{auc_opt_any:.3f} [{ao_lo:.3f}, {ao_hi:.3f}]"},
        {"External Validity Metric (Official Test Set)": "Expert inadequate AUROC (both views): mean u_opt [95% cluster CI]", "Estimate": f"{auc_opt_both:.3f} [{ab_lo:.3f}, {ab_hi:.3f}]"},
    ]
    df_ref = pd.DataFrame(ref_rows)

    # -----------------------------------------------------------------------
    # STEP 6: Triage Table 6 + Mechanism Ablation Table 6B + Figure 6
    # -----------------------------------------------------------------------
    print("\n[6/6] Evaluating Clinical Triage, Mechanism Ablations & Safety-Coverage Frontier...", flush=True)
    tau_q_floor = float(np.quantile(q_val["q_min"], 0.03))
    q_mean_val = 0.5 * (q_val["q1_used"] + q_val["q2_used"])
    q_mean_test = 0.5 * (q_test["q1_used"] + q_test["q2_used"])

    def build_triage_candidates(s: int):
        cands = {}
        if s in test_runs.get(ours_lbl, {}):
            vo, to = val_runs[ours_lbl][s], test_runs[ours_lbl][s]
            hi = float(np.max(vo["u_model"])) + 1.0
            cands["Ours Two-Stage (u_total + q_floor + Routing)"] = (
                np.where(q_val["q_min"] >= tau_q_floor, vo["u_model"], hi), vo["pred"],
                np.where(q_test["q_min"] >= tau_q_floor, to["u_model"], hi), to["pred"], True
            )
            cands["Ablation: Ours w/o q_floor (u_total only)"] = (vo["u_model"], vo["pred"], to["u_model"], to["pred"], False)
            cands["Ablation: Ours u_vac only (Dirichlet vacuity)"] = (vo["u_vac"], vo["pred"], to["u_vac"], to["pred"], False)
            cands["Ablation: Ours u_margin only (1 - max p_raw)"] = (vo["u_margin"], vo["pred"], to["u_margin"], to["pred"], False)
            cands["Ablation: 1D OET Entropy (probs_cal)"] = (entropy_norm(vo["probs"]), vo["pred"], entropy_norm(to["probs"]), to["pred"], False)

        for base_lbl, short_nm in [
            ("B1: CNN+Softmax", "B1: Softmax"),
            ("B2: Single-view EDL", "B2: Single EDL"),
            ("B7: Dual-view CORAL (BCE)", "B7: CORAL"),
            ("B8: Dual-view CORAL+ (Fair)", "B8: CORAL+ (Fair)"),
            ("B9: Dual-view CORN (Fair)", "B9: CORN (Fair)"),
            ("RIQA Pre-Filter -> CNN Cascade", "RIQA -> CNN Cascade"),
        ]:
            if base_lbl in test_runs and s in test_runs[base_lbl]:
                vb, tb = val_runs[base_lbl][s], test_runs[base_lbl][s]
                cands[f"{short_nm} (1D UQ)"] = (vb["u_model"], vb["pred"], tb["u_model"], tb["pred"], False)
                if short_nm in ("B1: Softmax", "B7: CORAL", "B8: CORAL+ (Fair)"):
                    cands[f"{short_nm} + Val Temp-Scaling"] = (
                        entropy_norm(vb["probs_ts"]), vb["pred"], entropy_norm(tb["probs_ts"]), tb["pred"], False
                    )
                    vp_eq14 = apply_dirichlet_smoothing_eq14(vb["probs"], q_mean_val, cfg.NUM_CLASSES)
                    tp_eq14 = apply_dirichlet_smoothing_eq14(tb["probs"], q_mean_test, cfg.NUM_CLASSES)
                    cands[f"{short_nm} + Eq.(14) Smoothing"] = (
                        entropy_norm(vp_eq14), vb["pred"], entropy_norm(tp_eq14), tb["pred"], False
                    )
        return cands

    triage_main_rows = []
    triage_ablation_rows = []
    retake_bench_list = []

    for eps in (0.01, 0.02, 0.03):
        per_m: Dict[str, List[Dict]] = {}
        rt_stats = []
        for s in ours_seeds_avail:
            cands = build_triage_candidates(s)
            vo_ours, to_ours = val_runs[ours_lbl][s], test_runs[ours_lbl][s]
            tau_clin = select_youden_tau(vo_ours["u_clinical"], (y_val >= 2).astype(int))

            for nm, (uv, pv, ut, pt, is_ours_main) in cands.items():
                tau = select_safety_tau(uv, y_val, pv, eps)
                mask = ut <= tau
                st = eval_triage_subset(mask, y_test, pt)
                st["iso_cov_1pct"] = iso_test_miss_coverage(ut, y_test, pt, 0.01)
                st["iso_cov_2pct"] = iso_test_miss_coverage(ut, y_test, pt, 0.02)
                st["mask"] = mask
                st["pred"] = pt
                per_m.setdefault(nm, []).append(st)

                if is_ours_main:
                    defer = ~mask
                    opt_bad = q_test["u_opt"] > tau_opt_global
                    clin_hi = to_ours["u_clinical"] > tau_clin
                    q2_rt = defer & opt_bad & (~clin_hi)
                    q3_sp = defer & (~opt_bad)
                    q4_ur = defer & opt_bad & clin_hi
                    n_rt = int(q2_rt.sum())

                    prec_ours = float(test_meta["bad_any"][q2_rt].mean()) if n_rt > 0 else np.nan
                    prec_qmin = float(test_meta["bad_any"][np.argsort(q_test["q_min"])[:n_rt]].mean()) if n_rt > 0 else np.nan
                    prec_ent = np.nan
                    if "B1: CNN+Softmax" in test_runs and s in test_runs["B1: CNN+Softmax"] and n_rt > 0:
                        top_ent = np.argsort(-test_runs["B1: CNN+Softmax"][s]["u_model"])[:n_rt]
                        prec_ent = float(test_meta["bad_any"][top_ent].mean())

                    rt_stats.append({
                        "rt_cov": float(q2_rt.mean()), "sp_cov": float(q3_sp.mean()), "ur_cov": float(q4_ur.mean()),
                        "prec_ours": prec_ours, "prec_qmin": prec_qmin, "prec_ent": prec_ent,
                    })
                    if eps == 0.01:
                        retake_bench_list.append((prec_ours, prec_qmin, prec_ent))

        df_rt = pd.DataFrame(rt_stats)
        for nm, m_list in per_m.items():
            df_m = pd.DataFrame(m_list)
            _, m_lo, m_hi = patient_bootstrap_ci(
                pat_test,
                lambda sel, _ml=m_list: float(np.mean([
                    (int(((y_test[sel][x["mask"][sel]] >= 2) & (x["pred"][sel][x["mask"][sel]] < 2)).sum()) / max(1, int(x["mask"][sel].sum())))
                    for x in _ml
                ])),
                n_boot=800, seed=42,
            )
            is_ours = nm.startswith("Ours Two-Stage")
            row_d = {
                "Val Bound": f"≤ {int(eps*100)}%",
                "Method": nm,
                "Auto-Approve (%)": f"{df_m['cov'].mean()*100:.1f} ± {df_m['cov'].std(ddof=0)*100:.1f} ({df_m['n_auto'].mean():.0f}/200)",
                "Test Missed Ref. (%) [95% CI]": f"{df_m['miss'].mean()*100:.2f} [{m_lo*100:.2f}, {m_hi*100:.2f}]",
                "Auto QWK": f"{df_m['qwk'].mean():.4f} ± {df_m['qwk'].std(ddof=0):.4f}",
                "Ref. Sens / Spec (%)": f"{df_m['sens'].mean()*100:.1f} / {df_m['spec'].mean()*100:.1f}",
                "Iso-Cov @≤1% / ≤2%": f"{df_m['iso_cov_1pct'].mean()*100:.1f}% / {df_m['iso_cov_2pct'].mean()*100:.1f}%",
                "Retake / Spec / Priority (%)": (
                    f"{df_rt['rt_cov'].mean()*100:.1f} / {df_rt['sp_cov'].mean()*100:.1f} / {df_rt['ur_cov'].mean()*100:.1f}"
                    if is_ours else "-"
                ),
                "Retake Bad Prec. (%)": f"{df_rt['prec_ours'].mean()*100:.1f} ± {df_rt['prec_ours'].std(ddof=0)*100:.1f}" if is_ours else "-",
            }
            if nm.startswith("Ablation:") or "+ Val Temp" in nm or "+ Eq.(14)" in nm:
                if eps == 0.01:
                    triage_ablation_rows.append(row_d)
            else:
                triage_main_rows.append(row_d)
                if eps == 0.01 and is_ours:
                    triage_ablation_rows.insert(0, row_d)

    df_t6 = pd.DataFrame(triage_main_rows)
    df_t6.to_csv(os.path.join(out_dir, "Table6_ClinicalTriage.csv"), index=False)
    write_latex_table(
        df_t6, os.path.join(tex_dir, "Table6_ClinicalTriage.tex"),
        "Safety-Constrained Clinical Triage on the Official Held-Out Test Set (200 pairs) with Validation-Calibrated Thresholds, Patient-Cluster 95\\% CIs, Referable DR Sensitivity/Specificity, and Iso-Miss-Rate Frontier Coverage.",
        "tab:clinical_triage", wide=True,
    )

    df_t6_ab = pd.DataFrame(triage_ablation_rows)
    df_t6_ab.to_csv(os.path.join(out_dir, "Table6B_TriageAblation.csv"), index=False)
    write_latex_table(
        df_t6_ab, os.path.join(tex_dir, "Table6B_TriageAblation.tex"),
        "Stage-1 Triage Mechanism Ablation and Post-Hoc Calibration Controls (Validation Temperature Scaling and Eq.~(14) Dirichlet Smoothing) at $\\epsilon \\le 1\\%$.",
        "tab:triage_ablation", wide=True,
    )

    if retake_bench_list:
        rb = np.array(retake_bench_list, dtype=float)
        extra_ref = pd.DataFrame([
            {"External Validity Metric (Official Test Set)": "Stage-2 Retake True-Bad Precision: Ours Pathway II (%)", "Estimate": f"{np.nanmean(rb[:,0])*100:.1f}% ± {np.nanstd(rb[:,0])*100:.1f}%"},
            {"External Validity Metric (Official Test Set)": "Stage-2 Retake Precision Baseline: Matched-Count Lowest q̂_min (%)", "Estimate": f"{np.nanmean(rb[:,1])*100:.1f}% ± {np.nanstd(rb[:,1])*100:.1f}%"},
            {"External Validity Metric (Official Test Set)": "Stage-2 Retake Precision Baseline: Matched-Count 1D Softmax Entropy (%)", "Estimate": f"{np.nanmean(rb[:,2])*100:.1f}% ± {np.nanstd(rb[:,2])*100:.1f}%"},
            {"External Validity Metric (Official Test Set)": "Stage-2 Retake Precision Baseline: Unfiltered Prevalence (%)", "Estimate": f"{float(test_meta['bad_any'].mean()*100):.1f}%"},
        ])
        df_ref = pd.concat([df_ref, extra_ref], ignore_index=True)

    df_ref.to_csv(os.path.join(out_dir, "Table8_ReferenceValidity.csv"), index=False)
    write_latex_table(
        df_ref, os.path.join(tex_dir, "Table8_ReferenceValidity.tex"),
        "External-Reference Validity of Uncertainty Signals and Stage-2 Retake Precision Baselines on the Official Held-Out Test Set.",
        "tab:reference_validity", wide=False,
    )

    if s0 in test_runs.get(ours_lbl, {}):
        vo0, to0 = val_runs[ours_lbl][s0], test_runs[ours_lbl][s0]
        tau_clin0 = select_youden_tau(vo0["u_clinical"], (y_val >= 2).astype(int))
        hi0 = float(np.max(vo0["u_model"])) + 1.0
        tau_tot0 = select_safety_tau(np.where(q_val["q_min"] >= tau_q_floor, vo0["u_model"], hi0), y_val, vo0["pred"], 0.01)
        auto0 = (to0["u_model"] <= tau_tot0) & (q_test["q_min"] >= tau_q_floor)
        defer0 = ~auto0

        fig6, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=250)
        uc, uo = to0["u_clinical"], q_test["u_opt"]
        xmax, ymax = max(0.75, float(uc.max()) * 1.06), 1.03

        ax1.add_patch(patches.Rectangle((0, tau_opt_global), tau_clin0, ymax - tau_opt_global, facecolor="#f39c12", alpha=0.13, lw=0))
        ax1.add_patch(patches.Rectangle((0, 0), xmax, tau_opt_global, facecolor="#8e44ad", alpha=0.07, lw=0))
        ax1.add_patch(patches.Rectangle((tau_clin0, tau_opt_global), xmax - tau_clin0, ymax - tau_opt_global, facecolor="#e74c3c", alpha=0.13, lw=0))

        ax1.scatter(uc[auto0], uo[auto0], c="#2ecc71", s=34, alpha=0.68, edgecolors="none", label=f"Stage 1 Auto-Approve ({auto0.mean()*100:.1f}%)")
        sc = ax1.scatter(uc[defer0], uo[defer0], c=y_test[defer0], cmap="plasma", vmin=0, vmax=4, marker="^", s=48, edgecolors="k", linewidths=0.35, label=f"Stage 2 Deferred ({defer0.mean()*100:.1f}%)")
        cbar = plt.colorbar(sc, ax=ax1, pad=0.02)
        cbar.set_label("True ICDR Grade (Deferred Cases)")

        ax1.axhline(tau_opt_global, color="#2c3e50", ls="--", lw=1.4, label=f"Val optical thr. τ_opt={tau_opt_global:.2f}")
        ax1.axvline(tau_clin0, color="#2c3e50", ls=":", lw=1.4, label=f"Val clinical thr. τ_clin={tau_clin0:.2f}")

        q2_c = (defer0 & (uo > tau_opt_global) & (uc <= tau_clin0)).mean() * 100
        q3_c = (defer0 & (uo <= tau_opt_global)).mean() * 100
        q4_c = (defer0 & (uo > tau_opt_global) & (uc > tau_clin0)).mean() * 100
        box_kw = dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#bbbbbb", alpha=0.88)
        ax1.text(tau_clin0 * 0.48, min(0.96, tau_opt_global + 0.22), f"II. Immediate Retake\n({q2_c:.1f}% of test)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#9c5600", bbox=box_kw)
        ax1.text(xmax * 0.52, tau_opt_global * 0.42, f"III. Specialist Tele-Referral\n({q3_c:.1f}% of test)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#4a235a", bbox=box_kw)
        ax1.text(tau_clin0 + (xmax - tau_clin0) * 0.52, min(0.96, tau_opt_global + 0.22), f"IV. Priority In-Person Review\n({q4_c:.1f}% of test)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#922b21", bbox=box_kw)

        ax1.set_xlim(0, xmax)
        ax1.set_ylim(0, ymax)
        ax1.set_xlabel("Quality-Aware Clinical Boundary Uncertainty ($u_{clinical}$)")
        ax1.set_ylabel("Pixel-Predicted Optical Inadequacy ($u_{opt}$)")
        ax1.set_title("(a) Two-Stage Quality-Aware Routing on Official Test", fontweight="bold")
        ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

        cov_grid = np.linspace(0.20, 0.95, 31)
        frontier_specs = [
            ("DVEC-Net+ (Two-Stage, u_total)", ours_lbl, "#1f77b4", "-", 2.6),
            ("RIQA -> CNN Cascade", "RIQA Pre-Filter -> CNN Cascade", "#16a085", "-.", 2.0),
            ("B1: CNN+Softmax", "B1: CNN+Softmax", "#d62728", "--", 1.9),
            ("B9: Dual-View CORN", "B9: Dual-view CORN (Fair)", "#d35400", "-.", 2.1),
            ("B7: Dual-View CORAL", "B7: Dual-view CORAL (BCE)", "#2ca02c", "--", 1.8),
            ("B2: Single-View EDL", "B2: Single-view EDL", "#9467bd", ":", 1.9),
        ]
        for disp_f, key_f, col_f, ls_f, lw_f in frontier_specs:
            if key_f not in test_runs:
                continue
            miss_curves = []
            for s in sorted(test_runs[key_f].keys()):
                d_s = test_runs[key_f][s]
                u_s = np.where(q_test["q_min"] >= tau_q_floor, d_s["u_model"], 99.0) if key_f == ours_lbl else d_s["u_model"]
                ord_s = np.argsort(u_s, kind="mergesort")
                missed_s = ((y_test >= 2) & (d_s["pred"] < 2))[ord_s]
                row_m = [float(missed_s[:max(5, int(round(c * len(y_test))))].mean() * 100.0) for c in cov_grid]
                miss_curves.append(row_m)
            ax2.plot(cov_grid * 100.0, np.mean(miss_curves, axis=0), ls=ls_f, color=col_f, lw=lw_f, label=disp_f)

        ax2.axhline(1.0, color="#c0392b", ls="--", lw=1.3, alpha=0.85, label="1.0% Validation Target")
        ax2.set_xlabel("Official Test Auto-Approve Coverage (%)")
        ax2.set_ylabel("Missed Referable DR Rate (%) [5-Seed Mean]")
        ax2.set_title("(b) Safety-Coverage Frontier (Missed Referable Risk)", fontweight="bold")
        ax2.set_ylim(bottom=0.0)
        ax2.grid(alpha=0.28)
        ax2.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

        fig6.tight_layout()
        for ext in ("pdf", "png"):
            fig6.savefig(os.path.join(fig_dir, f"Figure6_TriageQuadrantPlane.{ext}"))
        plt.close(fig6)

    print("\n" + "=" * 78)
    print(f"  ALL DONE IN {(time.time()-t_start_all)/60.0:.1f} MINUTES! Tables & Figures exported.")
    print(f"  LaTeX tables: {tex_dir} (mirrored to workspace root)")
    print(f"  Figures     : {fig_dir}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
