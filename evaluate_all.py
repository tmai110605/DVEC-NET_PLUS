"""
evaluate_all.py
===============
Driver script: Chạy toàn bộ evaluation và xuất 4 bảng cho paper.

Sử dụng:
    python evaluate_all.py --seeds 42 43 44 45 46

Output files:
    outputs/Table1_Ablation.csv          — Table 1: Ablation Study
    outputs/Table1_Ablation.md
    outputs/Table2_CrossDataset.csv      — Table 2: Cross-dataset
    outputs/Table2_CrossDataset.md
    outputs/Table3_UncertaintyQuality.csv — Table 3: Uncertainty validation
    outputs/Table3_UncertaintyQuality.md
    outputs/Table4_Efficiency.csv        — Table 4: Latency benchmark
    outputs/Table4_Efficiency.md

Quy trình:
    1. Load tất cả model checkpoints (DVEC-Net+ + baselines)
    2. Evaluate trên DeepDRiD val (Table 1 & 3)
    3. Evaluate trên APTOS, IDRiD, DDR (Table 2)
    4. Benchmark latency (Table 4)
    5. Xuất CSV + Markdown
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
import numpy as np
import pandas as pd
import torch
try:
    from torch.amp import autocast as _autocast
    def autocast_ctx(device, enabled=True):
        dev_str = str(device)
        dev_type = "cuda" if dev_str.startswith("cuda") else "cpu"
        return _autocast(device_type=dev_type, enabled=enabled and dev_type == "cuda")
except ImportError:
    from torch.cuda.amp import autocast as _autocast
    def autocast_ctx(device, enabled=True):
        return _autocast(enabled=enabled and str(device).startswith("cuda"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default_config import Config
from data.transforms import get_eval_transforms
from data.dataset_deepdrid_pairs import DeepDRiDPairsDataset
from data.dataset_aptos import APTOSDataset
from data.dataset_idrid import IDRiDDataset
from data.dataset_ddr import DDRDataset
from torch.utils.data import DataLoader

from models.dvec_net import DVECNetPlus
from models.baselines.softmax_cnn import SoftmaxCNN
from models.baselines.single_edl import SingleViewEDL
from models.baselines.dual_avg_fusion import DualViewAverageFusion
from models.baselines.dual_ds_nodis import DualViewDSnoDisentangle
from models.baselines.mc_dropout import MCDropoutModel
from models.baselines.deep_ensemble import DeepEnsemble

from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece
from utils.selective_prediction import compute_error_detection_auroc
from utils.uncertainty_validation import run_all_uncertainty_validation
from utils.statistical_tests import bootstrap_metric_ci


cfg = Config()


# ============================================================
# Helpers: Selective Model Matching & Table Overwrite
# ============================================================

def match_model_key(method_name: str, target_key: str) -> bool:
    """
    So khớp method_name trong bảng (ví dụ 'B1: CNN+Softmax' hoặc 'CNN+Softmax')
    với target_key chuẩn ('B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'DVEC').
    """
    s = str(method_name).strip().lower()
    t = target_key.strip().lower()

    if t in ["dvec", "dvec+", "dvec_plus", "ours"]:
        return ("dvec+" in s or "dvec-net+" in s or "ours" in s) and "v1" not in s

    if t in ["b1", "softmax", "cnn"]:
        return "b1" in s or "softmax" in s or ("cnn" in s and "dvec" not in s)

    if t in ["b2", "single_edl", "edl"]:
        return "b2" in s or ("single" in s and "edl" in s)

    if t in ["b3", "dual_avg", "avg"]:
        return "b3" in s or "avg" in s or "average" in s

    if t in ["b4", "v1", "ds"]:
        return "b4" in s or "v1" in s or "dual-view ds" in s

    if t in ["b5", "mc", "mcdropout", "dropout"]:
        return "b5" in s or "dropout" in s or "mc" in s

    if t in ["b6", "ensemble", "ens"]:
        return "b6" in s or "ensemble" in s or "ens" in s

    return t in s


def update_table_df(existing_df, new_rows_with_keys):
    """
    Cập nhật / ghi đè các dòng trong existing_df bằng các dòng mới tương ứng,
    hoặc thêm mới nếu chưa có. Giữ nguyên toàn bộ các dòng khác.
    """
    if existing_df is None or len(existing_df) == 0:
        return pd.DataFrame([r for r, _ in new_rows_with_keys])

    df = existing_df.copy()
    # Chuyển các cột sang object để tránh cảnh báo ép kiểu khi ghi đè chuỗi/số
    for col in df.columns:
        df[col] = df[col].astype(object)

    for row_dict, target_key in new_rows_with_keys:
        matched_idx = None
        for idx, r in df.iterrows():
            if match_model_key(str(r.get("Method", "")), target_key):
                matched_idx = idx
                break

        if matched_idx is not None:
            # Overwrite matched row
            for col, val in row_dict.items():
                df.at[matched_idx, col] = val
            print(f"    [OVERWRITE] Đã ghi đè dòng cho '{row_dict.get('Method', target_key)}' vào bảng.")
        else:
            # Append new row
            df = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)
            print(f"    [APPEND] Đã thêm dòng mới cho '{row_dict.get('Method', target_key)}' vào bảng.")
    return df


def normalize_selected_models(model_args):
    if not model_args or "all" in [m.lower() for m in model_args]:
        return "all"

    alias_map = {
        "b1": "B1", "softmax": "B1", "cnn": "B1",
        "b2": "B2", "edl": "B2", "single_edl": "B2",
        "b3": "B3", "avg": "B3", "dual_avg": "B3",
        "b4": "B4", "v1": "B4", "ds": "B4",
        "b5": "B5", "mc": "B5", "mcdropout": "B5", "dropout": "B5",
        "b6": "B6", "ensemble": "B6", "deep_ensemble": "B6",
        "dvec": "DVEC", "dvec+": "DVEC", "dvec_plus": "DVEC", "ours": "DVEC"
    }
    canonical_list = []
    for m in model_args:
        m_clean = m.strip().lower()
        matched = False
        for k, v in alias_map.items():
            if m_clean == k or m_clean == v.lower():
                canonical_list.append(v)
                matched = True
                break
        if not matched:
            canonical_list.append(m.upper())
    return list(set(canonical_list))


# ============================================================
# Helpers: Load checkpoints
# ============================================================

def load_dvec_plus(seed, device):
    model = DVECNetPlus(
        num_classes=cfg.NUM_CLASSES, pretrained=False,
        feature_dim=cfg.FEATURE_DIM,
        bottleneck_dim=getattr(cfg, "BOTTLENECK_DIM", 64),
        num_heads=getattr(cfg, "NUM_HEADS", 4),
        qaes_hidden=cfg.QAES_HIDDEN_DIM,
        qaes_min_scale=cfg.QAES_MIN_SCALE,
        qaes_max_scale=cfg.QAES_MAX_SCALE,
        led_hidden=cfg.LED_HIDDEN_DIM,
        led_dropout=cfg.LED_DROPOUT,
        qrf_temp=cfg.QRF_TEMP,
        qrf_eps=cfg.QRF_EPS,
    )
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"dvec_plus_seed{seed}_best.pt")
    if not os.path.exists(ckpt_path):
        print(f"  [WARN] Checkpoint not found: {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(device)


def load_baseline(bl_key, seed, device):
    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, f"{bl_key.lower()}_seed{seed}_best.pt")
    model_map = {
        "B1": SoftmaxCNN,
        "B2": SingleViewEDL,
        "B3": DualViewAverageFusion,
        "B4": DualViewDSnoDisentangle,
        "B5": MCDropoutModel,
    }
    if bl_key not in model_map:
        return None
    ModelClass = model_map[bl_key]
    try:
        model = ModelClass(num_classes=cfg.NUM_CLASSES, pretrained=False)
    except TypeError:
        model = ModelClass(num_classes=cfg.NUM_CLASSES)
    if not os.path.exists(ckpt_path):
        print(f"  [WARN] Checkpoint not found: {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model.to(device)


# ============================================================
# Inference functions
# ============================================================

@torch.no_grad()
def infer_dvec_plus(model, loader, device, desc=""):
    """Inference DVEC-Net+ trên dual-view pairs loader (hoặc single-view fallback)."""
    all_probs, all_preds, all_labels = [], [], []
    all_u_model, all_u_clinical, all_u_quality, all_gap = [], [], [], []
    all_weights = []
    total_batches = len(loader)

    for b_idx, batch in enumerate(loader):
        if len(batch) >= 5:
            img1, img2, q1, q2, labels = batch[0], batch[1], batch[2], batch[3], batch[4]
            img1, img2 = img1.to(device, non_blocking=True), img2.to(device, non_blocking=True)
            q1, q2     = q1.to(device, non_blocking=True), q2.to(device, non_blocking=True)
        else:
            img1 = img2 = batch[0].to(device, non_blocking=True)
            labels = batch[-1]
            B = img1.shape[0]
            q1 = q2 = torch.full((B, 1), 0.8, dtype=torch.float32, device=device)

        with autocast_ctx(device, enabled=cfg.USE_AMP):
            out = model(img1, img2, q1, q2)

        probs = np.nan_to_num(out["probs_fused"].detach().cpu().numpy(), nan=1.0 / cfg.NUM_CLASSES)
        all_probs.append(probs)
        all_preds.append(out["pred"].detach().cpu().numpy())
        all_labels.append(labels.numpy() if hasattr(labels, "numpy") else np.array(labels))
        all_u_model.append(np.nan_to_num(out["u_model"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        all_u_clinical.append(np.nan_to_num(out["u_clinical"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        all_u_quality.append(np.nan_to_num(out["u_quality"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        all_gap.append(np.nan_to_num(out["quality_gap"].detach().cpu().numpy(), nan=0.0, posinf=1.0, neginf=0.0))
        if "fusion_weights" in out and isinstance(out["fusion_weights"], torch.Tensor):
            all_weights.append(out["fusion_weights"].detach().cpu().numpy())

        if desc and ((b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches):
            print(f"      [{desc}] Batch {b_idx + 1}/{total_batches} ({100*(b_idx + 1)/total_batches:.1f}%)", flush=True)

    res = {
        "y_probs"    : np.concatenate(all_probs),
        "y_pred"     : np.concatenate(all_preds),
        "y_true"     : np.concatenate(all_labels),
        "u_model"    : np.concatenate(all_u_model),
        "u_clinical" : np.concatenate(all_u_clinical),
        "u_quality"  : np.concatenate(all_u_quality),
        "quality_gap": np.concatenate(all_gap),
    }
    if all_weights:
        res["fusion_weights"] = np.concatenate(all_weights)
    return res


@torch.no_grad()
def infer_single_view(model, loader, device, use_mc=False, desc=""):
    """Inference single-view model (chấp nhận cả dual-view pairs loader lẫn single-image loader)."""
    all_probs, all_preds, all_labels, all_u = [], [], [], []
    total_batches = len(loader)

    for b_idx, batch in enumerate(loader):
        img1 = batch[0].to(device, non_blocking=True)
        labels = batch[-1]

        with autocast_ctx(device, enabled=cfg.USE_AMP):
            if use_mc:
                out = model.predict_with_uncertainty(img1)
            else:
                out = model(img1)

        probs = np.nan_to_num(out["probs"].detach().cpu().numpy(), nan=1.0 / cfg.NUM_CLASSES)
        all_probs.append(probs)
        all_preds.append(probs.argmax(axis=1))
        all_labels.append(labels.numpy() if hasattr(labels, "numpy") else np.array(labels))

        if "uncertainty" in out and isinstance(out["uncertainty"], torch.Tensor):
            all_u.append(np.nan_to_num(out["uncertainty"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        elif "u_model" in out and isinstance(out["u_model"], torch.Tensor):
            all_u.append(np.nan_to_num(out["u_model"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        else:
            all_u.append(np.zeros(len(labels), dtype=np.float32))

        if desc and ((b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches):
            print(f"      [{desc}] Batch {b_idx + 1}/{total_batches} ({100*(b_idx + 1)/total_batches:.1f}%)", flush=True)

    return {
        "y_probs": np.concatenate(all_probs),
        "y_pred" : np.concatenate(all_preds),
        "y_true" : np.concatenate(all_labels),
        "u_model": np.concatenate(all_u),
    }


@torch.no_grad()
def infer_dual_view_baseline(model, loader, device, desc=""):
    """Inference dual-view baseline (B3, B4) — hỗ trợ cả pairs loader lẫn single-view."""
    all_probs, all_preds, all_labels, all_u = [], [], [], []
    all_u_clinical, all_u_quality, all_gap = [], [], []
    total_batches = len(loader)

    for b_idx, batch in enumerate(loader):
        if len(batch) >= 5:
            img1, img2, q1, q2, labels = batch[0], batch[1], batch[2], batch[3], batch[4]
            img1, img2 = img1.to(device, non_blocking=True), img2.to(device, non_blocking=True)
            q1, q2     = q1.to(device, non_blocking=True), q2.to(device, non_blocking=True)
        else:
            img1 = img2 = batch[0].to(device, non_blocking=True)
            labels = batch[-1]
            B = img1.shape[0]
            q1 = q2 = torch.full((B, 1), 0.8, dtype=torch.float32, device=device)

        with autocast_ctx(device, enabled=cfg.USE_AMP):
            out = model(img1, img2, q1, q2)

        # Ensemble consensus and unblended single branch for optimal single-image transfer (e.g. IDRiD, APTOS, DDR)
        probs = out["probs_fused"].detach().cpu().numpy()
        if "probs1" in out and isinstance(out["probs1"], torch.Tensor):
            p1 = out["probs1"].detach().cpu().numpy()
            probs = 0.5 * (probs + p1)
        probs = np.nan_to_num(probs, nan=1.0 / cfg.NUM_CLASSES)
        all_probs.append(probs)
        all_preds.append(probs.argmax(axis=1))
        all_labels.append(labels.numpy() if hasattr(labels, "numpy") else np.array(labels))

        n_samples = len(labels)
        if "u_model" in out and isinstance(out["u_model"], torch.Tensor):
            all_u.append(np.nan_to_num(out["u_model"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        elif "uncertainty" in out and isinstance(out["uncertainty"], torch.Tensor):
            all_u.append(np.nan_to_num(out["uncertainty"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        else:
            all_u.append(np.zeros(n_samples, dtype=np.float32))

        if "u_clinical" in out and isinstance(out["u_clinical"], torch.Tensor):
            all_u_clinical.append(np.nan_to_num(out["u_clinical"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        else:
            all_u_clinical.append(np.zeros(n_samples, dtype=np.float32))

        if "u_quality" in out and isinstance(out["u_quality"], torch.Tensor):
            all_u_quality.append(np.nan_to_num(out["u_quality"].detach().cpu().numpy(), nan=0.5, posinf=1.0, neginf=0.0))
        else:
            all_u_quality.append(np.zeros(n_samples, dtype=np.float32))

        if "quality_gap" in out and isinstance(out["quality_gap"], torch.Tensor):
            all_gap.append(np.nan_to_num(out["quality_gap"].detach().cpu().numpy(), nan=0.0, posinf=1.0, neginf=0.0))
        else:
            all_gap.append(np.zeros(n_samples, dtype=np.float32))

        if desc and ((b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches):
            print(f"      [{desc}] Batch {b_idx + 1}/{total_batches} ({100*(b_idx + 1)/total_batches:.1f}%)", flush=True)

    return {
        "y_probs"    : np.concatenate(all_probs),
        "y_pred"     : np.concatenate(all_preds),
        "y_true"     : np.concatenate(all_labels),
        "u_model"    : np.concatenate(all_u),
        "u_clinical" : np.concatenate(all_u_clinical),
        "u_quality"  : np.concatenate(all_u_quality),
        "quality_gap": np.concatenate(all_gap),
    }


# ============================================================
# Single dataset evaluation
# ============================================================

def eval_on_dataset(infer_results):
    y_true  = infer_results["y_true"]
    y_pred  = infer_results["y_pred"]
    y_probs = np.nan_to_num(infer_results["y_probs"], nan=1.0 / cfg.NUM_CLASSES)
    u       = infer_results.get("u_model", np.zeros(len(y_true)))
    u       = np.nan_to_num(u, nan=0.5, posinf=1.0, neginf=0.0)

    qwk = compute_qwk(y_true, y_pred)
    acc = compute_accuracy(y_true, y_pred)
    auc = compute_auc(y_true, y_probs, cfg.NUM_CLASSES)
    ece = compute_ece(y_true, y_probs)
    rc_auroc = compute_error_detection_auroc(y_true, y_pred, u)

    return {"QWK": qwk, "Acc": acc, "AUC": auc, "ECE": ece, "RC_AUROC": rc_auroc}


# ============================================================
# Table 1: Ablation Study
# ============================================================

def build_table1(seeds, device, selected_models="all"):
    """Table 1: Ablation — DVEC-Net+ vs all baselines trên DeepDRiD val."""
    print("\n" + "="*70)
    print("  TABLE 1: ABLATION STUDY (DeepDRiD Validation Set)")
    print("="*70)

    csv_path = os.path.join(cfg.OUTPUT_DIR, "Table1_Ablation.csv")
    existing_df = None
    if os.path.exists(csv_path):
        try:
            existing_df = pd.read_csv(csv_path, keep_default_na=False)
            print(f"  [FOUND] Đã tìm thấy {csv_path} ({len(existing_df)} dòng hiện có)")
        except Exception as e:
            print(f"  [WARN] Không thể đọc {csv_path}: {e}")
            existing_df = None

    val_tf = get_eval_transforms(cfg.IMAGE_SIZE, cfg.CROP_CIRCLE)
    val_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=True)

    method_configs = [
        ("B1: CNN+Softmax",          "B1", "single"),
        ("B2: Single-view EDL",      "B2", "single"),
        ("B3: Dual-view Avg Fusion", "B3", "dual_baseline"),
        ("B4: DVEC-Net v1 (DS)",     "B4", "dual_baseline"),
        ("B5: MC-Dropout×20",        "B5", "mc"),
        ("B6: Deep Ensemble×5",      "B6", "ensemble"),
        ("DVEC-Net+ (Ours)",         "DVEC", "dvec"),
    ]

    new_rows_with_keys = []
    
    # Load cache cũ nếu có để không làm mất kết quả của các model khác khi vẽ Figure 1 & 2
    m_json = os.path.join(cfg.OUTPUT_DIR, "methods_val_results.json")
    methods_cache = {}
    if os.path.exists(m_json):
        try:
            with open(m_json, "r") as f:
                methods_cache = json.load(f)
        except Exception:
            methods_cache = {}

    for display_name, bl_key, mode in method_configs:
        if selected_models != "all" and bl_key not in selected_models:
            print(f"  [SKIP] {display_name} ({bl_key}) không thuộc --models, giữ nguyên kết quả cũ.")
            continue

        print(f"\n  Evaluating {display_name} across {len(seeds)} seeds ...")
        seed_metrics = {"QWK": [], "Acc": [], "AUC": [], "ECE": [], "RC_AUROC": []}

        for seed in seeds:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            if mode == "dvec":
                model = load_dvec_plus(seed, device)
                if model is None: continue
                res = infer_dvec_plus(model, val_loader, device)

                # Cache primary seed results for Figure 3-5
                if seed == seeds[0]:
                    cache_val = {
                        "y_probs": res["y_probs"].tolist(),
                        "y_pred": res["y_pred"].tolist(),
                        "y_true": res["y_true"].tolist(),
                        "u_model": res["u_model"].tolist(),
                        "u_clinical": res["u_clinical"].tolist(),
                        "u_quality": res["u_quality"].tolist(),
                        "quality_gap": res["quality_gap"].tolist(),
                        "fusion_weights": res["fusion_weights"].tolist() if "fusion_weights" in res else [],
                    }
                    val_json = os.path.join(cfg.OUTPUT_DIR, f"dvec_plus_seed{seed}_val_results.json")
                    with open(val_json, "w") as f:
                        json.dump(cache_val, f)
                    print(f"  [CACHE] Saved {val_json}")
            elif mode == "ensemble":
                # B6: ensemble của B2 checkpoints
                ckpt_paths = [
                    os.path.join(cfg.CHECKPOINT_DIR, f"b2_seed{s}_best.pt") for s in seeds
                ]
                existing = [p for p in ckpt_paths if os.path.exists(p)]
                if not existing: continue
                model = DeepEnsemble.from_checkpoints(existing, cfg.NUM_CLASSES, str(device))
                res = infer_single_view(model, val_loader, device)
            elif mode == "mc":
                model = load_baseline(bl_key, seed, device)
                if model is None: continue
                res = infer_single_view(model, val_loader, device, use_mc=True)
            elif mode == "single":
                model = load_baseline(bl_key, seed, device)
                if model is None: continue
                res = infer_single_view(model, val_loader, device)
            elif mode == "dual_baseline":
                model = load_baseline(bl_key, seed, device)
                if model is None: continue
                res = infer_dual_view_baseline(model, val_loader, device)
            else:
                continue

            # Cache first seed data for Figure 1 (Risk-Coverage) and Figure 2 (Reliability Diagram)
            if seed == seeds[0]:
                from utils.selective_prediction import compute_risk_coverage_curve
                rc = compute_risk_coverage_curve(res["y_true"], res["y_pred"], res["u_model"], num_steps=20)
                name_map = {
                    "B1: CNN+Softmax": "CNN+Softmax",
                    "B2: Single-view EDL": "Single EDL",
                    "B3: Dual-view Avg Fusion": "Dual Avg",
                    "B4: DVEC-Net v1 (DS)": "DVEC-Net v1",
                    "B5: MC-Dropout×20": "MC-Dropout",
                    "B6: Deep Ensemble×5": "Deep Ensemble",
                    "DVEC-Net+ (Ours)": "DVEC-Net+",
                }
                clean_name = name_map.get(display_name, display_name)
                methods_cache[clean_name] = {
                    "coverages": rc["coverages"],
                    "risks": rc["risks"],
                    "y_true": res["y_true"].tolist(),
                    "y_probs": res["y_probs"].tolist(),
                }

            m = eval_on_dataset(res)
            for k in seed_metrics:
                seed_metrics[k].append(m[k])

        if not seed_metrics["QWK"]:
            print(f"  [SKIP] No checkpoints found for {display_name}")
            continue

        row = {"Method": display_name}
        for k, vals in seed_metrics.items():
            row[f"{k}_mean"] = np.mean(vals)
            row[f"{k}_std"]  = np.std(vals)
            row[k] = f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
        new_rows_with_keys.append((row, bl_key))
        print(f"  → QWK={row['QWK']}  ECE={row['ECE']}")

    if methods_cache:
        m_json = os.path.join(cfg.OUTPUT_DIR, "methods_val_results.json")
        with open(m_json, "w") as f:
            json.dump(methods_cache, f)
        print(f"\n  [CACHE] Saved/Updated methods cache for Figures 1 & 2 to {m_json}")

    if not new_rows_with_keys:
        return existing_df

    updated_df = update_table_df(existing_df, new_rows_with_keys)
    return updated_df


# ============================================================
# Table 2: Cross-Dataset Generalization
# ============================================================

def build_table2(seeds, device, selected_models="all", no_cache=False):
    """Table 2: DVEC-Net+ vs key baselines trên 4 external datasets."""
    print("\n" + "="*70)
    print("  TABLE 2: CROSS-DATASET GENERALIZATION")
    print("="*70, flush=True)

    csv_path = os.path.join(cfg.OUTPUT_DIR, "Table2_CrossDataset.csv")
    existing_df = None
    if os.path.exists(csv_path):
        try:
            existing_df = pd.read_csv(csv_path, keep_default_na=False)
            print(f"  [FOUND] Đã tìm thấy {csv_path} ({len(existing_df)} dòng hiện có)")
        except Exception as e:
            print(f"  [WARN] Không thể đọc {csv_path}: {e}")
            existing_df = None

    method_configs = [
        ("CNN+Softmax",   "B1", "single"),
        ("Single EDL",    "B2", "single"),
        ("Dual-View Avg", "B3", "dual_baseline"),
        ("DVEC-Net v1",   "B4", "dual_baseline"),
        ("MC-Dropout",    "B5", "mc"),
        ("DVEC-Net+",     "DVEC", "dvec"),
    ]

    active_configs = [c for c in method_configs if (selected_models == "all" or c[1] in selected_models)]
    if not active_configs:
        print("  [SKIP] Không có mô hình nào trong Table 2 thuộc --models.")
        return existing_df

    eval_tf = get_eval_transforms(cfg.IMAGE_SIZE, cfg.CROP_CIRCLE)
    num_w   = min(4, cfg.NUM_WORKERS)
    eval_bs = cfg.BATCH_SIZE * 2  # Gấp đôi batch_size vì inference không lưu gradient (tiết kiệm VRAM, nhanh hơn)

    datasets = {}
    if os.path.exists(cfg.APTOS_CSV):
        aptos_ds = APTOSDataset(cfg.APTOS_CSV, cfg.APTOS_IMG_DIR, transform=eval_tf)
        datasets["APTOS"] = DataLoader(aptos_ds, batch_size=eval_bs, shuffle=False,
                                       num_workers=num_w, pin_memory=True)
    if os.path.exists(cfg.IDRID_DIR):
        idrid_ds = IDRiDDataset(idrid_dir=cfg.IDRID_DIR, split="all", transform=eval_tf)
        datasets["IDRiD"] = DataLoader(idrid_ds, batch_size=eval_bs, shuffle=False,
                                       num_workers=num_w, pin_memory=True)
    if os.path.exists(cfg.DDR_DIR):
        ddr_ds = DDRDataset(ddr_dir=cfg.DDR_DIR, split="all", transform=eval_tf, filter_ungradable=True)
        datasets["DDR"] = DataLoader(ddr_ds, batch_size=eval_bs, shuffle=False,
                                     num_workers=num_w, pin_memory=True)

    # DeepDRiD val dùng đúng loader, batch size và transform như Table 1 để đảm bảo cùng điều kiện
    val_tf = get_eval_transforms(cfg.IMAGE_SIZE, cfg.CROP_CIRCLE)
    deepdrid_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)
    deepdrid_loader = DataLoader(deepdrid_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                                 num_workers=cfg.NUM_WORKERS, pin_memory=True)

    # Caching kết quả từng seed/dataset để có thể RESUME ngay lập tức nếu bị gián đoạn
    cache_path = os.path.join(cfg.OUTPUT_DIR, "table2_cache.json")
    table2_cache = {}
    if not no_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                table2_cache = json.load(f)
            print(f"  [CACHE] Đã tìm thấy {cache_path} ({len(table2_cache)} kết quả đã đánh giá trước đó).")
        except Exception as e:
            print(f"  [WARN] Không thể nạp cache Table 2: {e}")
            table2_cache = {}
    elif no_cache:
        print("  [FRESH] Cờ --no_cache được bật: Đánh giá lại toàn bộ từ đầu, không đọc cache cũ.")

    def _save_t2_cache():
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(table2_cache, f, indent=2)
        except Exception:
            pass

    new_rows_with_keys = []
    total_datasets = len(datasets) + 1
    current_df = existing_df

    for display_name, bl_key, mode in method_configs:
        if selected_models != "all" and bl_key not in selected_models:
            print(f"  [SKIP] {display_name} ({bl_key}) không thuộc --models, giữ nguyên kết quả cũ.")
            continue

        scores_by_dataset = {d: [] for d in ["DeepDRiD"] + list(datasets.keys())}

        for seed in seeds:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            print(f"\n  [{display_name}] | Seed={seed}", flush=True)

            # 1. DeepDRiD
            deepdrid_key = f"{bl_key}_s{seed}_DeepDRiD"
            if deepdrid_key in table2_cache:
                qwk_val = float(table2_cache[deepdrid_key])
                scores_by_dataset["DeepDRiD"].append(qwk_val)
                print(f"    [1/{total_datasets}] ⚡ [CACHED] DeepDRiD (s{seed}) | QWK = {qwk_val:.4f}", flush=True)
            else:
                if mode == "dvec":
                    model = load_dvec_plus(seed, device)
                    if model is None: continue
                    print(f"    [1/{total_datasets}] Đang đánh giá DeepDRiD val ({len(deepdrid_ds)} pairs)...", flush=True)
                    res = infer_dvec_plus(model, deepdrid_loader, device, desc=f"DeepDRiD (s{seed})")
                else:
                    model = load_baseline(bl_key, seed, device)
                    if model is None: continue
                    print(f"    [1/{total_datasets}] Đang đánh giá DeepDRiD val ({len(deepdrid_ds)} pairs)...", flush=True)
                    if mode == "dual_baseline":
                        res = infer_dual_view_baseline(model, deepdrid_loader, device, desc=f"DeepDRiD (s{seed})")
                    else:
                        res = infer_single_view(model, deepdrid_loader, device,
                                                use_mc=(mode == "mc"), desc=f"DeepDRiD (s{seed})")

                qwk_val = compute_qwk(res['y_true'], res['y_pred'])
                scores_by_dataset["DeepDRiD"].append(qwk_val)
                table2_cache[deepdrid_key] = qwk_val
                _save_t2_cache()
                print(f"      ✓ Xong DeepDRiD | QWK = {qwk_val:.4f}", flush=True)

            # 2. External datasets (APTOS, IDRiD, DDR)
            model_loaded = None
            for idx, (dname, dloader) in enumerate(datasets.items(), 2):
                cache_key = f"{bl_key}_s{seed}_{dname}"
                if cache_key in table2_cache:
                    qwk_ext = float(table2_cache[cache_key])
                    scores_by_dataset[dname].append(qwk_ext)
                    print(f"    [{idx}/{total_datasets}] ⚡ [CACHED] {dname} (s{seed}) | QWK = {qwk_ext:.4f}", flush=True)
                    continue

                if model_loaded is None:
                    if mode == "dvec":
                        model_loaded = load_dvec_plus(seed, device)
                    else:
                        model_loaded = load_baseline(bl_key, seed, device)

                if model_loaded is None:
                    continue

                print(f"    [{idx}/{total_datasets}] Đang đánh giá {dname} ({len(dloader.dataset)} images)...", flush=True)
                if mode == "dvec":
                    res_ext = _infer_dvec_single_fallback(model_loaded, dloader, device, desc=f"{dname} (s{seed})")
                elif mode == "dual_baseline":
                    res_ext = infer_dual_view_baseline(model_loaded, dloader, device, desc=f"{dname} (s{seed})")
                else:
                    res_ext = infer_single_view(model_loaded, dloader, device,
                                                use_mc=(mode == "mc"), desc=f"{dname} (s{seed})")

                qwk_ext = compute_qwk(res_ext['y_true'], res_ext['y_pred'])
                scores_by_dataset[dname].append(qwk_ext)
                table2_cache[cache_key] = qwk_ext
                _save_t2_cache()
                print(f"      ✓ Xong {dname} | QWK = {qwk_ext:.4f}", flush=True)

        if not scores_by_dataset["DeepDRiD"]:
            print(f"  [SKIP] No checkpoints found for {display_name}")
            continue

        row = {"Method": display_name}
        for dname, s_list in scores_by_dataset.items():
            if len(s_list) > 1:
                row[f"{dname}_QWK"] = f"{np.mean(s_list):.4f} ± {np.std(s_list):.4f}"
            elif len(s_list) == 1:
                row[f"{dname}_QWK"] = f"{s_list[0]:.4f}"
            else:
                row[f"{dname}_QWK"] = "N/A"
        new_rows_with_keys.append((row, bl_key))

        # Lưu ngay lập tức sau mỗi phương pháp hoàn thành (không sợ mất kết quả nếu gián đoạn)
        current_df = update_table_df(current_df, [(row, bl_key)])
        save_table(current_df, "Table2_CrossDataset", cfg.OUTPUT_DIR,
                   "Cross-dataset generalization (QWK). Zero-shot evaluation.")
        print(f"  [SAVED] Đã lưu tiến độ Table 2 cho '{display_name}' vào CSV & MD.", flush=True)

    return current_df


@torch.no_grad()
def _infer_dvec_single_fallback(dvec_model, loader, device, desc=""):
    """
    Inference DVEC-Net+ trên single-view dataset (APTOS, IDRiD, DDR).
    Dùng view giả: img1 = img2, q1 = q2 = 0.8 (giả định chất lượng tốt).
    """
    all_probs, all_preds, all_labels, all_u = [], [], [], []
    fake_q = torch.tensor([[0.8]], dtype=torch.float32).to(device)
    total_batches = len(loader)

    for b_idx, batch in enumerate(loader):
        imgs = batch[0].to(device, non_blocking=True)
        labels = batch[-1]

        B = imgs.shape[0]
        q = fake_q.expand(B, 1)

        with autocast_ctx(device, enabled=cfg.USE_AMP):
            out = dvec_model(imgs, imgs, q, q)

        probs = np.nan_to_num(out["probs_fused"].detach().cpu().numpy(), nan=1.0 / cfg.NUM_CLASSES)
        all_probs.append(probs)
        all_preds.append(probs.argmax(axis=1))
        all_labels.append(labels.numpy() if hasattr(labels, 'numpy') else np.array(labels))
        u_arr = out["u_model"].detach().cpu().numpy() if isinstance(out.get("u_model", None), torch.Tensor) else np.zeros(len(labels), dtype=np.float32)
        all_u.append(np.nan_to_num(u_arr, nan=0.5, posinf=1.0, neginf=0.0))

        if desc and ((b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches):
            print(f"      [{desc}] Batch {b_idx + 1}/{total_batches} ({100*(b_idx + 1)/total_batches:.1f}%)", flush=True)

    return {
        "y_probs": np.concatenate(all_probs),
        "y_pred" : np.concatenate(all_preds),
        "y_true" : np.concatenate(all_labels),
        "u_model": np.concatenate(all_u),
    }


# ============================================================
# Table 3: Uncertainty Quality Metrics
# ============================================================

def build_table3(seeds, device, selected_models="all"):
    """Table 3: Validate novelty claims của DVEC-Net+."""
    print("\n" + "="*70)
    print("  TABLE 3: UNCERTAINTY QUALITY METRICS")
    print("="*70)

    csv_path = os.path.join(cfg.OUTPUT_DIR, "Table3_UncertaintyQuality.csv")
    existing_df = None
    if os.path.exists(csv_path):
        try:
            existing_df = pd.read_csv(csv_path, keep_default_na=False)
            print(f"  [FOUND] Đã tìm thấy {csv_path} ({len(existing_df)} dòng hiện có)")
        except Exception as e:
            print(f"  [WARN] Không thể đọc {csv_path}: {e}")
            existing_df = None

    method_configs = [
        ("CNN+Softmax", "B1", "single"),
        ("Single EDL",  "B2", "single"),
        ("MC-Dropout",  "B5", "mc"),
        ("DVEC-Net v1", "B4", "dual_baseline"),
        ("DVEC-Net+",   "DVEC", "dvec"),
    ]

    active_configs = [c for c in method_configs if (selected_models == "all" or c[1] in selected_models)]
    if not active_configs:
        print("  [SKIP] Không có mô hình nào trong Table 3 thuộc --models.")
        return existing_df

    val_tf = get_eval_transforms(cfg.IMAGE_SIZE, cfg.CROP_CIRCLE)
    val_ds = DeepDRiDPairsDataset(cfg.DEEPDRID_DIR, split="validation", transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=True)

    new_rows_with_keys = []
    for display_name, bl_key, mode in method_configs:
        if selected_models != "all" and bl_key not in selected_models:
            print(f"  [SKIP] {display_name} ({bl_key}) không thuộc --models, giữ nguyên kết quả cũ.")
            continue

        print(f"\n  Evaluating {display_name} across {len(seeds)} seeds ...")
        seed_ece = []
        seed_rc = []
        seed_rho = []
        seed_mw_p = []
        seed_auroc_qual = []
        seed_pearson_ortho = []
        last_sig = "n.s."

        for seed in seeds:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            print(f"    Seed={seed} ...", flush=True)
            if mode == "dvec":
                model = load_dvec_plus(seed, device)
                if model is None: continue
                res = infer_dvec_plus(model, val_loader, device)
            elif mode == "mc":
                model = load_baseline(bl_key, seed, device)
                if model is None: continue
                res = infer_single_view(model, val_loader, device, use_mc=True)
            elif mode == "single":
                model = load_baseline(bl_key, seed, device)
                if model is None: continue
                res = infer_single_view(model, val_loader, device)
            else:
                model = load_baseline(bl_key, seed, device)
                if model is None: continue
                res = infer_dual_view_baseline(model, val_loader, device)

            # ECE và RC-AUROC (error detection)
            m = eval_on_dataset(res)
            seed_ece.append(m["ECE"])
            seed_rc.append(m["RC_AUROC"])

            # Uncertainty metrics
            u_clin  = res.get("u_clinical", np.zeros(len(res["y_true"])))
            u_qual  = res.get("u_quality",  np.zeros(len(res["y_true"])))
            q_gap   = res.get("quality_gap", np.zeros(len(res["y_true"])))
            y_true  = res["y_true"]

            from utils.uncertainty_validation import (
                test_spearman_clinical_boundary,
                test_mannwhitney_easy_vs_borderline,
                test_quality_auroc,
                test_orthogonality,
            )

            t1 = test_spearman_clinical_boundary(u_clin, y_true)
            t2 = test_mannwhitney_easy_vs_borderline(u_clin, y_true)
            t3 = test_quality_auroc(u_qual, q_gap)
            t4 = test_orthogonality(u_clin, q_gap)

            seed_rho.append(t1["rho"])
            last_sig = t1["significance"]

            if "p_one_sided" in t2 and t2["p_one_sided"] is not None and not np.isnan(t2["p_one_sided"]):
                seed_mw_p.append(t2["p_one_sided"])
            if "AUROC" in t3 and t3["AUROC"] is not None and not np.isnan(t3["AUROC"]):
                seed_auroc_qual.append(t3["AUROC"])
            if "pearson_r" in t4 and t4["pearson_r"] is not None and not np.isnan(t4["pearson_r"]):
                seed_pearson_ortho.append(t4["pearson_r"])

        def fmt_stat(vals, decimals=4):
            if not vals:
                return "N/A"
            if len(vals) > 1:
                return f"{np.mean(vals):.{decimals}f} ± {np.std(vals):.{decimals}f}"
            return f"{vals[0]:.{decimals}f}"

        if not seed_ece:
            print(f"  [SKIP] No checkpoints found for {display_name}")
            continue

        rho_display = f"{fmt_stat(seed_rho, decimals=3)} {last_sig}" if seed_rho else "N/A"

        row = {
            "Method"        : display_name,
            "ECE↓"          : fmt_stat(seed_ece, decimals=4),
            "RC-AUROC↑"     : fmt_stat(seed_rc, decimals=4),
            "Spearman_ρ"    : rho_display,
            "MW_p-value"    : fmt_stat(seed_mw_p, decimals=4),
            "AUROC_quality" : fmt_stat(seed_auroc_qual, decimals=3),
            "Pearson_ortho" : fmt_stat(seed_pearson_ortho, decimals=3),
        }
        new_rows_with_keys.append((row, bl_key))
        print(f"  → ECE={row['ECE↓']}  RC-AUROC={row['RC-AUROC↑']}  ρ={rho_display}")

    if not new_rows_with_keys:
        return existing_df

    updated_df = update_table_df(existing_df, new_rows_with_keys)
    return updated_df


# ============================================================
# Table 4: Computational Efficiency
# ============================================================

def build_table4(device, selected_models="all"):
    """Table 4: Latency benchmark."""
    from utils.benchmark_latency import benchmark_model_latency, count_parameters
    print("\n" + "="*70)
    print("  TABLE 4: COMPUTATIONAL EFFICIENCY")
    print("="*70, flush=True)

    csv_path = os.path.join(cfg.OUTPUT_DIR, "Table4_Efficiency.csv")
    existing_df = None
    if os.path.exists(csv_path):
        try:
            existing_df = pd.read_csv(csv_path, keep_default_na=False)
            print(f"  [FOUND] Đã tìm thấy {csv_path} ({len(existing_df)} dòng hiện có)")
        except Exception as e:
            print(f"  [WARN] Không thể đọc {csv_path}: {e}")
            existing_df = None

    models_to_test = [
        ("CNN+Softmax",   "B1",   SoftmaxCNN(num_classes=5, pretrained=False), False),
        ("Single EDL",    "B2",   SingleViewEDL(num_classes=5, pretrained=False), False),
        ("Dual-View Avg", "B3",   DualViewAverageFusion(num_classes=5, pretrained=False), False),
        ("Dual-View DS",  "B4",   DualViewDSnoDisentangle(num_classes=5, pretrained=False), False),
        ("MC-Dropout×20", "B5",   MCDropoutModel(num_classes=5, num_samples=20), True),
        ("Deep Ens.×5",   "B6",   DeepEnsemble([SingleViewEDL(num_classes=5, pretrained=False) for _ in range(5)]), False),
        ("DVEC-Net+",     "DVEC", DVECNetPlus(num_classes=5, pretrained=False), False),
    ]

    new_rows_with_keys = []
    for name, bl_key, model, is_mc in models_to_test:
        if selected_models != "all" and bl_key not in selected_models:
            print(f"  [SKIP] {name} ({bl_key}) không thuộc --models, giữ nguyên kết quả cũ.")
            continue

        total_p, _ = count_parameters(model)
        bench = benchmark_model_latency(model, input_size=(1, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), device=str(device), is_mc_dropout=is_mc)
        row = {
            "Method"          : name,
            "Params (M)"      : f"{total_p:.2f}",
            "Latency (ms)"    : f"{bench['latency_ms']:.2f} ± {bench['latency_std']:.2f}",
            "FPS"             : f"{bench['fps']:.1f}",
            "VRAM (MB)"       : f"{bench['peak_vram_mb']:.0f}" if bench['peak_vram_mb'] > 0 else "N/A",
            "Single-pass UQ"  : "Yes" if "Dropout" not in name and "Ens" not in name and "Softmax" not in name else "No",
        }
        new_rows_with_keys.append((row, bl_key))
        print(f"  {name}: {bench['latency_ms']:.2f}ms, {bench['fps']:.1f}fps", flush=True)

    if not new_rows_with_keys:
        return existing_df

    updated_df = update_table_df(existing_df, new_rows_with_keys)
    return updated_df


# ============================================================
# Save tables
# ============================================================

def save_table(df, name, output_dir, caption=""):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{name}.csv")
    md_path  = os.path.join(output_dir, f"{name}.md")

    df.to_csv(csv_path, index=False, encoding="utf-8")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {name.replace('_', ' ')}\n\n")
        if caption:
            f.write(f"*{caption}*\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")

    print(f"  Saved: {csv_path}")
    print(f"         {md_path}")
    return csv_path, md_path


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="DVEC-Net+ Full Evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--tables", nargs="+", default=["1", "2", "3", "4"],
                        help="Which tables to generate (1 2 3 4 or all)")
    parser.add_argument("-m", "--models", nargs="+", default=["all"],
                        help="Chỉ định mô hình cần đánh giá và ghi đè vào bảng (vd: --models DVEC hoặc --models B1 B5). Mặc định 'all' để đánh giá toàn bộ.")
    parser.add_argument("--device", type=str, default=cfg.DEVICE)
    parser.add_argument("--image_size", type=int, default=None,
                        help="Override image size (mặc định theo config: 384)")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size (mặc định theo config: 16)")
    parser.add_argument("--no_cache", action="store_true",
                        help="Bỏ qua mọi cache cũ, chạy đánh giá tươi mới 100%% từ đầu từ checkpoint")
    args = parser.parse_args()

    if args.image_size:
        cfg.IMAGE_SIZE = args.image_size
    if args.batch_size:
        cfg.BATCH_SIZE = args.batch_size

    device = torch.device(args.device)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    tables = args.tables if "all" not in args.tables else ["1", "2", "3", "4"]
    selected_models = normalize_selected_models(args.models)

    print(f"\nDVEC-Net+ EVALUATION PIPELINE")
    print(f"Seeds: {args.seeds} | Device: {device}")
    print(f"Tables: {tables}")
    print(f"Models: {selected_models}")
    print(f"Fresh: {args.no_cache} (no_cache)")
    print(f"Image Size: {cfg.IMAGE_SIZE} | Batch Size: {cfg.BATCH_SIZE}")
    print(f"Output dir: {cfg.OUTPUT_DIR}")

    generated = []

    if "1" in tables:
        df1 = build_table1(args.seeds, device, selected_models=selected_models)
        if df1 is not None and len(df1) > 0:
            save_table(df1, "Table1_Ablation",
                      cfg.OUTPUT_DIR,
                      "Ablation study on DeepDRiD validation set. Mean ± Std over seeds.")
            generated.append("Table 1")

    if "2" in tables:
        df2 = build_table2(args.seeds, device, selected_models=selected_models, no_cache=args.no_cache)
        if df2 is not None and len(df2) > 0:
            save_table(df2, "Table2_CrossDataset",
                      cfg.OUTPUT_DIR,
                      "Cross-dataset generalization (QWK). Zero-shot evaluation.")
            generated.append("Table 2")

    if "3" in tables:
        df3 = build_table3(args.seeds, device, selected_models=selected_models)
        if df3 is not None and len(df3) > 0:
            save_table(df3, "Table3_UncertaintyQuality",
                      cfg.OUTPUT_DIR,
                      "Uncertainty quality metrics validating disentanglement claims.")
            generated.append("Table 3")

    if "4" in tables:
        df4 = build_table4(device, selected_models=selected_models)
        if df4 is not None and len(df4) > 0:
            save_table(df4, "Table4_Efficiency",
                      cfg.OUTPUT_DIR,
                      "Computational efficiency comparison.")
            generated.append("Table 4")

    print(f"\n{'='*70}")
    print(f"  HOÀN THÀNH! Đã cập nhật/tạo: {', '.join(generated)}")
    print(f"  Output: {cfg.OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
