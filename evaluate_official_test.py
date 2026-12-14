"""
evaluate_official_test.py
=========================
Unified, zero-leakage evaluation on the Official DeepDRiD Held-Out Test Set
(Online-Challenge1&2-Evaluation: 100 patients, 200 dual-view pairs) using
image-predicted quality q_hat (zero oracle metadata at test time).

Generates consistent numbers across ALL main & ablation tables:
  * Table 1 (outputs/Table1_Ablation.csv/.md):
      B1 Softmax, B2 Single EDL, B3 Dual Avg, B4 Dual DS, B5 MC-Dropoutx20,
      B6 Deep Ensemblex5 (with patient-bootstrap std & 95% CI),
      B7 Dual-View CORAL (1-to-1 ordinal baseline),
      DVEC-Net+ (Ours, learned q_hat) + reference row DVEC-Net+ (oracle q).
  * Table 5 (outputs/module_ablation/Table5_ComponentAblation.csv/.md):
      Full DVEC-Net+ vs wo_gating, wo_oet, wo_qaes, wo_ortho, wo_qwk on Official Test.
  * Table B (outputs/backbone_ablation/TableB_BackboneEval.csv/.md):
      EfficientNet-B4, ConvNeXt-Tiny, Swin-Tiny on Official Test.
  * Raw JSONs in outputs/ for reliability & risk-coverage plotting (plot_figures.py).
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from eval_common import (
    cfg, EvalPairs, make_loader, default_eval_transform,
    load_quality_regressor, load_dvec, load_baseline,
    infer_quality, infer_dvec_with_q, infer_baseline_loader,
    compute_brier, patient_bootstrap_ci, paired_cluster_bootstrap_pvalue,
    holm_bonferroni, md_table,
)
from utils.metrics import compute_qwk, compute_accuracy, compute_auc, compute_ece
from utils.selective_prediction import compute_error_detection_auroc, compute_risk_coverage_curve


def _seed_metrics(y, probs, pred, u):
    return {
        "QWK": compute_qwk(y, pred),
        "Acc": compute_accuracy(y, pred),
        "AUC": compute_auc(y, probs, cfg.NUM_CLASSES),
        "ECE": compute_ece(y, probs),
        "Brier": compute_brier(y, probs),
        "RC_AUROC": compute_error_detection_auroc(y, pred, u),
    }


def evaluate_table1_and_plots(seeds, device, out_dir, ds, loader, q_learned, q_oracle):
    meta = ds.meta()
    y = meta["y"]
    patients = meta["patient"]

    specs = [
        ("B1: CNN+Softmax", "B1"),
        ("B2: Single-view EDL", "B2"),
        ("B3: Dual-view Avg Fusion", "B3"),
        ("B4: Dual-view DS", "B4"),
        ("B5: MC-Dropout×20", "B5"),
        ("B7: Dual-view CORAL", "B7"),
        ("DVEC-Net+ (Ours, learned q̂)", "DVEC_LEARNED"),
        ("DVEC-Net+ (oracle q, ref.)", "DVEC_ORACLE"),
    ]

    per_method_preds = {}
    per_method_probs = {}
    b2_seed_probs = []
    rows = []
    plot_cache = {}
    dvec_seed0_dump = None

    for label, key in specs:
        seed_ms = []
        s_preds, s_probs, s_u = [], [], []
        for idx, s in enumerate(seeds):
            if key == "DVEC_LEARNED":
                m = load_dvec(s, device)
                if m is None:
                    continue
                out = infer_dvec_with_q(m, loader, q_learned["q1_used"], q_learned["q2_used"], device)
                del m
                if idx == 0:
                    dvec_seed0_dump = {
                        "y_true": y.tolist(),
                        "y_pred": out["pred"].tolist(),
                        "y_probs": out["probs"].tolist(),
                        "u_model": out["u_model"].tolist(),
                        "u_clinical": out["u_clinical"].tolist(),
                        "u_quality": q_learned["u_opt"].tolist(),
                        "quality_gap": q_learned["q_gap_used"].tolist(),
                    }
            elif key == "DVEC_ORACLE":
                m = load_dvec(s, device)
                if m is None:
                    continue
                out = infer_dvec_with_q(m, loader, q_oracle["q1_used"], q_oracle["q2_used"], device)
                del m
            else:
                m = load_baseline(key, s, device)
                if m is None:
                    continue
                out = infer_baseline_loader(m, key, loader, q_learned["q1_used"], q_learned["q2_used"], device)
                del m
                if key == "B2":
                    b2_seed_probs.append(out["probs"])

            seed_ms.append(_seed_metrics(y, out["probs"], out["pred"], out["u_model"]))
            s_preds.append(out["pred"])
            s_probs.append(out["probs"])
            s_u.append(out["u_model"])

        if not seed_ms:
            print(f"  [SKIP] {label}: checkpoint not found.")
            continue

        per_method_preds[key] = np.stack(s_preds, axis=0)   # (S, N)
        per_method_probs[key] = np.mean(s_probs, axis=0)    # (N, K)

        # Save seed-0 prediction dict for utils/plot_figures.py compatibility
        short_name = {
            "B1": "CNN+Softmax", "B2": "Single EDL", "B3": "Dual Avg",
            "B4": "DVEC-Net v1", "B5": "MC-Dropout", "B7": "Dual CORAL",
            "DVEC_LEARNED": "DVEC-Net+",
        }.get(key)
        if short_name:
            rc = compute_risk_coverage_curve(y, s_preds[0], s_u[0])
            plot_cache[short_name] = {
                "y_true": y.tolist(),
                "y_pred": s_preds[0].tolist(),
                "y_probs": s_probs[0].tolist(),
                "u_model": s_u[0].tolist(),
                **rc,
            }

        def mean_qwk_fn(sel, arr=per_method_preds[key]):
            return float(np.mean([compute_qwk(y[sel], arr[k, sel]) for k in range(arr.shape[0])]))

        _, ci_lo, ci_hi = patient_bootstrap_ci(patients, mean_qwk_fn, n_boot=1000, seed=42)
        df_m = pd.DataFrame(seed_ms)
        rows.append({
            "_key": key,
            "Method": label,
            "QWK": f"{df_m['QWK'].mean():.4f} ± {df_m['QWK'].std(ddof=0):.4f}",
            "QWK [95% CI]": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            "Acc": f"{df_m['Acc'].mean():.4f} ± {df_m['Acc'].std(ddof=0):.4f}",
            "AUC": f"{df_m['AUC'].mean():.4f} ± {df_m['AUC'].std(ddof=0):.4f}",
            "ECE": f"{df_m['ECE'].mean():.4f} ± {df_m['ECE'].std(ddof=0):.4f}",
            "Brier": f"{df_m['Brier'].mean():.4f} ± {df_m['Brier'].std(ddof=0):.4f}",
            "RC_AUROC": f"{df_m['RC_AUROC'].mean():.4f} ± {df_m['RC_AUROC'].std(ddof=0):.4f}",
        })
        print(f"  [Table 1] {label:30s} | QWK={rows[-1]['QWK']} | ECE={rows[-1]['ECE']}", flush=True)

    # B6: Deep Ensemble x5 with proper patient-cluster bootstrap std & CI (never 0.0000!)
    if len(b2_seed_probs) >= 2:
        ens_probs = np.mean(b2_seed_probs, axis=0)
        ens_pred = ens_probs.argmax(axis=1)
        ens_u = -np.sum(ens_probs * np.log(np.clip(ens_probs, 1e-8, 1.0)), axis=1) / np.log(cfg.NUM_CLASSES)
        m_ens = _seed_metrics(y, ens_probs, ens_pred, ens_u)
        qwk_std, ci_lo, ci_hi = patient_bootstrap_ci(
            patients, lambda sel: compute_qwk(y[sel], ens_pred[sel]), n_boot=1000, seed=42
        )
        acc_std, _, _ = patient_bootstrap_ci(patients, lambda sel: compute_accuracy(y[sel], ens_pred[sel]), n_boot=500)
        auc_std, _, _ = patient_bootstrap_ci(patients, lambda sel: compute_auc(y[sel], ens_probs[sel], cfg.NUM_CLASSES), n_boot=500)
        ece_std, _, _ = patient_bootstrap_ci(patients, lambda sel: compute_ece(y[sel], ens_probs[sel]), n_boot=500)
        brier_std, _, _ = patient_bootstrap_ci(patients, lambda sel: compute_brier(y[sel], ens_probs[sel]), n_boot=500)
        rc_std, _, _ = patient_bootstrap_ci(patients, lambda sel: compute_error_detection_auroc(y[sel], ens_pred[sel], ens_u[sel]), n_boot=500)
        per_method_preds["B6"] = ens_pred[None, :]
        rc_ens = compute_risk_coverage_curve(y, ens_pred, ens_u)
        plot_cache["Deep Ensemble"] = {
            "y_true": y.tolist(), "y_pred": ens_pred.tolist(),
            "y_probs": ens_probs.tolist(), "u_model": ens_u.tolist(),
            **rc_ens,
        }
        ens_row = {
            "_key": "B6",
            "Method": "B6: Deep Ensemble×5 (boot.)",
            "QWK": f"{m_ens['QWK']:.4f} ± {qwk_std:.4f}",
            "QWK [95% CI]": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            "Acc": f"{m_ens['Acc']:.4f} ± {acc_std:.4f}",
            "AUC": f"{m_ens['AUC']:.4f} ± {auc_std:.4f}",
            "ECE": f"{m_ens['ECE']:.4f} ± {ece_std:.4f}",
            "Brier": f"{m_ens['Brier']:.4f} ± {brier_std:.4f}",
            "RC_AUROC": f"{m_ens['RC_AUROC']:.4f} ± {rc_std:.4f}",
        }
        # Insert B6 right before B7 / DVEC
        insert_pos = next((i for i, r in enumerate(rows) if r["_key"] in ("B7", "DVEC_LEARNED")), len(rows))
        rows.insert(insert_pos, ens_row)

    # Paired patient-cluster bootstrap p-values (Holm-Bonferroni adjusted) vs DVEC_LEARNED
    if "DVEC_LEARNED" in per_method_preds:
        ours_arr = per_method_preds["DVEC_LEARNED"]
        comp_indices, raw_ps = [], []
        for i, r in enumerate(rows):
            k = r["_key"]
            if k in ("DVEC_LEARNED", "DVEC_ORACLE") or k not in per_method_preds:
                r["p-value vs Ours (Holm)"] = "-"
                continue
            other_arr = per_method_preds[k]

            def diff_fn(sel, a=ours_arr, b=other_arr):
                qa = np.mean([compute_qwk(y[sel], a[s, sel]) for s in range(a.shape[0])])
                qb = np.mean([compute_qwk(y[sel], b[s, sel]) for s in range(b.shape[0])])
                return float(qa - qb)

            raw_ps.append(paired_cluster_bootstrap_pvalue(patients, diff_fn, n_boot=1500, seed=100 + i))
            comp_indices.append(i)

        adj_ps = holm_bonferroni(raw_ps) if raw_ps else []
        for idx_row, p_adj in zip(comp_indices, adj_ps):
            rows[idx_row]["p-value vs Ours (Holm)"] = f"{p_adj:.4f}"

    for r in rows:
        r.pop("_key", None)

    df1 = pd.DataFrame(rows)
    df1.to_csv(os.path.join(out_dir, "Table1_Ablation.csv"), index=False)
    note = (
        f"*Official DeepDRiD Held-Out Test Set (`Online-Challenge1&2-Evaluation`: {len(y)} pairs from "
        f"{len(np.unique(patients))} patients). Mean ± Std across {len(seeds)} seeds; 95% CIs and "
        "Holm-adjusted paired p-values computed via patient-cluster bootstrap. All test-time quality "
        "inputs predicted from images (`quality_regressor_best.pt`) except the explicit oracle reference row.*"
    )
    with open(os.path.join(out_dir, "Table1_Ablation.md"), "w", encoding="utf-8") as f:
        f.write(md_table(df1, "Table 1: Main Diagnostic & Calibration Benchmark (Official Test Set)", note))

    if plot_cache:
        with open(os.path.join(out_dir, "methods_val_results.json"), "w", encoding="utf-8") as f:
            json.dump(plot_cache, f)
    if dvec_seed0_dump:
        with open(os.path.join(out_dir, f"dvec_plus_seed{seeds[0]}_val_results.json"), "w", encoding="utf-8") as f:
            json.dump(dvec_seed0_dump, f)

    return df1


def _resolve_ablation_ckpt(code: str, seed: int, out_dir: str, extra_dir: str = None) -> str:
    fname = f"dvec_ablation_{code}_seed{seed}_best.pt"
    cand_dirs = [
        extra_dir,
        os.environ.get("ABLATION_CKPT_DIR"),
        os.path.join(ROOT, "module_ablation", "checkpoints"),
        os.path.join(out_dir, "module_ablation", "checkpoints"),
        "/data/thaimq/DiabeticRetinopathy/outputs/module_ablation/checkpoints",
        "/data/thaimq/DiabeticRetinopathy/module_ablation/checkpoints",
        cfg.CHECKPOINT_DIR,
    ]
    for d in cand_dirs:
        if d:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                return p
    return os.path.join(ROOT, "module_ablation", "checkpoints", fname)


def evaluate_table5_ablation(seeds, device, out_dir, ds, loader, q_learned, ab_ckpt_dir: str = None):
    meta = ds.meta()
    y = meta["y"]
    variants = [
        ("full", "Full DVEC-Net+ (Proposed)", {}),
        ("wo_gating", "w/o Quality Gating", {"use_gating": False}),
        ("wo_oet", "w/o OET (Categorical EDL)", {"use_oet": False}),
        ("wo_qaes", "w/o Evidence Scaling", {"use_qaes": False}),
        ("wo_ortho", "w/o L_ortho", {}),
        ("wo_qwk", "w/o L_qwk", {}),
    ]

    # Pre-compute 5-seed ensemble disagreement of Full DVEC-Net+ as clean external clinical reference
    full_exp = []
    for s in seeds:
        m = load_dvec(s, device)
        if m is not None:
            o = infer_dvec_with_q(m, loader, q_learned["q1_used"], q_learned["q2_used"], device)
            full_exp.append(o["probs"] @ np.arange(cfg.NUM_CLASSES))
            del m
    ens_disagree = np.std(full_exp, axis=0) if len(full_exp) > 1 else np.zeros_like(y, dtype=float)

    rows = []
    base_qwk = None
    for code, desc, kw in variants:
        ms = []
        for s in seeds:
            cpath = (
                os.path.join(cfg.CHECKPOINT_DIR, f"dvec_plus_seed{s}_best.pt")
                if code == "full"
                else _resolve_ablation_ckpt(code, s, out_dir, ab_ckpt_dir)
            )
            m = load_dvec(s, device, ckpt_path=cpath, **kw)
            if m is None:
                continue
            out = infer_dvec_with_q(m, loader, q_learned["q1_used"], q_learned["q2_used"], device)
            del m
            r_ortho = spearmanr(out["u_clinical"], q_learned["q_gap_used"])[0]
            rho_dis = spearmanr(out["u_clinical"], ens_disagree)[0] if len(full_exp) > 1 else np.nan
            ms.append({
                "QWK": compute_qwk(y, out["pred"]),
                "Acc": compute_accuracy(y, out["pred"]),
                "AUC": compute_auc(y, out["probs"], cfg.NUM_CLASSES),
                "ECE": compute_ece(y, out["probs"]),
                "Ortho": 0.0 if np.isnan(r_ortho) else float(r_ortho),
                "Rho_dis": 0.0 if np.isnan(rho_dis) else float(rho_dis),
            })
        if not ms:
            continue
        df_m = pd.DataFrame(ms)
        qwk_mean = df_m["QWK"].mean()
        if base_qwk is None:
            base_qwk = qwk_mean
        delta = "Baseline" if code == "full" else f"{qwk_mean - base_qwk:+.4f}"
        rows.append({
            "Variant": code,
            "Description": desc,
            "QWK": f"{qwk_mean:.4f} ± {df_m['QWK'].std(ddof=0):.4f}",
            "Delta_QWK": delta,
            "Accuracy": f"{df_m['Acc'].mean():.4f} ± {df_m['Acc'].std(ddof=0):.4f}",
            "AUC": f"{df_m['AUC'].mean():.4f} ± {df_m['AUC'].std(ddof=0):.4f}",
            "ECE": f"{df_m['ECE'].mean():.4f} ± {df_m['ECE'].std(ddof=0):.4f}",
            "Spearman_gap": f"{df_m['Ortho'].mean():.3f} ± {df_m['Ortho'].std(ddof=0):.3f}",
            "Spearman_disagree": f"{df_m['Rho_dis'].mean():.3f} ± {df_m['Rho_dis'].std(ddof=0):.3f}",
        })
        print(f"  [Table 5] {code:10s} | QWK={rows[-1]['QWK']} | ECE={rows[-1]['ECE']}", flush=True)

    if not rows:
        return None
    df5 = pd.DataFrame(rows)
    ab_out = os.path.join(out_dir, "module_ablation")
    os.makedirs(ab_out, exist_ok=True)
    df5.to_csv(os.path.join(ab_out, "Table5_ComponentAblation.csv"), index=False)
    with open(os.path.join(ab_out, "Table5_ComponentAblation.md"), "w", encoding="utf-8") as f:
        f.write(md_table(
            df5,
            "Table 5: Component-wise & Loss Ablation (Official Test Set, learned q̂)",
            "*Evaluated on the exact same Official Test Set and learned q̂ as Table 1 (100% consistent numbers).*",
        ))
    return df5


def evaluate_table_backbone(seeds, device, out_dir, ds, loader, q_learned):
    y = ds.meta()["y"]
    rows = []
    for bb, bb_label in (("efficientnet_b4", "EfficientNet-B4"),
                         ("convnext_tiny", "ConvNeXt-Tiny"),
                         ("swin_tiny", "Swin-Tiny")):
        for m_label, key in (("DVEC-Net+ (Ours)", "DVEC"),
                             ("CNN+Softmax (B1)", "B1"),
                             ("Single-view EDL (B2)", "B2")):
            ms = []
            for s in seeds:
                if key == "DVEC":
                    m = load_dvec(s, device, backbone_name=bb)
                    if m is None:
                        continue
                    out = infer_dvec_with_q(m, loader, q_learned["q1_used"], q_learned["q2_used"], device)
                else:
                    m = load_baseline(key, s, device, backbone_name=bb)
                    if m is None:
                        continue
                    out = infer_baseline_loader(m, key, loader, q_learned["q1_used"], q_learned["q2_used"], device)
                del m
                ms.append({
                    "QWK": compute_qwk(y, out["pred"]),
                    "Acc": compute_accuracy(y, out["pred"]),
                    "ECE": compute_ece(y, out["probs"]),
                })
            if not ms:
                continue
            df_m = pd.DataFrame(ms)
            rows.append({
                "Backbone": bb_label,
                "Method": m_label,
                "OfficialTest_QWK": f"{df_m['QWK'].mean():.4f} ± {df_m['QWK'].std(ddof=0):.4f}",
                "OfficialTest_Acc": f"{df_m['Acc'].mean():.4f} ± {df_m['Acc'].std(ddof=0):.4f}",
                "OfficialTest_ECE": f"{df_m['ECE'].mean():.4f} ± {df_m['ECE'].std(ddof=0):.4f}",
            })
            print(f"  [Table B] {bb_label:16s} | {m_label:20s} | QWK={rows[-1]['OfficialTest_QWK']}", flush=True)

    if not rows:
        return None
    dfb = pd.DataFrame(rows)
    bb_out = os.path.join(out_dir, "backbone_ablation")
    os.makedirs(bb_out, exist_ok=True)
    dfb.to_csv(os.path.join(bb_out, "TableB_BackboneEval.csv"), index=False)
    with open(os.path.join(bb_out, "TableB_BackboneEval.md"), "w", encoding="utf-8") as f:
        f.write(md_table(
            dfb,
            "Table B: Backbone Generalization on Official Test Set (learned q̂)",
            "*All backbones evaluated on Online-Challenge1&2-Evaluation with image-predicted q̂.*",
        ))
    return dfb


def main():
    ap = argparse.ArgumentParser(description="Evaluate Table 1, Table 5, and Table B on Official Test Set")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--device", default=cfg.DEVICE)
    ap.add_argument("--output_dir", default=cfg.OUTPUT_DIR)
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--max_pairs", type=int, default=None, help="Smoke-test cap only")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--skip_backbone", action="store_true")
    ap.add_argument("--skip_ablation", action="store_true")
    ap.add_argument("--only_ablation", action="store_true", help="Run only Table 5 ablation")
    ap.add_argument("--ablation_ckpt_dir", default=None, help="Directory with dvec_ablation_*_best.pt")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ds = EvalPairs(split="test", transform=default_eval_transform(args.image_size), max_pairs=args.max_pairs)
    loader = make_loader(ds, args.batch_size)

    q_reg = load_quality_regressor(args.device)
    if q_reg is None:
        print("  [WARN] quality_regressor_best.pt not found — using oracle q fallback.")
    else:
        meta = ds.meta()
        q_tmp = infer_quality(q_reg, loader, args.device)
        auroc_any = roc_auc_score(meta["bad_any"], q_tmp["u_opt"]) if len(np.unique(meta["bad_any"])) == 2 else np.nan
        mae_q = 0.5 * (np.mean(np.abs(q_tmp["q1_used"] - meta["q1_oracle"]))
                       + np.mean(np.abs(q_tmp["q2_used"] - meta["q2_oracle"])))
        print(f"  [Q-Regressor on Official Test] MAE(q̂)={mae_q:.4f} | AUROC(u_opt vs bad_any)={auroc_any:.4f}")

    q_learned = infer_quality(q_reg, loader, args.device)
    q_oracle = infer_quality(None, loader, args.device)
    del q_reg

    print("\n" + "=" * 70 + "\n  OFFICIAL TEST BENCHMARK (Online-Challenge1&2-Evaluation)\n" + "=" * 70)
    if args.only_ablation:
        evaluate_table5_ablation(args.seeds, args.device, args.output_dir, ds, loader, q_learned, args.ablation_ckpt_dir)
    else:
        evaluate_table1_and_plots(args.seeds, args.device, args.output_dir, ds, loader, q_learned, q_oracle)
        if not args.skip_ablation:
            evaluate_table5_ablation(args.seeds, args.device, args.output_dir, ds, loader, q_learned, args.ablation_ckpt_dir)
        if not args.skip_backbone:
            evaluate_table_backbone(args.seeds, args.device, args.output_dir, ds, loader, q_learned)
    print(f"\n  [DONE] Official test tables saved in {args.output_dir}")


if __name__ == "__main__":
    main()
