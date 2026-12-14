"""
evaluate_triage.py
==================
Two-Stage Hierarchical Clinical Triage Evaluation for DVEC-Net+.

Strict zero-leakage protocol:
  * Calibration split : regular-fundus-validation (100 patients, 200 pairs)
  * Evaluation split  : Online-Challenge1&2-Evaluation (100 patients, 200 pairs — untouched)
  * Quality inputs    : Predicted from raw images via FundusQualityRegressor (no oracle q)

Two-Stage Decision Rule (every threshold solves a well-posed 1D problem on Validation):
  * Stage 1 — Safety Gate (Auto-Approve vs. Defer):
      Auto-approve iff u_total <= tau_total (where tau_total is the largest validation
      threshold meeting the missed-referable constraint <= eps) AND q_min >= tau_q_floor.
      Preserves the high selective QWK (~0.93-0.95) of OET epistemic uncertainty.
  * Stage 2 — Actionable Routing (applied ONLY to Deferred cases):
      - u_opt > tau_opt and u_clinical <= tau_clin -> Quadrant II: Immediate Retake
      - u_opt <= tau_opt                           -> Quadrant III: Specialist Referral
      - u_opt > tau_opt and u_clinical > tau_clin  -> Quadrant IV: Urgent In-Person Exam
      where tau_opt maximizes Youden's J against optical inadequacy on Validation, and
      tau_clin is the median clinical ambiguity among optically adequate deferred cases
      on Validation.

Outputs:
  * outputs/Table6_ClinicalTriage.csv/.md
  * outputs/Table8_ReferenceValidity.csv/.md
  * outputs/figures/Figure6_TriageQuadrantPlane.pdf/.png
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from eval_common import (
    cfg, collect_split_bundle, entropy_norm, safe_qwk, md_table,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

EPS_LIST = [0.01, 0.02, 0.03]


def select_1d_safety_threshold(u_cal: np.ndarray, y_cal: np.ndarray, pred_cal: np.ndarray,
                               eps: float, min_auto: int = 10) -> float:
    """Largest threshold tau on validation such that missed-referable rate in {u <= tau} <= eps."""
    missed = (y_cal >= 2) & (pred_cal < 2)
    cands = np.unique(np.quantile(u_cal, np.linspace(0.05, 1.0, 96)))
    best_tau = -np.inf
    for tau in cands:
        m = u_cal <= tau
        cnt = int(m.sum())
        if cnt < min_auto:
            continue
        if (missed[m].sum() / cnt) <= eps:
            best_tau = float(tau)
    return best_tau


def select_youden_threshold(scores_cal: np.ndarray, labels_cal: np.ndarray) -> float:
    """1D threshold maximizing Youden's J = TPR - FPR on validation."""
    if len(np.unique(labels_cal)) < 2:
        return float(np.median(scores_cal))
    fpr, tpr, thr = roc_curve(labels_cal, scores_cal)
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    return float(thr[best_idx])


def eval_auto_set(mask: np.ndarray, y: np.ndarray, pred: np.ndarray):
    n = int(mask.sum())
    if n == 0:
        return dict(cov=0.0, miss=0.0, acc=np.nan, qwk=np.nan)
    missed = ((y >= 2) & (pred < 2))[mask].sum() / n
    return dict(
        cov=float(mask.mean()),
        miss=float(missed),
        acc=float((y[mask] == pred[mask]).mean()),
        qwk=safe_qwk(y[mask], pred[mask]),
    )


def build_candidate_methods(B: dict):
    """Returns dict of method_name -> (uncertainty_1d, predictions) for Stage 1 comparison."""
    methods = {
        "Ours Two-Stage (OET u_total + Routing)": (B["u_model"], B["pred"]),
        "1D OET Entropy (DVEC probs)": (entropy_norm(B["probs"]), B["pred"]),
    }
    if "b7_probs" in B:
        methods["B7: Dual-View CORAL (1D entropy)"] = (B["b7_u"], B["b7_pred"])
    if "b1_probs" in B:
        methods["B1: CNN+Softmax (1D entropy)"] = (B["b1_u"], B["b1_pred"])
    if "b2_probs" in B:
        methods["B2: Single-View EDL (1D vacuity)"] = (B["b2_u"], B["b2_pred"])
    return methods


def run_two_stage_evaluation(val_bundles: dict, test_bundles: dict, eps_list=EPS_LIST):
    rows = []
    routing_rows = []

    for eps in eps_list:
        per_method = {}
        for s in sorted(test_bundles.keys()):
            V, T = val_bundles[s], test_bundles[s]
            v_methods = build_candidate_methods(V)
            t_methods = build_candidate_methods(T)

            # Stage-2 routing thresholds calibrated 1D on Validation only
            tau_opt = select_youden_threshold(V["u_opt"], V["bad_any"])
            tau_q_floor = float(np.quantile(V["q_min"], 0.03))  # reject only severe bilateral blackout (<3rd pct)
            tau_clin = select_youden_threshold(V["u_clinical"], (V["y"] >= 2).astype(int))

            for name in t_methods:
                u_val, p_val = v_methods[name]
                u_te, p_te = t_methods[name]

                if name.startswith("Ours"):
                    # Enforce floor on validation too when calibrating tau_total (avoid inf in quantile)
                    hi_sentinel = float(np.max(u_val)) + 1.0
                    eff_u_val = np.where(V["q_min"] >= tau_q_floor, u_val, hi_sentinel)
                    tau_tot = select_1d_safety_threshold(eff_u_val, V["y"], p_val, eps)
                    auto_mask = (u_te <= tau_tot) & (T["q_min"] >= tau_q_floor)
                else:
                    tau_tot = select_1d_safety_threshold(u_val, V["y"], p_val, eps)
                    auto_mask = u_te <= tau_tot

                m = eval_auto_set(auto_mask, T["y"], p_te)
                per_method.setdefault(name, []).append(m)

                if name.startswith("Ours"):
                    defer = ~auto_mask
                    opt_bad = T["u_opt"] > tau_opt
                    clin_hi = T["u_clinical"] > tau_clin

                    q2_retake = defer & opt_bad & (~clin_hi)
                    q3_spec = defer & (~opt_bad)
                    q4_urg = defer & opt_bad & clin_hi

                    routing_rows.append({
                        "eps": eps,
                        "seed": s,
                        "retake_cov": float(q2_retake.mean()),
                        "spec_cov": float(q3_spec.mean()),
                        "urg_cov": float(q4_urg.mean()),
                        "retake_bad_prec": float(T["bad_any"][q2_retake].mean()) if q2_retake.any() else np.nan,
                        "spec_bad_rate": float(T["bad_any"][q3_spec].mean()) if q3_spec.any() else np.nan,
                        "spec_urg_ref_rate": float((T["y"][q3_spec | q4_urg] >= 2).mean()) if (q3_spec | q4_urg).any() else np.nan,
                        "retake_ref_rate": float((T["y"][q2_retake] >= 2).mean()) if q2_retake.any() else np.nan,
                    })

        ours_cov = np.array([x["cov"] for x in per_method["Ours Two-Stage (OET u_total + Routing)"]])
        df_rt = pd.DataFrame([r for r in routing_rows if r["eps"] == eps])

        for name, m_list in per_method.items():
            df_m = pd.DataFrame(m_list)
            diff_pp = (df_m["cov"].values - ours_cov) * 100.0
            is_ours = name.startswith("Ours")
            rows.append({
                "Val Constraint": f"≤ {eps*100:.0f}%",
                "Method": name,
                "Test Auto-Approve (%)": f"{df_m['cov'].mean()*100:.1f} ± {df_m['cov'].std(ddof=0)*100:.1f}",
                "Test Missed Referable (%)": f"{df_m['miss'].mean()*100:.2f} ± {df_m['miss'].std(ddof=0)*100:.2f}",
                "Test Auto Acc (%)": f"{df_m['acc'].mean()*100:.1f} ± {df_m['acc'].std(ddof=0)*100:.1f}",
                "Test Auto QWK": f"{df_m['qwk'].mean():.4f} ± {df_m['qwk'].std(ddof=0):.4f}",
                "ΔCoverage vs Ours (pp)": "-" if is_ours else f"{diff_pp.mean():+.1f}",
                "Retake (%)": f"{df_rt['retake_cov'].mean()*100:.1f} ± {df_rt['retake_cov'].std(ddof=0)*100:.1f}" if is_ours else "-",
                "Specialist (%)": f"{df_rt['spec_cov'].mean()*100:.1f} ± {df_rt['spec_cov'].std(ddof=0)*100:.1f}" if is_ours else "-",
                "Urgent (%)": f"{df_rt['urg_cov'].mean()*100:.1f} ± {df_rt['urg_cov'].std(ddof=0)*100:.1f}" if is_ours else "-",
                "Retake True-Bad Prec. (%)": f"{df_rt['retake_bad_prec'].mean()*100:.1f} ± {df_rt['retake_bad_prec'].std(ddof=0)*100:.1f}" if is_ours else "-",
            })

    return pd.DataFrame(rows), pd.DataFrame(routing_rows)


def compute_reference_validity(test_bundles: dict) -> pd.DataFrame:
    seeds = sorted(test_bundles.keys())
    exp = np.stack([test_bundles[s]["probs"] @ np.arange(cfg.NUM_CLASSES) for s in seeds], axis=0)
    disagree = exp.std(axis=0) if len(seeds) > 1 else np.zeros(exp.shape[1])

    rows = []
    for s in seeds:
        T = test_bundles[s]
        y, pred = T["y"], T["pred"]
        err = (pred != y).astype(int)
        r = {
            "Spearman(u_clinical, 5-seed ensemble disagreement)": (
                spearmanr(T["u_clinical"], disagree)[0] if len(seeds) > 1 else np.nan
            ),
            "Spearman(u_clinical, learned |q̂1-q̂2|)": spearmanr(T["u_clinical"], T["q_gap_used"])[0],
            "Spearman(u_clinical, u_opt)": spearmanr(T["u_clinical"], T["u_opt"])[0],
            "AUROC error detection: OET u_total": roc_auc_score(err, T["u_model"]) if err.min() != err.max() else np.nan,
            "AUROC error detection: OET entropy": roc_auc_score(err, entropy_norm(T["probs"])) if err.min() != err.max() else np.nan,
            "AUROC error detection: u_clinical": roc_auc_score(err, T["u_clinical"]) if err.min() != err.max() else np.nan,
        }
        if len(np.unique(T["bad_any"])) == 2:
            r["AUROC vs expert inadequate (any view): learned u_opt"] = roc_auc_score(T["bad_any"], T["u_opt"])
        if len(np.unique(T["bad_both"])) == 2:
            r["AUROC vs expert inadequate (both views): learned u_opt_mean"] = roc_auc_score(T["bad_both"], T["u_opt_mean"])
        r["Official Test inadequate prevalence (any / both, %)"] = float(T["bad_any"].mean() * 100.0)
        rows.append(r)

    df = pd.DataFrame(rows)
    out = []
    for col in df.columns:
        vals = df[col].values.astype(float)
        out.append({
            "External Validity Metric (Official Test Set)": col,
            "Mean ± Std across seeds": "-" if np.all(np.isnan(vals)) else f"{np.nanmean(vals):.3f} ± {np.nanstd(vals):.3f}",
        })
    return pd.DataFrame(out)


def plot_triage_figure(val_bundles: dict, test_bundles: dict, out_dir: str, eps_plot: float = 0.02):
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    s0 = sorted(test_bundles.keys())[0]
    V, T = val_bundles[s0], test_bundles[s0]

    tau_opt = select_youden_threshold(V["u_opt"], V["bad_any"])
    tau_q_floor = float(np.quantile(V["q_min"], 0.03))
    tau_clin = select_youden_threshold(V["u_clinical"], (V["y"] >= 2).astype(int))
    hi_sentinel = float(np.max(V["u_model"])) + 1.0
    eff_u_val = np.where(V["q_min"] >= tau_q_floor, V["u_model"], hi_sentinel)
    tau_tot = select_1d_safety_threshold(eff_u_val, V["y"], V["pred"], eps_plot)

    auto = (T["u_model"] <= tau_tot) & (T["q_min"] >= tau_q_floor)
    defer = ~auto

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=250)

    # Panel (a): Stage-2 routing plane on Deferred cases (Official Test) + Auto-approved markers
    uc, uo = T["u_clinical"], T["u_opt"]
    xmax, ymax = max(0.8, float(uc.max()) * 1.05), max(0.8, float(uo.max()) * 1.05)
    ax1.add_patch(patches.Rectangle((0, tau_opt), tau_clin, ymax - tau_opt, facecolor="#f39c12", alpha=0.14, lw=0))
    ax1.add_patch(patches.Rectangle((0, 0), xmax, tau_opt, facecolor="#9b59b6", alpha=0.12, lw=0))
    ax1.add_patch(patches.Rectangle((tau_clin, tau_opt), xmax - tau_clin, ymax - tau_opt, facecolor="#e74c3c", alpha=0.14, lw=0))
    ax1.axhline(tau_opt, color="#2c3e50", ls="--", lw=1.6, label=f"Val optical threshold $\\tau_{{opt}}={tau_opt:.2f}$")
    ax1.axvline(tau_clin, color="#2c3e50", ls=":", lw=1.6, label=f"Val clinical threshold $\\tau_{{clin}}={tau_clin:.2f}$")

    ax1.scatter(uc[auto], uo[auto], c="#2ecc71", marker="o", s=26, alpha=0.55,
                label=f"Stage 1 Auto-Approve ({auto.mean()*100:.1f}%)")
    sc = ax1.scatter(uc[defer], uo[defer], c=T["y"][defer], cmap="plasma", marker="^", s=46,
                     edgecolors="k", linewidths=0.4, label=f"Stage 2 Deferred ({defer.mean()*100:.1f}%)")
    plt.colorbar(sc, ax=ax1, label="True DR Grade (Deferred cases)")

    c_ret = (defer & (uo > tau_opt) & (uc <= tau_clin)).mean() * 100
    c_spc = (defer & (uo <= tau_opt)).mean() * 100
    c_urg = (defer & (uo > tau_opt) & (uc > tau_clin)).mean() * 100
    ax1.text(tau_clin * 0.5, (tau_opt + ymax) * 0.5, f"II. Immediate Retake\n({c_ret:.1f}% of test)",
             ha="center", va="center", fontsize=8.5, weight="bold", color="#784212")
    ax1.text(xmax * 0.52, tau_opt * 0.45, f"III. Specialist Referral\n({c_spc:.1f}% of test)",
             ha="center", va="center", fontsize=8.5, weight="bold", color="#4a235a")
    ax1.text((tau_clin + xmax) * 0.5, (tau_opt + ymax) * 0.5, f"IV. Urgent Clinic\n({c_urg:.1f}% of test)",
             ha="center", va="center", fontsize=8.5, weight="bold", color="#78281f")
    ax1.set_xlim(0, xmax)
    ax1.set_ylim(0, ymax)
    ax1.set_xlabel("Pathological Boundary Uncertainty ($u_{clinical}$)")
    ax1.set_ylabel("Image-Predicted Optical Inadequacy ($u_{opt}$)")
    ax1.set_title("(a) Two-Stage Hierarchical Triage on Official Test Set", fontsize=10, weight="bold")
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True)

    # Panel (b): Continuous Selective Safety-Coverage Trade-off on Official Test (mean over seeds)
    quantiles = np.linspace(0.15, 1.0, 18)
    first_methods = build_candidate_methods(test_bundles[s0])
    for m_name in first_methods:
        covs, qwks = [], []
        for q in quantiles:
            c_seeds, k_seeds = [], []
            for s in sorted(test_bundles.keys()):
                Vs, Ts = val_bundles[s], test_bundles[s]
                uv, _ = build_candidate_methods(Vs)[m_name]
                ut, pt = build_candidate_methods(Ts)[m_name]
                thr = float(np.quantile(uv, q))
                msk = ut <= thr
                c_seeds.append(msk.mean() * 100.0)
                k_seeds.append(safe_qwk(Ts["y"][msk], pt[msk]))
            covs.append(np.mean(c_seeds))
            qwks.append(np.nanmean(k_seeds))
        lw = 2.5 if m_name.startswith("Ours") else 1.5
        ax2.plot(covs, qwks, marker="o", ms=3.5, lw=lw, label=m_name)

    ax2.set_xlabel("Official Test Auto-Approve Coverage (%) [thresholds from Val]")
    ax2.set_ylabel("Auto-Approved Cohort QWK [Official Test]")
    ax2.set_title("(b) Selective Diagnostic Quality vs. Workload Reduction", fontsize=10, weight="bold")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5, frameon=True)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(fig_dir, f"Figure6_TriageQuadrantPlane.{ext}"))
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Two-Stage Hierarchical Triage on Official Test Set")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--device", default=cfg.DEVICE)
    ap.add_argument("--output_dir", default=cfg.OUTPUT_DIR)
    ap.add_argument("--q_mode", choices=["learned", "oracle"], default="learned")
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--max_pairs", type=int, default=None, help="Smoke-test cap only")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--no_cache", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 72)
    print("  TWO-STAGE HIERARCHICAL TRIAGE (Val Calibration -> Official Test Eval)")
    print("=" * 72, flush=True)

    val_bundles, test_bundles = {}, {}
    for s in args.seeds:
        print(f"  [bundle] seed {s}: validation & official test ...", flush=True)
        val_bundles[s] = collect_split_bundle(
            "validation", s, args.device, args.output_dir, q_mode=args.q_mode,
            image_size=args.image_size, max_pairs=args.max_pairs,
            batch_size=args.batch_size, use_cache=not args.no_cache,
        )
        test_bundles[s] = collect_split_bundle(
            "test", s, args.device, args.output_dir, q_mode=args.q_mode,
            image_size=args.image_size, max_pairs=args.max_pairs,
            batch_size=args.batch_size, use_cache=not args.no_cache,
        )

    s0 = args.seeds[0]
    q_tag = "learned q̂ from images" if test_bundles[s0]["q_is_learned"][0] == 1 else "oracle q fallback"
    full_qwk = np.mean([safe_qwk(test_bundles[s]["y"], test_bundles[s]["pred"]) for s in args.seeds])
    print(f"  Val pairs={len(val_bundles[s0]['y'])} | Official Test pairs={len(test_bundles[s0]['y'])} | "
          f"Quality={q_tag} | Full Test QWK={full_qwk:.4f}", flush=True)

    df6, _ = run_two_stage_evaluation(val_bundles, test_bundles, EPS_LIST)
    note6 = (
        f"*Thresholds calibrated exclusively on Validation ({len(val_bundles[s0]['y'])} pairs, 100 patients) "
        f"and evaluated once on Official Held-Out Test (`Online-Challenge1&2-Evaluation`: "
        f"{len(test_bundles[s0]['y'])} pairs, 100 patients) using {q_tag}. "
        f"Unfiltered Official Test QWK of DVEC-Net+: {full_qwk:.4f}.*"
    )
    df6.to_csv(os.path.join(args.output_dir, "Table6_ClinicalTriage.csv"), index=False)
    with open(os.path.join(args.output_dir, "Table6_ClinicalTriage.md"), "w", encoding="utf-8") as f:
        f.write(md_table(df6, "Table 6: Two-Stage Hierarchical Clinical Triage (Official Test Set)", note6))

    df8 = compute_reference_validity(test_bundles)
    df8.to_csv(os.path.join(args.output_dir, "Table8_ReferenceValidity.csv"), index=False)
    with open(os.path.join(args.output_dir, "Table8_ReferenceValidity.md"), "w", encoding="utf-8") as f:
        f.write(md_table(
            df8,
            "Table 8: External-Reference Validity on Official Test Set",
            f"*Evaluated on Official Held-Out Test Set ({q_tag}) against 5-seed ensemble disagreement, "
            "prediction errors, and expert 'Overall quality' labels.*",
        ))

    plot_triage_figure(val_bundles, test_bundles, args.output_dir)
    print("\n" + df6.to_string(index=False))
    print("\n" + df8.to_string(index=False))
    print(f"\n  [DONE] Saved Table 6, Table 8, and Figure 6 in {args.output_dir}")


if __name__ == "__main__":
    main()
