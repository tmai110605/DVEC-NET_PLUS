"""
evaluate_intervention.py
========================
End-to-End Pixel-Level Intervention Test on the Official Test Set.

Unlike heuristic interventions that manually alter metadata q, this test applies
Gaussian blur directly to raw View-2 images on Online-Challenge1&2-Evaluation,
re-estimates (q_hat2, u_opt) from pixels via FundusQualityRegressor, and feeds
q_hat into DVEC-Net+ end-to-end.

Verifies two orthogonal sensitivity properties:
  1. Optical intervention (blur radius 0 -> 3.0 on View 2):
     u_opt increases monotonically from pixels, whereas u_clinical exhibits an
     order-of-magnitude smaller drift.
  2. Pathological boundary contrast on clean Official Test images:
     u_clinical doubles on borderline grades {1,2,3} vs definitive grades {0,4},
     whereas u_opt does not differ significantly across DR severity groups.

Outputs:
  * outputs/Table7_InterventionSummary.csv/.md
  * outputs/figures/Figure7_Intervention_Disentanglement.pdf/.png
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
from scipy.stats import mannwhitneyu

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from eval_common import (
    cfg, EvalPairs, make_loader, default_eval_transform,
    load_quality_regressor, load_dvec, infer_quality, infer_dvec_with_q,
    safe_qwk, md_table,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RADII = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]


def boot_mean_ci(diff: np.ndarray, patients: np.ndarray, n_boot: int = 400, seed: int = 0):
    rng = np.random.RandomState(seed)
    uniq = np.unique(patients)
    idx = {p: np.where(patients == p)[0] for p in uniq}
    means = [diff[np.concatenate([idx[p] for p in rng.choice(uniq, len(uniq), replace=True)])].mean()
             for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description="End-to-end pixel intervention on Official Test Set")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--split", choices=["test", "validation"], default="test")
    ap.add_argument("--device", default=cfg.DEVICE)
    ap.add_argument("--output_dir", default=cfg.OUTPUT_DIR)
    ap.add_argument("--image_size", type=int, default=None)
    ap.add_argument("--max_pairs", type=int, default=None, help="Smoke-test cap only")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=400)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.output_dir, "figures"), exist_ok=True)
    tf = default_eval_transform(args.image_size)

    print("=" * 72)
    print(f"  END-TO-END PIXEL INTERVENTION EVALUATION (split={args.split})")
    print("=" * 72, flush=True)

    q_reg = load_quality_regressor(args.device)
    if q_reg is None:
        print("  [WARN] quality_regressor_best.pt not found — train_quality_and_coral.py must be run first for pixel reactivity!")

    dvec_models = []
    for s in args.seeds:
        m = load_dvec(s, args.device)
        if m is not None:
            dvec_models.append((s, m))
    if not dvec_models:
        raise SystemExit("No DVEC-Net+ checkpoints found.")

    base_ds = EvalPairs(split=args.split, transform=tf, max_pairs=args.max_pairs, deg_radius=0.0)
    meta = base_ds.meta()
    y, patients = meta["y"], meta["patient"]

    per_r = {}
    for r in RADII:
        ds = EvalPairs(split=args.split, transform=tf, max_pairs=args.max_pairs, deg_radius=r)
        loader = make_loader(ds, args.batch_size)
        q_out = infer_quality(q_reg, loader, args.device)

        uc_seeds, pred_seeds = [], []
        for s, m in dvec_models:
            out = infer_dvec_with_q(m, loader, q_out["q1_used"], q_out["q2_used"], args.device)
            uc_seeds.append(out["u_clinical"])
            pred_seeds.append(out["pred"])

        per_r[r] = {
            "q2_hat": q_out["q2_used"],
            "u_opt": q_out["u_opt"],
            "u_clinical": np.mean(uc_seeds, axis=0),
            "qwk": float(np.nanmean([safe_qwk(y, p) for p in pred_seeds])),
        }
        print(f"  radius={r:3.1f} | q̂2={per_r[r]['q2_hat'].mean():.4f} | "
              f"u_opt={per_r[r]['u_opt'].mean():.4f} | u_clinical={per_r[r]['u_clinical'].mean():.4f} | "
              f"QWK={per_r[r]['qwk']:.4f}", flush=True)

    rows = []
    summary = {}
    u_opt0 = per_r[0.0]["u_opt"]
    u_clin0 = per_r[0.0]["u_clinical"]
    for r in RADII:
        do = per_r[r]["u_opt"] - u_opt0
        dc = per_r[r]["u_clinical"] - u_clin0
        cio = boot_mean_ci(do, patients, args.n_boot, seed=0) if r > 0 else (0.0, 0.0)
        cic = boot_mean_ci(dc, patients, args.n_boot, seed=1) if r > 0 else (0.0, 0.0)
        rows.append({
            "Blur radius (View 2)": r,
            "Mean q̂2 (from pixels)": f"{per_r[r]['q2_hat'].mean():.4f}",
            "u_opt": f"{per_r[r]['u_opt'].mean():.4f}",
            "Δu_opt [95% CI]": f"{do.mean():+.4f} [{cio[0]:+.4f}, {cio[1]:+.4f}]",
            "u_clinical": f"{per_r[r]['u_clinical'].mean():.4f}",
            "Δu_clinical [95% CI]": f"{dc.mean():+.4f} [{cic[0]:+.4f}, {cic[1]:+.4f}]",
            "QWK": f"{per_r[r]['qwk']:.4f}",
        })
        summary[r] = {
            "u_opt": (float(do.mean()), float(cio[0]), float(cio[1])),
            "u_clinical": (float(dc.mean()), float(cic[0]), float(cic[1])),
        }

    df7 = pd.DataFrame(rows)
    df7.to_csv(os.path.join(args.output_dir, "Table7_InterventionSummary.csv"), index=False)

    clear, border = np.isin(y, [0, 4]), np.isin(y, [1, 2, 3])
    bnd = {}
    for nm, arr in (("u_clinical", u_clin0), ("u_opt", u_opt0)):
        pval = mannwhitneyu(arr[border], arr[clear], alternative="two-sided").pvalue if clear.any() and border.any() else np.nan
        bnd[nm] = (float(arr[clear].mean()), float(arr[border].mean()), float(pval))

    note7 = (
        f"*End-to-end pixel intervention on `{args.split}` ({len(y)} pairs): View 2 is blurred in pixel space, "
        "`FundusQualityRegressor` predicts `(q̂2, u_opt)` directly from the degraded image, and `DVEC-Net+` runs "
        "with `(q̂1, q̂2)`.*\n\n"
        f"*Clean pathological boundary contrast (`grades {{0,4}}` vs `{{1,2,3}}`): "
        f"`u_clinical` {bnd['u_clinical'][0]:.3f} vs {bnd['u_clinical'][1]:.3f} (Mann-Whitney p={bnd['u_clinical'][2]:.2g}); "
        f"`u_opt` {bnd['u_opt'][0]:.3f} vs {bnd['u_opt'][1]:.3f} (p={bnd['u_opt'][2]:.2g}).*"
    )
    with open(os.path.join(args.output_dir, "Table7_InterventionSummary.md"), "w", encoding="utf-8") as f:
        f.write(md_table(df7, "Table 7: End-to-End Pixel Optical & Pathological Intervention", note7))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=250)
    for nm, label, col in (("u_opt", "Δu_opt (optical inadequacy)", "#e67e22"),
                           ("u_clinical", "Δu_clinical (pathological ambiguity)", "#2980b9")):
        d = np.array([summary[r][nm][0] for r in RADII])
        lo = np.array([summary[r][nm][1] for r in RADII])
        hi = np.array([summary[r][nm][2] for r in RADII])
        ax1.plot(RADII, d, "o-", lw=2.2, color=col, label=label)
        ax1.fill_between(RADII, lo, hi, color=col, alpha=0.2)
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_xlabel("Gaussian Blur Radius Applied to View-2 Pixels")
    ax1.set_ylabel("Paired Change vs. Clean Image (95% CI)")
    ax1.set_title("(a) End-to-End Optical Degradation Intervention", fontsize=10.5, weight="bold")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(alpha=0.3)

    xs = np.arange(2)
    ax2.bar(xs - 0.18, [bnd["u_clinical"][0], bnd["u_clinical"][1]], 0.34,
            color="#2980b9", label=f"u_clinical (p={bnd['u_clinical'][2]:.1e})")
    ax2.bar(xs + 0.18, [bnd["u_opt"][0], bnd["u_opt"][1]], 0.34,
            color="#e67e22", label=f"u_opt (p={bnd['u_opt'][2]:.2f})")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Definitive Grades\n{0, 4}", "Borderline Grades\n{1, 2, 3}"])
    ax2.set_ylabel("Mean Score on Clean Official Test Images")
    ax2.set_title("(b) Pathological Boundary Contrast", fontsize=10.5, weight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(args.output_dir, "figures", f"Figure7_Intervention_Disentanglement.{ext}"))
    plt.close()

    print("\n" + df7.to_string(index=False))
    print(f"\n  [DONE] Saved Table 7 and Figure 7 in {args.output_dir}")


if __name__ == "__main__":
    main()
