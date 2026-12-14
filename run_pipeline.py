"""
run_pipeline.py
===============
Master End-to-End Reproducibility Pipeline for DVEC-Net+:
  Step 1: Train lightweight components if missing (ResNet-18 q_hat + B7 Dual-View CORAL)
  Step 2: Unified Official Test Set benchmark (Table 1, Table 5 Ablation, Table B Backbones)
  Step 3: External Zero-Shot Cross-Dataset evaluation on APTOS, IDRiD, DDR (Table 2)
  Step 4: Computational Efficiency & Single-Pass Latency benchmark (Table 4)
  Step 5: Two-Stage Hierarchical Clinical Triage & External Validity (Table 6, Table 8, Figure 6)
  Step 6: End-to-End Pixel Optical & Pathological Intervention (Table 7, Figure 7)
  Step 7: Core Diagnostic & Calibration Figures (Figures 1-4)
  Step 8: Export LaTeX booktabs tables + EXPERIMENTAL_RESULTS.md report

Usage on GPU server:
    ./run_pipeline.sh --all
    python run_pipeline.py --steps 1 2 5 6 7 8
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import shutil
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
LATEX_DIR = os.path.join(OUTPUT_DIR, "latex_tables")


def run_command(cmd: str, desc: str) -> bool:
    print("\n" + "=" * 75)
    print(f"  [PIPELINE STEP] {desc}")
    print(f"  Command: {cmd}")
    print("=" * 75, flush=True)

    t0 = time.time()
    res = subprocess.run(cmd, shell=True, cwd=BASE_DIR)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"  [ERROR] Failed ({res.returncode}): {desc}", flush=True)
        return False
    print(f"  [SUCCESS] Completed in {elapsed:.1f}s: {desc}\n", flush=True)
    return True


def generate_summary_report():
    report_path = os.path.join(OUTPUT_DIR, "EXPERIMENTAL_RESULTS.md")
    table_b_path = os.path.join(OUTPUT_DIR, "backbone_ablation", "TableB_BackboneEval.md")
    if not os.path.exists(table_b_path):
        table_b_path = os.path.join(BASE_DIR, "backbone_ablation", "TableB_BackboneEval.md")

    tables_to_include = [
        ("Table 1: Official Test Set Main Benchmark & Calibration", os.path.join(OUTPUT_DIR, "Table1_Ablation.md")),
        ("Table 2: Cross-Dataset Zero-Shot Generalization", os.path.join(OUTPUT_DIR, "Table2_CrossDataset.md")),
        ("Table 4: Computational Efficiency & Single-Pass Latency", os.path.join(OUTPUT_DIR, "Table4_Efficiency.md")),
        ("Table 5: Component-wise & Loss Ablation (Official Test)", os.path.join(OUTPUT_DIR, "module_ablation", "Table5_ComponentAblation.md")),
        ("Table 6: Two-Stage Hierarchical Clinical Triage (Val -> Official Test)", os.path.join(OUTPUT_DIR, "Table6_ClinicalTriage.md")),
        ("Table 7: End-to-End Pixel Optical & Pathological Intervention", os.path.join(OUTPUT_DIR, "Table7_InterventionSummary.md")),
        ("Table 8: External-Reference Validity on Official Test", os.path.join(OUTPUT_DIR, "Table8_ReferenceValidity.md")),
        ("Table B: Backbone Generalization (Official Test)", table_b_path),
    ]

    with open(report_path, "w", encoding="utf-8") as out_f:
        out_f.write("# EXPERIMENTAL RESULTS — OFFICIAL HELD-OUT TEST PROTOCOL\n\n")
        out_f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        out_f.write("**Protocol:** Train (300 patients) -> Validation (100 patients, threshold calibration) -> "
                    "Official Held-Out Test (`Online-Challenge1&2-Evaluation`, 100 patients, learned `q̂` from pixels).\n\n---\n\n")

        for title, path in tables_to_include:
            out_f.write(f"## {title}\n\n")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as in_f:
                    out_f.write(in_f.read().strip())
                out_f.write("\n\n---\n\n")
            else:
                out_f.write(f"*(Pending: `{os.path.relpath(path, BASE_DIR)}`)*\n\n---\n\n")

        out_f.write("## Publication Figures (`outputs/figures/`)\n\n")
        for fig in (
            "Figure1_RiskCoverage.pdf",
            "Figure2_ReliabilityDiagrams.pdf",
            "Figure3_UClinical_Scatter.pdf",
            "Figure4_EasyVsBorderline.pdf",
            "Figure6_TriageQuadrantPlane.pdf",
            "Figure7_Intervention_Disentanglement.pdf",
        ):
            status = "READY" if os.path.exists(os.path.join(FIGURES_DIR, fig)) else "MISSING"
            out_f.write(f"- `{fig}`: **{status}**\n")

    print(f"  [OK] Summary report written to: {report_path}")


def main():
    ap = argparse.ArgumentParser(description="Master End-to-End Experiment Pipeline for DVEC-Net+")
    ap.add_argument("--all", action="store_true", help="Run all steps 1..8")
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--device", default="cuda" if shutil.which("nvidia-smi") else "cpu")
    ap.add_argument("--no_cache", action="store_true")
    args = ap.parse_args()

    steps = list(range(1, 9)) if args.all else args.steps
    seeds_str = " ".join(str(s) for s in args.seeds)
    cache_flag = "--no_cache" if args.no_cache else ""
    py = sys.executable

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(LATEX_DIR, exist_ok=True)

    if 1 in steps:
        run_command(
            f'"{py}" train_quality_and_coral.py --stage all --seeds {seeds_str} --device {args.device} --skip_existing',
            "Step 1: Train Fundus Quality Regressor (ResNet-18) & B7 Dual-View CORAL (if not yet trained)",
        )
    if 2 in steps:
        run_command(
            f'"{py}" evaluate_official_test.py --seeds {seeds_str} --device {args.device}',
            "Step 2: Evaluate Official Test Set Benchmark (Table 1, Table 5, Table B)",
        )
    if 3 in steps:
        run_command(
            f'"{py}" evaluate_all.py --tables 2 --seeds {seeds_str} --device {args.device} {cache_flag}',
            "Step 3: Evaluate External Zero-Shot Generalization (Table 2: APTOS, IDRiD, DDR)",
        )
    if 4 in steps:
        run_command(
            f'"{py}" evaluate_all.py --tables 4 --device {args.device}',
            "Step 4: Benchmark Computational Latency & VRAM (Table 4)",
        )
    if 5 in steps:
        run_command(
            f'"{py}" evaluate_triage.py --seeds {seeds_str} --device {args.device} {cache_flag}',
            "Step 5: Evaluate Two-Stage Hierarchical Triage & External Validity (Table 6, Table 8, Figure 6)",
        )
    if 6 in steps:
        run_command(
            f'"{py}" evaluate_intervention.py --seeds {" ".join(str(s) for s in args.seeds[:3])} --device {args.device}',
            "Step 6: Evaluate End-to-End Pixel Optical & Pathological Intervention (Table 7, Figure 7)",
        )
    if 7 in steps:
        plot_script = os.path.join(BASE_DIR, "utils", "plot_figures.py")
        if os.path.exists(plot_script):
            run_command(
                f'"{py}" utils/plot_figures.py --input_dir "{OUTPUT_DIR}" --output_dir "{FIGURES_DIR}" --seed {args.seeds[0]}',
                "Step 7: Generate Core Diagnostic & Calibration Figures (Figures 1-4)",
            )
        else:
            print("  [SKIP] utils/plot_figures.py not found — skipping Step 7.")
    if 8 in steps:
        run_command(
            f'"{py}" export_latex_tables.py',
            "Step 8: Export Publication-Grade LaTeX Tables",
        )

    generate_summary_report()


if __name__ == "__main__":
    main()
