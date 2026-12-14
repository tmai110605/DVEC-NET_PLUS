"""
export_latex_tables.py
======================
Automatically converts all generated CSV/MD tables into publication-grade
LaTeX tables formatted with booktabs.

Outputs:
  - outputs/latex_tables/Table1_MainBenchmark.tex
  - outputs/latex_tables/Table2_CrossDataset.tex
  - outputs/latex_tables/Table4_Efficiency.tex
  - outputs/latex_tables/Table5_ComponentAblation.tex
  - outputs/latex_tables/Table6_ClinicalTriage.tex
  - outputs/latex_tables/Table7_Intervention.tex
  - outputs/latex_tables/Table8_ReferenceValidity.tex
  - outputs/latex_tables/TableB_BackboneGeneralization.tex
"""

import os
import sys
import pandas as pd
import re

TABLE_METADATA = {
    "Table1_Ablation.csv": {
        "out_name": "Table1_MainBenchmark.tex",
        "caption": "Main Diagnostic and Probability Calibration Performance on the Official DeepDRiD Held-Out Test Set across 5 random seeds (Mean $\\pm$ Std). Proposed DVEC-Net+ achieves the highest QWK, Accuracy, and Macro-AUROC with zero test-time human quality annotations.",
        "label": "tab:main_benchmark",
    },
    "Table2_CrossDataset.csv": {
        "out_name": "Table2_CrossDataset.tex",
        "caption": "Cross-Dataset Zero-Shot Generalization (Quadratic Weighted Kappa - QWK) across APTOS 2019, IDRiD, and DDR in single-view evaluation mode.",
        "label": "tab:cross_dataset",
    },
    "Table4_Efficiency.csv": {
        "out_name": "Table4_Efficiency.tex",
        "caption": "Computational Complexity, Real-Time Inference Latency, and Single-Pass Viability Comparison on GPU Hardware.",
        "label": "tab:efficiency",
    },
    "Table5_ComponentAblation.csv": {
        "out_name": "Table5_ComponentAblation.tex",
        "caption": "Component-wise and Loss Objective Ablation Study of DVEC-Net+ on the Official DeepDRiD Held-Out Test Set (5 Seeds, learned $\\hat{q}$).",
        "label": "tab:component_ablation",
    },
    "Table6_ClinicalTriage.csv": {
        "out_name": "Table6_ClinicalTriage.tex",
        "caption": "Two-Stage Hierarchical Clinical Triage Performance on the Official Held-Out Test Set with Thresholds Calibrated Exclusively on Validation (Mean $\\pm$ Std over 5 Seeds).",
        "label": "tab:clinical_triage",
    },
    "Table7_InterventionSummary.csv": {
        "out_name": "Table7_Intervention.tex",
        "caption": "End-to-End Pixel-Level Optical Degradation Intervention on the Official Held-Out Test Set confirming monotonic scaling of $u_{\\text{opt}}$ while $u_{\\text{clinical}}$ exhibits minimal drift.",
        "label": "tab:intervention",
    },
    "Table8_ReferenceValidity.csv": {
        "out_name": "Table8_ReferenceValidity.tex",
        "caption": "External-Reference Validity of Uncertainty Estimates on the Official Held-Out Test Set (5-seed ensemble disagreement, error detection, and expert ungradable labels).",
        "label": "tab:reference_validity",
    },
    "TableB_BackboneEval.csv": {
        "out_name": "TableB_BackboneGeneralization.tex",
        "caption": "Architectural Generalization across Modern Vision Backbones (EfficientNet-B4, ConvNeXt-Tiny, and Swin-Tiny) on the Official Held-Out Test Set.",
        "label": "tab:backbone_eval",
    },
}


def _latex_escape_Unicode(s: str) -> str:
    s = s.replace("%", "\\%")
    s = s.replace("±", "$\\pm$")
    s = s.replace("≤", "$\\le$")
    s = s.replace("≥", "$\\ge$")
    s = s.replace("×", "$\\times$")
    s = s.replace("q̂", "$\\hat{q}$")
    s = s.replace("ρ", "$\\rho$")
    s = s.replace("Δ", "$\\Delta$")
    s = s.replace("↓", "$\\downarrow$")
    s = s.replace("↑", "$\\uparrow$")
    return s


def sanitize_header(col_name: str) -> str:
    """Format column headers cleanly for LaTeX compilation."""
    name = col_name.replace("_", " ").strip()
    name = _latex_escape_Unicode(name)
    name = re.sub(r"\bQWK\b", r"\\textbf{QWK}", name)
    name = re.sub(r"\bAccuracy\b|\bAcc\b", r"\\textbf{Accuracy}", name)
    name = re.sub(r"\bAUROC\b|\bAUC\b", r"\\textbf{AUROC}", name)
    name = re.sub(r"\bECE\b", r"\\textbf{ECE}", name)
    name = re.sub(r"\bParams\b", r"\\textbf{Params}", name)
    name = re.sub(r"\bLatency\b", r"\\textbf{Latency}", name)
    name = re.sub(r"\bFPS\b", r"\\textbf{FPS}", name)
    name = re.sub(r"\bVRAM\b", r"\\textbf{VRAM}", name)
    return name


def format_cell(val) -> str:
    s = str(val).strip()
    s = _latex_escape_Unicode(s)
    # Escape bare underscores outside $...$ math spans
    parts = s.split("$")
    for idx in range(0, len(parts), 2):
        parts[idx] = parts[idx].replace("_", "\\_")
    s = "$".join(parts)
    if "dvec-net+" in s.lower() or "dvec+" in s.lower():
        s = f"\\textbf{{{s}}}"
    return s


def csv_to_latex(csv_path: str, meta: dict) -> str:
    df = pd.read_csv(csv_path)
    # Remove redundant columns if needed
    drop_cols = [c for c in df.columns if c.endswith("_mean") or c.endswith("_std")]
    if len(drop_cols) > 0 and any("±" in str(df[c].iloc[0]) for c in df.columns if c not in drop_cols):
        df = df.drop(columns=drop_cols)

    num_cols = len(df.columns)
    col_align = "l" + "c" * (num_cols - 1)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{meta['caption']}}}",
        f"\\label{{{meta['label']}}}",
        "\\small",
        f"\\begin{{tabular}}{{{col_align}}}",
        "\\toprule",
    ]

    # Header
    headers = [sanitize_header(c) for c in df.columns]
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\midrule")

    # Rows
    for _, row in df.iterrows():
        row_str = " & ".join([format_cell(row[c]) for c in df.columns]) + " \\\\"
        lines.append(row_str)

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    lines.append("")

    return "\n".join(lines)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "outputs")
    latex_dir = os.path.join(output_dir, "latex_tables")
    os.makedirs(latex_dir, exist_ok=True)

    print("\n" + "="*70)
    print("  EXPORTING PUBLICATION-GRADE LATEX TABLES")
    print("="*70, flush=True)

    # Quét đệ quy toàn bộ thư mục outputs/ và base_dir/ để tìm file CSV bất kể nó nằm ở thư mục con nào
    candidate_paths = []
    for root, _, files in os.walk(base_dir):
        # Bỏ qua git, cache, và checkpoints để quét nhanh
        if any(skip in root.lower() for skip in [".git", "__pycache__", "checkpoints", "venv", ".venv"]):
            continue
        for f in files:
            if f.endswith(".csv"):
                candidate_paths.append(os.path.join(root, f))

    exported = 0
    for fname, meta in TABLE_METADATA.items():
        found_path = None
        for p in candidate_paths:
            if os.path.basename(p) == fname:
                found_path = p
                # Ưu tiên file trong outputs/ nếu có
                if "outputs" in p:
                    break

        if found_path is not None:
            try:
                tex_code = csv_to_latex(found_path, meta)
                out_file = os.path.join(latex_dir, meta["out_name"])
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(tex_code)
                print(f"  [OK] Exported {meta['out_name']} từ {os.path.relpath(found_path, base_dir)}")
                exported += 1
            except Exception as e:
                print(f"  [WARN] Lỗi khi convert {fname}: {e}")
        else:
            print(f"  [SKIP] Chưa tìm thấy file nguồn: {fname} (Sẽ được tạo sau khi chạy Step tương ứng)")

    print(f"\n  [DONE] Đã xuất thành công {exported} bảng LaTeX vào thư mục:\n    {latex_dir}")


if __name__ == "__main__":
    main()

