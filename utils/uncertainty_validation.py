"""
uncertainty_validation.py
=========================
Validate các claims novelty của DVEC-Net+ về disentangled uncertainty.

Validation tests for disentangled clinical and optical uncertainty in DVEC-Net+.

Tests được thực hiện:
    1. Spearman ρ(u_clinical, grade_boundary_proximity)
       → u_clinical có cao hơn ở các ca grade biên giới (1↔2, 2↔3) không?

    2. Mann-Whitney U test: u_clinical (easy vs borderline grades)
       → u_clinical có phân biệt được ca khó vs ca dễ không?

    3. AUROC(u_quality, quality_gap)
       → u_quality có track quality_gap thực sự không?

    4. Orthogonality check: Pearson(u_clinical, quality_gap)
       → Sau khi train, u_clinical có độc lập với quality_gap không?
       → Validate hiệu quả của L_ortho

    5. Selective Prediction: AUROC(u_model → prediction errors)
       → u_model có cao hơn ở các ca dự đoán sai không?
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from typing import Dict, Optional


# ============================================================
# Grade boundary proximity
# ============================================================

def compute_grade_boundary_proximity(grades: np.ndarray, num_classes: int = 5) -> np.ndarray:
    """
    Tính khoảng cách đến boundary gần nhất cho mỗi sample.

    - Với continuous grades (ví dụ expected grade sum(k*p_k)):
      Boundaries ở [0.5, 1.5, 2.5, 3.5] (giữa các grade liền kề).
      proximity = 1 - min_distance / max_possible_distance
    - Với discrete integer grades (0, 1, 2, 3, 4):
      0 và 4 là ca rõ ràng (proximity = 0.0).
      1 và 3 là vùng chuyển tiếp lâm sàng (proximity = 0.75).
      2 là vùng biên giới khó phân định nhất (proximity = 1.0).

    Args:
        grades: (N,) — ground-truth hoặc continuous DR grades
    Returns:
        proximity: (N,) — ∈ [0, 1]
    """
    grades_f = np.asarray(grades, dtype=float)
    is_continuous = not np.all(np.isclose(grades_f, np.round(grades_f)))

    if is_continuous:
        boundaries = np.array([i + 0.5 for i in range(num_classes - 1)])
        dists = np.array([
            np.min(np.abs(g - boundaries)) for g in grades_f
        ])
        max_dist = 0.5
        proximity = 1.0 - np.clip(dists / max_dist, 0.0, 1.0)
    else:
        grade_prox_map = {0: 0.0, 1: 0.75, 2: 1.0, 3: 0.75, 4: 0.0}
        proximity = np.array([grade_prox_map.get(int(round(g)), 0.5) for g in grades_f])
    return proximity


# ============================================================
# Test 1: Spearman ρ(u_clinical, grade_boundary_proximity)
# ============================================================

def test_spearman_clinical_boundary(
    u_clinical: np.ndarray,
    grades: np.ndarray,
    num_classes: int = 5,
    y_probs: Optional[np.ndarray] = None,
) -> Dict:
    """
    Kiểm tra: u_clinical có tương quan với grade boundary proximity không?

    H1: u_clinical cao hơn ở các ca grade biên giới (1.5, 2.5, 3.5)
    → Spearman ρ > 0 với p < 0.05: hỗ trợ H1

    Returns:
        rho      : Spearman correlation coefficient
        p_value  : p-value (one-sided: H1: rho > 0)
        n        : số samples
        interp   : Nhận xét khoa học tự động
    """
    if y_probs is not None:
        continuous_grades = np.sum(y_probs * np.arange(num_classes), axis=-1)
        proximity = compute_grade_boundary_proximity(continuous_grades, num_classes)
    else:
        proximity = compute_grade_boundary_proximity(grades, num_classes)

    rho, p_two = stats.spearmanr(u_clinical, proximity)
    if np.isnan(rho):
        rho = 0.0
        p_one = 1.0
        sig = "n.s."
    else:
        # One-sided p-value (H1: rho > 0)
        p_one = p_two / 2.0 if rho > 0 else 1.0 - p_two / 2.0

        if p_one < 0.001:
            sig = "*** (p < 0.001)"
        elif p_one < 0.01:
            sig = "** (p < 0.01)"
        elif p_one < 0.05:
            sig = "* (p < 0.05)"
        else:
            sig = "n.s."

    interp = (
        f"u_clinical correlates significantly with grade boundary proximity "
        f"(ρ={rho:.3f}, {sig}), validating clinical disentanglement."
        if p_one < 0.05 else
        f"u_clinical does NOT significantly correlate with grade boundary proximity "
        f"(ρ={rho:.3f}, {sig}). Disentanglement may need adjustment."
    )

    return {
        "metric"     : "Spearman_rho(u_clinical, boundary_proximity)",
        "rho"        : float(rho),
        "p_one_sided": float(p_one),
        "significance": sig,
        "n"          : len(u_clinical),
        "interpretation": interp,
    }


# ============================================================
# Test 2: Mann-Whitney — easy vs borderline grades
# ============================================================

def test_mannwhitney_easy_vs_borderline(
    u_clinical: np.ndarray,
    grades: np.ndarray,
    easy_grades: tuple = (0, 4),
    borderline_grades: tuple = (1, 2, 3),
) -> Dict:
    """
    Mann-Whitney U test: u_clinical cao hơn ở borderline grades không?

    H1: median(u_clinical | borderline) > median(u_clinical | easy)

    Cách phân loại:
        easy_grades      = (0, 4) — No DR và Proliferative (rõ ràng về cả 2 hướng)
        borderline_grades= (1, 2, 3) — Mild, Moderate, Severe (khó phân biệt)

    Returns:
        u_stat    : Mann-Whitney U statistic
        p_value   : p-value (one-sided)
        median_easy, median_borderline : median u_clinical values
    """
    mask_easy       = np.isin(grades, easy_grades)
    mask_borderline = np.isin(grades, borderline_grades)

    u_easy       = u_clinical[mask_easy]
    u_borderline = u_clinical[mask_borderline]

    if len(u_easy) < 2 or len(u_borderline) < 2:
        return {
            "metric": "MannWhitney(u_clinical: easy vs borderline)",
            "error" : "Insufficient samples",
            "n_easy": int(len(u_easy)),
            "n_borderline": int(len(u_borderline)),
        }

    u_stat, p_two = stats.mannwhitneyu(u_borderline, u_easy, alternative="two-sided")
    # One-sided (H1: borderline > easy)
    u_stat_one, p_one = stats.mannwhitneyu(u_borderline, u_easy, alternative="greater")

    if p_one < 0.001:
        sig = "*** (p < 0.001)"
    elif p_one < 0.01:
        sig = "** (p < 0.01)"
    elif p_one < 0.05:
        sig = "* (p < 0.05)"
    else:
        sig = "n.s."

    return {
        "metric"           : "MannWhitney(u_clinical: easy vs borderline)",
        "U_statistic"      : float(u_stat_one),
        "p_one_sided"      : float(p_one),
        "significance"     : sig,
        "median_easy"      : float(np.median(u_easy)),
        "median_borderline": float(np.median(u_borderline)),
        "n_easy"           : int(mask_easy.sum()),
        "n_borderline"     : int(mask_borderline.sum()),
    }


# ============================================================
# Test 3: AUROC(u_quality, quality_gap)
# ============================================================

def test_quality_auroc(
    u_quality: np.ndarray,
    quality_gap: np.ndarray,
    threshold: float = 0.2,
) -> Dict:
    """
    Kiểm tra: u_quality có phân biệt được ảnh chênh lệch chất lượng cao không?

    Binarize: quality_gap > threshold → "high quality gap" (label=1)
    AUROC của u_quality dự đoán label này.

    → AUROC > 0.6: u_quality track quality gap tốt
    → AUROC ≈ 0.5: u_quality không có thông tin về quality

    Returns:
        auroc     : AUROC score
        threshold : ngưỡng dùng để binarize
        n_pos, n_neg : số samples mỗi class
    """
    high_gap_label = (quality_gap > threshold).astype(int)

    if len(np.unique(high_gap_label)) < 2:
        return {
            "metric"   : "AUROC(u_quality, quality_gap)",
            "error"    : f"All samples in same class with threshold={threshold}",
            "threshold": threshold,
        }

    auroc = float(roc_auc_score(high_gap_label, u_quality))

    return {
        "metric"   : "AUROC(u_quality, quality_gap)",
        "AUROC"    : auroc,
        "threshold": threshold,
        "n_pos"    : int(high_gap_label.sum()),
        "n_neg"    : int((1 - high_gap_label).sum()),
        "note"     : f"AUROC={auroc:.3f} {'(good, >0.6)' if auroc > 0.6 else '(poor, ≤0.6)'}",
    }


# ============================================================
# Test 4: Orthogonality check
# ============================================================

def test_orthogonality(
    u_clinical: np.ndarray,
    quality_gap: np.ndarray,
) -> Dict:
    """
    Kiểm tra orthogonality giữa u_clinical và quality_gap sau training.

    Nếu L_ortho hiệu quả: |Pearson(u_clinical, quality_gap)| gần 0.
    So sánh với baseline B4 (không có L_ortho).

    Returns:
        pearson_r : Pearson correlation
        p_value   : p-value
    """
    if len(u_clinical) < 2 or np.std(u_clinical) < 1e-7 or np.std(quality_gap) < 1e-7:
        r, p = 0.0, 1.0
    else:
        r, p = stats.pearsonr(u_clinical, quality_gap)
        if np.isnan(r):
            r, p = 0.0, 1.0
    return {
        "metric"  : "Pearson(u_clinical, quality_gap) [orthogonality]",
        "pearson_r": float(r),
        "p_value" : float(p),
        "note"    : (
            f"|r|={abs(r):.3f} (low = good disentanglement)"
        ),
    }


# ============================================================
# Test 5: Error Detection AUROC
# ============================================================

def test_error_detection_auroc(
    u_model: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict:
    """
    AUROC của u_model trong phát hiện prediction errors.

    H1: u_model cao hơn ở các sample dự đoán sai.
    → Đây là tiêu chuẩn đánh giá uncertainty quality phổ biến nhất.
    """
    is_error = (y_true != y_pred).astype(int)

    if len(np.unique(is_error)) < 2:
        return {
            "metric": "AUROC(u_model → errors)",
            "error" : "No errors or no correct predictions",
        }

    auroc = float(roc_auc_score(is_error, u_model))
    return {
        "metric"     : "AUROC(u_model → errors)",
        "AUROC"      : auroc,
        "n_errors"   : int(is_error.sum()),
        "n_correct"  : int((1 - is_error).sum()),
        "note"       : f"AUROC={auroc:.3f} {'(good, >0.7)' if auroc > 0.7 else '(moderate)'}",
    }


# ============================================================
# Batch validation — run all tests
# ============================================================

def run_all_uncertainty_validation(
    u_clinical: np.ndarray,
    u_quality: np.ndarray,
    u_model: np.ndarray,
    quality_gap: np.ndarray,
    grades_true: np.ndarray,
    grades_pred: np.ndarray,
    quality_threshold: float = 0.2,
    num_classes: int = 5,
    model_name: str = "DVEC-Net+",
) -> Dict:
    """
    Chạy toàn bộ 5 uncertainty validation tests.

    Args:
        u_clinical      : (N,) — clinical uncertainty từ LED
        u_quality       : (N,) — quality uncertainty từ LED
        u_model         : (N,) — epistemic uncertainty từ QRF
        quality_gap     : (N,) — |q1 - q2| per sample
        grades_true     : (N,) — ground-truth DR grades
        grades_pred     : (N,) — predicted DR grades
        quality_threshold: ngưỡng phân biệt high/low quality gap
        num_classes     : số classes (5)
        model_name      : tên model (cho reporting)

    Returns:
        results dict với tất cả test results
    """
    print(f"\n  [Uncertainty Validation] Model: {model_name} | N={len(u_clinical)}")

    results = {"model": model_name, "n_samples": len(u_clinical)}

    # Test 1
    r1 = test_spearman_clinical_boundary(u_clinical, grades_true, num_classes)
    results["test1_spearman"] = r1
    print(f"  T1 Spearman rho(u_clin, boundary) = {r1['rho']:.3f} {r1['significance']}")

    # Test 2
    r2 = test_mannwhitney_easy_vs_borderline(u_clinical, grades_true)
    results["test2_mannwhitney"] = r2
    if "error" not in r2:
        print(f"  T2 Mann-Whitney easy vs borderline: {r2['significance']} "
              f"(easy={r2['median_easy']:.3f}, border={r2['median_borderline']:.3f})")

    # Test 3
    r3 = test_quality_auroc(u_quality, quality_gap, quality_threshold)
    results["test3_quality_auroc"] = r3
    if "error" not in r3:
        print(f"  T3 AUROC(u_qual, gap>0.2) = {r3['AUROC']:.3f}")

    # Test 4
    r4 = test_orthogonality(u_clinical, quality_gap)
    results["test4_orthogonality"] = r4
    print(f"  T4 Pearson(u_clin, gap) = {r4['pearson_r']:.3f} (lower=better)")

    # Test 5
    r5 = test_error_detection_auroc(u_model, grades_true, grades_pred)
    results["test5_error_auroc"] = r5
    if "error" not in r5:
        print(f"  T5 AUROC(u_model -> errors) = {r5['AUROC']:.3f}")

    return results
