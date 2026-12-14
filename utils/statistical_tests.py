import numpy as np
from scipy import stats
from typing import List, Union, Tuple, Dict, Any

def format_p_value(p_val: float) -> str:
    """
    Định dạng p-value theo quy chuẩn quốc tế (APA / IEEE / Nature):
    *** p < 0.001, ** p < 0.01, * p < 0.05, n.s. (không có ý nghĩa thống kê)
    """
    if np.isnan(p_val):
        return "n/a"
    if p_val < 0.001:
        return f"{p_val:.4f} (***)"
    elif p_val < 0.01:
        return f"{p_val:.4f} (**)"
    elif p_val < 0.05:
        return f"{p_val:.4f} (*)"
    else:
        return f"{p_val:.4f} (n.s.)"

def compute_paired_significance(
    scores_proposed: Union[List[float], np.ndarray],
    scores_baseline: Union[List[float], np.ndarray]
) -> Dict[str, Any]:
    """
    Thực hiện kiểm định giả thuyết thống kê giữa phương pháp đề xuất và baseline:
    1. Paired t-test (kiểm định tham số)
    2. Wilcoxon Signed-Rank Test (kiểm định phi tham số chuẩn cho Medical Imaging)
    """
    a = np.array(scores_proposed, dtype=float)
    b = np.array(scores_baseline, dtype=float)
    diff = a - b

    # Paired t-test
    t_stat, t_pval = stats.ttest_rel(a, b)

    # Wilcoxon signed-rank test
    # Nếu tất cả các giá trị diff bằng 0, p-value = 1.0
    if np.all(diff == 0) or len(diff) < 3:
        w_stat, w_pval = 0.0, 1.0
    else:
        try:
            w_stat, w_pval = stats.wilcoxon(diff, zero_method="pratt")
        except Exception:
            w_stat, w_pval = 0.0, 1.0

    mean_diff = float(np.mean(diff))

    return {
        "mean_diff": mean_diff,
        "ttest_stat": float(t_stat) if not np.isnan(t_stat) else 0.0,
        "ttest_pval": float(t_pval) if not np.isnan(t_pval) else 1.0,
        "ttest_significance": format_p_value(float(t_pval)),
        "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else 0.0,
        "wilcoxon_pval": float(w_pval) if not np.isnan(w_pval) else 1.0,
        "wilcoxon_significance": format_p_value(float(w_pval))
    }

def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Tính khoảng tin cậy Bootstrap 95% Confidence Interval [lower, upper] cho bất kỳ metric nào.
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    bootstrapped_scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = metric_fn(y_true[indices], y_pred[indices])
        if not np.isnan(score):
            bootstrapped_scores.append(score)

    if len(bootstrapped_scores) == 0:
        base_score = metric_fn(y_true, y_pred)
        return base_score, base_score, base_score

    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(bootstrapped_scores, alpha * 100))
    upper = float(np.percentile(bootstrapped_scores, (1.0 - alpha) * 100))
    mean_val = float(np.mean(bootstrapped_scores))

    return mean_val, lower, upper
