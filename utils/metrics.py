import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score, roc_auc_score

def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Quadratic-Weighted Kappa (QWK) - Chỉ số đánh giá vàng cho DR grading 5 cấp độ (0-4).
    """
    try:
        val = cohen_kappa_score(y_true, y_pred, weights="quadratic")
        return 0.0 if np.isnan(val) else float(val)
    except Exception:
        return 0.0

def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred))

def compute_auc(y_true: np.ndarray, y_probs: np.ndarray, num_classes: int = 5) -> float:
    """
    Tính Multi-class AUC (One-vs-Rest). Bỏ qua nếu một số lớp không xuất hiện trong test set.
    """
    try:
        if y_probs.shape[1] == 1:
            return float(roc_auc_score(y_true, y_probs))
        return float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
    except Exception:
        return 0.0

def compute_ece(y_true: np.ndarray, y_probs: np.ndarray, n_bins: int = 15) -> float:
    """
    Expected Calibration Error (ECE):
    Đo độ chênh lệch giữa xác suất dự đoán (confidence) và độ chính xác thực tế.
    ECE càng thấp, mô hình càng đáng tin cậy.
    """
    confidences = np.max(y_probs, axis=1)
    predictions = np.argmax(y_probs, axis=1)
    accuracies = (predictions == y_true)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n_samples = len(y_true)

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)

def evaluate_all_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> dict:
    y_pred = np.argmax(y_probs, axis=1)
    return {
        "QWK": compute_qwk(y_true, y_pred),
        "Accuracy": compute_accuracy(y_true, y_pred),
        "AUC": compute_auc(y_true, y_probs),
        "ECE": compute_ece(y_true, y_probs)
    }
