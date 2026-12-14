import numpy as np
from sklearn.metrics import roc_auc_score

def compute_risk_coverage_curve(y_true: np.ndarray, y_pred: np.ndarray, uncertainties: np.ndarray, num_steps: int = 100):
    """
    Xây dựng đường cong Risk–Coverage (Selective Prediction / Abstention).
    Sắp xếp các mẫu theo độ bất định u tăng dần (ảnh tin cậy nhất được ưu tiên giữ lại).
    Đo lường sự cải thiện của độ chính xác khi từ chối (reject) dần các ảnh bất định cao.
    """
    uncertainties = np.nan_to_num(uncertainties, nan=0.5, posinf=1.0, neginf=0.0)
    sorted_indices = np.argsort(uncertainties)
    n = len(y_true)
    
    coverages = []
    accuracies = []
    risks = []

    # Quét coverage từ 100% xuống 20%
    steps = np.linspace(1.0, 0.2, num_steps)
    for cov in steps:
        cutoff = max(1, int(n * cov))
        subset_idx = sorted_indices[:cutoff]
        
        acc = np.mean(y_true[subset_idx] == y_pred[subset_idx])
        risk = 1.0 - acc

        coverages.append(float(cov))
        accuracies.append(float(acc))
        risks.append(float(risk))

    return {
        "coverages": coverages,
        "accuracies": accuracies,
        "risks": risks
    }

def compute_error_detection_auroc(y_true: np.ndarray, y_pred: np.ndarray, uncertainties: np.ndarray) -> float:
    """
    AUROC phát hiện dự đoán sai (Failure/Error Detection):
    Kiểm tra xem độ bất định u có cao hơn ở các ca dự đoán sai hay không.
    Ground-truth nhị phân: 1 nếu dự đoán SAI, 0 nếu dự đoán ĐÚNG.
    Điểm số: u (độ bất định).
    """
    try:
        uncertainties = np.nan_to_num(uncertainties, nan=0.5, posinf=1.0, neginf=0.0)
        is_error = (y_true != y_pred).astype(int)
        if len(np.unique(is_error)) < 2:
            return 0.5  # Toàn bộ đúng hoặc toàn bộ sai
        return float(roc_auc_score(is_error, uncertainties))
    except Exception:
        return 0.5
