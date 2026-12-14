import torch
import torch.nn as nn
import torch.nn.functional as F

class EvidentialHead(nn.Module):
    """
    Đầu ra Evidential Dirichlet (Single-pass Uncertainty Estimation).
    Dựa trên lý thuyết Dempster-Shafer và phân phối Dirichlet:
        e = softplus(logits) >= 0
        alpha = e * scale + 1     (scale làm evidence sắc nét hơn khi model tự tin)
        S = sum(alpha)
        p_k = alpha_k / S
        b_k = e_k / S (belief mass)
        u = K / S     (overall epistemic uncertainty)
        Bảo toàn: sum(b_k) + u = 1
    """
    def __init__(self, in_features: int = 1280, num_classes: int = 5, evidence_scale: float = 5.0):
        super().__init__()
        self.num_classes = num_classes
        self.evidence_scale = evidence_scale  # Khuếch đại evidence để Dirichlet probs sắc nét hơn
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor):
        logits = self.fc(x)
        # Sử dụng softplus để đảm bảo evidence không âm
        evidence = torch.nn.functional.softplus(logits)
        # evidence_scale khuếch đại để model tự tin cho ra probs sắc nét hơn softmax;
        # +1 giữ prior Dirichlet(1) — không đổi công thức bản chất của EDL.
        alpha = evidence * self.evidence_scale + 1.0
        S = torch.sum(alpha, dim=-1, keepdim=True)
        probs = alpha / S
        beliefs = (alpha - 1.0) / S   # b_k = e_k/S (loại bỏ prior khỏi beliefs)
        uncertainty = self.num_classes / S  # (B, 1)

        return {
            "logits": logits,
            "evidence": evidence,
            "alpha": alpha,
            "probs": probs,
            "beliefs": beliefs,
            "uncertainty": uncertainty.squeeze(-1)  # (B,)
        }
