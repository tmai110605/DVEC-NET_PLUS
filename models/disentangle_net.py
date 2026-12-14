"""
disentangle_net.py
==================
LED: Learned Evidential Disentanglement — Thuật toán mới 2.

Vấn đề với phương pháp cũ (heuristic):
    u_clinical = JSD(p1, p2) - λ * quality_gap   ← λ là magic number, không học được

LED thay thế bằng một MLP học trực tiếp từ data:
    [α₁, α₂, q₁, q₂] → MLP → (u_clinical, u_quality)

Cải tiến độc lập hóa tham số:
    u_clinical = Sigmoid(logit_clin) ∈ (0, 1) — phản ánh độ khó ca bệnh
    u_quality  = Sigmoid(logit_qual) ∈ (0, 1) — phản ánh chênh lệch chất lượng

Đồng thời thêm Orthogonality Loss (L_ortho) và Variance Regularization trong training:
    L_ortho = |Pearson(u_clinical, quality_gap)|²
    L_var   = ReLU(0.01 - Var(u_clinical))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class LearnedDisentangleNet(nn.Module):
    """
    LED Module: Learned Evidential Disentanglement.
    
    Tách bạch rõ ràng 2 nhánh xử lý:
      1. Clinical Head: Ánh xạ (p1, p2, entropy1, entropy2, jsd) → u_clinical ∈ (0, 1)
         (KHÔNG nhận trực tiếp q1, q2 để triệt tiêu phụ thuộc điểm chất lượng)
      2. Quality Head: Ánh xạ (q1, q2, quality_gap, entropy1, entropy2, jsd) → u_quality ∈ (0, 1)
         (Nhánh chuyên biệt có gradient độc lập, tối ưu tuyệt đối cho quality discrimination)
    """

    def __init__(
        self,
        num_classes: int = 5,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ── Nhánh Clinical (13 dims: 2*K + 3) ──────────────────────────────
        in_dim_clin = num_classes * 2 + 3  # [p1(K), p2(K), entropy1, entropy2, jsd]
        self.clinical_net = nn.Sequential(
            nn.Linear(in_dim_clin, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # ── Nhánh Quality (6 dims) ──────────────────────────────────────────
        in_dim_qual = 6  # [q1, q2, quality_gap, entropy1, entropy2, jsd]
        self.quality_net = nn.Sequential(
            nn.Linear(in_dim_qual, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Khởi tạo weights chuẩn kaiming và bias phù hợp cho LED."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            # Clinical: khởi tạo bias 0.0 (Sigmoid(0) = 0.5)
            self.clinical_net[-1].bias.data[0] = 0.0
            # Quality: khởi tạo bias -0.5
            self.quality_net[-1].bias.data[0] = -0.5

    def forward(
        self,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            alpha1 : (B, K) — Dirichlet params từ view 1
            alpha2 : (B, K) — Dirichlet params từ view 2
            q1     : (B, 1) — quality score view 1 (normalized [0,1])
            q2     : (B, 1) — quality score view 2 (normalized [0,1])
        """
        S1 = alpha1.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        S2 = alpha2.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p1 = alpha1 / S1  # (B, K)
        p2 = alpha2 / S2  # (B, K)

        # Shannon entropy (normalized [0, 1] qua log(K))
        log_k = torch.log(torch.tensor(float(self.num_classes), device=alpha1.device, dtype=alpha1.dtype)).clamp(min=1e-6)
        entropy1 = -(p1 * torch.log(p1.clamp(min=1e-9))).sum(dim=-1, keepdim=True) / log_k
        entropy2 = -(p2 * torch.log(p2.clamp(min=1e-9))).sum(dim=-1, keepdim=True) / log_k

        # Jensen-Shannon Divergence (view disagreement) ∈ [0, 1]
        m = 0.5 * (p1 + p2)
        kl1 = (p1 * torch.log(p1.clamp(min=1e-9) / m.clamp(min=1e-9))).sum(dim=-1, keepdim=True)
        kl2 = (p2 * torch.log(p2.clamp(min=1e-9) / m.clamp(min=1e-9))).sum(dim=-1, keepdim=True)
        jsd = (0.5 * (kl1 + kl2)).clamp(min=0.0, max=1.0)

        quality_gap = (q1 - q2).abs()  # (B, 1)

        # Nhánh Clinical
        x_clin = torch.cat([p1, p2, entropy1, entropy2, jsd], dim=-1)
        u_clinical = torch.sigmoid(self.clinical_net(x_clin)).squeeze(-1)  # (B,)

        # Nhánh Quality
        x_qual = torch.cat([q1, q2, quality_gap, entropy1, entropy2, jsd], dim=-1)
        u_quality = torch.sigmoid(self.quality_net(x_qual)).squeeze(-1)    # (B,)

        return {
            "u_clinical" : u_clinical,
            "u_quality"  : u_quality,
            "quality_gap": quality_gap.squeeze(-1),
            "jsd"        : jsd.squeeze(-1),
            "entropy1"   : entropy1.squeeze(-1),
            "entropy2"   : entropy2.squeeze(-1),
        }


# =============================================================================
# Orthogonality Loss & LED Supervision
# =============================================================================

def pearson_correlation(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Tính Pearson correlation coefficient giữa 2 vectors.
    Trả về scalar ∈ [-1, 1].
    """
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    num = (x_centered * y_centered).sum()
    var_x = x_centered.pow(2).sum()
    var_y = y_centered.pow(2).sum()
    denom = torch.sqrt(var_x * var_y + eps)
    return num / denom


def compute_orthogonality_loss(
    u_clinical: torch.Tensor,
    quality_gap: torch.Tensor,
    min_std: float = 1e-4,
) -> torch.Tensor:
    """
    L_ortho = |Pearson(u_clinical, quality_gap)|²

    Mục đích: ÉP u_clinical không tương quan với quality_gap.
    L_ortho → 0 khi disentanglement hoàn hảo.
    """
    if u_clinical.shape[0] < 4:
        return torch.tensor(0.0, device=u_clinical.device, requires_grad=True)

    std_c = u_clinical.std()
    std_q = quality_gap.std()
    if std_c < min_std or std_q < min_std:
        return torch.tensor(0.0, device=u_clinical.device, requires_grad=True)

    rho = pearson_correlation(u_clinical, quality_gap)
    return rho.pow(2)  # |ρ|² ∈ [0, 1]


def compute_led_supervision_loss(
    u_clinical: torch.Tensor,
    u_quality: torch.Tensor,
    quality_gap: torch.Tensor,
    min_std: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """
    Weak supervision & Regularization toàn diện cho LED:
    1. Orthogonality: L_ortho (ép u_clinical không phụ thuộc quality_gap)
    2. Quality supervision: L_qual (BCE + MSE trên normalized quality gap, đảm bảo AUROC > 0.85)
    3. Variance regularizer: L_var (ngăn u_clinical bị collapse thành hằng số)
    """
    l_ortho = compute_orthogonality_loss(u_clinical, quality_gap, min_std=min_std)

    # Chuẩn hóa quality gap theo ngưỡng phân tách lâm sàng (~0.25)
    target_qual = torch.clamp(quality_gap / 0.25, 0.0, 1.0).float()
    eps = 1e-7
    u_q_f = u_quality.float().clamp(min=eps, max=1.0 - eps)
    # Manual BCE in FP32 (tránh lỗi RuntimeError: binary_cross_entropy is unsafe to autocast với AMP)
    l_bce = -torch.mean(target_qual * torch.log(u_q_f) + (1.0 - target_qual) * torch.log(1.0 - u_q_f))
    l_mse = F.mse_loss(u_quality.float(), target_qual)
    l_qual = l_bce + l_mse

    # Penalize nếu phương sai u_clinical < 0.01 (ngăn sập biểu diễn)
    var_c = u_clinical.var()
    l_var = F.relu(0.01 - var_c)

    return {
        "loss_ortho": l_ortho,
        "loss_qual" : l_qual,
        "loss_var"  : l_var,
    }
