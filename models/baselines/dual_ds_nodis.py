"""
dual_ds_nodis.py
================
Baseline B4: DVEC-Net v1 — Dempster-Shafer Fusion + Heuristic Disentangle.

Đây là phiên bản gốc của DVEC-Net (theo README ban đầu):
    - Dùng Dempster-Shafer combination (thay vì QRF)
    - Dùng công thức heuristic: u_clinical = JSD(p1, p2) - λ * quality_gap
    - Không có QAES (fixed scale), không có LED (no learned MLP)

Mục đích ablation: Validate rằng DVEC-Net+ (QAES + LED + QRF) tốt hơn DVEC-Net v1.
Đây là ablation quan trọng nhất — chứng minh 3 thuật toán mới thực sự đóng góp.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from models.backbone import FundusBackbone
from models.evidential_head import EvidentialHead


def dempster_shafer_combine(alpha1: torch.Tensor, alpha2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Dempster-Shafer combination của 2 Dirichlet opinions.

    Theo Subjective Logic (Jøsang 2016):
        b_k^fused ∝ b1_k * b2_k + b1_k * u2 + b2_k * u1
        α_fused = b_fused / u_fused * K + 1

    Simplified form thường dùng trong code:
        α_fused = α1 + α2 - 1  [additive fusion, chỉ valid khi prior = Dirichlet(1)]

    Lưu ý: Cách này có thể bị Zadeh's Paradox khi 2 views mâu thuẫn.
    """
    # Additive fusion: thêm evidence từ 2 views
    # Trừ prior (1) để tránh double-counting
    alpha_fused = alpha1 + alpha2 - 1.0
    alpha_fused = alpha_fused.clamp(min=1.0)  # α_k ≥ 1 (prior constraint)
    return alpha_fused


def jsd_dirichlet(alpha1: torch.Tensor, alpha2: torch.Tensor) -> torch.Tensor:
    """
    Jensen-Shannon Divergence giữa 2 Dirichlet means (dùng probs, không phải phân phối đầy đủ).
    JSD(p1 || p2) = 0.5 * KL(p1 || m) + 0.5 * KL(p2 || m), m = 0.5*(p1+p2)

    Args:
        alpha1, alpha2: (B, K)
    Returns:
        jsd: (B,) ∈ [0, log(2)]
    """
    S1 = alpha1.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    S2 = alpha2.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    p1 = alpha1 / S1
    p2 = alpha2 / S2
    m  = 0.5 * (p1 + p2)

    # KL(p || m) = Σ p * log(p/m)
    kl1 = (p1 * (p1 / (m + 1e-8) + 1e-8).log()).sum(dim=-1)
    kl2 = (p2 * (p2 / (m + 1e-8) + 1e-8).log()).sum(dim=-1)
    return (0.5 * kl1 + 0.5 * kl2).clamp(min=0.0)  # (B,)


class DualViewDSnoDisentangle(nn.Module):
    """
    Baseline B4: DVEC-Net v1.
    - DS combination (có Zadeh's Paradox issue)
    - Heuristic disentangle: u_clinical = JSD - λ * quality_gap
    - Fixed evidence_scale (không có QAES)
    - Không có LED (không học disentanglement)
    """

    def __init__(
        self,
        num_classes: int    = 5,
        pretrained: bool    = True,
        backbone_name: str  = "efficientnet_b4",  # ← CHANGED: b0 → b4
        evidence_scale: float = 5.0,
        lambda_gap: float   = 0.2,   # heuristic λ (magic number)
    ):
        super().__init__()
        self.num_classes    = num_classes
        self.lambda_gap     = lambda_gap
        self.backbone       = FundusBackbone(pretrained=pretrained, backbone_name=backbone_name)
        self.edl_head       = EvidentialHead(
            in_features    = self.backbone.feature_dim,
            num_classes    = num_classes,
            evidence_scale = evidence_scale,
        )

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        feat1 = self.backbone(img1)
        feat2 = self.backbone(img2)

        out1  = self.edl_head(feat1)
        out2  = self.edl_head(feat2)

        alpha1 = out1["alpha"]
        alpha2 = out2["alpha"]

        # Heuristic disentangle (DVEC-Net v1 style)
        jsd         = jsd_dirichlet(alpha1, alpha2)         # (B,)
        quality_gap = (q1 - q2).abs().squeeze(-1)           # (B,)
        u_clinical  = (jsd - self.lambda_gap * quality_gap).clamp(min=0.0)  # (B,)
        u_quality   = quality_gap                           # proxy

        # DS combination
        alpha_fused = dempster_shafer_combine(alpha1, alpha2)
        S_fused     = alpha_fused.sum(dim=-1, keepdim=True)
        probs_fused = alpha_fused / S_fused
        u_model     = self.num_classes / S_fused.squeeze(-1)

        return {
            "alpha1"      : alpha1,
            "alpha2"      : alpha2,
            "probs1"      : out1["probs"],
            "probs2"      : out2["probs"],
            "alpha_fused" : alpha_fused,
            "probs_fused" : probs_fused,
            "u_model"     : u_model,
            "u_clinical"  : u_clinical,
            "u_quality"   : u_quality,
            "quality_gap" : quality_gap,
            "pred"        : probs_fused.argmax(dim=-1),
        }
