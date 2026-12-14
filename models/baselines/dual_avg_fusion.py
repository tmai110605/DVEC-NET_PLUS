"""
dual_avg_fusion.py
==================
Baseline B3: Dual-View Average Fusion.

Dùng 2 views như DVEC-Net+ nhưng fusion bằng TRUNG BÌNH ĐƠN GIẢN
thay vì QRF (Riemannian Barycenter). Không có QAES, không có LED.

Mục đích ablation: Validate rằng QRF tốt hơn simple averaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from models.backbone import FundusBackbone
from models.evidential_head import EvidentialHead


class DualViewAverageFusion(nn.Module):
    """
    Baseline B3: Dual-view với simple average fusion.
    alpha_fused = (alpha1 + alpha2) / 2  [không có quality weighting]

    So sánh với DVEC-Net+:
    - Có: dual-view input
    - Không có: QAES, LED (disentanglement), QRF (Riemannian fusion)
    """

    def __init__(
        self,
        num_classes: int    = 5,
        pretrained: bool    = True,
        backbone_name: str  = "efficientnet_b4",  # ← CHANGED: b0 → b4
        evidence_scale: float = 5.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone    = FundusBackbone(pretrained=pretrained, backbone_name=backbone_name)
        self.edl_head    = EvidentialHead(
            in_features    = self.backbone.feature_dim,
            num_classes    = num_classes,
            evidence_scale = evidence_scale,
        )

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        q1: torch.Tensor = None,  # Không dùng quality, nhưng giữ interface đồng nhất
        q2: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        feat1 = self.backbone(img1)
        feat2 = self.backbone(img2)

        out1  = self.edl_head(feat1)
        out2  = self.edl_head(feat2)

        # Simple average fusion (no quality weighting)
        alpha_fused = (out1["alpha"] + out2["alpha"]) / 2.0
        S_fused     = alpha_fused.sum(dim=-1, keepdim=True)
        probs_fused = alpha_fused / S_fused
        uncertainty = self.num_classes / S_fused.squeeze(-1)

        return {
            "alpha1"       : out1["alpha"],
            "alpha2"       : out2["alpha"],
            "probs1"       : out1["probs"],
            "probs2"       : out2["probs"],
            "alpha_fused"  : alpha_fused,
            "probs_fused"  : probs_fused,
            "uncertainty"  : uncertainty,
            "u_model"      : uncertainty,  # alias
            "u_clinical"   : torch.zeros_like(uncertainty),  # N/A for this baseline
            "u_quality"    : torch.zeros_like(uncertainty),  # N/A
            "pred"         : probs_fused.argmax(dim=-1),
        }
