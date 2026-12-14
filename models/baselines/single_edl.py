"""
single_edl.py
=============
Baseline B2: Single-View EDL (Evidential Deep Learning).

EDL chuẩn theo Sensoy et al. (NeurIPS 2018).
Dùng single image (không có dual-view).
Uncertainty = K/S (Dirichlet-based, không phải entropy proxy).

Cho thấy rằng dual-view là cần thiết — DVEC-Net+ vượt trội nhờ
dùng thông tin từ cả 2 góc chụp.
"""

import torch
import torch.nn as nn
from typing import Dict

from models.backbone import FundusBackbone
from models.evidential_head import EvidentialHead


class SingleViewEDL(nn.Module):
    """
    Baseline B2: Single-view EDL.
    Backbone + EvidentialHead (fixed evidence_scale).
    Không có QAES, không có dual-view fusion, không có disentanglement.
    """

    def __init__(
        self,
        num_classes: int      = 5,
        pretrained: bool      = True,
        backbone_name: str    = "efficientnet_b4",  # ← CHANGED: b0 → b4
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

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x)
        out  = self.edl_head(feat)
        out["pred"] = out["probs"].argmax(dim=-1)
        return out
