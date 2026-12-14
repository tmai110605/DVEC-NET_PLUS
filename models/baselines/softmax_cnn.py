"""
softmax_cnn.py
==============
Baseline B1: Standard CNN + Softmax.

Mô hình deterministic đơn giản nhất — không có uncertainty estimation.
Uncertainty proxy: softmax entropy = -Σ p_k log(p_k).

Dùng làm lower bound trong ablation study (Table 1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from models.backbone import FundusBackbone


class SoftmaxCNN(nn.Module):
    """
    EfficientNet (backbone_name) + Linear head + Softmax.
    Baseline B1: Deterministic CNN.

    Uncertainty = softmax entropy (KHÔNG phải true uncertainty).
    Dùng cho single-view input.
    """

    def __init__(
        self,
        num_classes: int    = 5,
        pretrained: bool    = True,
        backbone_name: str  = "efficientnet_b4",  # ← CHANGED: b0 → b4 cho fair comparison
        dropout: float      = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone    = FundusBackbone(pretrained=pretrained, backbone_name=backbone_name)
        self.dropout     = nn.Dropout(p=dropout)
        self.fc          = nn.Linear(self.backbone.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat   = self.backbone(x)
        feat   = self.dropout(feat)
        logits = self.fc(feat)
        probs  = F.softmax(logits, dim=-1)

        # Softmax entropy as uncertainty proxy
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)  # (B,)

        return {
            "logits"     : logits,
            "probs"      : probs,
            "uncertainty": entropy,  # proxy, not true uncertainty
            "pred"       : probs.argmax(dim=-1),
        }
