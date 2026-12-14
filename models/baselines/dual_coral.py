"""
models/baselines/dual_coral.py
==============================
Baseline B7: Dual-View CORAL (Cao et al., Pattern Recognition Letters 2020).

Strict 1-to-1 ordinal baseline for evaluating Ordinal Evidential Thresholding (OET):
  * Identical shared FundusBackbone (EfficientNet-B4, 1792-d) as DVEC-Net+.
  * Identical QualityConditionedCrossAttention (bottleneck=64, heads=4) as DVEC-Net+.
  * Replaces ONLY the OrdinalEvidentialHead + LED with standard rank-consistent
    CORAL binary logits (shared weight w + 4 ordered cutpoint biases) trained via
    cumulative binary cross-entropy.
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import FundusBackbone
from models.cross_view_attention import QualityConditionedCrossAttention


class CoralRankHead(nn.Module):
    """Standard CORAL rank-consistent ordinal head: z_k = w^T f + b_k (monotonically ordered)."""

    def __init__(self, in_features: int, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.base_bias = nn.Parameter(torch.tensor(1.5))
        self.step_deltas = nn.Parameter(torch.full((self.num_thresholds - 1,), 0.5))
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        base = self.fc(feat)  # (B, 1)
        steps = F.softplus(self.step_deltas)
        offsets = torch.cat([
            torch.zeros(1, device=feat.device, dtype=feat.dtype),
            torch.cumsum(steps, dim=0),
        ])  # [0, s1, s1+s2, s1+s2+s3]
        logits = base + self.base_bias - offsets.unsqueeze(0)  # (B, 4), z_1 >= z_2 >= z_3 >= z_4
        p_cum = torch.sigmoid(logits)                          # (B, 4), P(y >= k)

        p0 = (1.0 - p_cum[:, 0:1]).clamp(min=1e-7)
        p_mid = (p_cum[:, :-1] - p_cum[:, 1:]).clamp(min=1e-7)
        p_last = p_cum[:, -1:].clamp(min=1e-7)
        probs = torch.cat([p0, p_mid, p_last], dim=-1)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        pred = (p_cum > 0.5).sum(dim=-1).long()
        expected_grade = p_cum.sum(dim=-1)
        log_k = torch.log(torch.tensor(float(self.num_classes), device=feat.device, dtype=probs.dtype))
        entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1) / log_k

        return {
            "logits": logits,
            "p_cum": p_cum,
            "probs": probs,
            "pred": pred,
            "expected_grade": expected_grade,
            "u_model": entropy,
        }


def coral_binary_loss(logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """Standard CORAL cumulative binary cross-entropy loss over K-1 thresholds."""
    thresholds = torch.arange(1, num_classes, device=labels.device).unsqueeze(0)  # (1, 4)
    targets = (labels.unsqueeze(1) >= thresholds).float()                         # (B, 4)
    return F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="mean")


class DualViewCORAL(nn.Module):
    """Dual-View CORAL baseline matching DVEC-Net+ backbone and cross-view fusion."""

    def __init__(
        self,
        num_classes: int = 5,
        pretrained: bool = True,
        backbone_name: str = "efficientnet_b4",
        feature_dim: int = None,
        bottleneck_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = FundusBackbone(pretrained=pretrained, backbone_name=backbone_name)
        if feature_dim is None:
            feature_dim = self.backbone.feature_dim
        self.cross_attn = QualityConditionedCrossAttention(
            in_dim=feature_dim,
            bottleneck_dim=bottleneck_dim,
            num_heads=num_heads,
            dropout=dropout,
            use_gating=True,
        )
        self.coral_head = CoralRankHead(in_features=feature_dim, num_classes=num_classes)

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        f1 = self.backbone(img1)
        f2 = self.backbone(img2)
        cva = self.cross_attn(f1, f2, q1, q2)
        cons = self.coral_head(cva["f_consensus"])
        out1 = self.coral_head(cva["f1_enh"])
        out2 = self.coral_head(cva["f2_enh"])
        return {
            "logits_fused": cons["logits"],
            "logits1": out1["logits"],
            "logits2": out2["logits"],
            "probs_fused": cons["probs"],
            "pred": cons["pred"],
            "expected_grade": cons["expected_grade"],
            "u_model": cons["u_model"],
            "fusion_weights": cva["weights"],
        }
