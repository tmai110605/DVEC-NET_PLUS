"""
models/quality_regressor.py
===========================
Standalone image-based fundus quality estimator for DVEC-Net+.

Predicts two quantities directly from a single RGB fundus image (no metadata):
  1. q_hat   in (0, 1): continuous composite quality score used as input to DVEC-Net+
                        at inference time (eliminating oracle quality leakage).
  2. u_opt   in (0, 1): probability that the capture is optically inadequate
                        (1 - P(gradable)), supervised by DeepDRiD's binary
                        'Overall quality' annotation (1 = gradable, 0 = inadequate)
                        on the training split only.
"""

from typing import Dict
import torch
import torch.nn as nn
from torchvision import models, transforms


QUALITY_IMG_SIZE = 224

QUALITY_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((QUALITY_IMG_SIZE, QUALITY_IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class FundusQualityRegressor(nn.Module):
    """Lightweight ResNet-18 dual-head fundus quality estimator (~11.2M params, <3 ms/img)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),  # [logit_q_score, logit_gradable]
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.encoder(x)
        out = self.head(feat)
        q_hat = torch.sigmoid(out[:, 0:1]).clamp(0.05, 1.0)
        logit_grad = out[:, 1:2]
        p_grad = torch.sigmoid(logit_grad)
        u_opt = 1.0 - p_grad
        return {
            "q_hat": q_hat,            # (B, 1) continuous quality in [0.05, 1.0]
            "logit_grad": logit_grad,  # (B, 1) raw logit for BCEWithLogitsLoss
            "p_grad": p_grad,          # (B, 1) P(Overall quality == 1)
            "u_opt": u_opt,            # (B, 1) P(optically inadequate)
        }
