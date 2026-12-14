"""
backbone.py
===========
Shared Fundus Feature Backbone với multi-architecture support.

Backbone được hỗ trợ:
  - 'efficientnet_b0' : 1280-dim, ~4M params  (baseline nhỏ nhất)
  - 'efficientnet_b3' : 1536-dim, ~12M params (baseline trung bình)
  - 'efficientnet_b4' : 1792-dim, ~19M params ★ RECOMMENDED
  - 'convnext_tiny'   : 768-dim,  ~28M params (ConvNeXt-style)
  - 'convnext_small'  : 768-dim,  ~50M params
  - 'swin_tiny'       : 768-dim,  ~28M params (Swin Transformer)

Lý do chọn EfficientNet-B4 cho nghiên cứu:
  1. Feature dim 1792 vs 1280 của B0 (+40% richness)
  2. Kiểm chứng QWK ~0.92-0.94 trên APTOS/EyePACS trong nhiều paper DR
  3. Không quá nặng (~19M params vs 89M ConvNeXt-Base), phù hợp dataset ~1200 pairs
  4. Đã có trong torchvision, không thêm dependency mới
"""

import torch
import torch.nn as nn
from torchvision.models import (
    efficientnet_b0, EfficientNet_B0_Weights,
    efficientnet_b3, EfficientNet_B3_Weights,
    efficientnet_b4, EfficientNet_B4_Weights,
    convnext_tiny,   ConvNeXt_Tiny_Weights,
    convnext_small,  ConvNeXt_Small_Weights,
    swin_t,          Swin_T_Weights,
)


class FundusBackbone(nn.Module):
    """
    Trích xuất biểu diễn đặc trưng f(x) từ ảnh đáy mắt.

    Attributes:
        feature_dim (int): Số chiều output feature (phụ thuộc backbone).
    """

    # Registry: name → (feature_dim, builder_fn, default_weights)
    _REGISTRY = {
        "efficientnet_b0": (1280, efficientnet_b0, EfficientNet_B0_Weights.DEFAULT),
        "efficientnet_b3": (1536, efficientnet_b3, EfficientNet_B3_Weights.DEFAULT),
        "efficientnet_b4": (1792, efficientnet_b4, EfficientNet_B4_Weights.DEFAULT),
        "convnext_tiny":   (768,  convnext_tiny,   ConvNeXt_Tiny_Weights.DEFAULT),
        "convnext_small":  (768,  convnext_small,  ConvNeXt_Small_Weights.DEFAULT),
        "swin_tiny":       (768,  swin_t,          Swin_T_Weights.DEFAULT),
    }

    def __init__(
        self,
        pretrained: bool    = True,
        backbone_name: str  = "efficientnet_b4",
        dropout: float      = 0.0,
    ):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name not in self._REGISTRY:
            raise ValueError(
                f"Backbone '{backbone_name}' không được hỗ trợ. "
                f"Chọn một trong: {list(self._REGISTRY.keys())}"
            )

        feat_dim, builder, weights = self._REGISTRY[backbone_name]
        self.feature_dim = feat_dim
        base = builder(weights=weights if pretrained else None)

        if backbone_name.startswith("efficientnet"):
            # EfficientNet: features → AdaptiveAvgPool → Flatten
            self.features = base.features
            self.pool     = nn.AdaptiveAvgPool2d((1, 1))
            self.flatten  = nn.Flatten()
            self._arch    = "efficientnet"

        elif backbone_name.startswith("convnext"):
            # ConvNeXt: features → avgpool (adaptive 1×1) → norm → flatten
            # Trong torchvision, ConvNeXt không có top-level `flatten` attribute.
            # `classifier` là Sequential(LayerNorm2d, Flatten, Linear).
            # Ta trích xuất LayerNorm2d và Flatten từ classifier để chuẩn hóa đúng chuẩn pretrained.
            self.features = base.features
            self.pool     = base.avgpool   # ConvNeXt avgpool (~AdaptiveAvgPool2d)
            if hasattr(base, "classifier") and len(base.classifier) >= 2:
                self.norm    = base.classifier[0]  # LayerNorm2d
                self.flatten = base.classifier[1]  # Flatten
            else:
                self.norm    = nn.Identity()
                self.flatten = nn.Flatten(1)
            self._arch    = "convnext"

        elif backbone_name.startswith("swin"):
            # Swin Transformer: features → norm → permute → avgpool → flatten
            self.features  = base.features
            self.norm      = getattr(base, "norm", nn.Identity())
            self.permute   = getattr(base, "permute", nn.Identity())
            self.avgpool   = getattr(base, "avgpool", nn.AdaptiveAvgPool2d(1))
            self.flatten   = getattr(base, "flatten", nn.Flatten(1))
            self._arch     = "swin"

        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._arch == "efficientnet":
            feat = self.features(x)        # (B, C, H', W')
            feat = self.pool(feat)         # (B, C, 1, 1)
            feat = self.flatten(feat)      # (B, C)

        elif self._arch == "convnext":
            feat = self.features(x)        # (B, C, H', W')
            feat = self.pool(feat)         # (B, C, 1, 1)
            feat = self.norm(feat)         # (B, C, 1, 1)
            feat = self.flatten(feat)      # (B, C)

        else:  # swin
            feat = self.features(x)        # (B, H', W', C)
            feat = self.norm(feat)
            feat = self.permute(feat)      # (B, C, H', W')
            feat = self.avgpool(feat)      # (B, C, 1, 1)
            feat = self.flatten(feat)      # (B, C)

        return self.drop(feat)

    @classmethod
    def available_backbones(cls):
        """Trả về danh sách backbone được hỗ trợ và feature dims."""
        return {k: v[0] for k, v in cls._REGISTRY.items()}
