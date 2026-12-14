"""
cross_view_attention.py
=======================
Quality-Conditioned Cross-View Attention (QC-CrossAttn) for Dual-View Fundus Imaging.

Key Clinical & Mathematical Principles:
1. Anatomical Complementarity:
   Macula-centered (View 1) and Disc-centered (View 2) fundus photographs capture
   complementary regions of the retina. QC-CrossAttn allows each view to query
   the other view for lesions (microaneurysms, hemorrhages, venous beading, neovascularization).
2. Quality Gating (Vanishing Noise Principle):
   If View 2 has poor optical quality (q2 -> 0), its Keys and Values are scaled
   toward 0. View 2 cannot pollute View 1 with blur or optical artifacts.
3. Bottleneck Parameter Efficiency:
   Uses an ultra-lightweight adapter bottleneck (dim=16), adding only ~0.04M parameters
   to guarantee strict, unimpeachable fairness with baselines (~4.05M total vs 4.01M baselines).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict


class QualityConditionedCrossAttention(nn.Module):
    """
    Lightweight Quality-Conditioned Cross-View Attention Module.
    Takes features (B, in_dim) from View 1 and View 2 along with quality scores (B, 1),
    and produces mutually enhanced, quality-gated representations.
    """

    def __init__(
        self,
        in_dim: int = 1280,
        bottleneck_dim: int = 16,
        num_heads: int = 2,
        dropout: float = 0.1,
        use_gating: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.bottleneck_dim = bottleneck_dim
        self.num_heads = num_heads
        self.head_dim = bottleneck_dim // num_heads
        self.use_gating = use_gating

        # Down-projection to bottleneck
        self.down_proj = nn.Linear(in_dim, bottleneck_dim, bias=False)

        # Cross-attention projections inside bottleneck
        self.proj_q = nn.Linear(bottleneck_dim, bottleneck_dim, bias=False)
        self.proj_k = nn.Linear(bottleneck_dim, bottleneck_dim, bias=False)
        self.proj_v = nn.Linear(bottleneck_dim, bottleneck_dim, bias=False)

        # Up-projection back to full feature dimension
        self.up_proj = nn.Linear(bottleneck_dim, in_dim, bias=False)

        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(dropout)

        # Learnable gating scalars initialized to 0.1 for gentle residual start
        self.gamma1 = nn.Parameter(torch.tensor(0.1))
        self.gamma2 = nn.Parameter(torch.tensor(0.1))

        # Quality weighting network for consensus fusion
        self.quality_gate = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 2),
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.down_proj, self.proj_q, self.proj_k, self.proj_v, self.up_proj]:
            nn.init.xavier_uniform_(m.weight)
        nn.init.constant_(self.quality_gate[-1].bias, 0.0)

    def _cross_attend(
        self,
        q_feat: torch.Tensor,
        kv_feat: torch.Tensor,
        kv_quality: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-attention: q_feat queries kv_feat.
        kv_feat is gated by kv_quality so poor quality views have attenuated K and V.
        """
        B = q_feat.shape[0]

        # Down-project to bottleneck space (B, bottleneck_dim)
        q_bot = self.down_proj(q_feat)
        kv_bot = self.down_proj(kv_feat)

        # (B, H, 1, head_dim)
        Q = self.proj_q(q_bot).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        # Quality gating on Key and Value:
        # If kv_quality -> 0 and use_gating is True, K and V are suppressed, preventing noise transmission.
        if self.use_gating:
            q_factor = kv_quality.view(B, 1).clamp(min=0.0, max=1.0)
        else:
            q_factor = 1.0
        K = (self.proj_k(kv_bot) * q_factor).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V = (self.proj_v(kv_bot) * q_factor).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, H, 1, 1)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Weighted value aggregation
        out_bot = torch.matmul(attn, V)  # (B, H, 1, head_dim)
        out_bot = out_bot.transpose(1, 2).contiguous().view(B, self.bottleneck_dim)

        # Up-project back to full feature dimension (B, in_dim)
        out = self.up_proj(out_bot)
        return out

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            f1, f2 : (B, in_dim) — raw visual features from shared backbone
            q1, q2 : (B, 1)      — quality scores in [0, 1]
        Returns:
            Dict containing:
                f1_enh: (B, in_dim) enhanced feature 1
                f2_enh: (B, in_dim) enhanced feature 2
                f_consensus: (B, in_dim) quality-weighted consensus feature
                weights: (B, 2) fusion weights
        """
        norm_f1 = self.norm1(f1)
        norm_f2 = self.norm2(f2)

        # 1. View 1 queries View 2 (gated by q2)
        ctx1 = self._cross_attend(norm_f1, norm_f2, q2)
        f1_enh = f1 + self.gamma1 * ctx1

        # 2. View 2 queries View 1 (gated by q1)
        ctx2 = self._cross_attend(norm_f2, norm_f1, q1)
        f2_enh = f2 + self.gamma2 * ctx2

        # 3. Consensus weighting (Quality-adaptive if use_gating else equal 50/50)
        B = f1.shape[0]
        if self.use_gating:
            qual_cat = torch.cat([q1, q2], dim=-1)  # (B, 2)
            logits_w = self.quality_gate(qual_cat)  # (B, 2)
            # Inductive bias: prioritize view with higher quality
            q_bias = torch.cat([q1 - q2, q2 - q1], dim=-1) * 2.0
            weights = F.softmax((logits_w + q_bias) / 0.5, dim=-1)  # (B, 2)

            w1 = weights[:, 0:1]
            w2 = weights[:, 1:2]

            # Quality-scaled evidence accumulation in feature space:
            # When w1 ≈ w2 ≈ 0.5 (both clean): f_consensus = f1_enh + f2_enh (full accumulation)
            # When view 2 is degraded: f_consensus = (2*w1)*f1_enh (full filter of noise)
            f_consensus = (2.0 * w1) * f1_enh + (2.0 * w2) * f2_enh
        else:
            # w/o gating: equal unweighted consensus
            weights = torch.full((B, 2), 0.5, device=f1.device)
            f_consensus = 0.5 * f1_enh + 0.5 * f2_enh

        return {
            "f1_enh": f1_enh,
            "f2_enh": f2_enh,
            "f_consensus": f_consensus,
            "weights": weights,
        }
