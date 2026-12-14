"""
models/baselines/dual_ordinal_baselines.py
==========================================
Dual-View Ordinal & Weighted-Kappa Baselines:

1. B8: DualViewCORALPlus
   - Same shared FundusBackbone + QualityConditionedCrossAttention (d_b=64, H=4) as DVEC-Net+.
   - Rank-consistent CORAL head trained with FAIR auxiliary supervision matching DVEC-Net+:
     L = L_coral_bce + 0.50 * L_QWK_mse + 0.20 * L_CE + 0.15 * L_aux.
   - Resolves the low top-1 accuracy artifact of vanilla BCE-only CORAL (B7).

2. B9: DualViewCORN (Shi, Cao & Raschka, Pattern Analysis and Applications 2023)
   - Same shared FundusBackbone + QualityConditionedCrossAttention as DVEC-Net+.
   - Conditional Ordinal Regression head predicting K-1 unconstrained conditional logits
     q_k = P(Y >= k | Y >= k-1), chaining P(Y >= k) = prod_{j=1}^k q_j (guaranteed monotone!).
   - Trained with CORN conditional BCE + fair auxiliary supervision (L_QWK + L_CE + L_aux).

3. B10: DualViewWKappa (de La Torre et al., Pattern Recognition Letters 2018)
   - Same shared FundusBackbone + QualityConditionedCrossAttention as DVEC-Net+.
   - Trained with Differentiable Quadratic Weighted Kappa Loss + Expected-Grade MSE + L_CE + L_aux.
   - Supports both simplex MAP argmax (B10a) and Validation-Optimized Continuous Thresholds
     on expected grade y_hat in [0, 4] (B10b: Dual-View Reg + OptThresh).
"""

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from models.backbone import FundusBackbone
from models.cross_view_attention import QualityConditionedCrossAttention
from models.baselines.dual_coral import CoralRankHead, coral_binary_loss
from utils.metrics import compute_qwk


# ===========================================================================
# 1. B8: Fair-Loss Dual-View CORAL+
# ===========================================================================
class DualViewCORALPlus(nn.Module):
    """Dual-View CORAL with simplex argmax prediction and auxiliary view probabilities."""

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
        self.head = CoralRankHead(in_features=feature_dim, num_classes=num_classes)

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
        cons = self.head(cva["f_consensus"])
        out1 = self.head(cva["f1_enh"])
        out2 = self.head(cva["f2_enh"])
        # Use simplex MAP argmax (consistent with L_CE + L_QWK supervision)
        pred = cons["probs"].argmax(dim=-1)
        return {
            "logits_fused": cons["logits"],
            "logits1": out1["logits"],
            "logits2": out2["logits"],
            "probs_fused": cons["probs"],
            "probs1": out1["probs"],
            "probs2": out2["probs"],
            "pred": pred,
            "expected_grade": cons["expected_grade"],
            "u_model": cons["u_model"],
            "fusion_weights": cva["weights"],
        }


def compute_coral_plus_loss(
    out: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    num_classes: int = 5,
    lambda_qwk: float = 0.50,
    lambda_ce: float = 0.20,
    lambda_aux: float = 0.15,
) -> torch.Tensor:
    l_coral = coral_binary_loss(out["logits_fused"], labels, num_classes)
    l_qwk = F.mse_loss(out["expected_grade"].float(), labels.float())
    l_ce = F.cross_entropy(out["probs_fused"].float().clamp(min=1e-7).log(), labels)
    l_aux = 0.5 * (
        coral_binary_loss(out["logits1"], labels, num_classes)
        + coral_binary_loss(out["logits2"], labels, num_classes)
    ) + 0.5 * (
        F.cross_entropy(out["probs1"].float().clamp(min=1e-7).log(), labels)
        + F.cross_entropy(out["probs2"].float().clamp(min=1e-7).log(), labels)
    )
    return l_coral + lambda_qwk * l_qwk + lambda_ce * l_ce + lambda_aux * l_aux


# ===========================================================================
# 2. B9: Fair-Loss Dual-View CORN (Conditional Ordinal Regression)
# ===========================================================================
class CornRankHead(nn.Module):
    """
    CORN Head (Shi et al., 2023):
      Predicts K-1 unconstrained conditional logits c_k for P(Y >= k | Y >= k-1).
      Unconditional exceedance: P(Y >= k) = prod_{j=1}^k sigmoid(c_j), strictly monotone!
    """

    def __init__(self, in_features: int, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1
        self.fc = nn.Linear(in_features, self.num_thresholds)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        cond_logits = self.fc(feat)                        # (B, 4)
        cond_probs = torch.sigmoid(cond_logits.float())    # q_k = P(Y >= k | Y >= k-1)
        p_cum = torch.cumprod(cond_probs, dim=-1)          # P(Y >= k), strictly decreasing

        p0 = (1.0 - p_cum[:, 0:1]).clamp(min=1e-7)
        p_mid = (p_cum[:, :-1] - p_cum[:, 1:]).clamp(min=1e-7)
        p_last = p_cum[:, -1:].clamp(min=1e-7)
        probs = torch.cat([p0, p_mid, p_last], dim=-1)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        pred = probs.argmax(dim=-1)
        expected_grade = p_cum.sum(dim=-1)
        log_k = float(np.log(self.num_classes))
        entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1) / log_k

        return {
            "cond_logits": cond_logits,
            "p_cum": p_cum,
            "probs": probs,
            "pred": pred,
            "expected_grade": expected_grade,
            "u_model": entropy,
        }


def corn_conditional_loss(cond_logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """Exact CORN conditional binary cross-entropy loss across K-1 conditional subsets."""
    logits = cond_logits.float()
    total = torch.tensor(0.0, device=labels.device)
    n_active = 0
    for k in range(1, num_classes):
        # Subset condition: Y >= k - 1 (always true for k=1)
        mask = labels >= (k - 1)
        if mask.any():
            target_k = (labels[mask] >= k).float()
            total = total + F.binary_cross_entropy_with_logits(logits[mask, k - 1], target_k, reduction="mean")
            n_active += 1
    return total / max(1, n_active)


class DualViewCORN(nn.Module):
    """Dual-View CORN baseline matching DVEC-Net+ backbone and cross-view fusion."""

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
        self.head = CornRankHead(in_features=feature_dim, num_classes=num_classes)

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
        cons = self.head(cva["f_consensus"])
        out1 = self.head(cva["f1_enh"])
        out2 = self.head(cva["f2_enh"])
        return {
            "cond_logits_fused": cons["cond_logits"],
            "cond_logits1": out1["cond_logits"],
            "cond_logits2": out2["cond_logits"],
            "probs_fused": cons["probs"],
            "probs1": out1["probs"],
            "probs2": out2["probs"],
            "pred": cons["pred"],
            "expected_grade": cons["expected_grade"],
            "u_model": cons["u_model"],
            "fusion_weights": cva["weights"],
        }


def compute_corn_fair_loss(
    out: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    num_classes: int = 5,
    lambda_qwk: float = 0.50,
    lambda_ce: float = 0.20,
    lambda_aux: float = 0.15,
) -> torch.Tensor:
    l_corn = corn_conditional_loss(out["cond_logits_fused"], labels, num_classes)
    l_qwk = F.mse_loss(out["expected_grade"].float(), labels.float())
    l_ce = F.cross_entropy(out["probs_fused"].float().clamp(min=1e-7).log(), labels)
    l_aux = 0.5 * (
        corn_conditional_loss(out["cond_logits1"], labels, num_classes)
        + corn_conditional_loss(out["cond_logits2"], labels, num_classes)
    ) + 0.5 * (
        F.cross_entropy(out["probs1"].float().clamp(min=1e-7).log(), labels)
        + F.cross_entropy(out["probs2"].float().clamp(min=1e-7).log(), labels)
    )
    return l_corn + lambda_qwk * l_qwk + lambda_ce * l_ce + lambda_aux * l_aux


# ===========================================================================
# 3. B10: Dual-View Weighted Kappa Loss + Expected-Value Regression
# ===========================================================================
def differentiable_wkappa_loss(probs: torch.Tensor, labels: torch.Tensor, num_classes: int = 5,
                               eps: float = 1e-6) -> torch.Tensor:
    """
    Differentiable Quadratic Weighted Kappa Loss (de La Torre et al., PRL 2018).
    Minimizes (sum_{i,j} w_{ij} O_{ij}) / (sum_{i,j} w_{ij} E_{ij} + eps) == 1 - QWK_soft.
    """
    p = probs.float()
    bsz = p.shape[0]
    y_oh = F.one_hot(labels.long(), num_classes=num_classes).float()  # (B, K)

    idx = torch.arange(num_classes, device=p.device, dtype=torch.float32)
    w = (idx.unsqueeze(1) - idx.unsqueeze(0)).pow(2) / float((num_classes - 1) ** 2)  # (K, K)

    obs = torch.matmul(y_oh.t(), p) / max(1.0, float(bsz))  # (K, K)
    hist_y = y_oh.mean(dim=0, keepdim=True).t()             # (K, 1)
    hist_p = p.mean(dim=0, keepdim=True)                    # (1, K)
    exp = torch.matmul(hist_y, hist_p)                      # (K, K)

    num = (w * obs).sum()
    den = (w * exp).sum().clamp(min=eps)
    return num / den


class DualViewWKappa(nn.Module):
    """Dual-View model trained with Differentiable QWK Loss + Expected-Grade Regression."""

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
        self.fc = nn.Linear(feature_dim, num_classes)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def _decode(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.fc(feat)
        probs = F.softmax(logits.float(), dim=-1)
        grades = torch.arange(self.num_classes, device=feat.device, dtype=probs.dtype)
        expected_grade = (probs * grades).sum(dim=-1)
        pred = probs.argmax(dim=-1)
        log_k = float(np.log(self.num_classes))
        entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1) / log_k
        return {
            "logits": logits,
            "probs": probs,
            "pred": pred,
            "expected_grade": expected_grade,
            "u_model": entropy,
        }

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
        cons = self._decode(cva["f_consensus"])
        out1 = self._decode(cva["f1_enh"])
        out2 = self._decode(cva["f2_enh"])
        return {
            "logits_fused": cons["logits"],
            "probs_fused": cons["probs"],
            "probs1": out1["probs"],
            "probs2": out2["probs"],
            "pred": cons["pred"],
            "expected_grade": cons["expected_grade"],
            "u_model": cons["u_model"],
            "fusion_weights": cva["weights"],
        }


def compute_wkappa_fair_loss(
    out: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    num_classes: int = 5,
    lambda_qwk: float = 0.50,
    lambda_ce: float = 0.30,
    lambda_aux: float = 0.15,
) -> torch.Tensor:
    l_wk = differentiable_wkappa_loss(out["probs_fused"], labels, num_classes)
    l_mse = F.mse_loss(out["expected_grade"].float(), labels.float())
    l_ce = F.cross_entropy(out["logits_fused"].float(), labels)
    l_aux = 0.5 * (
        F.cross_entropy(out["probs1"].float().clamp(min=1e-7).log(), labels)
        + F.cross_entropy(out["probs2"].float().clamp(min=1e-7).log(), labels)
    )
    return l_wk + lambda_qwk * l_mse + lambda_ce * l_ce + lambda_aux * l_aux


def optimize_continuous_thresholds(y_cont_val: np.ndarray, y_true_val: np.ndarray) -> np.ndarray:
    """
    Optimizes 4 monotone cutpoints [t1 < t2 < t3 < t4] on Validation continuous predictions
    to maximize Validation QWK (standard Kaggle/DR ordinal regression post-processing).
    """
    init_t = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)

    def neg_qwk(t):
        t_sorted = np.sort(t)
        preds = np.digitize(y_cont_val, t_sorted)
        return -compute_qwk(y_true_val, preds)

    res = minimize(neg_qwk, init_t, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3})
    best_t = np.sort(res.x)
    if -neg_qwk(best_t) < -neg_qwk(init_t):
        return init_t
    return best_t


def apply_continuous_thresholds(y_cont: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(y_cont, np.sort(thresholds)).astype(int)
