"""
deep_ensemble.py
================
Baseline B6: Deep Ensemble (Lakshminarayanan et al., NeurIPS 2017).

Tiêu chuẩn vàng trong Bayesian deep learning:
Train M mô hình độc lập với các random seeds khác nhau,
rồi aggregate predictions để ước lượng epistemic uncertainty.

Uncertainty = Predictive Entropy H[E[p]] hoặc Mutual Information I(y; θ).
"""

import os
import torch
import torch.nn as nn
from typing import List, Dict

from models.baselines.single_edl import SingleViewEDL


class DeepEnsemble(nn.Module):
    """
    Baseline B6: Deep Ensemble của M SingleViewEDL models.

    Args:
        models: Danh sách M models đã train với seeds khác nhau
    """

    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models     = nn.ModuleList(models)
        self.num_models = len(models)

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_paths: List[str],
        num_classes: int = 5,
        device: str = "cpu",
    ):
        """Load Deep Ensemble từ các checkpoint đã lưu."""
        models = []
        for ckpt_path in checkpoint_paths:
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint không tìm thấy: {ckpt_path}")
            model = SingleViewEDL(num_classes=num_classes, pretrained=False)
            ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state)
            model.eval()
            models.append(model)
        return cls(models).to(device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Aggregate predictions từ M models.

        Returns:
            probs        : (B, K) — mean predicted probabilities
            uncertainty  : (B,)  — predictive entropy H[E[p]]
            mutual_info  : (B,)  — I(y; θ) = epistemic uncertainty
            variance     : (B,)  — variance across models
        """
        all_probs = []
        for model in self.models:
            out = model(x)
            all_probs.append(out["probs"])

        stacked    = torch.stack(all_probs, dim=1)   # (B, M, K)
        mean_probs = stacked.mean(dim=1)              # (B, K)

        # Predictive Entropy: H[E[p]]
        pred_entropy = -(mean_probs * (mean_probs + 1e-8).log()).sum(dim=-1)  # (B,)

        # Expected Entropy: E[H[p]]
        ind_entropy  = -(stacked * (stacked + 1e-8).log()).sum(dim=-1)   # (B, M)
        exp_entropy  = ind_entropy.mean(dim=1)                            # (B,)

        # Mutual Information I(y; θ) = H[E[p]] - E[H[p]] — pure epistemic
        mutual_info  = (pred_entropy - exp_entropy).clamp(min=0.0)        # (B,)

        # Variance
        var_probs = stacked.var(dim=1).sum(dim=-1) if self.num_models > 1 \
                    else torch.zeros(mean_probs.shape[0], device=mean_probs.device)

        return {
            "probs"      : mean_probs,
            "uncertainty": pred_entropy,
            "mutual_info": mutual_info,
            "variance"   : var_probs,
            "pred"       : mean_probs.argmax(dim=-1),
        }
