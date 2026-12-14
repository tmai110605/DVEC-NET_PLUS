import torch
import torch.nn as nn
import torch.nn.functional as F

def kl_divergence_dirichlet(alpha: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """
    Tính KL Divergence giữa Dirichlet(alpha_tilde) và Dirichlet(1).
    Regularization để ép evidence của các lớp sai về 0.
    """
    beta = torch.ones((1, num_classes), dtype=torch.float32, device=alpha.device)
    S_alpha = torch.sum(alpha, dim=-1, keepdim=True)
    S_beta = torch.sum(beta, dim=-1, keepdim=True)

    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=-1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=-1, keepdim=True) - torch.lgamma(S_beta)

    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)

    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=-1, keepdim=True) + lnB + lnB_uni
    return kl.squeeze(-1)

class EvidentialLoss(nn.Module):
    """
    Hàm mất mát Dirichlet Evidential Deep Learning (Sensoy et al., 2018)
    kết hợp Label Smoothing (Fix A6):
        L_evid = sum_k y_smooth * (digamma(S) - digamma(alpha_k))
        L_reg = KL[Dirichlet(alpha_tilde) || Dirichlet(1)]
    """
    def __init__(self, num_classes: int = 5, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing

    def forward(
        self,
        alpha: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        anneal_epochs: int = 10,
        smoothing: float = None,
    ):
        """
        Args:
            alpha: (B, K) - Tham số phân phối Dirichlet
            target: (B,) - Nhãn số nguyên (0 đến K-1)
            epoch: int - Epoch hiện tại cho KL annealing
            anneal_epochs: int - Số epoch annealing
            smoothing: float - Label smoothing epsilon (mặc định dùng self.smoothing)
        """
        if smoothing is None:
            smoothing = self.smoothing

        K = self.num_classes
        y_one_hot = F.one_hot(target, num_classes=K).float()  # (B, K)

        # Label smoothing cho Cross-Entropy under Dirichlet
        if smoothing > 0.0:
            y_smooth = y_one_hot * (1.0 - smoothing) + smoothing / K
        else:
            y_smooth = y_one_hot

        S = torch.sum(alpha, dim=-1, keepdim=True)  # (B, 1)

        # 1. Expected Cross-Entropy loss under Dirichlet with label smoothing
        loss_ce = torch.sum(y_smooth * (torch.digamma(S) - torch.digamma(alpha)), dim=-1)  # (B,)

        # 2. KL Regularization cho các lớp không phải ground-truth (dùng hard y_one_hot)
        alpha_tilde = y_one_hot + (1.0 - y_one_hot) * alpha
        kl_loss = kl_divergence_dirichlet(alpha_tilde, num_classes=K)  # (B,)

        # Annealing coefficient
        annealing_coef = min(1.0, float(epoch) / float(max(1, anneal_epochs)))
        total_evid_loss = torch.mean(loss_ce + annealing_coef * kl_loss)

        return total_evid_loss, torch.mean(loss_ce), torch.mean(kl_loss)

