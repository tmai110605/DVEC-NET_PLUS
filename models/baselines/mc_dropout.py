import torch
import torch.nn as nn
from models.backbone import FundusBackbone

class MCDropoutModel(nn.Module):
    """
    Baseline Monte-Carlo Dropout (MC-Dropout):
    Lấy mẫu N lần trong quá trình suy luận (Inference) bằng cách giữ Dropout hoạt động.
    Đo lường độ bất định thông qua phương sai dự đoán và predictive entropy.
    """
    def __init__(
        self,
        num_classes: int    = 5,
        dropout_p: float    = 0.3,
        num_samples: int    = 20,
        pretrained: bool    = False,
        backbone_name: str  = "efficientnet_b4",  # ← CHANGED: b0 → b4
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_samples = num_samples
        self.backbone    = FundusBackbone(pretrained=pretrained, backbone_name=backbone_name)
        self.dropout     = nn.Dropout(p=dropout_p)
        self.classifier  = nn.Linear(self.backbone.feature_dim, num_classes)

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x)
        feat = self.dropout(feat)
        logits = self.classifier(feat)
        probs = torch.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "uncertainty": entropy,
            "pred": probs.argmax(dim=-1),
        }

    @torch.no_grad()
    def predict_with_uncertainty(self, x: torch.Tensor):
        """
        Thực hiện lấy mẫu Monte-Carlo N lần bằng cách ép Dropout bật trong lúc inference.
        """
        self.dropout.train()  # Ép dropout luôn hoạt động
        preds = []
        for _ in range(self.num_samples):
            feat = self.backbone(x)
            feat = self.dropout(feat)
            logits = self.classifier(feat)
            probs = torch.softmax(logits, dim=-1)
            preds.append(probs)

        # preds: (num_samples, B, K) -> (B, num_samples, K)
        stacked = torch.stack(preds, dim=1)
        mean_probs = torch.mean(stacked, dim=1)  # (B, K)
        var_probs = torch.var(stacked, dim=1).sum(dim=-1)  # (B,)

        # Predictive Entropy
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=-1)

        return {
            "probs": mean_probs,
            "variance": var_probs,
            "uncertainty": entropy
        }
