"""
dataset_deepdrid_pairs.py
=========================
DeepDRiD Dual-View Pairs Dataset — dùng cho TRAINING DVEC-Net+.

Mỗi bệnh nhân trong DeepDRiD có 2 ảnh/mắt:
  - l1: macula-centered, l2: disc-centered  (mắt trái)
  - r1: macula-centered, r2: disc-centered  (mắt phải)

Dataset này ghép chúng thành pairs (img1, img2) kèm quality scores (q1, q2).
DVEC-Net+ cần cả 2 images cùng lúc trong forward pass.

Khác với dataset_deepdrid.py (dùng cho evaluation, load từng ảnh đơn).
"""

import os
import random
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset
from typing import Optional, Callable, Dict, List, Tuple


def extract_quality_score(row: pd.Series) -> float:
    """
    Trích xuất continuous quality score ∈ [0, 1] từ DeepDRiD annotations:
    - Clarity ∈ [0, 10]
    - Field definition ∈ [0, 10]
    - Artifact ∈ [0, 10] (10 là artifact nặng nhất → (10 - Artifact) là điểm sạch)
    Composite formula: (Clarity + Field definition + (10 - Artifact)) / 30.0
    """
    if "Clarity" in row and "Field definition" in row and "Artifact" in row:
        try:
            c = float(row["Clarity"])
            f = float(row["Field definition"])
            a = float(row["Artifact"])
            return float(max(0.05, min(1.0, (c + f + (10.0 - a)) / 30.0)))
        except (ValueError, TypeError):
            pass

    # Fallback cho các trường hợp khác
    raw = float(row.get("Overall quality", 0.0))
    # Trong DeepDRiD, Overall quality = 0 nghĩa là Good/Gradable, 1 là Ungradable
    return 0.8 if raw == 0.0 else 0.35


class DeepDRiDPairsDataset(Dataset):
    """
    Load DeepDRiD dưới dạng dual-view pairs cho DVEC-Net+ training.

    Mỗi sample trả về:
        img1    : Tensor (C, H, W) — view 1 (macula-centered, *1.jpg)
        img2    : Tensor (C, H, W) — view 2 (disc-centered,   *2.jpg)
        quality1: Tensor (1,)      — overall quality score view 1 (normalized 0-1)
        quality2: Tensor (1,)      — overall quality score view 2 (normalized 0-1)
        label   : Tensor long      — DR grade (0-4)

    Args:
        deepdrid_dir : Thư mục gốc chứa regular-fundus-training / regular-fundus-validation
        split        : "training" | "validation" | "all" (gộp cả 2)
        transform    : torchvision transform áp dụng cho từng ảnh
        max_quality  : Giá trị quality score tối đa để chuẩn hóa về [0,1]
                       (DeepDRiD dùng thang 0-10, mặc định normalize bằng 10)
    """

    def __init__(
        self,
        deepdrid_dir: str,
        split: str = "training",
        transform: Optional[Callable] = None,
        max_quality: float = 10.0,
    ):
        self.split = split
        self.transform = transform
        self.max_quality = max_quality
        self.pairs: List[Dict] = []

        splits = (
            ["training", "validation"] if split == "all" else [split]
        )

        for sp in splits:
            folder = f"regular-fundus-{sp}"
            csv_path = os.path.join(deepdrid_dir, folder, f"regular-fundus-{sp}.csv")
            img_root = os.path.join(deepdrid_dir, folder, "Images")

            if not os.path.exists(csv_path):
                print(f"[WARN] Không tìm thấy CSV: {csv_path}")
                continue

            df = pd.read_csv(csv_path)
            self._build_pairs(df, img_root)

        if len(self.pairs) == 0:
            print(f"[WARN] DeepDRiDPairsDataset: không tải được pair nào từ '{deepdrid_dir}'.")

    # ------------------------------------------------------------------
    def _build_pairs(self, df: pd.DataFrame, img_root: str) -> None:
        """
        Ghép (img_*1.jpg, img_*2.jpg) thành pairs từ DataFrame.

        Logic: Với mỗi patient_id, tìm tất cả images rồi group theo suffix:
          - suffix "1" (e.g. 4_l1.jpg) → view 1 (macula)
          - suffix "2" (e.g. 4_l2.jpg) → view 2 (disc)
        Nếu thiếu một trong hai → bỏ qua.
        """
        # Xác định cột DR grade
        grade_cols = ["left_eye_DR_Level", "right_eye_DR_Level", "patient_DR_Level"]

        for _, row in df.iterrows():
            patient_id = str(row["patient_id"]).strip()
            image_id   = str(row["image_id"]).strip()  # e.g. "4_l1" or "4_r2"

            # --- Đọc DR grade ---
            dr_level = None
            for col in grade_cols:
                val = row.get(col)
                if pd.notna(val) and str(val).strip() != "":
                    try:
                        dr_level = int(float(val))
                        break
                    except ValueError:
                        continue
            if dr_level is None:
                continue

            # --- Xác định view: 1 hay 2 ---
            # image_id thường kết thúc bằng "1" hoặc "2"
            if image_id.endswith("1"):
                base_id = image_id[:-1]   # strip trailing "1" → stem
                view_suffix_other = "2"
                is_view1 = True
            elif image_id.endswith("2"):
                base_id = image_id[:-1]
                view_suffix_other = "1"
                is_view1 = False
            else:
                continue  # không nhận dạng được

            # Chỉ xử lý view 1 để tránh tạo pair trùng
            if not is_view1:
                continue

            # --- Build paths ---
            id1 = image_id                           # e.g. "4_l1"
            id2 = base_id + view_suffix_other        # e.g. "4_l2"

            path1 = os.path.join(img_root, patient_id, id1 + ".jpg")
            path2 = os.path.join(img_root, patient_id, id2 + ".jpg")

            if not os.path.exists(path1) or not os.path.exists(path2):
                continue

            # --- Quality scores (chuẩn hóa [0, 1] từ Clarity, Field def, Artifact) ---
            q1 = extract_quality_score(row)
            mask = df["image_id"].astype(str).str.strip() == id2
            if mask.any():
                q2_row = df[mask].iloc[0]
                q2 = extract_quality_score(q2_row)
            else:
                q2 = q1  # fallback nếu không tìm được

            self.pairs.append({
                "path1"  : path1,
                "path2"  : path2,
                "q1"     : q1,
                "q2"     : q2,
                "label"  : dr_level,
                "patient": patient_id,
            })

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor,
                                             torch.Tensor, torch.Tensor,
                                             torch.Tensor]:
        pair = self.pairs[idx]

        img1 = Image.open(pair["path1"]).convert("RGB")
        img2 = Image.open(pair["path2"]).convert("RGB")

        # Quality scores đã là [0, 1]
        raw_q1 = float(pair["q1"])
        raw_q2 = float(pair["q2"])

        # Quality score & physical degradation augmentation (training only)
        # FIX: Giảm từ (0.35, noise=0.40) xuống (0.25, noise=0.30)
        # Mục đích: giảm distribution shift giữa training và validation, ổn định LED training
        # blur_radius linear với noise (đã được calibrate từ lần trước)
        aug_prob = getattr(self, "_aug_prob", 0.25)   # default 0.25 (giảm từ 0.35)
        aug_max  = getattr(self, "_aug_max",  0.30)   # default 0.30 (giảm từ 0.40)
        if getattr(self, "split", "") == "training" and random.random() < aug_prob:
            noise       = random.uniform(0.05, aug_max)
            blur_radius = 0.5 + (noise - 0.05) / 0.25 * 1.5  # linear: noise 0.05→0.30 → radius 0.5→2.0
            if random.random() < 0.5:
                raw_q1 = max(0.05, raw_q1 - noise)
                img1   = img1.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            else:
                raw_q2 = max(0.05, raw_q2 - noise)
                img2   = img2.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        q1 = torch.tensor([raw_q1], dtype=torch.float32)
        q2 = torch.tensor([raw_q2], dtype=torch.float32)
        label = torch.tensor(pair["label"], dtype=torch.long)

        return img1, img2, q1, q2, label

    # ------------------------------------------------------------------
    def get_labels(self) -> List[int]:
        """Trả về danh sách nhãn — dùng cho WeightedRandomSampler."""
        return [p["label"] for p in self.pairs]

    def __repr__(self) -> str:
        return (
            f"DeepDRiDPairsDataset | pairs={len(self.pairs)} | "
            f"quality_max={self.max_quality}"
        )
