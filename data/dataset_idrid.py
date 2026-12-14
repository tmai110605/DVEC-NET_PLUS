import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class IDRiDDataset(Dataset):
    """
    Dataset cho tập kiểm thử External 3: IDRiD.
    Hỗ trợ nạp TOÀN BỘ dữ liệu (Training Set + Testing Set) vì IDRiD hoàn toàn là miền lạ:
    - split = "all": Gộp cả 516 ảnh (413 train + 103 test).
    - split = "test": Chỉ nạp 103 ảnh test.
    """
    def __init__(self, idrid_dir: str = None, csv_path: str = None, img_dir: str = None,
                 split: str = "all", transform=None):
        self.transform = transform
        self.samples = []

        if split == "all" and idrid_dir is not None:
            pairs = [
                (
                    os.path.join(idrid_dir, "2. Groundtruths", "a. IDRiD_Disease Grading_Training Labels.csv"),
                    os.path.join(idrid_dir, "1. Original Images", "a. Training Set")
                ),
                (
                    os.path.join(idrid_dir, "2. Groundtruths", "b. IDRiD_Disease Grading_Testing Labels.csv"),
                    os.path.join(idrid_dir, "1. Original Images", "b. Testing Set")
                )
            ]
        elif idrid_dir is not None:
            if split == "train":
                prefix = "a"
                folder = "a. Training Set"
            else:
                prefix = "b"
                folder = "b. Testing Set"
            pairs = [(
                os.path.join(idrid_dir, "2. Groundtruths", f"{prefix}. IDRiD_Disease Grading_{split.capitalize()}ing Labels.csv"),
                os.path.join(idrid_dir, "1. Original Images", folder)
            )]
        else:
            pairs = [(csv_path, img_dir)]

        for c_path, i_dir in pairs:
            if not os.path.exists(c_path):
                continue
            df = pd.read_csv(c_path)
            df.columns = [c.strip() for c in df.columns]

            for _, row in df.iterrows():
                if pd.isna(row.get("Image name")) or pd.isna(row.get("Retinopathy grade")):
                    continue
                img_name = str(row["Image name"]).strip()
                if not img_name.endswith(".jpg"):
                    img_name += ".jpg"
                full_img_path = os.path.join(i_dir, img_name)
                label = int(row["Retinopathy grade"])
                self.samples.append((full_img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
