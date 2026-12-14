import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class DeepDRiDDataset(Dataset):
    """
    Dataset cho tập kiểm thử External 4: DeepDRiD.
    Hỗ trợ nạp TOÀN BỘ dữ liệu (Training + Validation = 1,600 ảnh) làm tập kiểm thử zero-shot:
    - split = "all": Gộp cả regular-fundus-training và regular-fundus-validation (1,600 ảnh).
    - split = "val": Chỉ nạp tập validation (400 ảnh).
    """
    def __init__(self, deepdrid_dir: str = None, csv_path: str = None, img_dir: str = None,
                 split: str = "all", transform=None):
        self.transform = transform
        self.samples = []

        if split == "all" and deepdrid_dir is not None:
            pairs = [
                (
                    os.path.join(deepdrid_dir, "regular-fundus-training", "regular-fundus-training.csv"),
                    os.path.join(deepdrid_dir, "regular-fundus-training", "Images")
                ),
                (
                    os.path.join(deepdrid_dir, "regular-fundus-validation", "regular-fundus-validation.csv"),
                    os.path.join(deepdrid_dir, "regular-fundus-validation", "Images")
                )
            ]
        elif deepdrid_dir is not None:
            folder = f"regular-fundus-{split}"
            pairs = [(
                os.path.join(deepdrid_dir, folder, f"{folder}.csv"),
                os.path.join(deepdrid_dir, folder, "Images")
            )]
        else:
            pairs = [(csv_path, img_dir)]

        for c_path, i_dir in pairs:
            if not os.path.exists(c_path):
                continue
            df = pd.read_csv(c_path)

            for _, row in df.iterrows():
                patient_id = str(row["patient_id"]).strip()
                image_id = str(row["image_id"]).strip()

                dr_level = None
                if pd.notna(row.get("left_eye_DR_Level")) and str(row.get("left_eye_DR_Level")).strip() != "":
                    dr_level = int(float(row["left_eye_DR_Level"]))
                elif pd.notna(row.get("right_eye_DR_Level")) and str(row.get("right_eye_DR_Level")).strip() != "":
                    dr_level = int(float(row["right_eye_DR_Level"]))
                elif pd.notna(row.get("patient_DR_Level")) and str(row.get("patient_DR_Level")).strip() != "":
                    dr_level = int(float(row["patient_DR_Level"]))

                if dr_level is None:
                    continue

                img_filename = image_id + ".jpg" if not image_id.endswith(".jpg") else image_id
                full_img_path = os.path.join(i_dir, patient_id, img_filename)

                if not os.path.exists(full_img_path):
                    continue

                quality_score = float(row.get("Overall quality", 0.0))
                clarity = float(row.get("Clarity", 0.0))

                self.samples.append({
                    "path": full_img_path,
                    "label": dr_level,
                    "overall_quality": quality_score,
                    "clarity": clarity
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item["path"]).convert("RGB")
        label = item["label"]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long), {
            "overall_quality": item["overall_quality"],
            "clarity": item["clarity"]
        }
