import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class APTOSDataset(Dataset):
    """
    Dataset cho tập kiểm thử External 1: APTOS 2019.
    """
    def __init__(self, csv_path: str, img_dir: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["id_code"])
        if not img_name.endswith(".png"):
            img_name += ".png"
            
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        label = int(row["diagnosis"])

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
