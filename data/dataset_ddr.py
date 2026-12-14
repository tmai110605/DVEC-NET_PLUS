import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class DDRDataset(Dataset):
    """
    Dataset cho tập kiểm thử External 2: DDR.
    Hỗ trợ nạp TOÀN BỘ dữ liệu (train + valid + test) hoặc từng split riêng:
    - split = "all": Gộp toàn bộ ~13,000 ảnh từ train, valid, test làm tập kiểm thử zero-shot.
    - split = "test": Chỉ nạp tập test (4,106 ảnh).
    Hỗ trợ cờ filter_ungradable:
    - filter_ungradable = True: Loại bỏ lớp 5 (ungradable), chỉ giữ lớp 0-4 để đánh giá chuẩn ICDR.
    - filter_ungradable = False: Giữ lại toàn bộ lớp 0-5 cho thí nghiệm phát hiện ảnh kém chất lượng.
    """
    def __init__(self, ddr_dir: str = None, txt_path: str = None, img_dir: str = None,
                 split: str = "all", transform=None, filter_ungradable: bool = True):
        self.transform = transform
        self.filter_ungradable = filter_ungradable
        self.samples = []

        if split == "all" and ddr_dir is not None:
            # Gộp toàn bộ train, valid, test
            split_configs = [
                (os.path.join(ddr_dir, "train.txt"), os.path.join(ddr_dir, "train")),
                (os.path.join(ddr_dir, "valid.txt"), os.path.join(ddr_dir, "valid")),
                (os.path.join(ddr_dir, "test.txt"), os.path.join(ddr_dir, "test"))
            ]
        elif ddr_dir is not None:
            split_configs = [
                (os.path.join(ddr_dir, f"{split}.txt"), os.path.join(ddr_dir, split))
            ]
        else:
            split_configs = [(txt_path, img_dir)]

        for t_path, i_dir in split_configs:
            if not os.path.exists(t_path):
                continue
            with open(t_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        img_name, label = parts[0], int(parts[1])
                        if self.filter_ungradable and label == 5:
                            continue
                        full_path = os.path.join(i_dir, img_name)
                        self.samples.append((full_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
