import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from configs.default_config import Config
from data.transforms import get_train_transforms, get_eval_transforms
from data.dataset_eyepacs import EyePACSDataset
from data.dataset_aptos import APTOSDataset
from data.dataset_ddr import DDRDataset
from data.dataset_idrid import IDRiDDataset
from data.dataset_deepdrid import DeepDRiDDataset

def build_eyepacs_loaders(config=Config, val_split: float = 0.15, include_degradation: bool = True, batch_size: int = None, seed: int = None):
    """
    Xây dựng train/val dataloaders từ tập EyePACS.
    Sử dụng StratifiedGroupKFold theo bệnh nhân (patient_id):
    - Đảm bảo 2 mắt (left/right) của cùng 1 bệnh nhân luôn nằm trọn vẹn trong train HOẶC validation (chống rò rỉ dữ liệu).
    - Bảo toàn tỷ lệ 5 cấp độ bệnh ICDR hoàn hảo ở cả hai tập.
    """
    bs = batch_size if batch_size is not None else config.BATCH_SIZE
    cur_seed = seed if seed is not None else config.SEED
    df = pd.read_csv(config.EYEPACS_CSV)

    # Tách ID bệnh nhân (ví dụ '10_left' -> '10')
    df["patient_id"] = df["image"].apply(lambda x: str(x).split("_")[0])

    n_splits = max(2, int(round(1.0 / val_split)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cur_seed)
    train_idx, val_idx = next(sgkf.split(df, df["level"], groups=df["patient_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    train_tf = get_train_transforms(config.IMAGE_SIZE, crop_circle=config.CROP_CIRCLE)
    eval_tf = get_eval_transforms(config.IMAGE_SIZE, crop_circle=config.CROP_CIRCLE)

    train_ds = EyePACSDataset(
        csv_path=config.EYEPACS_CSV,
        img_dir=config.EYEPACS_IMG_DIR,
        transform=train_tf,
        include_degradation=include_degradation,
        p_degrade=getattr(config, "P_DEGRADE", 0.35),
        split_df=train_df
    )
    val_ds = EyePACSDataset(
        csv_path=config.EYEPACS_CSV,
        img_dir=config.EYEPACS_IMG_DIR,
        transform=eval_tf,
        include_degradation=False,
        split_df=val_df
    )

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )
    return train_loader, val_loader

def build_external_loaders(config=Config, batch_size: int = None, split: str = "all"):
    """
    Xây dựng DataLoaders kiểm thử độc lập cho cả 4 tập external: APTOS, DDR, IDRiD, DeepDRiD.
    Mặc định split='all' để gộp toàn bộ ảnh (train + valid + test) của các tập external,
    vì mô hình chỉ học trên EyePACS nên toàn bộ ảnh của các tập external đều là dữ liệu kiểm thử zero-shot!
    """
    bs = batch_size if batch_size is not None else config.BATCH_SIZE
    eval_tf = get_eval_transforms(config.IMAGE_SIZE, crop_circle=config.CROP_CIRCLE)

    # 1. APTOS (toàn bộ 3,662 ảnh có nhãn)
    aptos_ds = APTOSDataset(config.APTOS_CSV, config.APTOS_IMG_DIR, transform=eval_tf)
    aptos_loader = DataLoader(aptos_ds, batch_size=bs, shuffle=False, num_workers=config.NUM_WORKERS)

    # 2. DDR: Gộp toàn bộ train, valid, test (mặc định lọc lớp 5 cho 5-class DR benchmark)
    ddr_ds = DDRDataset(ddr_dir=config.DDR_DIR, split=split, transform=eval_tf, filter_ungradable=True)
    ddr_loader = DataLoader(ddr_ds, batch_size=bs, shuffle=False, num_workers=config.NUM_WORKERS)

    # 3. IDRiD: Gộp cả Training Set và Testing Set (516 ảnh)
    idrid_ds = IDRiDDataset(idrid_dir=config.IDRID_DIR, split=split, transform=eval_tf)
    idrid_loader = DataLoader(idrid_ds, batch_size=bs, shuffle=False, num_workers=config.NUM_WORKERS)

    # 4. DeepDRiD: Gộp cả Training và Validation (1,600 ảnh)
    deepdrid_ds = DeepDRiDDataset(deepdrid_dir=config.DEEPDRID_DIR, split=split, transform=eval_tf)
    deepdrid_loader = DataLoader(deepdrid_ds, batch_size=bs, shuffle=False, num_workers=config.NUM_WORKERS)

    return {
        "APTOS": aptos_loader,
        "DDR": ddr_loader,
        "IDRiD": idrid_loader,
        "DeepDRiD": deepdrid_loader
    }

