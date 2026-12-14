import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image


# ============================================================
# CLAHE Preprocessing (Contrast Limited Adaptive Histogram Equalization)
# ============================================================

class CLAHETransform:
    """
    CLAHE trên kênh Lab (L-channel) — chuẩn công nghiệp cho ảnh đáy mắt.

    Tại sao CLAHE quan trọng cho DR?
    - Tăng contrast cục bộ → phát hiện microaneurysms, hemorrhages tốt hơn
    - Không over-amplify noise (khác với AHE thông thường)
    - Consistent với EyePACS, APTOS, IDRiD preprocessing pipelines
    - Đã chứng minh +0.01-0.02 QWK trên nhiều DR papers (2019-2024)

    Args:
        clip_limit : CLAHE clip limit (2.0 mặc định — cân bằng contrast/noise)
        tile_size  : Grid tile size cho CLAHE (8x8 mặc định)
    """

    def __init__(self, clip_limit: float = 2.0, tile_size: int = 8):
        self.clip_limit = clip_limit
        self.tile_size  = tile_size

    def __call__(self, img: Image.Image) -> Image.Image:
        # PIL RGB → NumPy BGR (OpenCV format)
        img_np  = np.array(img, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # BGR → Lab color space
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)

        # Áp dụng CLAHE chỉ trên kênh L (Luminance)
        clahe   = cv2.createCLAHE(
            clipLimit    = self.clip_limit,
            tileGridSize = (self.tile_size, self.tile_size)
        )
        img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])

        # Lab → BGR → RGB → PIL
        img_bgr_out = cv2.cvtColor(img_lab, cv2.COLOR_Lab2BGR)
        img_rgb_out = cv2.cvtColor(img_bgr_out, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb_out)

    def __repr__(self) -> str:
        return f"CLAHETransform(clip_limit={self.clip_limit}, tile_size={self.tile_size})"


# ============================================================
# Fundus Circle Crop
# ============================================================

def crop_fundus_circle(image: Image.Image, tol: int = 7) -> Image.Image:
    """
    Cắt bỏ các dải viền đen không chứa thông tin quanh ảnh đáy mắt.
    Sử dụng Dynamic Background Thresholding trên Thumbnail (Thuần PIL + NumPy).
    """
    w, h = image.size
    if w <= 0 or h <= 0:
        return image

    thumb_w = 256
    thumb_h = max(16, int(h * (thumb_w / w)))
    thumb_gray = np.array(image.resize((thumb_w, thumb_h), resample=Image.Resampling.NEAREST).convert("L"))

    cw, ch = max(3, int(thumb_w * 0.03)), max(3, int(thumb_h * 0.03))
    corners = np.concatenate([
        thumb_gray[:ch, :cw].flatten(),
        thumb_gray[:ch, -cw:].flatten(),
        thumb_gray[-ch:, :cw].flatten(),
        thumb_gray[-ch:, -cw:].flatten()
    ])
    bg_val = float(np.median(corners))
    dynamic_tol = max(tol, bg_val + 10)

    mask  = thumb_gray > dynamic_tol
    h_idx = np.where(mask.any(axis=1))[0]
    w_idx = np.where(mask.any(axis=0))[0]

    if len(h_idx) == 0 or len(w_idx) == 0:
        return image

    scale_y = h / thumb_h
    scale_x = w / thumb_w
    y1 = max(0, int(h_idx[0]  * scale_y))
    y2 = min(h, int((h_idx[-1] + 1) * scale_y))
    x1 = max(0, int(w_idx[0]  * scale_x))
    x2 = min(w, int((w_idx[-1] + 1) * scale_x))

    if ((y2 - y1) * (x2 - x1)) < 0.15 * (w * h):
        return image

    return image.crop((x1, y1, x2, y2))


class FundusCircleCrop:
    def __call__(self, img: Image.Image) -> Image.Image:
        return crop_fundus_circle(img)


# ============================================================
# Transform Pipelines
# ============================================================

def get_train_transforms(
    image_size: int  = 448,
    crop_circle: bool = False,
    use_clahe: bool  = True,
    clahe_clip: float = 2.0,
    clahe_tile: int  = 8,
):
    """
    Training augmentation pipeline cho ảnh fundus DR.

    Thứ tự chuẩn:
      1. Circle crop (optional, loại bỏ viền đen)
      2. CLAHE (optional, tăng contrast lesion)
      3. RandomResizedCrop — zoom/field-of-view augmentation
      4. Flips + Rotation
      5. ColorJitter — thiết bị chụp khác nhau
      6. RandomGrayscale — grayscale robustness
      7. ToTensor + Normalize (ImageNet stats)

    Args:
        image_size  : Output resolution (448 cho EfficientNet-B4)
        crop_circle : Có crop vòng fundus trước không
        use_clahe   : Có áp dụng CLAHE không (khuyến nghị True)
        clahe_clip  : CLAHE clip limit
        clahe_tile  : CLAHE grid size
    """
    ops = []

    # Optional: crop fundus region
    if crop_circle:
        ops.append(FundusCircleCrop())

    # Optional: CLAHE trước khi augment
    if use_clahe:
        ops.append(CLAHETransform(clip_limit=clahe_clip, tile_size=clahe_tile))

    ops.extend([
        # RandomResizedCrop: mô phỏng sự khác biệt zoom level / field-of-view
        transforms.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(0.75, 1.0),          # ← CHANGED: (0.8,1.0) → (0.75,1.0) (more aggressive)
            ratio=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.BICUBIC,  # ← ADDED: BICUBIC tốt hơn BILINEAR
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),                    # ← CHANGED: 20 → 30 degrees

        # ColorJitter mô phỏng sự khác nhau giữa thiết bị chụp
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.35,                                        # ← INCREASED: 0.3 → 0.35
            saturation=0.25,                                      # ← INCREASED: 0.2 → 0.25
            hue=0.05,
        ),

        # RandomGrayscale: robustness với màu sắc thiết bị
        transforms.RandomGrayscale(p=0.1),

        # Gaussian blur: mô phỏng motion blur / focus issues
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))],
            p=0.2,                                                # ← NEW: giả lập ảnh hơi mờ
        ),

        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),

        # Random Erasing: che một vùng nhỏ để tăng occlusion robustness
        transforms.RandomErasing(
            p=0.1, scale=(0.02, 0.08), ratio=(0.3, 3.3),         # ← NEW: simulates artifacts
        ),
    ])

    return transforms.Compose(ops)


def get_eval_transforms(
    image_size: int  = 448,
    crop_circle: bool = False,
    use_clahe: bool  = True,
    clahe_clip: float = 2.0,
    clahe_tile: int  = 8,
):
    """
    Evaluation/Test transform pipeline.
    Không có random augmentation — chỉ resize + normalize.
    CLAHE áp dụng giống training để consistency.

    Args:
        image_size  : Output resolution
        crop_circle : Có crop vòng fundus trước không
        use_clahe   : Có áp dụng CLAHE không (phải khớp với training)
        clahe_clip  : CLAHE clip limit (phải khớp với training)
        clahe_tile  : CLAHE grid size (phải khớp với training)
    """
    ops = []

    if crop_circle:
        ops.append(FundusCircleCrop())

    if use_clahe:
        ops.append(CLAHETransform(clip_limit=clahe_clip, tile_size=clahe_tile))

    ops.extend([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,  # ← CHANGED: BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),
    ])

    return transforms.Compose(ops)
