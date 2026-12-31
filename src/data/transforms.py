"""
LungRay Medical Image Transforms & Augmentations
===============================================
Defines clinically safe transformations using Albumentations.

Rules & Inviolable Constraints:
- Default input resolution: 512x512. The 20_11 DenseNet uses 256x256.
- Interpolation: cv2.INTER_AREA for downsampling.
- STRICTLY PROHIBITED: Vertical flip (violates thoracic anatomical gravity/structure:
  lung apices always superior, diaphragmatic domes always inferior).
- Allowed augmentations: Horizontal flip, subtle rotation (+-7 degrees simulating a
  supine/portable cassette tilt), subtle scale (0.96-1.04) and translation (4%),
  subtle brightness/contrast, and CLAHE for lung-field contrast.
- API compatibility: Albumentations 1.3.x through 2.x (no deprecated ``value=`` arguments).
"""
import inspect
import os
from typing import Any, Optional

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Clinically safe geometric envelope (TASK-013).
MAX_ROTATION_DEGREES = 7.0
SCALE_RANGE = (0.96, 1.04)
TRANSLATE_PERCENT = 0.04


def _resolve_size(img_size: int = 512, image_size: Optional[int] = None) -> int:
    """Accepts both legacy ``image_size`` and canonical ``img_size`` arguments."""
    size = image_size if image_size is not None else img_size
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"Image size must be a positive integer, got: {size!r}")
    return size


def _affine_kwargs() -> dict:
    """Returns border-mode kwargs compatible with Albumentations 1.x and 2.x."""
    params = inspect.signature(A.Affine.__init__).parameters
    kwargs = {
        "translate_percent": (-TRANSLATE_PERCENT, TRANSLATE_PERCENT),
        "scale": SCALE_RANGE,
        "rotate": (-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES),
        "p": 0.5,
    }
    if "border_mode" in params:
        kwargs["border_mode"] = cv2.BORDER_CONSTANT
    elif "mode" in params:
        kwargs["mode"] = cv2.BORDER_CONSTANT
    return kwargs


def get_train_transforms(
    img_size: int = 512,
    anti_shortcut: bool = True,
    image_size: Optional[int] = None,
) -> A.Compose:
    """
    Returns training transformations with safe medical augmentations & anti-shortcut mechanisms.

    - Medical Letterboxing: Preserves thoracic anatomical aspect ratio without distortion.
    - CLAHE: Balances contrast distribution across multi-center imaging machines.
    - Safe Affine: Subtle +-7 deg rotation, 0.96-1.04 scale, 4% translation, constant border.
    - STRICTLY PROHIBITED: Vertical flip (violates thoracic gravity & organ topology).

    Args:
        img_size: Canonical square output resolution (default 512).
        anti_shortcut: Enables CLAHE when True.
        image_size: Legacy alias for ``img_size`` (kept for backward compatibility).

    Returns:
        Albumentations composition producing a float tensor ``(3, S, S)``.
    """
    effective_size = _resolve_size(img_size=img_size, image_size=image_size)

    aug_list = [
        A.LongestMaxSize(max_size=effective_size, interpolation=cv2.INTER_AREA),
        A.PadIfNeeded(
            min_height=effective_size,
            min_width=effective_size,
            border_mode=cv2.BORDER_CONSTANT,
        ),
    ]

    if anti_shortcut:
        aug_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.7))

    aug_list.extend(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(**_affine_kwargs()),
            A.RandomBrightnessContrast(
                brightness_limit=0.10,
                contrast_limit=0.10,
                p=0.4,
            ),
            A.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )

    return A.Compose(aug_list)


def get_val_transforms(
    img_size: int = 512,
    image_size: Optional[int] = None,
) -> A.Compose:
    """
    Returns validation and test deterministic transformations (letterbox + normalize only).

    Args:
        img_size: Canonical square output resolution (default 512).
        image_size: Legacy alias for ``img_size`` (kept for backward compatibility).

    Returns:
        Albumentations composition producing a float tensor ``(3, S, S)``.
    """
    effective_size = _resolve_size(img_size=img_size, image_size=image_size)

    return A.Compose(
        [
            A.LongestMaxSize(max_size=effective_size, interpolation=cv2.INTER_AREA),
            A.PadIfNeeded(
                min_height=effective_size,
                min_width=effective_size,
                border_mode=cv2.BORDER_CONSTANT,
            ),
            A.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )


def evaluation_three_views(image: np.ndarray, transform: Any) -> torch.Tensor:
    """Build the same deterministic three views used by the serving endpoint."""
    first = transform(image=image)["image"]
    try:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        second = transform(image=contrast)["image"]
    except Exception:
        second = first.clone()
    try:
        h, w = image.shape[:2]
        scaled_w, scaled_h = int(w * 1.03), int(h * 1.03)
        scaled = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
        x0, y0 = (scaled_w - w) // 2, (scaled_h - h) // 2
        crop = scaled[y0 : y0 + h, x0 : x0 + w]
        third = transform(image=crop)["image"]
    except Exception:
        third = first.clone()
    return torch.stack((first, second, third), dim=0)


def apply_20_11_morphology_mask(image: np.ndarray, dilation_kernel: int = 25) -> np.ndarray:
    """Reproduce the training-time CLAHE/Otsu/ellipse mask for the 20_11 model."""
    image = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel, dilation_kernel))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    keep = dilated > 0
    return image * keep[:, :, None].astype(image.dtype) if image.ndim == 3 else image * keep.astype(image.dtype)
