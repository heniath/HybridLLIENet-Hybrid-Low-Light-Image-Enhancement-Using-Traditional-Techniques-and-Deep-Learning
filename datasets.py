"""
datasets.py — Data loading and preprocessing for HybridLLIENet.

Provides:
  - enhance_channel()
  - extract_luminance_priors()
  - build_6ch_tensor()
  - get_image_pairs()
  - LOLDataset
"""

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Per-channel enhancement
# ---------------------------------------------------------------------------

def enhance_channel(ch_f32, clip_limit=2.0, tile_size=8, gamma=0.7):
    """CLAHE followed by gamma correction on a single-channel float32 image.

    Args:
        ch_f32: float32 array in [0, 1], shape (H, W).
        clip_limit: CLAHE contrast limit.
        tile_size: CLAHE tile grid size.
        gamma: exponent < 1 brightens; 0.7 is a good default for low-light.

    Returns:
        float32 array in [0, 1], shape (H, W).
    """
    ch_u8 = (ch_f32 * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    enhanced = clahe.apply(ch_u8).astype(np.float32) / 255.0
    return np.power(enhanced.clip(0, 1), gamma).astype(np.float32)


def extract_luminance_priors(rgb_img):
    """Convert a float32 RGB image to three enhanced luminance channels.

    Extracts:
      L: LAB  L-channel — perceptually uniform brightness.
      V: HSV  V-channel — max of R, G, B; captures highlights.
      Y: YCbCr Y-channel — broadcast standard luminance.

    Each channel is independently processed with CLAHE + gamma correction.

    Args:
        rgb_img: float32 array in [0, 1], shape (H, W, 3).

    Returns:
        Dict with keys 'L', 'V', 'Y', each a float32 array in [0, 1] of
        shape (H, W).
    """
    img_u8 = (rgb_img * 255).clip(0, 255).astype(np.uint8)
    L = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32) / 255.0
    V = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV)[:, :, 2].astype(np.float32) / 255.0
    Y = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) / 255.0
    return {
        'L': enhance_channel(L),
        'V': enhance_channel(V),
        'Y': enhance_channel(Y),
    }


# ---------------------------------------------------------------------------
# 6-channel tensor builder
# ---------------------------------------------------------------------------

def build_6ch_tensor(rgb_img, priors):
    """Concatenate RGB with three luminance priors into a 6-channel tensor.

    Channel order: [R, G, B, L, V, Y].

    Args:
        rgb_img: float32 array in [0, 1], shape (H, W, 3).
        priors: dict returned by extract_luminance_priors().

    Returns:
        torch.float32 tensor, shape (1, 6, H, W).
    """
    rgb_t = torch.from_numpy(rgb_img).permute(2, 0, 1)   # (3, H, W)
    L_t = torch.from_numpy(priors['L']).unsqueeze(0)       # (1, H, W)
    V_t = torch.from_numpy(priors['V']).unsqueeze(0)
    Y_t = torch.from_numpy(priors['Y']).unsqueeze(0)
    return torch.cat([rgb_t, L_t, V_t, Y_t], dim=0).unsqueeze(0)  # (1, 6, H, W)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def get_image_pairs(root_path, split='Train'):
    """Scan root/split/Low and root/split/Normal for matching image pairs.

    Args:
        root_path: path to the dataset root directory.
        split: 'Train' or 'Test'.

    Returns:
        List of (low_path, high_path) string tuples.
    """
    root = Path(os.path.expanduser(str(root_path)))
    low_dir = root / split / 'Low'
    high_dir = root / split / 'Normal'

    if not low_dir.exists() or not high_dir.exists():
        print(f'  [Error] Directory not found!')
        print(f'  Looking for: {low_dir} and {high_dir}')
        return []

    low_files = sorted(
        list(low_dir.glob('*.png')) +
        list(low_dir.glob('*.jpg')) +
        list(low_dir.glob('*.jpeg'))
    )

    pairs = []
    for low_path in low_files:
        high_path = high_dir / low_path.name
        if high_path.exists():
            pairs.append((str(low_path), str(high_path)))
        else:
            print(f'  [warn] No match for {low_path.name} in {high_dir.name}')

    print(f'  [info] Dataset: {root.name} | Split: {split} | Pairs: {len(pairs)}')
    return pairs


class LOLDataset(Dataset):
    """PyTorch dataset for LOL low-light image pairs.

    Returns (low_6ch, high_3ch, filename) per sample.
      low_6ch:  float32 tensor (6, H, W) — channels [R, G, B, L, V, Y] in [0, 1].
      high_3ch: float32 tensor (3, H, W) — ground-truth RGB in [0, 1].
      filename: basename string of the low-light image.

    Pass crop_size=None for validation / test to use full-resolution images.
    """

    def __init__(self, image_pairs, crop_size=None, augment=False):
        self.pairs = image_pairs
        self.crop_size = crop_size
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        low_path, high_path = self.pairs[idx]

        low_np = cv2.cvtColor(cv2.imread(low_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        high_np = cv2.cvtColor(cv2.imread(high_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if self.crop_size:
            h, w = low_np.shape[:2]
            cs = self.crop_size
            i = np.random.randint(0, h - cs + 1)
            j = np.random.randint(0, w - cs + 1)
            low_np = low_np[i:i + cs, j:j + cs]
            high_np = high_np[i:i + cs, j:j + cs]

        if self.augment:
            if np.random.rand() > 0.5:
                low_np = np.fliplr(low_np).copy()
                high_np = np.fliplr(high_np).copy()
            if np.random.rand() > 0.5:
                low_np = np.flipud(low_np).copy()
                high_np = np.flipud(high_np).copy()

        priors = extract_luminance_priors(low_np)
        low_6ch = build_6ch_tensor(low_np, priors).squeeze(0)  # (6, H, W)
        high_3ch = torch.from_numpy(high_np).permute(2, 0, 1)  # (3, H, W)

        return low_6ch, high_3ch, os.path.basename(low_path)
