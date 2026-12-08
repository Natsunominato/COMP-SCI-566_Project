"""dataset.py - cropping helper and the PyTorch Dataset used by train.py."""
from pathlib import Path

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

# Some images are corrupt; load what's there instead of crashing
ImageFile.LOAD_TRUNCATED_IMAGES = True


def crop_box(img, row, pad=0.12):
    """Crop the ground-truth box (normalized coords) with fractional padding."""
    W, H = img.size
    w, h = (row.x1 - row.x0) * W, (row.y1 - row.y0) * H
    return img.crop((max(0, row.x0 * W - pad * w), max(0, row.y0 * H - pad * h),
                     min(W, row.x1 * W + pad * w), min(H, row.y1 * H + pad * h)))


class DeerDataset(Dataset):
    """mode: 'full' (whole image) or 'gt_crop'.  target: 'antler' or 'adult'."""

    def __init__(self, df, img_dir, mode="gt_crop", target="antler", transform=None, pad=0.12):
        self.df = df.reset_index(drop=True)
        self.img_dir, self.mode, self.target = Path(img_dir), mode, target
        self.transform, self.pad = transform, pad

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.img_dir / row.filename).convert("RGB")
        if self.mode == "gt_crop":
            img = crop_box(img, row, self.pad)
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(float(row[self.target]))