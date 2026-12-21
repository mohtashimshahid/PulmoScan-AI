"""PyTorch Dataset that serves nodule patches in 2.5D or 3D form."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_patch(patches_dir, nodule_id):
    """Patch axes are (row, col, slice); values are HU scaled to [0, 1]."""
    return np.load(Path(patches_dir) / f"{nodule_id}.npy").astype(np.float32)


def to_25d(vol, slice_offset=2):
    """Three axial slices (centre and +/- slice_offset mm) stacked as RGB channels.

    This lets an ImageNet-pretrained 2D network see a little 3D context, and keeps
    Grad-CAM easy to read because every channel lives in the same axial plane.
    """
    c = vol.shape[2] // 2
    return np.stack([vol[:, :, c - slice_offset], vol[:, :, c], vol[:, :, c + slice_offset]])


class NoduleDataset(Dataset):
    def __init__(self, csv_path, patches_dir, mode="2.5d", augment=False):
        assert mode in ("2.5d", "3d")
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.patches_dir = patches_dir
        self.mode = mode
        self.augment = augment

    def __len__(self):
        return len(self.df)

    @property
    def labels(self):
        return self.df.label.to_numpy()

    @staticmethod
    def _augment(vol):
        # Nodules have no fixed orientation, so flips and 90-degree rotations are safe.
        for axis in range(3):
            if np.random.rand() < 0.5:
                vol = np.flip(vol, axis=axis)
        vol = np.rot90(vol, k=np.random.randint(4), axes=(0, 1))
        if np.random.rand() < 0.5:  # mild scanner-noise simulation
            vol = np.clip(vol + np.random.normal(0, 0.02, vol.shape), 0, 1)
        return np.ascontiguousarray(vol, dtype=np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        vol = load_patch(self.patches_dir, row.nodule_id)
        if self.augment:
            vol = self._augment(vol)

        if self.mode == "3d":
            x = torch.from_numpy(vol)[None]  # (1, D, H, W)
        else:
            x = torch.from_numpy(to_25d(vol))  # (3, H, W)
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = torch.tensor(float(row.label))
        return x, y
