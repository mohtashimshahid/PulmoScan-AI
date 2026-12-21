"""Model side of the demo: load a trained 2.5D run, predict, Grad-CAM. No UI code here."""
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, to_25d
from src.evaluate import load_run
from src.gradcam import GradCAM


class PatchError(ValueError):
    """A patch the model can't use; the message is shown to the user."""


class Predictor:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.device = torch.device("cpu")
        self.model, self.cfg, _ = load_run(self.run_dir, self.device)
        if self.cfg["train"]["mode"] != "2.5d":
            raise SystemExit("The demo supports 2.5D runs only (Grad-CAM needs the 2D model)")
        self.cam = GradCAM(self.model, self.model.cam_layer)
        self.lock = threading.Lock()  # Grad-CAM keeps hook results on itself: one request at a time
        metrics = self.run_dir / "metrics.json"
        self.threshold = json.loads(metrics.read_text())["threshold"] if metrics.exists() else 0.5
        self.patch_size = self.cfg["preprocess"]["patch_size"]
        self.patches_dir = Path(self.cfg["paths"]["patches_dir"])

    def __call__(self, vol):
        """vol: (32, 32, 32) in [0, 1] -> (probability of malignancy, 32x32 Grad-CAM in [0, 1])."""
        x = (torch.from_numpy(to_25d(vol)) - IMAGENET_MEAN) / IMAGENET_STD
        with self.lock:
            cam, prob = self.cam(x[None].to(self.device))
        return float(prob), cam

    def check_patch(self, vol):
        p = self.patch_size
        if vol.ndim != 3 or vol.shape != (p, p, p):
            raise PatchError(f"The patch must be a {p}×{p}×{p} cube; this file has shape {vol.shape}.")
        if not np.isfinite(vol).all():
            raise PatchError("The patch contains empty (NaN) or infinite values.")
        if vol.min() < -0.01 or vol.max() > 1.01:
            raise PatchError("Values must be between 0 and 1 (CT clipped to -1000…400 HU and scaled), "
                             "as saved by src/extract_patches.py. Raw HU values aren't accepted.")
        return np.clip(vol, 0, 1).astype(np.float32)

    def load_file(self, path):
        try:
            vol = np.load(path, allow_pickle=False)
        except Exception:
            raise PatchError("That file isn't a readable NumPy .npy array.")
        return self.check_patch(vol.astype(np.float32))

    def test_samples(self):
        """The held-out test nodules, as listed in this run's splits."""
        df = pd.read_csv(Path(self.cfg["paths"]["splits_dir"]) / "test.csv")
        return df.reset_index(drop=True)

    def load_sample(self, nodule_id):
        return self.check_patch(np.load(self.patches_dir / f"{nodule_id}.npy").astype(np.float32))
