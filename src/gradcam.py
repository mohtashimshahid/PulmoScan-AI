"""Step 5 - Grad-CAM heatmaps for error analysis (2.5D model only).

  python -m src.gradcam --run runs/<run-name> --per-group 3

Run evaluate.py first. Picks examples of correct and wrong predictions from
test_predictions.csv (true positives, false negatives, false positives, true negatives)
and shows which part of the centre axial slice drove each prediction.
Look hardest at the false negatives: those are missed cancers.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, load_patch, to_25d
from src.evaluate import load_run
from src.utils import get_device


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.acts = out
        out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x):
        self.model.zero_grad()
        logit = self.model(x)
        logit.sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy(), torch.sigmoid(logit).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--per-group", type=int, default=3)
    args = ap.parse_args()
    run_dir = Path(args.run)
    device = get_device()

    model, cfg, _ = load_run(run_dir, device)
    if cfg["train"]["mode"] != "2.5d":
        raise SystemExit("gradcam.py supports the 2.5D model only")
    preds = pd.read_csv(run_dir / "test_predictions.csv")

    groups = {
        "True positive": preds[(preds.label == 1) & (preds.pred == 1)].sort_values("prob_malignant", ascending=False),
        "False negative (missed)": preds[(preds.label == 1) & (preds.pred == 0)].sort_values("prob_malignant"),
        "False positive": preds[(preds.label == 0) & (preds.pred == 1)].sort_values("prob_malignant", ascending=False),
        "True negative": preds[(preds.label == 0) & (preds.pred == 0)].sort_values("prob_malignant"),
    }
    picks = [(g, r) for g, df in groups.items() for _, r in df.head(args.per_group).iterrows()]
    if not picks:
        raise SystemExit("no predictions to show")

    cam_fn = GradCAM(model, model.cam_layer)
    cols = 2 * args.per_group
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, (group, r) in zip(axes.ravel(), picks):
        vol = load_patch(cfg["paths"]["patches_dir"], r.nodule_id)
        x = (torch.from_numpy(to_25d(vol)) - IMAGENET_MEAN) / IMAGENET_STD
        cam, prob = cam_fn(x[None].to(device))
        centre = vol[:, :, vol.shape[2] // 2]  # cam is already at patch resolution
        ax.imshow(centre, cmap="gray", vmin=0, vmax=1)
        ax.imshow(cam, cmap="jet", alpha=0.35)
        ax.set_title(f"{group}\np={prob:.2f} | {r.diameter_mm:.0f} mm | rating {r.malignancy_median:g}",
                     fontsize=7)

    fig.suptitle("Grad-CAM on centre axial slice (32 mm field of view)", fontsize=10)
    fig.tight_layout()
    out = run_dir / "gradcam.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
