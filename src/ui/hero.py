"""Make assets/hero.png: test-set nodule patches (top) and their Grad-CAM (bottom).

  python -m src.ui.hero                     # uses runs/r18_50pt

Only images generated from LIDC-IDRI (CC BY 3.0). Picks benign AND malignant examples and
prints each one's real label and the model's probability, so the picture isn't cherry-picked
to look better than the model is. Re-run after training the full model.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.ui import components as ui
from src.ui.predictor import Predictor


def pick(samples, n_benign=2, n_malignant=3):
    """Largest benign nodules and mid-sized malignant ones, so sizes overlap as much as possible."""
    ben = samples[samples.label == 0].sort_values("diameter_mm", ascending=False).head(n_benign)
    mal = samples[samples.label == 1].sort_values("diameter_mm")
    mal = mal.iloc[len(mal) // 2 - n_malignant // 2:][:n_malignant] if len(mal) > n_malignant else mal
    return list(ben.itertuples()) + list(mal.itertuples())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/r18_50pt")
    ap.add_argument("--out", default=str(ui.ASSETS / "hero.png"))
    args = ap.parse_args()
    pred = Predictor(args.run)
    rows = pick(pred.test_samples())

    navy, light, muted = ui.PALETTE["navy"], "#e2e8f0", "#94a3b8"
    fig, axes = plt.subplots(2, len(rows), figsize=(2.6 * len(rows), 6.2), facecolor=navy)
    for col, r in enumerate(rows):
        vol = pred.load_sample(r.nodule_id)
        prob, cam = pred(vol)
        label = "Malignant" if r.label == 1 else "Benign"
        colour = ui.PALETTE["red"] if r.label == 1 else ui.PALETTE["green"]
        axes[0, col].imshow(ui.gray_image(ui.slices(vol)["Axial"]))
        axes[1, col].imshow(ui.cam_overlay(vol, cam, 0.55))
        axes[0, col].set_title(f"{label} · {r.diameter_mm:.0f} mm", color=colour, fontsize=11,
                               fontweight="bold", pad=8)
        axes[1, col].set_xlabel(f"model p = {prob:.2f}", color=light, fontsize=10, labelpad=6)
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#334155")
    axes[0, 0].set_ylabel("CT patch (axial)", color=muted, fontsize=10)
    axes[1, 0].set_ylabel("Grad-CAM", color=muted, fontsize=10)
    fig.suptitle("PulmoScan AI  ·  lung nodule patches from the held-out test set and where the model looked",
                 color="white", fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, "Labels: radiologist consensus (LIDC-IDRI, CC BY 3.0). "
             "Research prototype trained on 50 patients, not for clinical use.",
             ha="center", color=muted, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(args.out, dpi=130, facecolor=navy)
    print(f"saved {args.out}")
    for r in rows:
        print(f"  {r.nodule_id}: {'malignant' if r.label else 'benign'}, {r.diameter_mm:.1f} mm")


if __name__ == "__main__":
    main()
