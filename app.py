"""Local Gradio demo: pick a test-set nodule (or upload a patch) and see the model's prediction.

  python app.py                          # uses runs/r18_50pt
  python app.py --run runs/<run-name>    # another 2.5D run

Shows the patch (axial / coronal / sagittal centre slices), the predicted probability of
malignancy and a Grad-CAM heatmap of what drove the prediction. NOT FOR CLINICAL USE.
"""
import argparse
import json
import threading
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, to_25d
from src.evaluate import load_run
from src.gradcam import GradCAM

BANNER = (
    "## ⚠️ Not for clinical use\n"
    "Educational / portfolio demo. The model was trained on only **56 nodules from 38 patients** "
    "(LIDC-IDRI) and its labels are radiologist opinions, not biopsy results. On this small data, "
    "nodule size alone predicts the label as well as the model does. Do not use it to make any "
    "decision about a real patient."
)


class Predictor:
    def __init__(self, run_dir):
        self.device = torch.device("cpu")
        self.model, self.cfg, _ = load_run(run_dir, self.device)
        if self.cfg["train"]["mode"] != "2.5d":
            raise SystemExit("app.py supports 2.5D runs only (Grad-CAM needs the 2D model)")
        self.cam = GradCAM(self.model, self.model.cam_layer)
        self.lock = threading.Lock()  # Grad-CAM stores hook results on self, so one at a time
        metrics = Path(run_dir) / "metrics.json"
        self.threshold = json.loads(metrics.read_text())["threshold"] if metrics.exists() else None
        self.patch_size = self.cfg["preprocess"]["patch_size"]

    def __call__(self, vol):
        x = (torch.from_numpy(to_25d(vol)) - IMAGENET_MEAN) / IMAGENET_STD
        with self.lock:
            cam, prob = self.cam(x[None].to(self.device))
        return prob, cam


def load_test_table(cfg):
    df = pd.read_csv(Path(cfg["paths"]["splits_dir"]) / "test.csv")
    df["choice"] = [f"{r.nodule_id}  |  {r.diameter_mm:.1f} mm  |  "
                    f"{'malignant' if r.label == 1 else 'benign'} (rating {r.malignancy_median:g})"
                    for r in df.itertuples()]
    return df


def check_patch(vol, p):
    if vol.shape != (p, p, p):
        raise gr.Error(f"Patch must have shape ({p}, {p}, {p}); got {vol.shape}.")
    if not np.isfinite(vol).all():
        raise gr.Error("Patch contains NaN or infinite values.")
    if vol.min() < -0.01 or vol.max() > 1.01:
        raise gr.Error("Values must be in [0, 1] (HU clipped to [-1000, 400] and scaled), "
                       "as saved by src/extract_patches.py.")
    return np.clip(vol, 0, 1).astype(np.float32)


def make_figure(vol, cam):
    c = vol.shape[0] // 2
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    views = [("Axial", vol[:, :, c], "upper"), ("Coronal", vol[c, :, :].T, "lower"),
             ("Sagittal", vol[:, c, :].T, "lower")]
    for ax, (name, img, origin) in zip(axes, views):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin=origin)
        ax.set_title(name, fontsize=9)
    axes[3].imshow(vol[:, :, c], cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(cam, cmap="jet", alpha=0.4)
    axes[3].set_title("Grad-CAM (axial)\nred = drove the prediction", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("32 mm patch around the nodule (1 mm voxels)", fontsize=10)
    fig.tight_layout()
    return fig


def build_app(pred, test_df):
    patches_dir = Path(pred.cfg["paths"]["patches_dir"])

    def explain(prob, truth=None):
        lines = [f"**Predicted probability of malignancy: {prob:.1%}**"]
        if pred.threshold is not None:
            call = "malignant" if prob >= pred.threshold else "benign"
            lines.append(f"Decision at the threshold chosen on the validation set "
                         f"({pred.threshold:.3f}, aimed at >= 90% sensitivity): **{call}**")
        if truth is not None:
            lines.append(f"Radiologist label: **{truth}**")
        return "\n\n".join(lines)

    def run_test(choice):
        if not choice:
            raise gr.Error("Pick a test-set nodule first.")
        r = test_df[test_df.choice == choice].iloc[0]
        vol = check_patch(np.load(patches_dir / f"{r.nodule_id}.npy").astype(np.float32), pred.patch_size)
        prob, cam = pred(vol)
        truth = f"{'malignant' if r.label == 1 else 'benign'} (median rating {r.malignancy_median:g}, " \
                f"{r.diameter_mm:.1f} mm, patient {r.patient_id})"
        return make_figure(vol, cam), {"malignant": prob, "benign": 1 - prob}, explain(prob, truth)

    def run_upload(path):
        if path is None:
            raise gr.Error("Upload a .npy patch first.")
        try:
            vol = np.load(path, allow_pickle=False).astype(np.float32)
        except Exception as e:
            raise gr.Error(f"Could not read the file as a numpy array: {e}")
        vol = check_patch(vol, pred.patch_size)
        prob, cam = pred(vol)
        return make_figure(vol, cam), {"malignant": prob, "benign": 1 - prob}, explain(prob)

    with gr.Blocks(title="PulmoScan-AI demo") as demo:
        gr.Markdown(BANNER)
        gr.Markdown("# Lung nodule malignancy: 2.5D ResNet18 + Grad-CAM")
        with gr.Tab("Test-set nodule"):
            choice = gr.Dropdown(list(test_df.choice), label="Nodule from the held-out test set "
                                 "(id | diameter | radiologist label)", value=test_df.choice.iloc[0])
            btn_test = gr.Button("Predict", variant="primary")
        with gr.Tab("Upload a patch"):
            upload = gr.File(label="32x32x32 .npy patch, values in [0, 1] (from src/extract_patches.py)",
                             file_types=[".npy"], type="filepath")
            btn_up = gr.Button("Predict", variant="primary")
        plot = gr.Plot(label="Patch and Grad-CAM")
        with gr.Row():
            label = gr.Label(label="Model output", num_top_classes=2)
            info = gr.Markdown()
        btn_test.click(run_test, choice, [plot, label, info])
        btn_up.click(run_upload, upload, [plot, label, info])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/r18_50pt")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    pred = Predictor(args.run)
    build_app(pred, load_test_table(pred.cfg)).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
