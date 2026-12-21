"""PulmoScan AI demo layout: theme, tabs and the wiring between buttons and the model."""
import json
from pathlib import Path

import gradio as gr
import pandas as pd

from src.ui import components as ui
from src.ui.predictor import PatchError, Predictor

CSS_PATH = ui.ASSETS / "style.css"

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f1f5f9",
    block_background_fill="#ffffff",
    block_border_color="#e2e8f0",
    border_color_primary="#e2e8f0",
    block_shadow="0 1px 2px rgba(15,23,42,.04), 0 6px 20px rgba(15,23,42,.06)",
    button_primary_background_fill="#0d9488",
    button_primary_background_fill_hover="#0f766e",
    slider_color="#0d9488",
)

# Page-level CSS goes straight into <head> (Gradio would re-scope it if passed as css_paths),
# and the design is light-only: if the visitor's system is in dark mode, reload in light mode.
HEAD = f"<style>{(ui.ASSETS / 'global.css').read_text(encoding='utf-8')}</style>" + """<script>
(() => { const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); } })();
</script>"""


def _read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _analyze(pred, vol, facts):
    prob, cam = pred(vol)
    views = ui.slices(vol)
    return (ui.result_html(prob, pred.threshold), ui.facts_html(facts),
            ui.gray_image(views["Axial"]), ui.gray_image(views["Coronal"]), ui.gray_image(views["Sagittal"]),
            (vol, cam))


def build_demo(pred: Predictor, baseline_dir="runs/diameter_baseline"):
    samples = pred.test_samples()
    thumbs = [(ui.thumbnail(pred.load_sample(r.nodule_id)), f"#{r.patient_id[-4:]} · {r.diameter_mm:.0f} mm")
              for r in samples.itertuples()]
    cnn_metrics = _read_json(pred.run_dir / "metrics.json")
    base_metrics = _read_json(Path(baseline_dir) / "metrics.json")
    preds_csv = pred.run_dir / "test_predictions.csv"
    splits = Path(pred.cfg["paths"]["splits_dir"])
    n_train, n_val = (len(pd.read_csv(splits / f"{s}.csv")) for s in ("train", "val"))

    # ----- event handlers -----
    def on_sample(alpha, evt: gr.SelectData):
        row = samples.iloc[evt.index]
        out = _analyze(pred, pred.load_sample(row.nodule_id), ui.sample_facts(row))
        return *out, ui.cam_overlay(*out[-1], alpha)

    def on_first_load(alpha):
        row = samples.iloc[0]
        out = _analyze(pred, pred.load_sample(row.nodule_id), ui.sample_facts(row))
        return *out, ui.cam_overlay(*out[-1], alpha)

    def on_upload(path, alpha):
        # Bad input: explain in a pop-up and keep the current results (gr.skip = "don't change"),
        # instead of raising, which would mark every result panel with a red "Error" badge.
        keep = tuple(gr.skip() for _ in range(7))
        if not path:
            gr.Warning("Choose a .npy patch file first, then press Analyze upload.", title="No file selected")
            return keep
        try:
            vol = pred.load_file(path)
        except PatchError as e:
            gr.Warning(str(e), title="Can't use this file")
            return keep
        out = _analyze(pred, vol, ui.upload_facts(Path(path).name, vol))
        return *out, ui.cam_overlay(*out[-1], alpha)

    def on_alpha(alpha, state):
        return ui.cam_overlay(*state, alpha) if state else None

    image_kw = dict(type="numpy", interactive=False, buttons=["fullscreen"])  # size set in style.css

    with gr.Blocks(title="PulmoScan AI · research demo", fill_width=False) as demo:
        gr.HTML(ui.header_html(), elem_id="ps-top")
        state = gr.State()

        with gr.Tabs(elem_id="ps-tabs"):
            # ---------------- 1. Analyze ----------------
            with gr.Tab("Analyze", id="analyze"):
                with gr.Row(equal_height=False, elem_classes="ps-analyze"):
                    with gr.Column(scale=2, min_width=320):
                        with gr.Column(elem_classes="ps-card"):
                            gr.Markdown("### Sample nodules\nHeld-out test set. Click one to analyse it.",
                                        elem_classes="ps-card-head")
                            gallery = gr.Gallery(value=thumbs, columns=3, height="auto", allow_preview=False,
                                                 object_fit="cover", show_label=False, buttons=[],
                                                 elem_id="ps-gallery")
                        with gr.Column(elem_classes="ps-card"):
                            gr.Markdown("### Or upload a patch\nA 32×32×32 `.npy` cube with values 0–1, "
                                        "as saved by `src/extract_patches.py`.", elem_classes="ps-card-head")
                            upload = gr.File(file_types=[".npy"], type="filepath", show_label=False,
                                             height=150, elem_id="ps-upload")
                            analyze_btn = gr.Button("Analyze upload", variant="primary")

                    with gr.Column(scale=3, min_width=340):
                        with gr.Column(elem_classes="ps-card"):
                            result = gr.HTML(ui.placeholder_html())
                        with gr.Column(elem_classes="ps-card"):
                            gr.Markdown("### Patch views\n32 mm around the nodule centre, 1 mm per pixel.",
                                        elem_classes="ps-card-head")
                            with gr.Row(elem_classes="ps-views"):
                                axial = gr.Image(label="Axial", **image_kw)
                                coronal = gr.Image(label="Coronal", **image_kw)
                                sagittal = gr.Image(label="Sagittal", **image_kw)
                        with gr.Column(elem_classes="ps-card"):
                            gr.Markdown("### Grad-CAM\nWarm colours = regions that pushed the prediction "
                                        "most (axial slice). Coarse by design: the last layer is a 4×4 grid.",
                                        elem_classes="ps-card-head")
                            with gr.Row(elem_classes="ps-cam-row"):
                                overlay = gr.Image(label="Grad-CAM overlay", **image_kw)
                                with gr.Column(min_width=200):
                                    alpha = gr.Slider(0, 1, value=0.5, step=0.05, label="Heatmap opacity")
                                    facts = gr.HTML()

                outputs = [result, facts, axial, coronal, sagittal, state, overlay]
                gallery.select(on_sample, [alpha], outputs, show_progress="full")
                analyze_btn.click(on_upload, [upload, alpha], outputs, show_progress="full")
                alpha.change(on_alpha, [alpha, state], overlay, show_progress="hidden")
                demo.load(on_first_load, [alpha], outputs)

            # ---------------- 2. Model performance ----------------
            with gr.Tab("Model performance", id="performance"):
                gr.HTML(f"""<div class="ps-callout"><b>Early pilot, not a final result.</b> Trained on
                    only <b>50 patients</b> so far ({n_train} training and {n_val} validation nodules).
                    The test set has just <b>{cnn_metrics['n_test'] if cnn_metrics else '?'} nodules</b>
                    from 6 patients (all benign ones from a single patient), so the confidence intervals
                    are wide and one nodule changes sensitivity by 17 points. The decision threshold was
                    chosen on the validation set; the test set was used once.</div>""")
                if cnn_metrics and preds_csv.exists():
                    with gr.Column(elem_classes="ps-card"):
                        gr.HTML(ui.metrics_table_html(cnn_metrics, base_metrics))
                    with gr.Row(equal_height=True):
                        with gr.Column(elem_classes="ps-card"):
                            gr.Image(ui.roc_image(pd.read_csv(preds_csv), cnn_metrics["test_auc"],
                                                  base_metrics["test_auc"] if base_metrics else None),
                                     show_label=False, interactive=False, buttons=["fullscreen"])
                        with gr.Column(elem_classes="ps-card"):
                            gr.Image(ui.confusion_image(cnn_metrics), show_label=False, interactive=False,
                                     buttons=["fullscreen"])
                    gr.HTML("""<div class="ps-callout ps-callout-info"><b>How to read this.</b> In this
                        small pilot, nodule <b>size alone</b> separates benign from malignant perfectly
                        (every benign nodule is ≤ 8.4 mm, every malignant one ≥ 9.7 mm), and the CNN's
                        scores mostly follow size. Beating the diameter-only baseline on the full
                        422-patient dataset is the real test.</div>""")
                else:
                    gr.Markdown("Run `python -m src.evaluate --run <run>` to see metrics here.")

            # ---------------- 3. How it works ----------------
            with gr.Tab("How it works", id="how"):
                gr.HTML(ui.pipeline_html())
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="ps-card"):
                        gr.Markdown(f"""### Dataset
**LIDC-IDRI** (Lung Image Database Consortium): ~1,010 patients with chest CT, where up to four
radiologists outlined each nodule ≥ 3 mm and rated its malignancy from 1 to 5.

- **Label:** median rating ≤ 2 → benign, ≥ 4 → malignant, 3 → excluded; at least 3 readers.
- **Split by patient** (train / validation / test), so no patient's nodules appear in two splits.

*Data credit:* Armato III, S. G., et al. (2015). *Data From LIDC-IDRI.* The Cancer Imaging Archive.
[{ui.LIDC_DOI.replace('https://', '')}]({ui.LIDC_DOI}). Licensed under
[CC BY 3.0]({ui.CC_BY}). All images in this demo are generated from this dataset.""",
                                    elem_classes="ps-card-body")
                    with gr.Column(elem_classes="ps-card"):
                        gr.Markdown("""### Limitations
- **Labels are opinions**, not biopsy results, and the hard "rating 3" cases are left out, which
  makes the task easier than real screening.
- **Size confounding:** larger nodules are mostly labelled malignant, so a model can score well
  by learning size. Always compare with the diameter-only baseline.
- **Tiny pilot:** 50 patients so far; no external validation on another hospital's scans.
- **Classification only:** the nodule must already be found; this doesn't detect nodules.
- **Grad-CAM is a rough guide** to where the model looked, not an explanation of why.""",
                                    elem_classes="ps-card-body")

            # ---------------- 4. About ----------------
            with gr.Tab("About", id="about"):
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="ps-card"):
                        gr.Markdown(f"""### About the project
PulmoScan AI is a portfolio project by **Mohtashim Shahid**, an AI undergraduate learning
medical imaging and deep learning.

**Goal:** build an honest, end-to-end pipeline for lung nodule malignancy classification on
CT: careful data handling (patient-level splits, no test-set tuning), a strong simple baseline,
and explainability, rather than chasing a headline number.

[Source code on GitHub]({ui.REPO_URL}) · [LIDC-IDRI dataset]({ui.LIDC_DOI})""",
                                    elem_classes="ps-card-body")
                    with gr.Column(elem_classes="ps-card"):
                        gr.Markdown("""### Tech stack
- **Data:** pylidc, pydicom, NumPy, SciPy (resampling)
- **Model:** PyTorch, torchvision ResNet18 (2.5D) and a small 3D CNN
- **Evaluation:** scikit-learn (patient-level splits, ROC, bootstrap CIs)
- **Explainability:** Grad-CAM
- **Demo:** Gradio, matplotlib""", elem_classes="ps-card-body")
    return demo


def launch(demo, port=7860):
    demo.launch(server_name="127.0.0.1", server_port=port, theme=THEME, css_paths=[CSS_PATH],
                head=HEAD, footer_links=["gradio"], favicon_path=str(ui.ASSETS / "logo.svg"))
