"""Building blocks of the demo UI: images, the probability gauge, info cards and plots.

Every function returns something Gradio can show directly (a numpy RGB image or an HTML
string). Colours live in one place (PALETTE) so the app, plots and hero image match.
"""
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve

ASSETS = Path(__file__).resolve().parents[2] / "assets"
REPO_URL = "https://github.com/mohtashimshahid/PulmoScan-AI"
LIDC_DOI = "https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX"
CC_BY = "https://creativecommons.org/licenses/by/3.0/"

PALETTE = dict(navy="#0f172a", slate="#334155", muted="#64748b", line="#e2e8f0",
               teal="#0d9488", green="#16a34a", amber="#d97706", red="#dc2626")
VIEW_PX = 256  # patches are 32 px; shown larger (1 px = 1 mm, so 256 px = 32 mm)


# ---------- images ----------

def _to_uint8(img):
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _resize(rgb, px=VIEW_PX):
    return np.asarray(Image.fromarray(rgb).resize((px, px), Image.BICUBIC))


def slices(vol):
    """Centre axial / coronal / sagittal slices of a (row, col, slice) patch, head side up."""
    c = vol.shape[0] // 2
    return {"Axial": vol[:, :, c],
            "Coronal": np.flipud(vol[c, :, :].T),
            "Sagittal": np.flipud(vol[:, c, :].T)}


def gray_image(img2d, px=VIEW_PX):
    g = _to_uint8(img2d)
    return _resize(np.stack([g, g, g], axis=-1), px)


def cam_overlay(vol, cam, alpha, px=VIEW_PX):
    """Axial centre slice with the Grad-CAM heatmap blended on top (alpha = heatmap opacity)."""
    gray = slices(vol)["Axial"][..., None].repeat(3, axis=-1)
    heat = matplotlib.colormaps["turbo"](cam)[..., :3]
    weight = alpha * (0.35 + 0.65 * cam[..., None])  # cold areas stay more see-through
    return _resize(_to_uint8((1 - weight) * gray + weight * heat), px)


def thumbnail(vol, px=160):
    return gray_image(slices(vol)["Axial"], px)


# ---------- HTML pieces ----------

def logo_svg():
    return (ASSETS / "logo.svg").read_text(encoding="utf-8")


def header_html():
    return f"""
<header class="ps-header">
  <div class="ps-brand">
    <div class="ps-logo">{logo_svg()}</div>
    <div>
      <h1>PulmoScan <span>AI</span></h1>
      <p>Lung nodule malignancy assessment from CT — research demo</p>
    </div>
  </div>
  <a class="ps-gh" href="{REPO_URL}" target="_blank" rel="noopener">
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 6 2 12l6 6M16 6l6 6-6 6M14 4l-4 16"
      fill="none" stroke="#5eead4" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
    Source on GitHub
  </a>
</header>
<div class="ps-banner" role="alert">
  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 2 21h20L12 3Zm0 6v5m0 3.5v.5"
    fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
  <span><b>Research prototype. Not for clinical use.</b> Trained on 50 patients from a public
  dataset; it must not inform any decision about a real patient.</span>
</div>"""


def band(prob, threshold):
    """Colour band for the gauge: (css class, short text)."""
    if prob >= threshold:
        return "red", "High suspicion"
    if prob >= 0.5:
        return "amber", "Elevated, below the decision threshold"
    return "green", "Low suspicion"


def result_html(prob, threshold):
    colour, text = band(prob, threshold)
    label = "Malignant" if prob >= threshold else "Benign"
    return f"""
<div class="ps-result">
  <div class="ps-result-top">
    <div>
      <div class="ps-kicker">Predicted probability of malignancy</div>
      <div class="ps-prob ps-{colour}-text">{prob:.1%}</div>
    </div>
    <span class="ps-pill ps-pill-{colour}">{label}</span>
  </div>
  <div class="ps-bar" aria-label="probability gauge">
    <div class="ps-bar-fill ps-{colour}-bg" style="width:{prob * 100:.1f}%"></div>
    <div class="ps-bar-thr" style="left:{threshold * 100:.1f}%"></div>
  </div>
  <div class="ps-bar-scale"><span>0%</span><span>50%</span><span>100%</span></div>
  <p class="ps-note"><b class="ps-{colour}-text">{text}.</b> The label uses a decision threshold of
  {threshold:.1%} (black tick), chosen on the validation set to catch at least 90% of malignant
  nodules. Colours: green below 50%, amber from 50% up to the threshold, red above it.</p>
</div>"""


def placeholder_html():
    return """<div class="ps-result ps-empty">Choose a sample nodule or upload a patch to see the
    model's assessment.</div>"""


def facts_html(facts):
    rows = "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(str(v))}</dd></div>"
                   for k, v in facts.items())
    return f'<dl class="ps-facts">{rows}</dl>'


def sample_facts(row):
    return {
        "Source": "Held-out test set (never used in training)",
        "Patient": row.patient_id,
        "Nodule": row.nodule_id.split("_")[-1].upper(),
        "Diameter": f"{row.diameter_mm:.1f} mm (mean of readers)",
        "Radiologist ratings": f"{str(row.malignancy_scores).replace(';', ', ')} → median {row.malignancy_median:g}",
        "Reference label": "Malignant" if row.label == 1 else "Benign",
    }


def upload_facts(name, vol):
    return {"Source": f"Uploaded file ({name})", "Patch": "32 × 32 × 32 voxels, 1 mm",
            "Mean intensity": f"{vol.mean():.2f} (0 = air, 1 = dense tissue)",
            "Reference label": "Unknown for uploads"}


def metrics_table_html(cnn, base):
    def row(name, m, note):
        lo, hi = m["test_auc_ci95"]
        return (f"<tr><th>{name}<small>{note}</small></th><td><b>{m['test_auc']:.3f}</b>"
                f"<small>{lo:.3f} – {hi:.3f}</small></td><td>{m['sensitivity']:.0%}"
                f"<small>{m['tp']} of {m['tp'] + m['fn']}</small></td><td>{m['specificity']:.0%}"
                f"<small>{m['tn']} of {m['tn'] + m['fp']}</small></td></tr>")
    rows = row("2.5D ResNet18", cnn, f"threshold {cnn['threshold']:.3f}")
    if base:
        rows += row("Diameter only (baseline)", base, f"threshold {base['threshold_mm']:.1f} mm")
    return f"""<table class="ps-table"><thead><tr><th>Model</th><th>Test AUC<small>95% CI</small></th>
<th>Sensitivity</th><th>Specificity</th></tr></thead><tbody>{rows}</tbody></table>"""


def pipeline_html():
    steps = [("CT scan", "Chest CT from LIDC-IDRI (DICOM), with up to 4 radiologists' nodule outlines"),
             ("Nodule patch", "32 mm cube around the nodule, resampled to 1 mm voxels, HU −1000…400 → 0…1"),
             ("2.5D ResNet18", "3 axial slices (±2 mm) as RGB channels into an ImageNet-pretrained ResNet18"),
             ("Probability + Grad-CAM", "Malignancy probability, plus a heatmap of the image regions that drove it")]
    cards = "".join(f'<div class="ps-step"><span class="ps-step-n">{i}</span><h4>{t}</h4><p>{d}</p></div>'
                    + ('<div class="ps-arrow" aria-hidden="true">→</div>' if i < len(steps) else "")
                    for i, (t, d) in enumerate(steps, 1))
    return f'<div class="ps-pipeline">{cards}</div>'


# ---------- plots (matplotlib, styled to match) ----------

def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PALETTE["line"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.xaxis.label.set_color(PALETTE["slate"])
    ax.yaxis.label.set_color(PALETTE["slate"])
    ax.title.set_color(PALETTE["navy"])


def _fig_to_rgb(fig):
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def roc_image(preds, cnn_auc, base_auc):
    """ROC curves of the CNN and the diameter-only baseline on the test set."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    fpr, tpr, _ = roc_curve(preds.label, preds.prob_malignant)
    ax.plot(fpr, tpr, color=PALETTE["teal"], lw=2.4, label=f"2.5D ResNet18 (AUC {cnn_auc:.3f})")
    if base_auc is not None:
        fpr, tpr, _ = roc_curve(preds.label, preds.diameter_mm)
        ax.plot(fpr, tpr, color=PALETTE["amber"], lw=2, ls="--", label=f"Diameter only (AUC {base_auc:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["line"], lw=1, ls=":")
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="False positive rate (1 − specificity)",
           ylabel="True positive rate (sensitivity)")
    ax.set_title("ROC curve · test set", fontsize=10, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=PALETTE["slate"])
    _style(ax)
    fig.tight_layout()
    return _fig_to_rgb(fig)


def confusion_image(m):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#f0fdfa", PALETTE["teal"]]))
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for (i, j), v in np.ndenumerate(cm):
        dark = v > cm.max() / 2
        ax.text(j, i - 0.08, str(v), ha="center", va="center", fontsize=20, fontweight="bold",
                color="white" if dark else PALETTE["navy"])
        ax.text(j, i + 0.22, names[i][j], ha="center", va="center", fontsize=7.5,
                color="white" if dark else PALETTE["muted"])
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set(xlabel="Predicted", ylabel="Reference (radiologists)")
    ax.set_title(f"Confusion matrix · threshold {m['threshold']:.3f}", fontsize=10, loc="left",
                 fontweight="bold")
    _style(ax)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return _fig_to_rgb(fig)
