# Lung Nodule Malignancy Classification on CT (LIDC-IDRI)

![PulmoScan AI: held-out test nodules (top) and the model's Grad-CAM (bottom)](assets/hero.png)

<sub>Held-out test nodules from LIDC-IDRI (CC BY 3.0) and where the model looked. Each column shows
the radiologists' label and the model's probability. Pilot model trained on 50 patients.</sub>

Predict whether a lung nodule seen on a chest CT scan is likely **benign** or **malignant**,
using the public LIDC-IDRI dataset. The project compares a pretrained **2.5D ResNet18** with a
**3D CNN** trained from scratch, and uses Grad-CAM to inspect what the model looks at.

> **Progress:** see [docs/PROGRESS.md](docs/PROGRESS.md) for what's done, what's next, and a dated log.

> **Not for clinical use.** This is an educational / portfolio project. Labels are radiologist
> opinions, not biopsy-confirmed diagnoses.

---

## Why this problem

Lung cancer is often first seen as a small nodule on a CT scan. Most nodules are harmless, but
some are early cancer. Deciding which ones are suspicious is a real step in lung cancer
screening, and it's a good test of whether a model can work with messy, 3D medical data.

## Dataset

**LIDC-IDRI** (The Cancer Imaging Archive): about 1,010 patients and 1,018 thoracic CT scans.
Up to 4 radiologists outlined each nodule ≥ 3 mm and rated its malignancy from 1 (very unlikely)
to 5 (very likely).

**Label rule (common in the literature):**

| Median rating | Label |
|---|---|
| ≤ 2 | benign (0) |
| 3 | ambiguous, excluded |
| ≥ 4 | malignant (1) |

Only nodules marked by **at least 3 radiologists** are kept, to reduce label noise.

**What this gives you** (computed from the annotations bundled with `pylidc`):

| | Count |
|---|---|
| All annotated nodules | 2,651 from 875 patients |
| Usable nodules | **616** (315 benign, 301 malignant) |
| Patients you actually need to download | **422** |

## Project structure

```
lung-nodule-classification/
├── configs/
│   ├── default.yaml        # real LIDC-IDRI pipeline - edit lidc_dicom_dir
│   └── synthetic.yaml      # fake data smoke test (runs on CPU in ~1 minute)
├── src/
│   ├── extract_patches.py  # step 1: labels + 32 mm 3D patches around each nodule
│   ├── splits.py           # step 2: patient-level train/val/test split
│   ├── dataset.py          # 2.5D / 3D PyTorch dataset + augmentation
│   ├── models.py           # ResNet18 (2.5D) and Small3DCNN (3D)
│   ├── train.py            # step 3: training with early stopping on val AUC
│   ├── evaluate.py         # step 4: test metrics, ROC, confusion matrix
│   ├── gradcam.py          # step 5: heatmaps for error analysis
│   ├── make_synthetic.py   # fake nodules for testing the code
│   ├── baseline_diameter.py# "bigger = more suspicious" baseline the CNN must beat
│   ├── check_patches.py    # sanity checks + figure for extracted patches
│   ├── utils.py
│   └── ui/                 # the demo: layout.py (tabs), components.py (visual pieces),
│                           #   predictor.py (model + Grad-CAM), hero.py, screenshots.py
├── app.py                  # starts the PulmoScan AI demo (Gradio)
├── assets/                 # logo.svg, style.css, global.css, hero.png
├── docs/                   # PROGRESS.md and README screenshots
├── data/                   # created by the scripts (git-ignored)
└── runs/                   # one folder per experiment (git-ignored)
```

## How to run

### 0. Set up

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

All commands are run from the project root with `python -m src.<script>`.

### 1. Smoke test on fake data (do this first, ~1 minute on CPU)

```bash
python -m src.make_synthetic --config configs/synthetic.yaml
python -m src.splits         --config configs/synthetic.yaml
python -m src.train          --config configs/synthetic.yaml --run-name synth_25d
python -m src.evaluate       --run runs/synth_25d
python -m src.gradcam        --run runs/synth_25d
```

If this finishes and `runs/synth_25d/` has `metrics.json`, `roc_curve.png` and `gradcam.png`,
your environment works. The synthetic task is easy on purpose; ignore its scores.

### 2. Plan the real data (no download needed)

```bash
python -m src.extract_patches --config configs/default.yaml --labels-only
python -m src.splits          --config configs/default.yaml
```

This writes `data/splits/patients_needed.txt` - the 422 patients with usable nodules.

### 3. Download the CT scans

1. Open the LIDC-IDRI page on The Cancer Imaging Archive (TCIA) and download the CT images
   manifest (`.tcia` file).
2. Install the **NBIA Data Retriever** and open the manifest with it.
3. The full collection is about 125 GB. To save space, download only the patients in
   `patients_needed.txt`, or start with the first 50-100 of them.
4. Make sure the folder layout is `.../LIDC-IDRI/LIDC-IDRI-0001/...` and put that path in
   `configs/default.yaml` under `paths.lidc_dicom_dir`.

### 4. Extract patches and split again

```bash
python -m src.extract_patches --config configs/default.yaml             # all downloaded scans
python -m src.extract_patches --config configs/default.yaml --max-scans 50   # quick test
python -m src.splits          --config configs/default.yaml
```

Each nodule becomes a 32×32×32 cube at 1 mm resolution, with HU clipped to [-1000, 400] and
scaled to [0, 1]. Re-run `splits.py` after extraction so the splits contain only nodules that
have a patch.

Only part of the plan downloaded so far (e.g. the first 50 patients)? Split with
`--config configs/pilot50.yaml` instead: it writes to `data/splits_50pt/`, so the full plan in
`data/splits/` stays untouched (`splits.py` refuses to overwrite it with a partial set).

Short on disk space? Download and extract in batches. Each run **merges** into
`data/metadata.csv` (rows for the same nodule are replaced, all others are kept), so you can
delete a batch's DICOMs once its patches are saved. Use `--overwrite` to start the file fresh.

### 5. Train, evaluate, explain

```bash
python -m src.train    --config configs/default.yaml --run-name r18_seed42
python -m src.evaluate --run runs/r18_seed42
python -m src.gradcam  --run runs/r18_seed42

python -m src.train    --config configs/default.yaml --mode 3d --run-name cnn3d_seed42
python -m src.evaluate --run runs/cnn3d_seed42
```

Run each model with 3 seeds (`--seed 1`, `--seed 2`, `--seed 3`) and report mean ± std.

Patches are small, so training is fast on a free **Kaggle or Colab GPU**. The slow part is
patch extraction, which only needs a CPU and is run once.

### 6. Run the demo (PulmoScan AI)

```bash
python -m src.baseline_diameter --config configs/pilot50.yaml   # metrics for the comparison table
python app.py                                                    # -> http://127.0.0.1:7860
```

A local Gradio app with four tabs: **Analyze** (pick a held-out test nodule or upload a
32×32×32 `.npy` patch; see the probability, three views and a Grad-CAM overlay with an opacity
slider), **Model performance** (ROC, confusion matrix, comparison with the diameter-only
baseline), **How it works** and **About**. Use `python app.py --run runs/<name>` for another run.

| Analyze | Model performance |
|---|---|
| ![Analyze tab](docs/screenshots/analyze.png) | ![Model performance tab](docs/screenshots/performance.png) |
| **How it works** | **Mobile** |
| ![How it works tab](docs/screenshots/how-it-works.png) | ![Phone layout](docs/screenshots/mobile.png) |

To refresh the pictures after training a new model: `python -m src.ui.hero` (hero image), and with
the app running, `pip install -r requirements-dev.txt` then `python -m src.ui.screenshots`.

## Design decisions

| Decision | Why |
|---|---|
| **Patient-level split** (`StratifiedGroupKFold`) | Nodules from one patient never appear in two splits. Splitting by nodule would leak patient/scanner information and inflate the score. The script asserts this. |
| **1 mm isotropic resampling** | Scanners have different pixel and slice spacing; resampling makes every patch the same physical size. |
| **2.5D input = 3 axial slices** | Lets an ImageNet-pretrained 2D network use some 3D context, and keeps Grad-CAM readable. |
| **3D CNN baseline** | Uses the full volume; tests whether true 3D context beats transfer learning on this small dataset. |
| **Weighted loss** | Handles class imbalance without throwing data away. |
| **Model selection on val AUC** | AUC doesn't depend on a threshold, so it's a stable selection metric. |
| **Threshold picked on validation** for ≥ 90 % sensitivity | Missing a cancer costs more than a false alarm. The threshold is fixed before the test set is used. |
| **Bootstrap 95 % CI on test AUC** | The test set is small (~90 nodules), so a single number hides a lot of uncertainty. |

## Results

_Fill in after running on the real data._

| Model | Test AUC (95% CI) | Sensitivity | Specificity | F1 |
|---|---|---|---|---|
| 2.5D ResNet18 (pretrained) | | | | |
| 3D CNN (scratch) | | | | |

## Limitations

- Labels are subjective radiologist ratings, not pathology; rating-3 nodules are excluded,
  which makes the task easier than real screening.
- The dataset is small (616 nodules) and comes from a limited set of scanners and sites.
- The model classifies a nodule that is already located; it doesn't detect nodules in a full scan.
- No external validation on a different dataset.

## Next steps

- 5-fold patient-level cross-validation instead of one split.
- Add nodule diameter as an extra input and compare with a diameter-only baseline
  (a strong, honest baseline - size alone predicts a lot).
- Pretrained 3D backbones (e.g. MedicalNet) or MONAI.
- A small Gradio / Streamlit demo that shows the prediction and Grad-CAM for a patch.

## References

- Armato et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource
  Initiative (IDRI): a completed reference database of lung nodules on CT scans.* Medical Physics.
- pylidc: https://pylidc.github.io/
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization.* ICCV.
