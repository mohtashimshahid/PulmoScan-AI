# Progress Report

This file tracks how far the project has come. Update it after every finished step.

**Overall: about 65% done** (steps 1-4 of 6 done, step 6 half done; step 5 in progress: downloading the remaining 372 patients in chunks)

```
[#############-------]  65%
```

Last updated: 2026-12-22

---

## Roadmap

| # | Step | Status | Done on |
|---|---|---|---|
| 1 | Build the pipeline and pass the synthetic smoke test | ✅ Done | 2026-12-20 |
| 2 | Make the patient list (`data/splits/patients_needed.txt`, 422 patients) | ✅ Done | 2026-12-20 |
| 3 | Download the first 50 patients from IDC to `D:\LIDC-IDRI` (4.5 GB, 9,082 DICOMs) and verify | ✅ Done | 2026-12-21 |
| 4 | First real run on the 50 patients | ✅ Done | 2026-12-21 |
| 5 | Download all 422 patients and train the full models | 🟡 In progress (downloading) | |
| 6 | Portfolio polish (README results, Grad-CAM figures, demo, write-up) | 🟡 In progress (2 of 4) | |

### Step 4 checklist

- [x] Extract patches from the 50 real scans (77 usable nodules, all checks passed, see `reports/step4_validation.md`)
- [x] Train a first model on the 50 patients (`runs/r18_50pt`, 2.5D ResNet18, CPU, 4.7 min, stopped at epoch 12)
- [x] Evaluate it (and compare with a diameter-only baseline, because nodule size gives the label away): diameter alone wins on this tiny test set
- [x] Gradio demo running on localhost (`python app.py` -> http://127.0.0.1:7860)

### Step 5 checklist

- [ ] Download the remaining 372 patients in chunks (`python -m src.extract_in_chunks`; add `--status` to see how far it is)
- [ ] Extract patches for all 422 patients and re-run `splits.py`
- [ ] Train 2.5D ResNet18 with 3 seeds
- [ ] Train 3D CNN with 3 seeds
- [ ] Evaluate on the test set once, and fill in the results table below

### Step 6 checklist

- [ ] Results and Grad-CAM pictures in the README (hero image + app screenshots added; results table waits for the full model)
- [x] Demo polished: "PulmoScan AI" redesign (4 tabs, works on phone widths). Not hosted online yet (optional)
- [ ] Short write-up of what worked, what didn't, and limitations
- [x] Code pushed to [github.com/mohtashimshahid/PulmoScan-AI](https://github.com/mohtashimshahid/PulmoScan-AI) (public; code, configs and docs only: no data, patches, reports or weights)

---

## Results

_Fill in as models are trained. "50-patient" numbers are only a sanity check: the test set has 11 nodules._

| Date | Data | Model | Test AUC (95% CI) | Sensitivity | Specificity | F1 | Run folder |
|---|---|---|---|---|---|---|---|
| 2026-12-21 | 50 patients | Diameter-only baseline | 1.000 (1.000-1.000) | 0.667 | 1.000 | 0.800 | `runs/diameter_baseline` |
| 2026-12-21 | 50 patients | 2.5D ResNet18 | 0.967 (0.857-1.000) | 0.667 | 1.000 | 0.800 | `runs/r18_50pt` |
| | 422 patients | Diameter-only baseline | | | | | |
| | 422 patients | 2.5D ResNet18 (3 seeds, mean ± std) | | | | | |
| | 422 patients | 3D CNN (3 seeds, mean ± std) | | | | | |

---

## Log

Newest first. One line per thing done, plus anything learned or broken.

- **2026-12-22** Not enough disk space for everything at once, so added `src/extract_in_chunks.py`: download 10 patients, extract and check their patches, delete only those CT scans, repeat. It can be stopped and continued. Trial on 2 patients passed (5 nodules), then started the full run. Learned: the remaining 372 patients are 51 GB, not the 35 GB estimated before. The CTs are gone afterwards, so changing the patch size later means downloading again.
- **2026-12-21** Redesigned the demo as "PulmoScan AI": navy header, own SVG logo, permanent "not for clinical use" banner, 4 tabs (Analyze with sample gallery/upload, probability gauge, 3 views, Grad-CAM opacity slider; Model performance vs diameter baseline; How it works; About). UI moved to `src/ui/`, `app.py` is now 25 lines. Checked every tab in a real browser and at 360/390/768/1280 px widths. Learned: Gradio re-scopes custom CSS, so page-level rules live in `assets/global.css`; bad uploads now show a warning instead of red error badges. Added `assets/hero.png` and `docs/screenshots/` to the README.
- **2026-12-21** Pushed to GitHub (public): app + diameter baseline + protected download plan, then docs and this progress report (commits `7b6dbb0`, `f64ff7d`). Checked first that no data, patches, reports, weights, keys or large files were included.
- **2026-12-21** Restored the 422-patient plan in `data/splits/` (re-running `splits.py` on the 50 patients had replaced `patients_needed.txt`). The 50-patient splits now live in `data/splits_50pt/` via `configs/pilot50.yaml`. `splits.py` now only writes `patients_needed.txt` before any patches exist, and refuses to overwrite the plan with a partial set. Pointed `runs/r18_50pt` at the new folder; its metrics are unchanged.
- **2026-12-21** Added `app.py` (Gradio 6.34): pick a test nodule or upload a .npy patch, shows 3 views, probability, val-threshold decision and Grad-CAM, with a 'Not for clinical use' banner. Its predictions match `evaluate.py` exactly. Added gradio to requirements.txt.
- **2026-12-21** Evaluated on the test set (11 nodules, 6 malignant; all 5 benign from one patient, LIDC-IDRI-0049). ResNet18 AUC 0.967 (CI 0.857-1.000); diameter alone AUC 1.000, because every benign nodule is <= 8.4 mm and every malignant one >= 9.7 mm. CNN scores track size closely (Spearman 0.89). Threshold picked on val (6 malignant) gave only 67% sensitivity on test for both. Grad-CAM is coarse (4x4) and often not on the nodule. Added `src/baseline_diameter.py`.
- **2026-12-21** Trained the first real model (2.5D ResNet18, default config) on 56 train nodules, CPU only: 4.7 min, early stop at epoch 12, best val AUC 1.00 at epoch 5. Val has only 10 nodules, so that number is very noisy.
- **2026-12-21** Patch extraction on the 50 real scans: 50/50 scans worked, 177 nodules, 77 usable (26 benign, 51 malignant). All checks passed. Noticed that size alone separates the classes well, so a diameter-only baseline is needed. Details in `reports/step4_validation.md` (local only, not on GitHub).
- **2026-12-21** Downloaded 50 patients from IDC (the TCIA site is blocked on my network) to `D:\LIDC-IDRI`: 4.5 GB, 9,082 DICOM files, verified. Config points there.
- **2026-12-20** Ran `--labels-only` extraction and made `patients_needed.txt`: 616 usable nodules from 422 patients.
- **2026-12-20** Built the full pipeline (extract, split, train, evaluate, Grad-CAM). Synthetic smoke test passed end to end.
