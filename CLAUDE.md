# Project context for Claude Code

Lung nodule malignancy classification (benign vs malignant) on chest CT, using the LIDC-IDRI
dataset. Portfolio project by an AI undergrad who is still learning ML: explain changes clearly
and keep code readable.

## Pipeline (run from the project root with `python -m src.<script>`)
1. `extract_patches.py` - pylidc annotations -> labels + 32 mm, 1 mm-isotropic 3D patches (.npy)
   (`--labels-only` works without CT files; `--max-scans N` for a subset)
   `extract_in_chunks.py` does download + extract + check + delete CT, 10 patients at a time, for
   everyone in patients_needed.txt (resumable; `--status`). Its stats: reports/patch_stats_chunks.csv
2. `splits.py` - patient-level StratifiedGroupKFold train/val/test; asserts no patient overlap
3. `train.py` - 2.5D ResNet18 (default) or `--mode 3d` small 3D CNN; early stop on val AUC
4. `evaluate.py --run runs/<name>` - threshold picked on VAL for >= 90% sensitivity, test metrics + bootstrap CI
5. `gradcam.py --run runs/<name>` - heatmaps for TP/FN/FP/TN (2.5D only)
`make_synthetic.py` + `configs/synthetic.yaml` = fake-data smoke test (~1 min on CPU).

## Rules that must not be broken
- Split by PATIENT, never by nodule (leakage).
- Never tune thresholds, hyperparameters or model choice on the test set.
- Labels: median radiologist rating <= 2 benign, >= 4 malignant, 3 excluded; >= 3 readers.
- Suspiciously high scores (> 0.95 AUC on real data) = check for leakage first.

## Environment notes
- Windows machine. pylidc reads its DICOM path from `%USERPROFILE%\pylidc.conf`
  (written automatically from `paths.lidc_dicom_dir` in configs/default.yaml).
- pylidc 0.2.3 needs the numpy shim in `src/utils.py` (`patch_numpy_for_pylidc`).
- pylidc 0.2.3 also imports `pkg_resources`, which setuptools >= 81 removed; call
  `patch_pkg_resources_for_pylidc` (in `src/utils.py`) before `import pylidc`.
- pylidc 0.2.3 uses `configparser.SafeConfigParser` (removed in Python 3.12) to read
  pylidc.conf; `patch_configparser_for_pylidc` aliases it. Without it every scan fails.
- Status: pipeline tested end-to-end on synthetic data. Real extraction validated on the first
  50 patients (77 usable nodules), see reports/step4_validation.md; no model trained on real data yet.

## Progress report (keep it up to date)
- `docs/PROGRESS.md` tracks the project. After finishing any step or sub-step, update it:
  tick the checklist item, change the step status and the overall percent, set "Last updated",
  add a dated line at the top of the Log (what was done + anything learned or broken), and
  put any new test metrics in the Results table.
- Keep entries short and in plain language. Use real dates (YYYY-MM-DD).
