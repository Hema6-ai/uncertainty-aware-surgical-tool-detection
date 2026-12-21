# Uncertainty Quantification for YOLO-Based Surgical Tool Detection

A sequence-grouped evaluation, under a pre-specified analysis protocol, of whether a YOLOv8
detector's own confidence score can serve as a usable signal of its own unreliability for
laparoscopic surgical instrument detection — with mostly negative results, reported as such.

## Abstract

> Confidence-based failure detection is attractive for computer-assisted surgery: an
> overconfident wrong detection is more dangerous than one flagged as uncertain. An earlier
> unpublished version of this work reported near-perfect error detection for YOLO-based tool
> detection, but that came from tuning a confidence threshold on the same data used to report
> it. We re-evaluate six uncertainty-quantification methods for YOLOv8s/YOLOv8m on two
> laparoscopic datasets (OpenCAS, 4 sequences; EndoVis 2017, 8 sequences), with
> threshold-free AUROC and Holm-Bonferroni correction across 46 comparisons; 14 survive under
> the datasets' merged-instrument box label. That label is lenient enough that a full-frame
> prediction alone scores IoU ≥ 0.5 on 62.6% of EndoVis frames and 23.75% of OpenCAS frames,
> so we re-scored all 30,120 predictions against individual-instrument boxes. Under this
> any-instrument definition, EndoVis/YOLOv8s error detection falls to near chance (mean AUROC
> 0.548), and 6 of the 14 merged-box findings, including ensembling's EndoVis benefit and a
> Monte Carlo Dropout/test-time-augmentation variance contrast, do not hold. Cross-dataset
> shift, most perturbations, and a temperature-scaling calibration gain hold under both
> definitions; label smoothing and architecture choice stay null. Most
> uncertainty-quantification techniques tested do not improve error detection at this scale;
> we report this as a cautionary evaluation.

## Research problem

A surgical object detector that is confidently wrong is more dangerous than one that is
uncertain and says so. This study asks a narrow, falsifiable question: for a standard
YOLOv8 detector on laparoscopic instrument data, does its native confidence score (or one of
five common alternatives — temperature scaling, deep ensembling, Monte Carlo Dropout,
test-time augmentation, split-conformal prediction) reliably distinguish correct detections
from incorrect ones, under a protocol that cannot leak evaluation information back into the
reported number?

## Main contributions

1. A fully pre-specified, sequence-grouped evaluation protocol (`study/PREREG.md`, locked
   before training) for confidence-based error detection in surgical tool detection, built
   specifically to foreclose the evaluation-leakage error found in an earlier, unpublished
   version of this work.
2. A 46-comparison, Holm-Bonferroni-corrected statistical audit of six uncertainty methods
   across two architectures (YOLOv8s, YOLOv8m), two datasets, four label-smoothing strengths,
   six synthetic perturbation types at three severities, and genuine cross-dataset
   distribution shift — of which 14 comparisons survive full correction.
3. A quantified demonstration that both datasets' merged (all-instrument) ground-truth box
   convention is lenient enough that a trivial full-frame prediction alone scores as "correct"
   on 62.6% of EndoVis frames and 23.75% of OpenCAS frames, and a full re-certification of all
   46 comparisons under an alternative any-instrument correctness definition, reported as a
   finding-by-finding concordance table.

## Methodology

- **Datasets:** OpenCAS (4 operative sequences) and EndoVis 2017 (8 sequences), laparoscopic
  instrument-detection frames with bounding-box annotations.
- **Splitting:** strictly sequence-grouped — no frame from any sequence appears in more than
  one split under any condition (`study/PREREG.md`, "Splitting rule").
- **Training:** YOLOv8s and YOLOv8m, label smoothing at four strengths (λ ∈ {0, 0.05, 0.1,
  0.2}), 5 seeds per cell, no best-seed selection.
- **Uncertainty methods compared:** native confidence, temperature scaling, deep ensembling
  (5 seeds), Monte Carlo Dropout, test-time augmentation, split-conformal prediction.
- **Robustness evaluation:** six synthetic perturbation types (Blur, Noise, Occlusion,
  Illumination, Smoke, Motion Blur) at three severities each, plus genuine cross-dataset
  distribution shift (train on one dataset, evaluate on the other).
- **Statistics:** threshold-free error-detection AUROC as the primary metric, sequence-level
  cluster-bootstrap confidence intervals (10,000 resamples), Holm-Bonferroni correction across
  the full pre-specified 46-comparison family.
- **Sensitivity analysis:** every prediction additionally re-scored against the
  best-matching individual-instrument box (rather than the datasets' native merged-box
  ground truth) as a sensitivity check on an already-trained model's predictions — not an
  alternative training target — with the entire 46-comparison family recomputed under this
  definition using the identical statistical protocol.

## Repository structure

```
.
├── README.md                     this file
├── LICENSE                       MIT
├── requirements.txt
├── CITATION.cff
│
└── study/                        the full study (see study/README.md)
    ├── PREREG.md                 pre-registered protocol
    ├── RESULTS.md                auto-generated results report
    ├── src/                      all pipeline code
    ├── results/                  final result JSON/CSV files (large raw archives excluded;
    │                             see study/README.md)
    └── kaggle_upload/            Kaggle kernel scripts used for GPU-side re-inference
```

## Dataset access

Neither dataset's raw images are redistributed in bulk in this repository. Six small derived
images (illustrative failure cases with prediction/ground-truth overlays,
`study/results/failure_analysis/fig_04,05,06,10,11,12`) are included — see "License" below
for their provenance and licence status.

- **OpenCAS**: obtain the full dataset from its original source and point the dataset-build
  scripts (`study/src/build_dataset.py`) at your local copy. Licensed CC BY-NC-SA 3.0 by its
  maintainers at KIT IAR (<https://archive.iar.kit.edu/opencas/>): attribution required,
  non-commercial use only, share-alike. The six OpenCAS-derived images in
  `failure_analysis/` (`fig_04,05,06,10,11,12`) are included under these terms, not under this
  repository's MIT licence — see "License" below.
- **EndoVis 2017** (Robotic Instrument Segmentation Challenge, Allan et al. 2019,
  arXiv:1902.06426): obtain from the official, registration-gated challenge release. This
  study's own development used two public Kaggle mirrors
  (`aithammadiabdellatif/endovis-2017-labels`, `ljhstaunch/endovis2017`) whose redistribution
  licence could not be confirmed (disclosed in `study/PREREG.md`) — **do not** re-source the
  data from those mirrors; use the official release instead. Neither the official challenge
  page nor a similarly-named KIT IAR archive page (checked and ruled out — it hosts a
  different, 2015 sub-challenge dataset) resolves this. Six EndoVis-derived illustrative
  images have been excluded from this repository for the same reason.

## Environment and installation

```bash
git clone <this-repository-url>
cd uncertainty-aware-surgical-tool-detection
pip install -r requirements.txt
```

Core dependencies: `ultralytics`, `torch`, `opencv-python-headless`, `scikit-learn`, `scipy`,
`matplotlib`, `seaborn`, `pandas`, `numpy`, `albumentations`, `kaggle` (only needed for the
Kaggle-kernel reproducibility scripts in `study/kaggle_upload/`). A CUDA-capable GPU is
strongly recommended for training and MC-Dropout/perturbation inference; the statistical
analysis and figure/table generation scripts are CPU-only.

## Reproducing the results

See [`study/README.md`](study/README.md) for the full, step-by-step reproduction guide
(dataset preparation, training grid, analysis scripts, and what is/isn't included directly in
this repository due to size). In brief:

| What | Script(s) | Requires |
|---|---|---|
| Dataset splits | `study/src/build_dataset*.py` | Local copy of OpenCAS/EndoVis |
| Training grid (480 native + 60 MC-Dropout runs) | `study/src/train_eval_run.py` | GPU |
| Uncertainty-method analysis | `study/src/run_uncertainty_analysis.py`, `run_mcdropout_analysis.py` | Trained checkpoints |
| Cross-dataset shift, perturbations, TTA | `study/src/gapfill_eval.py`, `study/kaggle_upload/run_instrument_sensitivity_kaggle.py` | Trained checkpoints |
| Any-instrument sensitivity (raw re-scoring) | `study/src/run_sensitivity_local_cpu.py`, `run_full_recertification.py` | Trained checkpoints |
| Core statistics (46-comparison family) | `study/src/run_statistics.py`, `run_corrected_statistics.py` | Nothing beyond this repository — reads only `study/results/*.json` already included here |
| Any-instrument concordance table | `study/src/build_concordance_table.py` | Nothing beyond this repository — reads only `study/results/*.json` already included here |
| Manuscript LaTeX tables (all numerical tables) | `study/src/generate_manuscript_tables.py` | Nothing beyond this repository — reads only `study/results/*.json`/`*.csv` already included here |
| Results report | `study/src/generate_results_report.py` | Nothing beyond this repository — reads only `study/results/*.json`/`*.csv` already included here |

**Verified independently runnable from a fresh checkout, no GPU/dataset/checkpoints needed:**
`run_statistics.py`, `run_corrected_statistics.py`, `build_concordance_table.py`,
`generate_manuscript_tables.py`, and `generate_results_report.py` were each re-run against
only the files already committed in `study/results/` and reproduced their respective output
files byte-for-byte (or, for `generate_manuscript_tables.py`, value-for-value against the
manuscript's own tables — see `study/manuscript_tables/README.md`). These five scripts are
the ones that turn the per-run metrics into every statistical claim and every numerical
table reported in the paper, so the core statistical analysis and all manuscript tables can
be independently checked without any of the external resources listed above. The one
exception is `run_full_recertification.py` (any-instrument re-scoring of the full
46-comparison family): it depends on `sensitivity_results.json` and
`gapfill_sensitivity_results.json`, two large per-prediction result files that are not
included in this repository due to size; only its small aggregated output
(`full_recertification_any_instrument.json`) is committed, and that file is what
`build_concordance_table.py` and `generate_manuscript_tables.py` actually consume. Separately,
`study/src/test_mc_dropout.py` is a self-contained sanity check of the MC-Dropout hook
against a pretrained `yolov8n.pt` and a synthetic image — it needs network access to fetch
the pretrained weights on first run, but no OpenCAS/EndoVis data.

## Expected outputs

Each analysis script writes one or more JSON/CSV files to `study/results/`; the versions
produced during this study (with large raw per-prediction archives and raw per-checkpoint
training logs excluded — see `study/README.md`) are included directly in this repository, so
`study/RESULTS.md` can be inspected without re-running anything.

## Distinguishing reported vs. reproduced results

- **Results reported**: every number in `study/RESULTS.md` is generated by the scripts above
  from the JSON/CSV files included in `study/results/`; this is the full evidence chain.
- **Results independently reproduced in this repository pass**: none. This repository
  publication pass organized and documented the existing, already-completed study; it did not
  re-run the training grid or statistical analysis from a clean environment.
  `study/README.md` states which scripts were actually executed during the study itself (per
  `study/PREREG.md` and `study/RESULTS.md`).
- **Results requiring external resources**: the 480 trained checkpoints (+60 MC-Dropout) and
  the two large per-prediction archive files (`sensitivity_results.json`,
  `gapfill_sensitivity_results.json`) are not included directly in this repository (tens of
  GB combined); they require either re-training/re-inference from the scripts above or an
  external data snapshot.

## Computational requirements

The native training grid is 480 runs (2 datasets × 2 architectures × 4 label-smoothing values
× 5 seeds × held-out sequences) plus 60 MC-Dropout runs; this study ran the bulk of this
compute on Kaggle's free GPU tier across multiple kernels (see `study/kaggle_upload/` for the
kernel scripts actually used). A full from-scratch reproduction should be expected to take
on the order of tens of GPU-hours.

## Reproducibility and random seeds

Five training seeds (7, 13, 42, 99, 777) per cell; statistical resampling seed fixed at
`RNG_SEED=20261118` with `N_BOOTSTRAP=10000` for the cluster bootstrap by held-out sequence.
See `study/PREREG.md` for the complete, timestamped protocol record.

## Limitations

Briefly: OpenCAS contributes only 4 independent held-out sequences and EndoVis 8, so every
cluster-bootstrap interval in this study is built from a small number of clusters; the merged
(all-instrument) ground-truth box convention used by both datasets is demonstrably lenient,
addressed directly via the any-instrument sensitivity analysis described above but not
eliminated; the six synthetic perturbation types are deterministic approximations of
real-world nuisance variation, not validated against real intraoperative footage; this study
evaluates offline error-detection quality only, with no latency, throughput, or human-factors
evaluation.

## Ethical and data usage considerations

This study uses only publicly available, previously collected and de-identified surgical
video datasets (OpenCAS, EndoVis 2017); no human subjects were recruited and no new clinical
data were collected. See "Dataset access" above for an open licence-provenance question on the
specific EndoVis mirrors used during development.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE) — for the **code** in this repository only. It does not cover,
and does not grant any rights to, the OpenCAS or EndoVis datasets themselves.

The six derived images in `study/results/failure_analysis/` are a partial exception: they are
used under OpenCAS's own CC BY-NC-SA 3.0 licence (attribution: Karlsruhe Institute of
Technology, IAR, OpenCAS archive, <https://archive.iar.kit.edu/opencas/>) — non-commercial
use, share-alike, not MIT.

See "Dataset access" above for the full provenance of included data.
