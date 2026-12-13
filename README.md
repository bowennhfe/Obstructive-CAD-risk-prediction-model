# CAD-RADS 3–5 obstructive coronary artery disease — analysis code and risk calculator

This repository accompanies a multicentre external validation study of a nine-variable
model that estimates the probability of obstructive coronary artery disease (CAD-RADS 3–5)
in patients already referred for coronary CT angiography. The model uses nine variables
from the admission record and no imaging measurement.

It contains two independent components:

| Folder | What it is | Language |
|---|---|---|
| [`Code/`](Code) | The modelling pipeline: preprocessing, collinearity screening, four-method feature selection, nested cross-validation, calibration, external validation and figure generation. | Python 3 + R |
| [`software/`](software) | A standalone Windows desktop calculator that applies the final model at the point of care, with no Python installation required. | Python 3 (PySide6) |

Each folder has its own README with installation and usage details.

**No patient-level data are included in this repository and none can be reconstructed
from it.** The four cohorts are available from the corresponding author on reasonable
request under the conditions described in [Data availability](#data-availability).

**Version** 1.1.0 · final analysis date **1 October 2026** · see [Version history](#version-history).

---

## Repository layout

```
.
├── Code/
│   ├── README.md            pipeline documentation
│   ├── 01 … 09              analysis scripts
│   ├── pipeline_lib.py      shared fit/transform library
│   └── gen_report.py        plain-text summary
│   └── (place the four cohort CSV files in the repository root, beside Code/)
├── requirements.txt         Python dependencies for the pipeline
└── software/
    ├── README.md            application documentation
    ├── main.py              entry point
    ├── core/                inference engine and exported model parameters
    ├── ui/                  PySide6 interface
    ├── assets/  screenshots/
    ├── tools/               model export, parity test, screenshot utilities
    └── build_exe.py         PyInstaller packaging
```

The four cohort files are expected in the repository root (the parent of `Code/`), because
every script resolves its paths relative to its own location. They are listed in
`.gitignore` and cannot be committed by accident.

---

## Quick start

### Analysis pipeline

```bash
pip install -r requirements.txt          # Python 3.11+
python Code/01_data_preprocessing.py
python Code/02_vif_analysis.py
Rscript Code/03_feature_selection.R
python Code/04_Model_Selection.py        # long-running: nested CV, hours to days
python Code/05_Model_Development.py
Rscript Code/06_Clinical_Plots_R.R
python Code/07_Blinded_Validation.py --temporal-mode calibration
Rscript Code/07_Blinded_Validation.R
```

R 4.5.2 with `Rscript` on the `PATH` is required: step 4 calls the step-3 selector inside
every outer cross-validation fold.

### Risk calculator

```bash
cd software
python -m pip install PySide6
python main.py                # run from source
python main.py --selftest     # headless check, writes _selftest.txt
python build_exe.py           # optional: single-file Windows executable in dist/
```

The application reproduces the pipeline's predicted probabilities for **complete cases** to
within 5.0 × 10⁻⁷. For the small number of patients with a missing model input (24 of 1,217
across the four cohorts) the application substitutes the derivation-cohort median, whereas the
pipeline used random-forest iterative imputation, so those probabilities differ by up to about
0.07; the per-cohort distribution is written to
`Revision Statistics/parity_missing_input_differences.csv` by `software/tools/test_parity.py`.
It is a research decision aid: it does not read images and does not replace coronary CT
angiography interpretation or clinical judgement.

---

## Data availability

The cohorts contain patient-level clinical records and are not publicly available.
De-identified data can be obtained from the corresponding author on reasonable request,
subject to approval by the institutional ethics committee and a signed data-use
agreement. Requests should state the intended analysis and the institutional affiliation
of the requester.

The study was approved by the ethics committee of the lead institution. Because the
analysis is retrospective, the requirement for informed consent was waived by that
committee under the applicable national regulation.

## License

MIT; see [`LICENSE`](LICENSE). The license covers the source code only. It does not
grant any right to the underlying patient data, which remains governed by the ethics
approval and the data-use agreement.

## Citation

> Local recalibration and temporal updating of an obstructive coronary artery disease
> model for CAD-RADS 3–5 in patients already referred for CCTA: an exploratory external
> validation study.

Bibliographic details will be added once the manuscript is published.

## Version history

| Version | Date | Changes |
|---|---|---|
| 1.1.0 | 2026-10-01 | Revision round: cohort labels aligned with the manuscript (temporal calibration cohort, cross-hospital validation cohort, prediction-locked cohort); per-fold selection scalars written to `fold_scalars.csv`; new `08_Revision_Statistics.py` (primary estimate with patient-level BCa interval, paired ΔBrier) and `09_Baseline_and_Subgroups.py` (age–sex and age–sex–diabetes–smoking comparators, subgroup performance with interaction tests); decision-curve output moved to supplementary figures; parity statement restricted to complete cases and missing-input differences reported. |
| 1.0.0 | 2026-08-05 | First public release accompanying the original submission. |
