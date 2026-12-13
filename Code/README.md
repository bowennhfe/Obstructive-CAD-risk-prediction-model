# Analysis pipeline — nine-variable CAD-RADS 3–5 model

Code for the feature selection, model selection, calibration and external validation
analyses reported in the manuscript. Nothing here reads images, and no patient-level
data are included.

---

## Contents

| File | Step | What it does |
|---|---|---|
| `01_data_preprocessing.py` | 1 | Derives the ratio variables in log space, applies log1p to skewed columns (decided per column from the training data), imputes with random-forest iterative imputation (`IterativeImputer` + `RandomForestRegressor`), scales with `RobustScaler` (median/IQR), and encodes categorical variables by training-set mode plus one-hot. Writes `data_preprocessing/`. |
| `02_vif_analysis.py` | 2 | Collinearity screen: iterative Spearman filtering at \|ρ\| > 0.6 (keeping the column that comes first in the panel order), then iterative VIF > 10 removal. A random `noise_feature` is injected as a positive control and protected from removal. All thresholds come from the derivation cohort only. Writes `vif_analysis/`. |
| `03_feature_selection.R` | 3 | Four complementary selectors — Boruta (wrapper), LASSO with `lambda.min` and 50 bootstrap resamples (embedded), exhaustive best-subset AIC (filter), mRMRe with the 1-SE rule (filter). Variables retained by at least three of the four form the consensus set. |
| `04_Model_Selection.py` | 4 | Ten-repeat nested cross-validation: outer 5 folds × inner 5 folds. Preprocessing and selection are **replayed inside every outer training fold** through `pipeline_lib.py`, so no statistic from the test fold reaches feature selection. Nine algorithms are tuned with Optuna (50 trials, two objectives) and compared on an AUC/Brier composite. Writes `Model Selection/` and `Nested CV Work/`. |
| `05_Model_Development.py` | 5 | Trains the selected model on the full derivation cohort and evaluates it, without refitting, in the derivation, temporal calibration and cross-hospital validation cohorts. Platt scaling: the derivation-fitted calibrator is used for the derivation and temporal cohorts, the temporal-fitted calibrator for the geographical cohort. Reports discrimination, calibration, Brier decomposition and (for the supplement) decision-curve net benefit with bootstrap intervals, plus the subgroup analysis. Writes `Model Development/` and `Subgroup Analysis/`. |
| `06_Clinical_Plots_R.R` | 6 | Figures from the step-5 outputs: ROC curves, calibration plots, decision curves (written as `eFigure2`/`eFigure3`, supplementary only), variable importance, subgroup panels. Writes `Clinical_Plots_R/`. |
| `07_Blinded_Validation.py`, `.R` | 7 | Applies the locked model to the prediction-locked cohort, whose outcomes were released only after the predictions were fixed. Modes: `--temporal-mode calibration` (raw and temporally recalibrated probabilities) and `--temporal-mode merge`. Writes `Blinded Validation/`. |
| `08_Revision_Statistics.py` | 8 | Revision analysis on existing outputs: procedure-level primary estimate with a patient-level BCa interval, external differences with independent bootstrap intervals, paired ΔBrier between raw and recalibrated probabilities, and the per-fold audit of the three selection scalars. Writes `Revision Statistics/`. |
| `09_Baseline_and_Subgroups.py` | 9 | Age–sex and age–sex–diabetes–smoking comparators under the same outer folds and in-fold preprocessing, and subgroup performance (n, events, AUC with interval, O:E, interaction likelihood-ratio test). Writes `Revision Statistics/`. |
| `pipeline_lib.py` | — | Shared library. Re-implements the numeric logic of steps 1 and 2 as fit-on-train / transform-on-test functions, so step 4 can replay the chain inside a fold. The column panel and all thresholds are defined here. |
| `gen_report.py` | — | Plain-text summary assembled from the step-5 outputs. |

---

## Data required

Four files are needed in the **repository root** (the parent of this `Code/` folder), with these exact names:

```
Derivation cohort.csv
Temporal external validation cohort.csv
Geographical external validation cohort.csv
blinded cohort.csv
```

Each file holds one row per patient and these columns:

- **Continuous**: `age`, `mean arterial pressure`, `pulse pressure index`, `pulse pressure`,
  `total cholesterol`, `triglycerides`, `LDL-C`, `HDL-C`, `LDL-C/HDL-C`,
  `total cholesterol/HDL-C`, `triglycerides/HDL-C`, `uric acid`, `plasma fibrinogen`,
  `creatinine`, `urea`
- **Binary (0/1)**: `gender`, `hypertension`, `diabetes`, `smoking`
- **Outcome**: `label`, coded 1 for obstructive disease (CAD-RADS 3–5) and 0 for CAD-RADS 0–2
- **Identifier**: one unique ID per row

Values are the raw clinical measurements; missing values are expected and handled inside
the pipeline. The coding of the binary variables follows the data dictionary supplied with
the dataset.

---

## Environment

- Python 3.11 or later (run on 3.13): `pip install -r requirements.txt`
- R 4.5.2 with `Rscript` **on the `PATH`**. Step 4 locates it with `shutil.which("Rscript")`
  and stops with an explicit error if it is missing.

```r
install.packages(c("Boruta", "bestglm", "car", "caret", "ComplexUpset", "dcurves",
                   "dplyr", "ggplot2", "ggridges", "glmnet", "pheatmap", "pROC",
                   "ResourceSelection", "scales", "tidyr", "VennDiagram"))
BiocManager::install("mRMRe")   # distributed through Bioconductor
```

`dcurves` is optional: step 6 falls back to a hand-computed net benefit if it is absent.

---

## Running the pipeline

Run the scripts in numeric order from the repository root. Every script resolves its paths
from its own location, so the current working directory does not matter:

```bash
python Code/01_data_preprocessing.py
python Code/02_vif_analysis.py
Rscript Code/03_feature_selection.R
python Code/04_Model_Selection.py
python Code/05_Model_Development.py
Rscript Code/06_Clinical_Plots_R.R
python Code/07_Blinded_Validation.py --temporal-mode calibration
Rscript Code/07_Blinded_Validation.R
```

Step 4 is the expensive one: ten repeats of a 5 × 5 nested cross-validation over nine
algorithms, with Optuna tuning and a full replay of preprocessing and feature selection
inside every outer fold. It runs for hours to days depending on the number of cores. The
repeat count and the Optuna trial budget sit near the top of the script if a shorter run
is wanted.

Steps 3 and 4 are coupled: step 3 produces the consensus feature set on the full
derivation cohort, and step 4 calls the same R script on each outer training fold.

---

## Outputs

Each step writes to its own directory beside `Code/` (that is, in the repository root). These
directories are generated and are listed in `.gitignore`:

```
data_preprocessing/    cleaned and scaled cohorts, imputation and scaling logs
vif_analysis/          correlation and VIF tables, screening figures
feature_selection/     per-method selections, consensus table, processed cohorts
Model Selection/       per-algorithm metrics, out-of-fold predictions, chosen model
Nested CV Work/        fold-level intermediates
Model Development/     final_model_summary.csv, calibration and decision-curve tables,
                       bootstrap intervals, Hosmer-Lemeshow and DeLong tests
Subgroup Analysis/     subgroup and interaction results
Clinical_Plots_R/      manuscript and supplementary figures
Blinded Validation/    blinded-cohort predictions and performance tables
```

`Model Development/final_model_summary.csv` is the reference table for the headline
performance figures quoted in the manuscript.

---

## Reproducibility notes

- The global seed is 123 (`pipeline_lib.RANDOM_STATE`); resampling, imputation and model
  fitting all inherit it.
- Every preprocessing statistic — skewness for the log1p decision, imputation parameters,
  median and IQR for scaling, the mode and category list for one-hot encoding,
  correlation and VIF thresholds — is estimated on training data only. The test folds and
  the three validation cohorts are transformed, never fitted.
- No cohort contributes to model fitting except the derivation cohort. The temporal
  cohort contributes only the two calibration parameters passed to the geographical
  cohort.
- The blinded cohort was predicted before its outcome column was released; the prediction
  step does not read `label` from that file.
- Exact package versions from the original run were not archived. The bounds in
  `requirements.txt` reproduce the reported results in our environment; results may shift
  marginally under substantially newer releases of scikit-learn or Optuna.
