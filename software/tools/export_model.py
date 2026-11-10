# -*- coding: utf-8 -*-
"""export_model.py — rebuild core/model_params.py and core/model.json.

Single source of truth, all read from the current run of the analysis pipeline
(set PIPELINE_ROOT to that folder):

  data_preprocessing/scaling_comparison.csv          median / IQR of every scaled variable
  feature_selection/Derivation cohort.csv            the 649 scaled derivation records
  Model Selection/best_params_all_models.pkl         penalty C for L2_LR
  Model Selection/nested_cv_oof_bca_ci.csv           out-of-fold AUC and its BCa interval
  Model Selection/nested_cv_repeat_auc_summary.csv   repeat-level AUC, SD, operating cut-off
  Model Development/final_model_summary.csv          apparent AUC / Brier
  Model Development/predicted_probabilities_L2_LR_derivation.csv   reproduction check
  Blinded Validation/blinded_calibrator.csv          calibration slope / intercept, cut-offs

The calibration transform is the one fitted in the temporal cohort and transferred unchanged
to the geographical and prediction-locked cohorts (07_Blinded_Validation.py, temporal_mode =
"calibration").  The decision cut-off is the median over the ten repeats of the derivation
Youden-optimal cut-off, mapped through that transform.

Run:  python tools/export_model.py
"""
from __future__ import annotations

import json
import os
import pickle
import pprint

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
EXP = os.environ.get("PIPELINE_ROOT", "")
if not EXP:
    raise SystemExit(
        "Set PIPELINE_ROOT to the folder that holds the four cohort CSV files and the "
        "pipeline output directories (data_preprocessing, Model Selection, "
        "Model Development, Blinded Validation)."
    )

# model term -> column in the scaled derivation file
FEATURES = ["age", "mean.arterial.pressure", "pulse.pressure.index", "HDL.C",
            "uric.acid", "plasma.fibrinogen", "gender", "diabetes", "smoking"]
COLUMN = {**{f: f for f in FEATURES[:6]},
          "gender": "gender_1", "diabetes": "diabetes_1", "smoking": "smoking_1"}

# model term -> raw column name, kind, and whether log(1+x) was applied before scaling
SPEC = {
    "age": ("age", "numeric", False),
    "mean.arterial.pressure": ("mean arterial pressure", "numeric", False),
    "pulse.pressure.index": ("pulse pressure index", "numeric", False),
    "HDL.C": ("HDL-C", "numeric", False),
    "uric.acid": ("uric acid", "numeric", False),
    "plasma.fibrinogen": ("plasma fibrinogen", "numeric", True),
    "gender": ("gender", "binary", False),
    "diabetes": ("diabetes", "binary", False),
    "smoking": ("smoking", "binary", False),
}


def main() -> None:
    # --- 1. penalty ---------------------------------------------------------
    with open(os.path.join(EXP, "Model Selection", "best_params_all_models.pkl"), "rb") as f:
        C = float(pickle.load(f)["L2_LR"]["C"])

    # --- 2. refit on the scaled derivation cohort ---------------------------
    d = pd.read_csv(os.path.join(EXP, "feature_selection", "Derivation cohort.csv"),
                    encoding="utf-8-sig")
    X = d[[COLUMN[f] for f in FEATURES]].to_numpy(float)
    y = d["label"].to_numpy(int)

    lr = LogisticRegression(C=C, max_iter=5000, solver="lbfgs")
    lr.fit(X, y)
    intercept = float(lr.intercept_[0])
    coef = {f: float(c) for f, c in zip(FEATURES, lr.coef_[0])}

    p = lr.predict_proba(X)[:, 1]
    auc_app = float(roc_auc_score(y, p))
    brier_app = float(brier_score_loss(y, p))
    print(f"refit: AUC {auc_app:.6f}  Brier {brier_app:.6f}  n {len(d)}  events {int(y.sum())}")

    ref = pd.read_csv(os.path.join(EXP, "Model Development",
                                   "predicted_probabilities_L2_LR_derivation.csv"))
    diff = float(np.abs(p - ref["y_pred_prob_raw"].to_numpy()).max())
    print(f"max |diff| against the saved raw probabilities = {diff:.2e}")
    assert diff < 1e-4, "reproduction failed — the pipeline outputs and this script disagree"

    # --- 3. preprocessing constants ----------------------------------------
    sc = pd.read_csv(os.path.join(EXP, "data_preprocessing", "scaling_comparison.csv"))
    sc = sc.set_index("Variable")
    preprocess = {}
    for f in FEATURES:
        raw_name, kind, log1p = SPEC[f]
        if kind == "binary":
            preprocess[f] = {"raw_name": raw_name, "kind": "binary", "log1p": False}
        else:
            preprocess[f] = {"raw_name": raw_name, "kind": "numeric", "log1p": log1p,
                             "median": float(sc.loc[raw_name, "Median"]),
                             "iqr": float(sc.loc[raw_name, "IQR"])}
    print("preprocessing constants read for", len(preprocess), "terms")

    # --- 4. reported metrics ----------------------------------------------
    ci = pd.read_csv(os.path.join(EXP, "Model Selection", "nested_cv_oof_bca_ci.csv"))
    row = ci[ci.Model == "L2_LR"].iloc[0]
    rep = pd.read_csv(os.path.join(EXP, "Model Selection",
                                   "nested_cv_repeat_auc_summary.csv"))
    rep = rep[rep.Model == "L2_LR"]

    # --- 5. calibration and cut-off ---------------------------------------
    cal = pd.read_csv(os.path.join(EXP, "Blinded Validation", "blinded_calibrator.csv")).iloc[0]
    slope = float(cal["Slope_logit"])
    icpt = float(cal["Intercept_logit"])
    cut_raw = float(cal["Cutoff_Raw"])
    cut_cal = float(cal["Cutoff_Recalibrated"])

    # cross-check: the raw cut-off is the median of the ten repeat-level cut-offs
    med = float(rep["Optimal_Cutoff"].median())
    assert abs(med - cut_raw) < 5e-4, (med, cut_raw)
    mapped = 1.0 / (1.0 + np.exp(-(slope * np.log(cut_raw / (1 - cut_raw)) + icpt)))
    assert abs(mapped - cut_cal) < 5e-4, (mapped, cut_cal)

    params = {
        "meta": {
            "model": "L2-regularized logistic regression",
            "n_derivation": int(len(d)),
            "n_events": int(y.sum()),
            "n_predictors": len(FEATURES),
            "intercept": intercept,
            "coefficients": coef,
            "auc_apparent": auc_app,
            "auc_out_of_fold": float(row.AUC_OOF_BCa_Mean),
            "auc_out_of_fold_ci": [float(row.AUC_BCa_Lower), float(row.AUC_BCa_Upper)],
            "auc_repeat_mean": float(rep.AUC.mean()),
            "auc_repeat_sd": float(rep.AUC.std(ddof=1)),
            "auc_repeat_range": [float(rep.AUC.min()), float(rep.AUC.max())],
            "brier_apparent": brier_app,
            "brier_out_of_fold": float(rep[rep.Repeat == 1].Brier.iloc[0]),
            "cutoff_raw": cut_raw,
            "cutoff_calibrated": cut_cal,
            "cutoff_source": "median of the ten repeat-level Youden-optimal cut-offs "
                             "(04_Model_Selection.py), mapped through the temporal transform",
            "calibrator_slope": slope,
            "calibrator_intercept": icpt,
            "calibration_cohort": "Temporal external validation cohort (n=183, 86 events)",
            "calibration_applied_to": "geographical and prediction-locked cohorts "
                                      "(07_Blinded_Validation.py, temporal_mode = calibration)",
            "hyperparams": {"C": C, "solver": "lbfgs", "penalty": "l2", "max_iter": 5000},
            "source": "analysis pipeline outputs (data_preprocessing, feature_selection, "
                      "Model Selection, Model Development, Blinded Validation)",
        },
        "features": FEATURES,
        "preprocess": preprocess,
        "coefficients": coef,
        "intercept": intercept,
    }

    out = os.path.join(APP, "core", "model_params.py")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# -*- coding: utf-8 -*-\n")
        f.write('"""自动生成，请勿手工编辑。生成脚本：tools/export_model.py"""\n\n')
        f.write("PARAMS = ")
        f.write(pprint.pformat(params, width=100, sort_dicts=False))
        f.write("\n")
    print("written", out)

    with open(os.path.join(APP, "core", "model.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=1)
    print("written", os.path.join(APP, "core", "model.json"))

    print(f"\nintercept = {intercept:.10f}")
    for name in FEATURES:
        print(f"  {name:24s}{coef[name]: .10f}")
    print(f"\nout-of-fold AUC {row.AUC_OOF_BCa_Mean:.6f} "
          f"({row.AUC_BCa_Lower:.6f}-{row.AUC_BCa_Upper:.6f}); "
          f"repeat mean {rep.AUC.mean():.6f}, SD {rep.AUC.std(ddof=1):.6f}")
    print(f"calibrator slope {slope:.6f}, intercept {icpt:.6f}")
    print(f"cut-off raw {cut_raw:.6f} -> calibrated {cut_cal:.6f}")


if __name__ == "__main__":
    main()
