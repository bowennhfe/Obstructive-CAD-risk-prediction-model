# -*- coding: utf-8 -*-
"""test_parity.py — consistency check against the modelling pipeline.

Every patient of the four cohorts (derivation, temporal, geographical, prediction-locked) is
re-scored through the same entry path the interface uses — SBP/DBP -> MAP/PPI -> log(1+x) for
plasma fibrinogen -> robust standardization -> linear predictor -> logistic recalibration — and
the result is compared patient by patient with the probabilities written by the pipeline.

Complete cases must agree to within the precision at which the pipeline stored them (5e-7).
Cases with a missing predictor differ slightly, because the interface substitutes the derivation
median whereas the pipeline used random-forest iterative imputation; those are counted separately.

The prediction-locked cohort is checked on both scales (raw and recalibrated), which exercises the
calibrator as well as the model.

Usage:  python tools/test_parity.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

from core import inference as inf  # noqa: E402
from core.inference import Patient, predict  # noqa: E402

EXP = os.environ.get("PIPELINE_ROOT", "")
if not EXP:
    raise SystemExit(
        "Set PIPELINE_ROOT to the folder that holds the four cohort CSV files and the "
        "pipeline output directories (data_preprocessing, Model Selection, "
        "Model Development, Blinded Validation)."
    )

# label, raw cohort file, prediction file, column of the raw probability, column of the
# recalibrated probability (None when that column is not produced by the temporal transfer:
# in the derivation and temporal cohorts the "calibrated" column comes from the transform
# fitted in the derivation cohort, which is a de-shrinkage step and not the one shipped here)
CASES = [
    ("Derivation", "Derivation cohort.csv",
     "Model Development/predicted_probabilities_L2_LR_derivation.csv",
     "y_pred_prob_raw", None),
    ("Temporal", "Temporal external validation cohort.csv",
     "Model Development/predicted_probabilities_L2_LR_temporal.csv",
     "y_pred_prob_raw", None),
    ("Geographical", "Geographical external validation cohort.csv",
     "Model Development/predicted_probabilities_L2_LR_geographical.csv",
     "y_pred_prob_raw", "y_pred_prob_calibrated"),
    ("Pred-locked", "blinded cohort.csv",
     "Blinded Validation/blinded_predictions.csv",
     "prob_blind_raw", "prob_blind_recalibrated"),
]

REQUIRED = ["age", "mean arterial pressure", "pulse pressure index", "HDL-C",
            "uric acid", "plasma fibrinogen"]


def build(row: pd.Series) -> Patient:
    """Enter a cohort row the way the interface would: MAP/PPI taken as recorded."""
    return Patient(
        age=float(row["age"]),
        sbp=None, dbp=None,
        hdl=float(row["HDL-C"]),
        uric=(float(row["uric acid"]) if pd.notna(row["uric acid"])
              else inf.MEDIAN_RAW["uric.acid"]),
        fibrinogen=(float(row["plasma fibrinogen"]) if pd.notna(row["plasma fibrinogen"])
                    else inf.MEDIAN_RAW["plasma.fibrinogen"]),
        female=bool(int(row["gender"])),
        diabetes=bool(int(row["diabetes"])),
        smoking=bool(int(row["smoking"])),
        _map=float(row["mean arterial pressure"]),
        _ppi=float(row["pulse pressure index"]),
    )


def main() -> int:
    ok = True
    total = 0
    worst = 0.0
    missing_report = []   # P0-9: 缺失输入病例的差异分布（方向与幅度）

    print(f"model: n = {inf.META['n_derivation']}, events = {inf.META['n_events']}; "
          f"calibrator slope {inf.CAL_SLOPE:.6f}, intercept {inf.CAL_INTERCEPT:.6f}; "
          f"cut-off raw {inf.CUTOFF_RAW:.4f} -> calibrated {inf.CUTOFF_CAL:.4f}\n")

    for name, raw_name, pred_name, col_raw, col_cal in CASES:
        raw = pd.read_csv(os.path.join(EXP, raw_name), encoding="utf-8-sig")
        pred = pd.read_csv(os.path.join(EXP, pred_name))
        assert len(pred) == len(raw), f"{name}: length mismatch {len(pred)} vs {len(raw)}"
        ref_raw = pred[col_raw].to_numpy(float)
        ref_cal = pred[col_cal].to_numpy(float) if col_cal in pred.columns else None

        diffs, diffs_cal, complete = [], [], []
        signed_missing = []
        for i, row in raw.iterrows():
            pr = predict(build(row), with_contributions=False)
            diffs.append(abs(pr.raw_probability - ref_raw[i]))
            if ref_cal is not None:
                diffs_cal.append(abs(pr.probability - ref_cal[i]))
            is_complete = bool(row[REQUIRED].notna().all())
            complete.append(is_complete)
            if not is_complete:
                signed_missing.append(float(pr.raw_probability) - float(ref_raw[i]))

        diffs = np.array(diffs)
        complete = np.array(complete)
        m_complete = float(diffs[complete].max())
        m_missing = float(diffs[~complete].max()) if (~complete).any() else 0.0
        if signed_missing:
            sm = np.array(signed_missing)
            missing_report.append({
                "cohort": name,
                "n_missing_input": int(sm.size),
                "median_signed_diff": float(np.median(sm)),
                "min_signed_diff": float(sm.min()),
                "max_signed_diff": float(sm.max()),
                "median_abs_diff": float(np.median(np.abs(sm))),
                "max_abs_diff": float(np.abs(sm).max()),
                "n_app_higher": int((sm > 0).sum()),
                "n_app_lower": int((sm < 0).sum()),
            })
        cal_txt = ""
        if diffs_cal:
            dc = np.array(diffs_cal)
            cal_txt = (f"   calibrated: max|diff|={dc[complete].max():.2e}")
            m_complete_cal = float(dc[complete].max())
        else:
            m_complete_cal = 0.0

        worst = max(worst, m_complete, m_complete_cal)
        total += len(raw)
        flag = "OK" if max(m_complete, m_complete_cal) < 1e-6 else "CHECK"
        if max(m_complete, m_complete_cal) >= 1e-6:
            ok = False
        print(f"{name:12s} n={len(raw):4d}  complete={complete.sum():4d}  "
              f"max|diff| raw={m_complete:.2e}{cal_txt}  [{flag}]"
              + (f"   imputed={int((~complete).sum())}, max|diff|={m_missing:.2e}"
                 if (~complete).any() else ""))

    # --- interface path: SBP/DBP -> MAP/PPI, checked on the prediction-locked cohort ----
    pro = pd.read_csv(os.path.join(EXP, "blinded cohort.csv"), encoding="utf-8-sig")
    ref = pd.read_csv(os.path.join(EXP, "Blinded Validation", "blinded_predictions.csv"))
    d, skipped = [], 0
    for i, row in pro.iterrows():
        if pd.isna(row["plasma fibrinogen"]) or pd.isna(row["uric acid"]):
            skipped += 1
            continue
        pt = Patient(age=float(row["age"]), sbp=float(row["systolic blood pressure"]),
                     dbp=float(row["diastolic blood pressure"]), hdl=float(row["HDL-C"]),
                     uric=float(row["uric acid"]), fibrinogen=float(row["plasma fibrinogen"]),
                     female=bool(int(row["gender"])), diabetes=bool(int(row["diabetes"])),
                     smoking=bool(int(row["smoking"])))
        d.append(abs(predict(pt, with_contributions=False).raw_probability
                     - float(ref["prob_blind_raw"].iloc[i])))
    print(f"\nGUI path (SBP/DBP -> MAP/PPI), prediction-locked: max|diff|={max(d):.2e} "
          f"over {len(d)} cases ({skipped} skipped for missing predictors)")

    # --- arithmetic self-check of the calibrator and the cut-off -----------------------
    p_mid = 0.5
    cal = 1.0 / (1.0 + np.exp(-(inf.CAL_SLOPE * np.log(p_mid / (1 - p_mid))
                                + inf.CAL_INTERCEPT)))
    mapped = 1.0 / (1.0 + np.exp(-(inf.CAL_SLOPE * np.log(inf.CUTOFF_RAW / (1 - inf.CUTOFF_RAW))
                                   + inf.CAL_INTERCEPT)))
    print(f"calibrator: raw 0.5 -> calibrated {cal:.4f};  "
          f"cut-off {inf.CUTOFF_RAW:.6f} -> {mapped:.6f} (stored {inf.CUTOFF_CAL:.6f})")
    if abs(mapped - inf.CUTOFF_CAL) > 5e-4:
        ok = False
        print("  the stored cut-off is not the image of the raw cut-off under the calibrator")

    print(f"\ncohorts scored: {total} patients")

    # --- P0-9: 缺失输入病例差异分布（供补充材料表格） -----------------------------------
    if missing_report:
        out_dir = os.path.join(EXP, "Revision Statistics")
        os.makedirs(out_dir, exist_ok=True)
        out_csv = os.path.join(out_dir, "parity_missing_input_differences.csv")
        pd.DataFrame(missing_report).to_csv(out_csv, index=False, float_format="%.6f")
        print(f"\nmissing-input difference distribution -> {out_csv}")
        for r in missing_report:
            print(f"  {r['cohort']:12s} n={r['n_missing_input']:3d}  "
                  f"median {r['median_signed_diff']:+.4f}  "
                  f"range {r['min_signed_diff']:+.4f} to {r['max_signed_diff']:+.4f}  "
                  f"(app higher {r['n_app_higher']}, lower {r['n_app_lower']})")

    print("RESULT:", "PASS" if ok and worst < 1e-6 else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
