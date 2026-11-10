# -*- coding: utf-8 -*-
"""
inference.py — Pure-Python inference core (no numpy / sklearn / pandas at runtime).

Model: L2-regularized logistic regression, 9 standardized inputs -> linear logit -> probability.
Preprocessing: raw -> log1p (plasma fibrinogen only) -> RobustScaler(median/IQR).
Calibration: logistic recalibration of the raw logit (slope / intercept fitted in the
temporal validation cohort, n = 183).

Missing values: optional median imputation. Continuous predictors are replaced by the
derivation-cohort median (i.e. scaled value 0); systolic/diastolic pressure are replaced
by the cohort median MAP and PPI. Every imputed field is reported so the user interface
and the exported record can flag it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .model_params import PARAMS

META = PARAMS["meta"]
PRE = PARAMS["preprocess"]
COEF = PARAMS["coefficients"]
INTERCEPT = float(PARAMS["intercept"])
FEATURES: List[str] = PARAMS["features"]

CUTOFF_RAW = META["cutoff_raw"]
CUTOFF_CAL = META["cutoff_calibrated"]
CAL_SLOPE = META["calibrator_slope"]
CAL_INTERCEPT = META["calibrator_intercept"]

FEATURE_LABELS: Dict[str, str] = {
    "age": "Age",
    "mean.arterial.pressure": "MAP",
    "pulse.pressure.index": "PPI",
    "HDL.C": "HDL-C",
    "uric.acid": "Uric acid",
    "plasma.fibrinogen": "Fibrinogen",
    "gender": "Gender",
    "diabetes": "Diabetes",
    "smoking": "Smoking",
}


def _to_raw(name: str, z: float) -> float:
    """Inverse of the scaling step, used for cohort medians in clinical units."""
    cfg = PRE[name]
    if cfg["kind"] == "binary":
        return float(z)
    v = z * cfg["iqr"] + cfg["median"]
    return math.expm1(v) if cfg["log1p"] else v


MEDIAN_RAW: Dict[str, float] = {n: _to_raw(n, 0.0) for n in FEATURES}
MEDIAN_MAP = MEDIAN_RAW["mean.arterial.pressure"]
MEDIAN_PPI = MEDIAN_RAW["pulse.pressure.index"]


@dataclass
class Patient:
    """Clinical inputs. Blood pressure is entered as SBP/DBP; MAP and PPI are derived."""

    age: float
    sbp: Optional[float]
    dbp: Optional[float]
    hdl: float
    uric: float
    fibrinogen: float
    female: bool = False
    diabetes: bool = False
    smoking: bool = False
    imputed: Tuple[str, ...] = ()
    _map: Optional[float] = None
    _ppi: Optional[float] = None
    _pp: Optional[float] = None

    # -- derived hemodynamics ------------------------------------------------
    @property
    def pp(self) -> Optional[float]:
        if self._pp is not None:
            return self._pp
        if self.sbp is None or self.dbp is None:
            return None
        return self.sbp - self.dbp

    @property
    def map(self) -> Optional[float]:
        if self._map is not None:
            return self._map
        if self.sbp is None or self.dbp is None:
            return None
        # rounded to two decimals, the precision at which the derivation data were stored
        return round(self.dbp + (self.sbp - self.dbp) / 3.0, 2)

    @property
    def ppi(self) -> Optional[float]:
        if self._ppi is not None:
            return self._ppi
        if self.sbp is None or self.dbp is None or self.sbp == 0:
            return None
        return round((self.sbp - self.dbp) / self.sbp, 2)

    def raw_values(self) -> Dict[str, float]:
        return {
            "age": self.age,
            "mean.arterial.pressure": self.map,
            "pulse.pressure.index": self.ppi,
            "HDL.C": self.hdl,
            "uric.acid": self.uric,
            "plasma.fibrinogen": self.fibrinogen,
            "gender": 1.0 if self.female else 0.0,
            "diabetes": 1.0 if self.diabetes else 0.0,
            "smoking": 1.0 if self.smoking else 0.0,
        }

    def display_values(self) -> List[Tuple[str, str]]:
        """Input values as shown in the result panel (derived quantities included)."""
        bp_imputed = "Blood pressure" in self.imputed
        age_txt = f"{self.age:.0f}" + (" (median)" if "Age" in self.imputed else "")
        items = [
            ("Age", f"{age_txt} yr"),
            ("Gender", "Female" if self.female else "Male"),
        ]
        if bp_imputed or self.sbp is None:
            items += [("SBP", "not measured"), ("DBP", "not measured")]
        else:
            items += [("SBP", f"{self.sbp:.0f} mmHg"), ("DBP", f"{self.dbp:.0f} mmHg")]
        items += [
            ("MAP", f"{self.map:.2f} mmHg" + (" (median)" if bp_imputed else "")),
            ("Pulse pressure", f"{self.pp:.0f} mmHg" if self.pp is not None else "n/a"),
            ("PPI", f"{self.ppi:.2f}" + (" (median)" if bp_imputed else "")),
            ("HDL-C",
             f"{self.hdl:.2f} mmol/L" + (" (median)" if "HDL-C" in self.imputed else "")),
            ("Uric acid",
             f"{self.uric:.0f} μmol/L" + (" (median)" if "Uric acid" in self.imputed else "")),
            ("Fibrinogen",
             f"{self.fibrinogen:.2f} g/L"
             + (" (median)" if "Plasma fibrinogen" in self.imputed else "")),
            ("Diabetes", "Yes" if self.diabetes else "No"),
            ("Smoking", "Yes" if self.smoking else "No"),
        ]
        return items


@dataclass
class Prediction:
    raw_probability: float
    probability: float                       # calibrated probability (displayed value)
    high_risk: bool
    contributions: List[Tuple[str, float, str]] = field(default_factory=list)

    @property
    def percent(self) -> float:
        return self.probability * 100.0


def _scale(name: str, value: float) -> float:
    cfg = PRE[name]
    if cfg["kind"] == "binary":
        return float(value)
    x = math.log1p(value) if cfg["log1p"] else float(value)
    iqr = cfg["iqr"]
    if not iqr:
        return 0.0
    return (x - cfg["median"]) / iqr


def scaled_vector(patient: Patient) -> List[float]:
    raw = patient.raw_values()
    return [_scale(n, raw[n]) for n in FEATURES]


def _logit(x: List[float]) -> float:
    """Raw (uncalibrated) linear predictor on the standardized scale."""
    z = INTERCEPT
    for i, name in enumerate(FEATURES):
        z += x[i] * COEF[name]
    return z


def _forward(x: List[float]) -> float:
    """Raw (uncalibrated) probability."""
    return 1.0 / (1.0 + math.exp(-_logit(x)))


def _calibrate(p: float) -> float:
    p = min(max(p, 1e-10), 1 - 1e-10)
    z = math.log(p / (1 - p))
    return 1.0 / (1.0 + math.exp(-(CAL_SLOPE * z + CAL_INTERCEPT)))


def _reference_text(name: str) -> str:
    cfg = PRE[name]
    if cfg["kind"] == "binary":
        return "reference: male" if name == "gender" else "reference: absent"
    med = _to_raw(name, 0.0)
    unit = {
        "age": " yr",
        "mean.arterial.pressure": " mmHg",
        "pulse.pressure.index": "",
        "HDL.C": " mmol/L",
        "uric.acid": " μmol/L",
        "plasma.fibrinogen": " g/L",
    }.get(name, "")
    if name == "pulse.pressure.index":
        return f"reference: median {med:.2f}"
    return f"reference: median {med:.0f}{unit}" if unit else f"reference: median {med:.2f}"


def predict(patient: Patient, with_contributions: bool = True) -> Prediction:
    x = scaled_vector(patient)
    raw = _forward(x)
    prob = _calibrate(raw)
    pred = Prediction(raw_probability=raw, probability=prob, high_risk=prob >= CUTOFF_CAL)

    if with_contributions:
        items = []
        for idx, name in enumerate(FEATURES):
            if abs(x[idx]) < 1e-12:
                delta = 0.0
            else:
                ablated = list(x)
                ablated[idx] = 0.0      # reference: median (continuous) or 0 (binary)
                delta = (prob - _calibrate(_forward(ablated))) * 100.0
            items.append((FEATURE_LABELS[name], delta, _reference_text(name)))
        items.sort(key=lambda t: abs(t[1]), reverse=True)
        pred.contributions = items
    return pred


# ---------------------------------------------------------------------------
# Input validation and patient construction
# ---------------------------------------------------------------------------
# Absolute limits: only non-computable values are blocked. Anything else that looks
# unusual is reported as a warning and the estimate is still produced.
ABSOLUTE_LIMITS = {
    "age": (0.0, 120.0, "Age", "yr"),
    "sbp": (0.0, 400.0, "Systolic blood pressure", "mmHg"),
    "dbp": (0.0, 300.0, "Diastolic blood pressure", "mmHg"),
    "hdl": (0.0, 30.0, "HDL-C", "mmol/L"),
    "uric": (0.0, 5000.0, "Uric acid", "μmol/L"),
    "fibrinogen": (0.0, 50.0, "Plasma fibrinogen", "g/L"),
}

# Observed range in the derivation cohort: outside means extrapolation, not an error.
SUPPORT = {
    "age": (19, 89, "yr"),
    "map": (50.7, 164.0, "mmHg"),
    "ppi": (0.167, 0.710, ""),
    "hdl": (0.10, 2.52, "mmol/L"),
    "uric": (106, 684, "μmol/L"),
    "fibrinogen": (1.24, 8.14, "g/L"),
}

FIELD_NAMES = {
    "age": "Age",
    "sbp": "Systolic blood pressure",
    "dbp": "Diastolic blood pressure",
    "hdl": "HDL-C",
    "uric": "Uric acid",
    "fibrinogen": "Plasma fibrinogen",
}


def _median_for(key: str) -> float:
    return {
        "age": MEDIAN_RAW["age"],
        "hdl": MEDIAN_RAW["HDL.C"],
        "uric": MEDIAN_RAW["uric.acid"],
        "fibrinogen": MEDIAN_RAW["plasma.fibrinogen"],
    }[key]


def _check_absolute(key: str, value: float, errors: List[str]) -> bool:
    lo, hi, label, unit = ABSOLUTE_LIMITS[key]
    if value <= lo or value > hi:
        errors.append(f"{label} = {value:g} {unit} cannot be used "
                      f"(must be > {lo:g} and ≤ {hi:g} {unit}).")
        return False
    return True


def build_patient(values: Dict[str, Optional[float]], impute_missing: bool,
                  female: bool = False, diabetes: bool = False,
                  smoking: bool = False) -> Tuple[Optional[Patient], List[str], List[str]]:
    """Validate form values and build a Patient.

    ``values`` keys: age, sbp, dbp, hdl, uric, fibrinogen (None when the field is empty).
    Returns (patient, errors, warnings); patient is None when calculation is impossible.
    """
    errors: List[str] = []
    warnings: List[str] = []
    imputed: List[str] = []

    # --- 1. missing values -------------------------------------------------
    if (values["sbp"] is None) != (values["dbp"] is None):
        errors.append("Enter both systolic and diastolic pressure, or leave both empty.")
        return None, errors, warnings

    bp_missing = values["sbp"] is None
    missing = [k for k in ("age", "hdl", "uric", "fibrinogen") if values[k] is None]
    if bp_missing:
        missing.append("bp")

    if missing and not impute_missing:
        names = ["Systolic/diastolic pressure" if k == "bp" else FIELD_NAMES[k]
                 for k in missing]
        errors.append("Missing value(s): " + ", ".join(names)
                      + ". Fill them in, or tick “impute missing values”.")
        return None, errors, warnings

    filled = dict(values)
    for k in ("age", "hdl", "uric", "fibrinogen"):
        if filled[k] is None:
            filled[k] = _median_for(k)
            imputed.append(FIELD_NAMES[k])

    # --- 2. absolute limits (blocking) ------------------------------------
    ok = True
    for k in ("age", "hdl", "uric", "fibrinogen"):
        ok &= _check_absolute(k, float(filled[k]), errors)

    if bp_missing:
        imputed.append("Blood pressure")
    else:
        ok &= _check_absolute("sbp", float(filled["sbp"]), errors)
        ok &= _check_absolute("dbp", float(filled["dbp"]), errors)
        if ok and float(filled["sbp"]) <= float(filled["dbp"]):
            errors.append("Systolic pressure must be higher than diastolic pressure.")
            ok = False

    if not ok:
        return None, errors, warnings

    # --- 3. build the patient object --------------------------------------
    if bp_missing:
        patient = Patient(
            age=float(filled["age"]), sbp=None, dbp=None,
            hdl=float(filled["hdl"]), uric=float(filled["uric"]),
            fibrinogen=float(filled["fibrinogen"]),
            female=female, diabetes=diabetes, smoking=smoking,
            imputed=tuple(imputed),
            _map=MEDIAN_MAP, _ppi=MEDIAN_PPI, _pp=None,
        )
    else:
        patient = Patient(
            age=float(filled["age"]), sbp=float(filled["sbp"]), dbp=float(filled["dbp"]),
            hdl=float(filled["hdl"]), uric=float(filled["uric"]),
            fibrinogen=float(filled["fibrinogen"]),
            female=female, diabetes=diabetes, smoking=smoking,
            imputed=tuple(imputed),
        )

    # --- 4. soft range checks (warning only) ------------------------------
    checks = [
        ("Age", patient.age, "age"),
        ("Mean arterial pressure", patient.map, "map"),
        ("Pulse pressure index", patient.ppi, "ppi"),
        ("HDL-C", patient.hdl, "hdl"),
        ("Uric acid", patient.uric, "uric"),
        ("Plasma fibrinogen", patient.fibrinogen, "fibrinogen"),
    ]
    for label, val, key in checks:
        if key in ("map", "ppi") and bp_missing:
            continue
        lo, hi, unit = SUPPORT[key]
        suffix = f" {unit}" if unit else ""
        if val < lo or val > hi:
            warnings.append(f"{label} {val:g}{suffix} is outside the derivation-cohort "
                            f"range ({lo:g}–{hi:g}{suffix}); the estimate is an extrapolation.")
    if patient.age < 19:
        warnings.append("The youngest patient in the derivation cohort was 19 years old; "
                        "estimates for younger patients are extrapolated.")
    if patient.ppi is not None and patient.ppi < 0.15:
        warnings.append("Unusually narrow pulse pressure; please double-check the readings.")

    return patient, errors, warnings


def model_summary() -> Dict[str, object]:
    return dict(META)
