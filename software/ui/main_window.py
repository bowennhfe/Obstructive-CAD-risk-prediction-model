# -*- coding: utf-8 -*-
"""main_window.py — Main window (English UI)."""
from __future__ import annotations

import csv
import datetime as dt
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core import inference as inf
from core.inference import CUTOFF_CAL, CUTOFF_RAW, build_patient, predict

from .theme import COLORS, stylesheet
from .widgets import Card, ContributionChart, Field, ProbGauge, SegmentedControl

APP_TITLE = "Obstructive CAD Risk Calculator"
APP_SUBTITLE = "9-variable L2-regularized logistic model · target: CAD-RADS ≥ 3 (obstructive CAD)"

DISCLAIMER = ("Research decision aid only. Probabilities come from a single-center derivation "
              "cohort (n = 649) with temporal, geographical and prediction-locked external "
              "validation, and do not replace coronary CTA interpretation or clinical judgement.")

_ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

RECO_IDLE = "Enter the variables and press Calculate risk"

RECO_HIGH = "Obstructive CAD risk: high, probability above the operating cut-off"
RECO_LOW = "Obstructive CAD risk: low, probability below the operating cut-off"

FIELD_LABELS = {
    "age": "Age",
    "sbp": "Systolic blood pressure",
    "dbp": "Diastolic blood pressure",
    "hdl": "HDL-C",
    "uric": "Uric acid",
    "fibrinogen": "Plasma fibrinogen",
}


def _labelled(text: str, widget) -> QWidget:
    """Label above a control, wrapped so it can live in a grid cell."""
    box = QWidget()
    v = QVBoxLayout(box)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(4)
    lab = QLabel(text)
    lab.setObjectName("fieldLabel")
    v.addWidget(lab)
    v.addWidget(widget)
    return box


def _hline() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setStyleSheet(f"color: {COLORS['border']}; background: {COLORS['border']}; max-height: 1px;")
    return line


class ModelInfoDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model information")
        self.resize(680, 640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 18, 18, 14)
        lay.setSpacing(12)

        m = inf.model_summary()
        hp = m["hyperparams"]
        html = f"""
        <style>
          body {{ font-family: 'Microsoft YaHei UI', 'Segoe UI'; color: {COLORS['text']}; }}
          h3 {{ font-size: 14px; margin: 8px 0 4px 0; }}
          td {{ padding: 5px 10px; font-size: 12px; }}
          .k {{ color: {COLORS['text_muted']}; }}
          .v {{ color: {COLORS['text']}; font-weight: 600; }}
          p {{ font-size: 12px; line-height: 1.7; }}
        </style>
        <h3>Model</h3>
        <table>
          <tr><td class="k">Algorithm</td><td class="v">L2-regularized logistic regression
              (lbfgs solver), nine standardized predictors</td></tr>
          <tr><td class="k">Regularisation C</td><td class="v">{hp['C']:.4f}</td></tr>
          <tr><td class="k">Output</td><td class="v">logit(P) = {m['intercept']:+.4f} + Σ β·z,
              where z is the robustly standardized predictor</td></tr>
          <tr><td class="k">Derivation cohort</td><td class="v">{m['n_derivation']} patients,
              {m['n_events']} events</td></tr>
        </table>
        <h3>Discrimination and calibration</h3>
        <table>
          <tr><td class="k">Apparent AUC</td><td class="v">{m['auc_apparent']:.4f}</td></tr>
          <tr><td class="k">Out-of-fold AUC (nested CV, first repeat)</td><td class="v">{m['auc_out_of_fold']:.4f}
              (95% CI {m['auc_out_of_fold_ci'][0]:.4f}–{m['auc_out_of_fold_ci'][1]:.4f})</td></tr>
          <tr><td class="k">Repeat-averaged AUC</td><td class="v">{m['auc_repeat_mean']:.4f}
              (SD {m['auc_repeat_sd']:.4f}; range {m['auc_repeat_range'][0]:.3f}–{m['auc_repeat_range'][1]:.3f})</td></tr>
          <tr><td class="k">Brier score (apparent / out of fold)</td>
              <td class="v">{m['brier_apparent']:.4f} / {m['brier_out_of_fold']:.4f}</td></tr>
          <tr><td class="k">Decision cut-off (raw / calibrated)</td>
              <td class="v">{CUTOFF_RAW:.4f} / {CUTOFF_CAL:.4f}</td></tr>
          <tr><td class="k">Recalibration</td><td class="v">logistic in logit space, fitted in
              the temporal validation cohort (n = 183): slope {m['calibrator_slope']:.4f},
              intercept {m['calibrator_intercept']:.4f}</td></tr>
        </table>
        <h3>Predictors and preprocessing</h3>
        <p>Age, mean arterial pressure, pulse pressure index, HDL-C, uric acid, plasma
        fibrinogen, gender, diabetes and smoking.<br/>
        Mean arterial pressure and pulse pressure index are derived from the readings:
        MAP = DBP + (SBP − DBP)/3 and PPI = (SBP − DBP)/SBP.<br/>
        Continuous predictors are robustly standardized (median/IQR) after log(1+x) for
        plasma fibrinogen; missing values in the development data were handled by
        random-forest-based iterative imputation; binary predictors enter as 0/1
        (gender: 1 = female).<br/>
        Because the model is linear in the nine standardized predictors, each prediction is
        an additive sum of nine terms; the contribution shown for a variable is the
        change in calibrated probability when that variable is set to its reference value.</p>
        <h3>Scope</h3>
        <p>Intended for patients already referred for coronary CTA and not yet reported.
        Not for population screening and not a criterion for ordering CTA. Values outside the
        derivation-cohort range are extrapolations; the interface flags them.</p>
        """
        browser = QTextBrowser()
        browser.setHtml(html)
        lay.addWidget(browser, 1)

        btn = QPushButton("Close")
        btn.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(btn)
        lay.addLayout(row)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE} · v2.0")
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        w = min(1180, (avail.width() - 60) if avail else 1180)
        h = min(940, (avail.height() - 60) if avail else 940)
        self.resize(w, h)
        self.setMinimumSize(1000, 720)
        self._last = None            # (Patient, Prediction)
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header())

        body = QWidget()
        body_lay = QHBoxLayout(body)
        body_lay.setContentsMargins(18, 16, 18, 10)
        body_lay.setSpacing(16)
        body_lay.addWidget(self._build_left(), 0)
        body_lay.addWidget(self._build_result(), 1)
        outer.addWidget(body, 1)

        outer.addWidget(self._build_footer())

    def _build_header(self) -> QWidget:
        head = QWidget()
        head.setObjectName("header")
        lay = QHBoxLayout(head)
        lay.setContentsMargins(22, 14, 22, 14)
        lay.setSpacing(10)

        texts = QVBoxLayout()
        texts.setSpacing(2)
        t = QLabel(APP_TITLE)
        t.setObjectName("appTitle")
        s = QLabel(APP_SUBTITLE)
        s.setObjectName("appSubtitle")
        texts.addWidget(t)
        texts.addWidget(s)
        lay.addLayout(texts)
        lay.addStretch(1)

        info_btn = QPushButton("Model information")
        info_btn.setObjectName("link")
        info_btn.setCursor(Qt.PointingHandCursor)
        info_btn.clicked.connect(lambda: ModelInfoDialog(self).exec())
        lay.addWidget(info_btn)

        logo_path = os.path.join(_ASSETS, "logo.png")
        if os.path.exists(logo_path):
            pix = QPixmap(logo_path)
            if not pix.isNull():
                pix = pix.scaledToHeight(56, Qt.SmoothTransformation)
                logo = QLabel()
                logo.setObjectName("logo")
                logo.setPixmap(pix)
                logo.setFixedSize(pix.size())
                logo.setToolTip("The Second Affiliated Hospital, University of South China")
                lay.addWidget(logo, 0, Qt.AlignVCenter)
        return head

    def _build_left(self) -> QWidget:
        container = QWidget()
        container.setFixedWidth(438)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 6, 0)
        outer.setSpacing(10)

        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        outer.addWidget(self.banner)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # --- patient card ---
        card1 = Card("Patient")
        b = card1.body()
        self.f_age = Field("Age", "e.g. 63", "yr")
        self.seg_gender = SegmentedControl(["Male", "Female"])
        self.seg_dm = SegmentedControl(["No", "Yes"])
        self.seg_smoke = SegmentedControl(["No", "Yes"])

        # 2x2 equal-width grid so Gender lines up exactly with Smoking
        grid1 = QGridLayout()
        grid1.setHorizontalSpacing(12)
        grid1.setVerticalSpacing(10)
        grid1.setColumnStretch(0, 1)
        grid1.setColumnStretch(1, 1)
        grid1.addWidget(self.f_age, 0, 0)
        grid1.addWidget(_labelled("Gender", self.seg_gender), 0, 1)
        grid1.addWidget(_labelled("Diabetes", self.seg_dm), 1, 0)
        grid1.addWidget(_labelled("Smoking", self.seg_smoke), 1, 1)
        b.addLayout(grid1)
        lay.addWidget(card1)

        # --- blood pressure card ---
        card2 = Card("Blood pressure")
        b2 = card2.body()
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        self.f_sbp = Field("Systolic (SBP)", "e.g. 146", "mmHg")
        self.f_dbp = Field("Diastolic (DBP)", "e.g. 88", "mmHg")
        grid.addWidget(self.f_sbp, 0, 0)
        grid.addWidget(self.f_dbp, 0, 1)
        b2.addLayout(grid)

        self.lbl_derived = QLabel("MAP —   ·   PP —   ·   PPI —")
        self.lbl_derived.setObjectName("derived")
        self.lbl_derived.setWordWrap(True)
        b2.addWidget(self.lbl_derived)
        self.f_sbp.edit.textChanged.connect(self._update_derived)
        self.f_dbp.edit.textChanged.connect(self._update_derived)
        lay.addWidget(card2)

        # --- laboratory card ---
        card3 = Card("Laboratory")
        b3 = card3.body()
        self.f_hdl = Field("HDL-C", "e.g. 1.05", "mmol/L")
        self.f_uric = Field("Uric acid", "e.g. 389", "μmol/L")
        self.f_fib = Field("Plasma fibrinogen", "e.g. 3.79", "g/L")
        row_lab = QHBoxLayout()
        row_lab.setSpacing(12)
        row_lab.addWidget(self.f_hdl, 1)
        row_lab.addWidget(self.f_uric, 1)
        b3.addLayout(row_lab)
        b3.addWidget(self.f_fib)

        self.chk_impute = QCheckBox("Impute missing values with the cohort median")
        check_icon = os.path.join(_ASSETS, "check.png")
        if os.path.exists(check_icon):
            url = check_icon.replace(os.sep, "/")
            self.chk_impute.setStyleSheet(
                f"QCheckBox::indicator:checked {{ image: url('{url}'); }}")
        self.chk_impute.setCursor(Qt.PointingHandCursor)
        self.chk_impute.setToolTip(
            "Empty fields are replaced by the derivation-cohort median "
            "(blood pressure: median MAP and pulse pressure index).\n"
            "Imputed fields are flagged in the result and in the exported record.")
        b3.addWidget(self.chk_impute)
        lay.addWidget(card3)

        lay.addStretch(1)

        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)
        return container

    def _build_result(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        holder = QWidget()
        holder.setStyleSheet("background: transparent;")
        holder_lay = QVBoxLayout(holder)
        holder_lay.setContentsMargins(0, 0, 0, 0)
        holder_lay.setSpacing(0)
        card = Card("Predicted risk")
        self._result_card = card
        b = card.body()
        b.setSpacing(8)

        self.reco = QLabel()
        self.reco.setObjectName("recoIdle")
        self.reco.setAlignment(Qt.AlignCenter)
        self.reco.setWordWrap(True)
        self.reco.setTextFormat(Qt.RichText)
        self.reco.setText(f"<div style='font-size:13px;'>{RECO_IDLE}</div>")
        b.addWidget(self.reco)

        self.gauge = ProbGauge(CUTOFF_CAL)
        b.addWidget(self.gauge)

        self.lbl_cut = QLabel(
            f"Decision cut-off: calibrated probability ≥ {CUTOFF_CAL * 100:.1f}% "
            f"is classified as high risk")
        self.lbl_cut.setObjectName("hint")
        self.lbl_cut.setAlignment(Qt.AlignCenter)
        b.addWidget(self.lbl_cut)

        b.addWidget(_hline())

        cols = QHBoxLayout()
        cols.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(6)
        sec2 = QLabel("Input values")
        sec2.setObjectName("sectionLabel")
        left.addWidget(sec2)

        self.metric_host = QWidget()
        self.metric_grid = QGridLayout(self.metric_host)
        self.metric_grid.setContentsMargins(0, 0, 0, 0)
        self.metric_grid.setHorizontalSpacing(12)
        self.metric_grid.setVerticalSpacing(3)
        left.addWidget(self.metric_host)
        left.addStretch(1)

        right = QVBoxLayout()
        right.setSpacing(6)
        sec3 = QLabel("Variable contributions (pp)")
        sec3.setObjectName("sectionLabel")
        sec3.setToolTip("Change in the calibrated probability after setting that variable to "
                        "its reference level\n(median for continuous variables, 0/absent for "
                        "binary variables).")
        right.addWidget(sec3)

        note = QLabel("red = raises risk, green = lowers risk")
        note.setObjectName("hint")
        right.addWidget(note)

        self.chart = ContributionChart()
        right.addWidget(self.chart)
        right.addStretch(1)

        cols.addLayout(left, 4)
        cols.addLayout(right, 3)
        b.addLayout(cols, 1)
        holder_lay.addWidget(card)
        scroll.setWidget(holder)
        return scroll

    def _build_footer(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("footer")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(22, 10, 22, 10)
        lay.setSpacing(10)

        self.status = QLabel(DISCLAIMER)
        self.status.setObjectName("footer")
        self.status.setWordWrap(True)
        lay.addWidget(self.status, 1)

        self.btn_demo = QPushButton("Example")
        self.btn_demo.setCursor(Qt.PointingHandCursor)
        self.btn_demo.clicked.connect(self._fill_demo)
        lay.addWidget(self.btn_demo)

        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setCursor(Qt.PointingHandCursor)
        self.btn_reset.clicked.connect(self._reset)
        lay.addWidget(self.btn_reset)

        self.btn_save = QPushButton("Save record")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save_record)
        lay.addWidget(self.btn_save)

        self.btn_calc = QPushButton("Calculate risk")
        self.btn_calc.setObjectName("primary")
        self.btn_calc.setCursor(Qt.PointingHandCursor)
        self.btn_calc.setMinimumWidth(132)
        self.btn_calc.setDefault(True)
        self.btn_calc.clicked.connect(self._calculate)
        lay.addWidget(self.btn_calc)

        for f in (self.f_age, self.f_sbp, self.f_dbp, self.f_hdl, self.f_uric, self.f_fib):
            f.edit.returnPressed.connect(self._calculate)
        return bar

    # ------------------------------------------------------------- behavior
    def _update_derived(self):
        sbp = self._num(self.f_sbp)
        dbp = self._num(self.f_dbp)
        if sbp and dbp and sbp > dbp:
            pp = sbp - dbp
            mp = dbp + pp / 3.0
            # displayed at the precision used by the model (MAP 2 dp, PPI 2 dp)
            self.lbl_derived.setText(
                f"MAP {mp:.2f} mmHg   ·   PP {pp:.0f} mmHg   ·   PPI {pp / sbp:.2f}")
        else:
            self.lbl_derived.setText("MAP —   ·   PP —   ·   PPI —")

    @staticmethod
    def _num(field: Field):
        try:
            return float(field.text())
        except (TypeError, ValueError):
            return None

    def _read(self, field: Field, key: str):
        """Return (value, error). Empty text -> (None, None)."""
        text = field.text().strip()
        if text == "":
            return None, None
        try:
            return float(text), None
        except ValueError:
            return None, f"{FIELD_LABELS[key]}: “{text}” is not a number."

    def _collect(self):
        values, errs = {}, []
        for key, field in (("age", self.f_age), ("sbp", self.f_sbp), ("dbp", self.f_dbp),
                           ("hdl", self.f_hdl), ("uric", self.f_uric),
                           ("fibrinogen", self.f_fib)):
            val, err = self._read(field, key)
            values[key] = val
            if err:
                errs.append(err)
        if errs:
            return None, errs, []

        patient, errors, warnings = build_patient(
            values,
            impute_missing=self.chk_impute.isChecked(),
            female=self.seg_gender.value() == 1,
            diabetes=self.seg_dm.value() == 1,
            smoking=self.seg_smoke.value() == 1,
        )
        return (patient, errors, warnings) if patient else (None, errors, warnings)

    def _calculate(self):
        patient, errors, warnings = self._collect()
        if errors:
            self._show_banner(errors, kind="error")
            self._clear_result()
            return

        if patient.imputed:
            warnings = [f"Imputed with the cohort median: {', '.join(patient.imputed)}."] + warnings

        pred = predict(patient)
        self._last = (patient, pred)
        self._show_banner(warnings, kind="warn")
        self.gauge.set_value(pred.probability)

        self._set_recommendation(pred.high_risk)

        self._fill_metrics(patient)
        shown = [t for t in pred.contributions if abs(t[1]) >= 0.1][:6] or pred.contributions[:5]
        self.chart.set_items(shown)
        self._sync_result_height()
        self.btn_save.setEnabled(True)
        self.status.setText(DISCLAIMER)

    def _set_recommendation(self, high: bool):
        name, text = ("recoHigh", RECO_HIGH) if high else ("recoLow", RECO_LOW)
        self.reco.setObjectName(name)
        self.reco.setText(f"<div style='font-size:15px; font-weight:700;'>{text}</div>")
        self.reco.style().unpolish(self.reco)
        self.reco.style().polish(self.reco)

    def _sync_result_height(self):
        """Guarantee the result card can hold its content; the outer area scrolls if needed."""
        card = getattr(self, "_result_card", None)
        if card is None:
            return
        card.setMinimumHeight(0)
        lay = card.layout()
        lay.invalidate()
        lay.activate()
        card.setMinimumHeight(lay.sizeHint().height())

    def _fill_metrics(self, patient):
        while self.metric_grid.count():
            item = self.metric_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        items = patient.display_values()
        for i, (key, val) in enumerate(items):
            row, col = divmod(i, 2)
            box = QWidget()
            h = QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            k = QLabel(key)
            k.setObjectName("metricKey")
            k.setFixedWidth(88)
            v = QLabel(val)
            v.setObjectName("metricVal")
            h.addWidget(k)
            h.addWidget(v, 1)
            self.metric_grid.addWidget(box, row, col)
        self.metric_grid.setColumnStretch(0, 1)
        self.metric_grid.setColumnStretch(1, 1)

    def _show_banner(self, messages, kind="warn"):
        if not messages:
            self.banner.setVisible(False)
            return
        text = ("⚠  " if kind == "warn" else "") + "\n".join(f"• {m}" for m in messages)
        self.banner.setObjectName("bannerError" if kind == "error" else "bannerWarn")
        self.banner.setText(text)
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        avail = max(200, (self.banner.width() or 400) - 32)
        br = self.banner.fontMetrics().boundingRect(0, 0, avail, 900, Qt.TextWordWrap, text)
        self.banner.setFixedHeight(br.height() + 26)
        self.banner.setVisible(True)

    def _fill_demo(self):
        self.f_age.set_text("63")
        self.f_sbp.set_text("146")
        self.f_dbp.set_text("88")
        self.f_hdl.set_text("1.05")
        self.f_uric.set_text("389")
        self.f_fib.set_text("3.79")
        self.seg_gender.set_value(0)
        self.seg_dm.set_value(0)
        self.seg_smoke.set_value(1)
        self.chk_impute.setChecked(False)
        self._update_derived()
        self._calculate()

    def _clear_result(self):
        self.gauge.set_value(None)
        self.reco.setObjectName("recoIdle")
        self.reco.setText(f"<div style='font-size:13px;'>{RECO_IDLE}</div>")
        self.reco.style().unpolish(self.reco)
        self.reco.style().polish(self.reco)
        self.chart.set_items([])
        self._sync_result_height()
        while self.metric_grid.count():
            item = self.metric_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.btn_save.setEnabled(False)
        self._last = None

    def _reset(self):
        for f in (self.f_age, self.f_sbp, self.f_dbp, self.f_hdl, self.f_uric, self.f_fib):
            f.clear()
        for s in (self.seg_gender, self.seg_dm, self.seg_smoke):
            s.set_value(0)
        self.chk_impute.setChecked(False)
        self.lbl_derived.setText("MAP —   ·   PP —   ·   PPI —")
        self._clear_result()
        self.banner.setVisible(False)
        self.status.setText(DISCLAIMER)

    # ------------------------------------------------------------- export
    def _records_dir(self) -> str:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if getattr(sys, "frozen", False):
            base = os.path.dirname(sys.executable)
        path = os.path.join(base, "records")
        os.makedirs(path, exist_ok=True)
        return path

    def _save_record(self):
        if not self._last:
            return
        patient, pred = self._last
        folder = self._records_dir()
        path = os.path.join(folder, f"predictions_{dt.date.today():%Y%m%d}.csv")
        new_file = not os.path.exists(path)
        header = ["timestamp", "age", "gender", "sbp", "dbp", "map", "pulse_pressure", "ppi",
                  "hdl_c", "uric_acid", "plasma_fibrinogen", "diabetes", "smoking",
                  "raw_probability", "calibrated_probability", "risk_category",
                  "recommendation", "imputed"]
        try:
            with open(path, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(header)
                w.writerow([
                    dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    f"{patient.age:g}", "female" if patient.female else "male",
                    "" if patient.sbp is None else f"{patient.sbp:g}",
                    "" if patient.dbp is None else f"{patient.dbp:g}",
                    f"{patient.map:.2f}",
                    "" if patient.pp is None else f"{patient.pp:.1f}",
                    f"{patient.ppi:.4f}",
                    f"{patient.hdl:g}", f"{patient.uric:g}", f"{patient.fibrinogen:g}",
                    1 if patient.diabetes else 0, 1 if patient.smoking else 0,
                    f"{pred.raw_probability:.4f}", f"{pred.probability:.4f}",
                    "high" if pred.high_risk else "low",
                    ("above operating cut-off" if pred.high_risk
                     else "below operating cut-off"),
                    "; ".join(patient.imputed),
                ])
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Cannot write the record file:\n{e}")
            return
        self.status.setText(f"Record saved: {path}")
