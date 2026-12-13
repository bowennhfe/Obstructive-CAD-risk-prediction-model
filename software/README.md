# CAD-RADS Risk Calculator (v2.0)

Portable Windows desktop tool that estimates the probability of **obstructive coronary artery
disease (CAD-RADS ≥ 3)** from nine routine clinical variables, using the L2-regularized logistic
regression model developed on the derivation cohort of the analysis pipeline in
`../Code`.

Research decision aid only. It does not read images and does not replace coronary CTA
interpretation or clinical judgement.

---

## 1. Run it

The header carries the emblem of The Second Affiliated Hospital, University of South China.

```bash
python main.py            # run from source (PySide6 required)
python main.py --selftest # headless check, writes _selftest.txt
```

A packaged one-file executable is produced by `python build_exe.py`
(`dist\CAD-RADS_Risk_Calculator.exe`, Windows 10/11 64-bit, no Python required).

1. Enter age, sex, diabetes and current smoking.
2. Enter systolic and diastolic pressure — mean arterial pressure, pulse pressure and pulse
   pressure index are derived and displayed live.
3. Enter HDL-C, uric acid and plasma fibrinogen.
4. Press **Calculate risk**; the calibrated probability and the risk category appear on the right.
5. **Save record** appends one row to `records\predictions_YYYYMMDD.csv` next to the executable
   (UTF-8 with BOM, opens directly in Excel).

If Windows shows "Windows protected your PC", choose **More info → Run anyway**. Unsigned
PyInstaller builds are occasionally flagged by antivirus software; that is a false positive.

## 2. Output and interpretation

| Item | Value |
| --- | --- |
| Displayed probability | **calibrated** probability (Platt scaling in logit space, slope 0.6203, intercept −0.3462, fitted in the temporal validation cohort, n = 183, 86 events) |
| Decision cut-off | **41.8 %** calibrated (raw model output 50.7 %) |
| Risk category | ≥ 41.8 % → high risk; below → low risk |
| Recommendation banner | high: “Obstructive CAD risk: high, probability above the operating cut-off”; low: “Obstructive CAD risk: low, probability below the operating cut-off”. The banner places the probability relative to the cut-off and issues no scanning recommendation |
| Variable contributions | single-variable ablation in percentage points, not SHAP and not causal |

Contributions are computed by setting one variable to its reference level (median for continuous
variables, 0/absent for binary variables) and reporting the change in the calibrated probability.
Because the model is linear in the nine standardized predictors, the prediction is an exact
additive sum of nine terms; the ablation value is the probability-scale expression of each term,
so it differs from the SHAP value only by the (monotone) calibration transform.

## 3. Missing values and implausible values

**Missing values.** Empty fields are only accepted when **“Impute missing values with the cohort
median”** is ticked. Continuous predictors are then replaced by the derivation-cohort median
(age 63 yr, HDL-C 1.28 mmol/L, uric acid 322 μmol/L, plasma fibrinogen 2.97 g/L, MAP 96.67 mmHg,
PPI 0.40). Every imputed field is listed in an amber banner, marked “(median)” in the result
table and recorded in the `imputed` column of the exported CSV.

**Implausible values.** The program blocks only what cannot be computed:

- a non-numeric entry;
- systolic ≤ diastolic;
- a value outside the absolute calculable range (age ≤ 0 or > 120; SBP ≤ 0 or > 400 mmHg;
  DBP ≤ 0 or > 300 mmHg; HDL-C ≤ 0 or > 30 mmol/L; uric acid ≤ 0 or > 5000 μmol/L;
  fibrinogen ≤ 0 or > 50 g/L);
- a single blood-pressure value without its counterpart.

Everything else that is merely unusual (outside the derivation-cohort range, e.g. age 92 or
SBP 190 mmHg) produces an **amber warning and the estimate is still calculated**, flagged as an
extrapolation. Pulse pressure index < 0.15 also raises a “check the readings” warning.

MAP and PPI are rounded to two decimals before scaling — the precision at which the derivation
and validation cohorts were stored — so that derived values reproduce the modelling matrix exactly.

## 4. Model and reproducibility

| Item | Value |
| --- | --- |
| Algorithm | L2-regularized logistic regression, lbfgs, C = 0.1737, nine standardized predictors |
| Derivation cohort | 649 patients, 314 events (overall 1,217 patients across four cohorts) |
| Apparent AUC | 0.8112 |
| Out-of-fold AUC (nested CV, first repeat) | 0.7969 (95 % CI 0.7610–0.8277); out-of-fold Brier 0.1839 |
| Repeat-averaged AUC, selected model (ten repeats) | 0.7919 (SD 0.0048; range 0.785–0.800) |
| Procedure-level AUC, ten-repeat mean (95 % CI) | 0.756 (0.726–0.787); see `08_Revision_Statistics.py` |
| Brier score (apparent) | 0.1780 |
| External AUC | temporal calibration 0.699 (0.624–0.776), cross-hospital validation 0.745 (0.665–0.811), prediction-locked 0.713 (0.646–0.782) |
| Decision cut-off | raw 0.5069 / calibrated 0.4185 |

The fitted equation on the standardized scale is

```
logit(P) = -0.3575 + 0.9535·age + 0.3176·MAP + 0.3144·PPI − 0.3466·HDL-C
           + 0.3769·uric acid + 0.4668·fibrinogen − 0.3349·female
           + 0.8526·diabetes + 0.5692·smoking
```

Preprocessing: raw → log(1 + x) (plasma fibrinogen only) → RobustScaler (median/IQR fitted on the
derivation cohort). Missing values in the development data were handled by random-forest-based
iterative imputation (`mFIM`; 15 of the 649 patients had one missing predictor each). The optional
median substitution offered by the interface for blank fields is a separate, explicitly flagged
convenience and is **not** the imputation used during model development.

The coefficients, scaling parameters, calibrator and cut-offs are embedded in
`core/model_params.py`, so the executable **does not need numpy, pandas or scikit-learn at
runtime**; the same inputs always produce the same probability regardless of library versions.

Verification:

```bash
python tools/export_model.py      # rebuild the parameters from the saved artefacts
python tools/test_parity.py       # 1,217 patients: complete cases reproduced to 5e-7
python tools/screenshot.py        # render UI screenshots (PNG)
python tools/screenshot_tiff.py   # 600-dpi TIFF of the main window for the figure
```

`tools/export_model.py` refits the model from `feature_selection/Derivation cohort.csv` and
`Model Selection/best_params_all_models.pkl`, and asserts agreement with the saved raw
probabilities before writing `core/model_params.py` (apparent AUC 0.8112, Brier 0.1780).
`tools/test_parity.py` feeds every patient of the four cohorts through the same entry point as the
GUI (SBP/DBP → MAP/PPI → preprocessing → linear model) and compares the result with the saved
probabilities; for complete cases the maximum absolute deviation is 5.0 × 10⁻⁷, which is the rounding
of the stored CSV values. The 24 patients with a missing predictor differ by up to 0.07 because the
interface imputes with the derivation median while the pipeline used iterative random-forest
imputation; their per-cohort difference distribution is written to
`Revision Statistics/parity_missing_input_differences.csv`.

## 5. Source layout

```
软件/
├─ main.py                 entry point (python main.py; --selftest for deployed builds)
├─ core/
│  ├─ inference.py         pure-Python preprocessing, linear predictor, calibration, validation
│  ├─ model_params.py      generated parameters (do not edit by hand)
│  └─ model.json           same content as JSON, for audit
├─ ui/
│  ├─ theme.py             colors and style sheet
│  ├─ widgets.py           cards, segmented controls, probability gauge, contribution bars
│  └─ main_window.py       main window and model-information dialog
├─ tools/
│  ├─ export_model.py      rebuild the model from the saved artefacts
│  ├─ test_parity.py       per-patient agreement test (1,217 patients)
│  ├─ screenshot.py        render UI screenshots
│  ├─ screenshot_tiff.py   one print-resolution TIFF (600 dpi, LZW) of the main window
│  └─ make_icon.py         generate assets/app.ico
├─ assets/app.ico
├─ screenshots/            UI screenshots
├─ build_exe.py            build the one-file exe and the portable zip
└─ records/                created at run time
```

## 6. Build from source

```bash
python -m pip install PySide6 pyinstaller
python main.py                  # run from source
python build_exe.py             # build dist/CAD-RADS_Risk_Calculator.exe + portable zip
```

## 7. Scope and limitations

- Intended for patients **already referred for coronary CTA**; not for population screening and
  not a criterion for ordering CTA.
- The nine predictors contain **no imaging variable**. The model does not read CTA images; CTA is
  only the reference standard used to define the outcome.
- Derivation-cohort support: age 19–89 yr, MAP 50.7–164 mmHg, PPI 0.167–0.710, HDL-C
  0.10–2.52 mmol/L, uric acid 106–684 μmol/L, fibrinogen 1.24–8.14 g/L. Values outside these
  ranges are extrapolations, and the interface says so.
- Sex coding: 1 = female, 0 = male.
- One patient in the derivation cohort was younger than 19 years; results in minors are
  extrapolated.
- The calibration embedded in the application is the temporal-cohort transform, which is the
  operational form of the model for cohorts from a later period. A derivation-fitted calibrator is
  reported separately in the paper and is not the one used here.

---

## 8. 中文速览

**程序**：`python main.py` 直接运行；打包用 `python build_exe.py`，生成
`dist\CAD-RADS_Risk_Calculator.exe`（单文件，Win10/11 64 位，免安装、免 Python）。

**输入**：年龄、性别、糖尿病、吸烟、收缩压、舒张压、HDL-C、血尿酸、血浆纤维蛋白原。
平均动脉压 = DBP + (SBP − DBP)/3，脉压指数 = (SBP − DBP)/SBP，由程序自动计算，并按建模数据的
精度取两位小数。

**输出**：校准后概率；切点 **41.8%**，达到或超过判为高风险。结果卡顶部给出英文结论条：
高风险 “Obstructive CAD risk: high, probability above the operating cut-off”，
低风险 “Obstructive CAD risk: low, probability below the operating cut-off”。结论条只标示概率
相对切点的位置，不给检查建议（是否行 CCTA 由临床判断）。指标贡献为单变量消融的百分点变化，
不是 SHAP，也不代表因果效应。

**模型**：9 变量 L2 正则化 logistic 回归（C = 0.1737），推导队列 649 例（事件 314）。
表观 AUC 0.8112；防泄漏嵌套交叉验证 AUC 0.7969（0.7610–0.8277）；Brier 0.1780。
外部验证 AUC：时间 0.699、地理 0.745、预测锁定 0.713。校准为时间队列拟合的 logistic 变换
（斜率 0.6203，截距 −0.3462），原始切点 0.5069 映射为校准后 0.4185。

**缺值**：勾选 “Impute missing values with the cohort median” 后，空项用推导队列中位数填补
（年龄 63 岁、HDL-C 1.28 mmol/L、血尿酸 322 μmol/L、纤维蛋白原 2.97 g/L、MAP 96.67 mmHg、
PPI 0.40），填补项会在提示条、结果表与导出 CSV 中标注。

**不合理值**：仅拦截无法计算的情形（非数字、收缩压 ≤ 舒张压、超出生理可计算区间、只填一侧血压）；
仅属“少见”的取值（超出建模人群范围）只给黄色提示，仍然出结果并注明属外推。

**复现**：`python tools/export_model.py` 重建模型并自校验；`python tools/test_parity.py`
对四个队列共 1217 例逐例比对：完整病例最大偏差 5.0×10⁻⁷；24 例存在缺失输入者因插补方式不同
（界面用推导队列中位数，管线用迭代随机森林）偏差可达 0.07，逐队列分布写入
`Revision Statistics/parity_missing_input_differences.csv`。

**边界**：仅用于已转诊 CTA 人群的研究性辅助；9 个变量不含影像特征，模型不读片。
