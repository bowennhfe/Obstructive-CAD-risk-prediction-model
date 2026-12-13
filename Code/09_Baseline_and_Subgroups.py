#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
09_Baseline_and_Subgroups.py — 修回阶段临床对照与亚组分析（P1-1 / P1-9 / P1-6 配套）

一、基线对照（P1-1）
    在完全相同的外层折切分与折内预处理重放下，比较三个嵌套模型：
      M0 = 年龄 + 性别
      M1 = 年龄 + 性别 + 糖尿病 + 吸烟
      M2 = 九个模型输入（最终模型）
    三者均用折内 5 折 CV 选择 L2 正则强度 C，共用一个调参网格，保证比较对等。
    报告 10 次重复的平均 OOF AUC / Brier，以及 ΔAUC(M2−M0)、ΔAUC(M2−M1) 的
    患者级配对 bootstrap 95% CI。

二、亚组（P1-9）
    在交叉医院验证队列与预测锁定队列上，按性别、高血压、年龄分层报告
    n / 事件数 / AUC（bootstrap 95% CI）/ 观察-期望比（O:E），
    并以「logit(p) × 分组」交互项的似然比检验给出交互 P 值。

输出（Revision Statistics/）
    baseline_models_oof_metrics.csv      各重复 × 各模型的 AUC/Brier/Δ
    baseline_models_summary.csv          均值与配对 bootstrap CI
    subgroup_performance.csv             逐亚组 n/events/AUC/O:E/交互 P
    baseline_subgroup_numbers.txt        可直接摘入手稿的数字块

用法
    python 09_Baseline_and_Subgroups.py [--boot 2000] [--repeats 10]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_lib import find_raw_cohort_path, replay_preprocess  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV_DIR = os.path.join(BASE_DIR, "Model Development")
LOCK_DIR = os.path.join(BASE_DIR, "Blinded Validation")
OUT_DIR = os.path.join(BASE_DIR, "Revision Statistics")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 123
OUTER_FOLDS = 5
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]

MODELS = {
    "M0_age_sex": ["age", "gender_1"],
    "M1_age_sex_dm_smk": ["age", "gender_1", "diabetes_1", "smoking_1"],
    "M2_nine_variables": ["age", "mean arterial pressure", "pulse pressure index",
                          "HDL-C", "uric acid", "plasma fibrinogen",
                          "gender_1", "diabetes_1", "smoking_1"],
}


# --------------------------------------------------------------------------- helpers
def _auc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


def _brier(y, p):
    return brier_score_loss(np.asarray(y), np.asarray(p))


def _loglik(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, dtype=float)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def pick_C(X, y, seed):
    """折内 5 折 CV 选择 C（三个模型共用同一网格与同一折切分）。"""
    if len(np.unique(y)) < 2:
        return 1.0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_c, best_auc = 1.0, -np.inf
    for c in C_GRID:
        aucs = []
        for tr, ev in cv.split(X, y):
            clf = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=5000)
            clf.fit(X[tr], y[tr])
            aucs.append(_auc(y[ev], clf.predict_proba(X[ev])[:, 1]))
        m = np.nanmean(aucs)
        if np.isfinite(m) and m > best_auc:
            best_auc, best_c = m, c
    return best_c


def bootstrap_ci(y, p, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = _auc(y[idx], p[idx])
    vals = vals[np.isfinite(vals)]
    if len(vals) < 50:
        return np.nan, np.nan
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def interaction_p(y, p, group):
    """logit(p) × 分组 交互项似然比检验（两模型均含主效应）。"""
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1 - 1e-9))
    g = np.asarray(group, dtype=float)
    X0 = np.column_stack([np.ones(len(lp)), lp, g])
    X1 = np.column_stack([np.ones(len(lp)), lp, g, lp * g])
    lls = []
    for X in (X0, X1):
        clf = LogisticRegression(C=1e6, penalty="l2", solver="lbfgs", max_iter=5000)
        clf.fit(X, y)
        lls.append(_loglik(y, clf.predict_proba(X)[:, 1]))
    lr = 2 * (lls[1] - lls[0])
    return float(chi2.sf(max(lr, 0.0), df=1)), float(lr)


# --------------------------------------------------------------------------- 一、基线对照
def run_baselines(n_repeats, n_boot):
    raw_path = find_raw_cohort_path(BASE_DIR)
    raw = pd.read_csv(raw_path)
    y_all = raw["label"].to_numpy(int)
    print(f"  raw derivation: {raw_path}  n={len(raw)}  events={int(y_all.sum())}")

    fold_rows = []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True,
                              random_state=RANDOM_STATE + rep)
        oof = {k: [] for k in MODELS}
        for fold, (tr, te) in enumerate(skf.split(raw, y_all), 1):
            train_raw = raw.iloc[tr].reset_index(drop=True)
            test_raw = raw.iloc[te].reset_index(drop=True)
            try:
                train_f, test_f, _ = replay_preprocess(train_raw, test_raw,
                                                       fold_tag=f"R{rep + 1}F{fold}")
            except Exception as e:  # 折内重放失败：跳过该折并记录
                print(f"    WARNING replay failed rep{rep + 1} fold{fold}: {e}")
                continue
            y_tr = train_f["label"].to_numpy(int)
            y_te = test_f["label"].to_numpy(int)
            for name, cols in MODELS.items():
                cols = [c for c in cols if c in train_f.columns]
                if len(cols) < 2:
                    print(f"    WARNING {name}: 折内缺列 {cols}")
                    continue
                X_tr = train_f[cols].to_numpy(float)
                X_te = test_f[cols].to_numpy(float)
                c_best = pick_C(X_tr, y_tr, RANDOM_STATE + rep)
                clf = LogisticRegression(C=c_best, penalty="l2", solver="lbfgs",
                                         max_iter=5000)
                clf.fit(X_tr, y_tr)
                p = clf.predict_proba(X_te)[:, 1]
                oof[name].append(pd.DataFrame({
                    "ID": test_f["ID"].to_numpy(),
                    "model": name,
                    "repeat": rep + 1,
                    "y_true": y_te,
                    "y_pred": p,
                }))
        for name in MODELS:
            if not oof[name]:
                continue
            d = pd.concat(oof[name], ignore_index=True)
            if len(d) != len(raw):
                print(f"    WARNING {name} rep{rep + 1}: OOF {len(d)}/{len(raw)}")
            fold_rows.append({
                "repeat": rep + 1,
                "model": name,
                "AUC": _auc(d["y_true"], d["y_pred"]),
                "Brier": _brier(d["y_true"], d["y_pred"]),
                "n": len(d),
            })
            d.to_pickle(os.path.join(OUT_DIR, f"_oof_{name}_rep{rep + 1}.pkl"))

    rep_df = pd.DataFrame(fold_rows)
    rep_df.to_csv(os.path.join(OUT_DIR, "baseline_models_oof_metrics.csv"),
                  index=False, float_format="%.6f")

    # 患者级配对 bootstrap（每重复均值差）
    oof = {}
    for name in MODELS:
        frames = []
        for rep in range(1, n_repeats + 1):
            p = os.path.join(OUT_DIR, f"_oof_{name}_rep{rep}.pkl")
            if os.path.exists(p):
                frames.append(pd.read_pickle(p))
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df["ID"] = df["ID"].astype(str)
            oof[name] = df

    summary_rows = []
    common_ids = None
    for name, df in oof.items():
        ids = pd.Index(sorted(df["ID"].unique()))
        common_ids = ids if common_ids is None else common_ids.intersection(ids)
    if common_ids is None or len(common_ids) == 0:
        print("  WARNING: 无共同患者集合，跳过 bootstrap")
        return rep_df, pd.DataFrame()

    aligned = {}
    for name, df in oof.items():
        per_rep = {}
        for rep, g in df.groupby("repeat"):
            g = g.drop_duplicates("ID").set_index("ID")
            per_rep[int(rep)] = (g.loc[common_ids, "y_true"].to_numpy(float),
                                 g.loc[common_ids, "y_pred"].to_numpy(float))
        aligned[name] = per_rep

    n = len(common_ids)
    rng = np.random.default_rng(20261001)
    boot = {f"{a}_minus_{b}": np.empty(n_boot)
            for a in MODELS for b in MODELS if a != b}
    reps = sorted(aligned["M2_nine_variables"])
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        means = {}
        for name, per_rep in aligned.items():
            means[name] = np.nanmean([_auc(per_rep[r][0][idx], per_rep[r][1][idx])
                                      for r in reps])
        for key in boot:
            a, b = key.split("_minus_")
            boot[key][k] = means[a] - means[b]

    for name in MODELS:
        per_rep = aligned[name]
        point = float(np.nanmean([_auc(*per_rep[r]) for r in reps]))
        summary_rows.append({"comparison": name, "metric": "AUC", "estimate": point,
                             "ci_lower": np.nan, "ci_upper": np.nan})
        for other in MODELS:
            if other == name:
                continue
            key = f"{name}_minus_{other}"
            vals = boot[key][np.isfinite(boot[key])]
            summary_rows.append({
                "comparison": key, "metric": "delta_AUC",
                "estimate": float(np.mean([_auc(*aligned[name][r]) for r in reps])
                                  - np.mean([_auc(*aligned[other][r]) for r in reps])),
                "ci_lower": float(np.quantile(vals, 0.025)),
                "ci_upper": float(np.quantile(vals, 0.975)),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(OUT_DIR, "baseline_models_summary.csv"),
                   index=False, float_format="%.6f")

    # 清理中间 pkl
    for f in os.listdir(OUT_DIR):
        if f.startswith("_oof_") and f.endswith(".pkl"):
            os.remove(os.path.join(OUT_DIR, f))
    return rep_df, summary


# --------------------------------------------------------------------------- 二、亚组
def _hospital_col(df):
    """可选：若队列文件含医院/中心标识列，则返回列名（P1-14 一旦提供归属即可分层）。"""
    for c in df.columns:
        lc = str(c).lower()
        if lc in ("hospital", "site", "center", "centre") or "医院" in str(c):
            return c
    return None


def load_cohort_preds():
    out = {}
    p = os.path.join(DEV_DIR, f"predicted_probabilities_L2_LR_geographical.csv")
    raw_geo = pd.read_csv(os.path.join(BASE_DIR, "Geographical external validation cohort.csv"))
    if os.path.exists(p):
        d = pd.read_csv(p).rename(columns={"y_pred_prob_calibrated": "y_pred"})
        if len(d) == len(raw_geo):
            d = d.copy()
            d["ID"] = raw_geo["ID"].to_numpy()
            for c in ("age", "gender", "hypertension"):
                d[c] = raw_geo[c].to_numpy()
            h = _hospital_col(raw_geo)
            if h:
                d["_hospital"] = raw_geo[h].to_numpy()
        out["cross-hospital validation cohort"] = d
    p2 = os.path.join(LOCK_DIR, "blinded_predictions.csv")
    raw_lock = pd.read_csv(os.path.join(BASE_DIR, "blinded cohort.csv"))
    if os.path.exists(p2):
        d = pd.read_csv(p2).rename(columns={"label": "y_true",
                                            "prob_blind_recalibrated": "y_pred"})
        keep = ["ID", "age", "gender", "hypertension"]
        h = _hospital_col(raw_lock)
        if h:
            keep.append(h)
        d = d.merge(raw_lock[keep], on="ID", how="left")
        if h:
            d = d.rename(columns={h: "_hospital"})
        out["prediction-locked cohort"] = d
    return out


def run_subgroups(n_boot):
    rows = []
    for cohort, d in load_cohort_preds().items():
        y = d["y_true"].to_numpy(float)
        p = d["y_pred"].to_numpy(float)
        strata = []
        if "gender" in d:
            # 编码：0 = male, 1 = female（与 Table 2 脚注一致）
            strata.append(("sex", np.where(d["gender"].astype(float) == 1, "female", "male"),
                           d["gender"].astype(float) == 1))
        if "hypertension" in d:
            strata.append(("hypertension",
                           np.where(d["hypertension"].astype(float) == 1, "yes", "no"),
                           d["hypertension"].astype(float) == 1))
        if "age" in d:
            age = d["age"].astype(float)
            band = np.where(age < 60, "<60", np.where(age < 75, "60-74", ">=75"))
            strata.append(("age", band, age >= 75))
        if "_hospital" in d and d["_hospital"].notna().any():
            hosp = d["_hospital"].astype(str)
            strata.append(("hospital", hosp, hosp == hosp.iloc[0]))

        for var, labels, group_bin in strata:
            for level in sorted(set(labels)):
                m = labels == level
                yy, pp = y[m], p[m]
                lo, hi = bootstrap_ci(yy, pp, n_boot, 20261001) if len(yy) > 5 else (np.nan, np.nan)
                oe = (yy.sum() / pp.sum()) if pp.sum() > 0 else np.nan
                rows.append({
                    "cohort": cohort, "variable": var, "level": level,
                    "n": int(m.sum()), "events": int(yy.sum()),
                    "AUC": _auc(yy, pp), "AUC_CI_lower": lo, "AUC_CI_upper": hi,
                    "observed_rate": float(yy.mean()) if len(yy) else np.nan,
                    "mean_predicted": float(pp.mean()) if len(pp) else np.nan,
                    "O_E_ratio": oe,
                })
            p_int, lr = interaction_p(y, p, group_bin.astype(float)) \
                if len(set(group_bin)) > 1 else (np.nan, np.nan)
            rows.append({
                "cohort": cohort, "variable": var, "level": "interaction_test",
                "n": int(len(y)), "events": int(y.sum()),
                "AUC": np.nan, "AUC_CI_lower": np.nan, "AUC_CI_upper": np.nan,
                "observed_rate": np.nan, "mean_predicted": np.nan,
                "O_E_ratio": np.nan, "interaction_LR_chi2": lr, "interaction_P": p_int,
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "subgroup_performance.csv"),
              index=False, float_format="%.6f")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    print("=" * 70)
    print("09_Baseline_and_Subgroups.py")
    print(f"  repeats={args.repeats}  bootstrap={args.boot}")
    print("=" * 70)

    base_txt = ""
    if not args.skip_baselines:
        print("\n[1/2] Baseline comparators (age+sex / +diabetes+smoking / nine variables)")
        rep_df, summary = run_baselines(args.repeats, args.boot)
        if len(summary):
            lines = ["基线对照（P1-1）：同一外层折切分与折内预处理重放，折内 5 折 CV 选 C", "=" * 60]
            for name in MODELS:
                sub = rep_df[rep_df["model"] == name]
                if len(sub):
                    lines.append(f"{name}: AUC {sub['AUC'].mean():.3f} "
                                 f"(SD {sub['AUC'].std(ddof=1):.3f}), "
                                 f"Brier {sub['Brier'].mean():.3f}")
            for _, r in summary[summary["metric"] == "delta_AUC"].iterrows():
                lines.append(f"  ΔAUC {r['comparison']}: {r['estimate']:+.4f} "
                             f"(95% CI {r['ci_lower']:+.4f} to {r['ci_upper']:+.4f})")
            base_txt = "\n".join(lines) + "\n"
            print(base_txt)

    print("\n[2/2] Subgroup performance (n / events / AUC / O:E / interaction)")
    sg = run_subgroups(args.boot)
    print(f"  rows: {len(sg)}")

    buf = [base_txt, "", "亚组表现（P1-9）", "=" * 60]
    for cohort in sg["cohort"].unique():
        buf.append(f"\n{cohort}")
        sub = sg[sg["cohort"] == cohort]
        for var in sub["variable"].unique():
            s = sub[sub["variable"] == var]
            for _, r in s[s["level"] != "interaction_test"].iterrows():
                buf.append(f"  {var}={r['level']:<10s} n={int(r['n']):>3d} "
                           f"events={int(r['events']):>3d} "
                           f"AUC={r['AUC']:.3f} ({r['AUC_CI_lower']:.3f}-{r['AUC_CI_upper']:.3f}) "
                           f"O:E={r['O_E_ratio']:.2f}")
            it = s[s["level"] == "interaction_test"]
            if len(it):
                buf.append(f"  interaction {var}: chi2={it.iloc[0]['interaction_LR_chi2']:.2f}, "
                           f"P={it.iloc[0]['interaction_P']:.3f}")
    txt = "\n".join(buf) + "\n"
    open(os.path.join(OUT_DIR, "baseline_subgroup_numbers.txt"), "w",
         encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
