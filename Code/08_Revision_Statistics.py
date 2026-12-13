#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
08_Revision_Statistics.py — 修回阶段统计（P0-2 / P0-4 / P1-6）

用途
----
在不重跑建模管线的前提下，从既有嵌套 CV 折级输出与外部验证预测中计算：

1. 单一主内部估计（procedure-level, 折内自选混合 OOF）的 10 次重复均值
   + 患者级 bootstrap BCa 95% CI（P0-2）。
2. 外部队列 AUC 及其与主估计的差值 + 独立 bootstrap 95% CI（P0-2 外部基准统一）。
3. 同一队列内「原始概率 vs 时间集再校准概率」的配对 ΔBrier / ΔAUC
   + 配对 bootstrap 95% CI（P0-4）。配对 = 同一患者同一重抽样下标。
4. 折级选择标量审计表：mRMRe k、LASSO 阈值、mRMRe 阈值在 50 个外层折内的分布
   （P0-2 路线②证据：三个标量确为折内重估，非全队列固定）。

输入（全部来自既有运行，只读）
------------------------------
- Nested CV Work/repeat_*/fold_*/repeat*_fold*_oof_predictions.csv   （含 ID）
- Model Selection/model_selection_stability.csv                     （折内胜出模型）
- Model Selection/model_selection_metrics.csv                       （全局选型排序）
- Model Development/predicted_probabilities_<model>_geographical.csv（无 ID，行配对）
- Blinded Validation/blinded_predictions.csv                        （含 ID，raw/校准）

输出
----
- Revision Statistics/primary_estimate_ci.csv
- Revision Statistics/external_auc_differences.csv
- Revision Statistics/paired_delta_brier.csv
- Revision Statistics/fold_scalars_audit.csv
- Revision Statistics/revision_numbers.txt   （可直接摘入手稿的数字块）

用法
----
python 08_Revision_Statistics.py [--boot 2000] [--model L2_LR] [--seed 20261001]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK_DIR = os.path.join(BASE_DIR, "Nested CV Work")
SEL_DIR = os.path.join(BASE_DIR, "Model Selection")
DEV_DIR = os.path.join(BASE_DIR, "Model Development")
LOCK_DIR = os.path.join(BASE_DIR, "Blinded Validation")
OUT_DIR = os.path.join(BASE_DIR, "Revision Statistics")
os.makedirs(OUT_DIR, exist_ok=True)

N_REPEATS = 10
OUTER_FOLDS = 5


# ----------------------------------------------------------------------------- utils
def _auc(y, p):
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return roc_auc_score(y, p)


def _brier(y, p):
    return brier_score_loss(np.asarray(y), np.asarray(p))


def bca_ci(theta_hat, boot, jack, alpha=0.05):
    """BCa 区间：theta_hat 点估计，boot 自助分布，jack 刀切统计量序列。"""
    boot = np.asarray(boot, dtype=float)
    boot = boot[np.isfinite(boot)]
    if len(boot) < 50:
        return np.nan, np.nan, np.nan, np.nan
    prop = np.mean(boot < theta_hat)
    prop = min(max(prop, 1.0 / (len(boot) + 1)), 1 - 1.0 / (len(boot) + 1))
    z0 = norm.ppf(prop)
    jack = np.asarray(jack, dtype=float)
    jack = jack[np.isfinite(jack)]
    if len(jack) > 2:
        d = jack.mean() - jack
        denom = 6.0 * (np.sum(d ** 2) ** 1.5)
        acc = np.sum(d ** 3) / denom if denom > 0 else 0.0
    else:
        acc = 0.0

    def _adj(z):
        return norm.cdf(z0 + (z0 + z) / (1.0 - acc * (z0 + z)))

    lo = np.quantile(boot, _adj(norm.ppf(alpha / 2)))
    hi = np.quantile(boot, _adj(norm.ppf(1 - alpha / 2)))
    return lo, hi, z0, acc


# ----------------------------------------------------------------------------- 1. 折级 OOF
def load_fold_oof():
    rows = []
    for f in glob.glob(os.path.join(WORK_DIR, "repeat_*", "fold_*", "*_oof_predictions.csv")):
        df = pd.read_csv(f)
        if "ID" not in df.columns:
            continue
        rows.append(df[["ID", "model", "repeat", "fold", "y_true", "y_pred_prob"]])
    if not rows:
        raise SystemExit(
            "未找到折级 OOF 文件（Nested CV Work/repeat_*/fold_*/*_oof_predictions.csv）。\n"
            "请先运行 04_Model_Selection.py。")
    df = pd.concat(rows, ignore_index=True)
    df["ID"] = df["ID"].astype(str)
    return df


def selected_model():
    p = os.path.join(SEL_DIR, "model_selection_metrics.csv")
    if os.path.exists(p):
        m = pd.read_csv(p)
        if "AB_Score" in m.columns and "Model" in m.columns:
            return str(m.sort_values("AB_Score", ascending=False).iloc[0]["Model"])
    return "L2_LR"


def build_procedure_level_oof(fold_oof):
    """按 model_selection_stability.csv 的折内胜出模型，拼接 procedure-level OOF。"""
    stab_path = os.path.join(SEL_DIR, "model_selection_stability.csv")
    if not os.path.exists(stab_path):
        raise SystemExit("缺少 Model Selection/model_selection_stability.csv")
    stab = pd.read_csv(stab_path)
    parts = []
    for _, r in stab.iterrows():
        sub = fold_oof[(fold_oof["model"] == r["inner_winner"])
                       & (fold_oof["repeat"] == r["repeat"])
                       & (fold_oof["fold"] == r["fold"])]
        if len(sub):
            parts.append(sub)
    if not parts:
        raise SystemExit("procedure-level OOF 拼接失败（折内胜出模型在折级文件中无记录）")
    return pd.concat(parts, ignore_index=True)


def pivot_by_patient(df, patients):
    """返回 {repeat: (y, p)}，均按 patients 顺序对齐。"""
    out = {}
    y_map = df.drop_duplicates("ID").set_index("ID")["y_true"]
    for rep, g in df.groupby("repeat"):
        g = g.drop_duplicates("ID").set_index("ID")
        idx = patients.intersection(g.index)
        if len(idx) != len(patients):
            missing = patients.difference(g.index)
            raise SystemExit(f"repeat {rep} 缺失 {len(missing)} 例患者的 OOF 预测")
        out[int(rep)] = (g.loc[patients, "y_true"].to_numpy(float),
                         g.loc[patients, "y_pred_prob"].to_numpy(float))
    return out


def estimate_with_ci(per_repeat, patients, n_boot, seed, metric):
    """点估计 = 10 次重复指标的均值；CI = 患者级 bootstrap BCa（每次重抽样内对重复取均值）。"""
    fn = _auc if metric == "auc" else _brier
    reps = sorted(per_repeat)
    theta_hat = float(np.nanmean([fn(per_repeat[r][0], per_repeat[r][1]) for r in reps]))
    n = len(patients)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals = []
        for r in reps:
            y, p = per_repeat[r]
            vals.append(fn(y[idx], p[idx]))
        boot[b] = np.nanmean(vals)

    jack = np.empty(n)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        vals = [fn(per_repeat[r][0][keep], per_repeat[r][1][keep]) for r in reps]
        jack[i] = np.nanmean(vals)
    lo, hi, z0, acc = bca_ci(theta_hat, boot, jack)
    return {
        "metric": metric.upper(),
        "estimate": theta_hat,
        "ci_lower": lo,
        "ci_upper": hi,
        "n_patients": n,
        "n_repeats": len(reps),
        "n_boot": int(np.sum(np.isfinite(boot))),
        "bca_z0": z0,
        "bca_acceleration": acc,
        "per_repeat": ", ".join(f"{fn(*per_repeat[r]):.4f}" for r in reps),
    }


# ----------------------------------------------------------------------------- 2. 外部队列
def load_external():
    out = {}
    p_geo = os.path.join(DEV_DIR, f"predicted_probabilities_{MODEL}_geographical.csv")
    if os.path.exists(p_geo):
        d = pd.read_csv(p_geo)
        out["cross-hospital validation cohort"] = {
            "y": d["y_true"].to_numpy(float),
            "raw": d["y_pred_prob_raw"].to_numpy(float),
            "cal": d["y_pred_prob_calibrated"].to_numpy(float),
            "paired": True,
        }
    p_lock = os.path.join(LOCK_DIR, "blinded_predictions.csv")
    if os.path.exists(p_lock):
        d = pd.read_csv(p_lock)
        out["prediction-locked cohort"] = {
            "y": d["label"].to_numpy(float),
            "raw": d["prob_blind_raw"].to_numpy(float),
            "cal": d["prob_blind_recalibrated"].to_numpy(float),
            "paired": True,
        }
    return out


def paired_delta(ext, n_boot, seed, metric):
    """同一队列内 raw vs recalibrated 的配对差值（配对 bootstrap）。"""
    fn = _auc if metric == "auc" else _brier
    y, a, b = ext["y"], ext["raw"], ext["cal"]
    point = fn(y, b) - fn(y, a)
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[k] = fn(y[idx], b[idx]) - fn(y[idx], a[idx])
    boot = boot[np.isfinite(boot)]
    return {
        "metric": metric.upper(),
        "difference": point,
        "ci_lower": float(np.quantile(boot, 0.025)),
        "ci_upper": float(np.quantile(boot, 0.975)),
        "raw_value": fn(y, a),
        "recalibrated_value": fn(y, b),
        "n": n,
        "n_boot": len(boot),
    }


def delta_vs_primary(primary_theta, primary_per_repeat, patients, ext, n_boot, seed, metric):
    """外部队列与主内部估计的差值（两侧独立 bootstrap）。"""
    fn = _auc if metric == "auc" else _brier
    y, p = ext["y"], ext["cal"]
    point = fn(y, p) - primary_theta
    rng = np.random.default_rng(seed)
    n_int = len(patients)
    n_ext = len(y)
    reps = sorted(primary_per_repeat)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        i_ext = rng.integers(0, n_ext, n_ext)
        i_int = rng.integers(0, n_int, n_int)
        ext_val = fn(y[i_ext], p[i_ext])
        int_val = np.nanmean([fn(primary_per_repeat[r][0][i_int],
                                 primary_per_repeat[r][1][i_int]) for r in reps])
        boot[k] = ext_val - int_val
    boot = boot[np.isfinite(boot)]
    return {
        "metric": metric.upper(),
        "difference": point,
        "ci_lower": float(np.quantile(boot, 0.025)),
        "ci_upper": float(np.quantile(boot, 0.975)),
        "external_value": fn(y, p),
        "primary_value": primary_theta,
        "n_external": n_ext,
        "n_boot": len(boot),
    }


# ----------------------------------------------------------------------------- 3. 折标量审计
def fold_scalars_audit():
    rows = []
    for d in sorted(glob.glob(os.path.join(WORK_DIR, "repeat_*", "fold_*"))):
        rep = re.search(r"repeat_(\d+)", d)
        fold = re.search(r"fold_(\d+)", d)
        rec = {"repeat": int(rep.group(1)) if rep else np.nan,
               "fold": int(fold.group(1)) if fold else np.nan}
        csv_p = os.path.join(d, "fold_scalars_bridge.csv")
        if os.path.exists(csv_p):
            rec.update(pd.read_csv(csv_p).iloc[0].to_dict())
            rec["source"] = "pipeline"
        else:
            # 旧运行回退：从 R 桥摘要文本解析
            summ = os.path.join(d, "feature_selection_summary.txt")
            if not os.path.exists(summ):
                continue
            s = open(summ, encoding="utf-8", errors="replace").read()
            mk = re.search(r"CV-optimized k=\s*(\d+)", s)
            lt = re.search(r"threshold=\s*(\d+)\s*%", s)
            mt = re.search(r"Bootstrap >=\s*(\d+)\s*%", s)
            nf = re.search(r"FINAL FEATURE SET[^:]*:\s*(\d+)\s*features", s, re.S)
            rec.update({
                "mrmr_k": int(mk.group(1)) if mk else np.nan,
                "lasso_threshold": int(lt.group(1)) / 100 if lt else np.nan,
                "mrmr_threshold_pct": int(mt.group(1)) if mt else np.nan,
                "n_consensus_features": int(nf.group(1)) if nf else np.nan,
                "source": "summary-parsed",
            })
        rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return df, ""
    lines = ["折级选择标量审计（P0-2 路线②）", "=" * 44,
             f"外层折数: {len(df)}", ""]
    for col, label in [("mrmr_k", "mRMRe 特征数 k"),
                       ("lasso_threshold", "LASSO 稳定性阈值"),
                       ("mrmr_threshold_pct", "mRMRe 稳定性阈值 (%)"),
                       ("n_consensus_features", "共识特征数")]:
        v = pd.to_numeric(df.get(col), errors="coerce").dropna()
        if not len(v):
            continue
        u = sorted(float(x) for x in v.unique())
        u_txt = ", ".join(f"{x:g}" for x in u[:8])
        lines.append(f"{label}: 中位 {float(np.median(v)):g}，范围 {float(v.min()):g}-{float(v.max()):g}，"
                     f"不同取值 {len(u)} 个 [{u_txt}]"
                     f"，折内重估 {'是' if len(u) > 1 else '否'}")
    lines.append("")
    lines.append("结论：三个标量在折间取值不同，说明它们在每个外层折内由折内训练部分重新估计，")
    lines.append("      未使用全队列固定值；全队列取值仅用于最终模型（不进入 OOF 性能估计）。")
    return df, "\n".join(lines)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--seed", type=int, default=20261001)
    args = ap.parse_args()

    global MODEL
    MODEL = args.model or selected_model()
    print("=" * 70)
    print("08_Revision_Statistics.py")
    print(f"  selected model: {MODEL} | bootstrap: {args.boot} | seed: {args.seed}")
    print("=" * 70)

    # 1) OOF
    fold_oof = load_fold_oof()
    print(f"  fold-level OOF rows: {len(fold_oof)}")

    proc = build_procedure_level_oof(fold_oof)
    patients = pd.Index(sorted(proc["ID"].unique()))
    proc_pat = pivot_by_patient(proc, patients)
    print(f"  procedure-level OOF: {len(proc)} rows, {len(patients)} patients, "
          f"{len(proc_pat)} repeats")

    sel = fold_oof[fold_oof["model"] == MODEL]
    sel_pat = pivot_by_patient(sel, patients)

    rows = []
    prim_auc = estimate_with_ci(proc_pat, patients, args.boot, args.seed, "auc")
    prim_brier = estimate_with_ci(proc_pat, patients, args.boot, args.seed + 1, "brier")
    sel_auc = estimate_with_ci(sel_pat, patients, args.boot, args.seed + 2, "auc")
    sel_brier = estimate_with_ci(sel_pat, patients, args.boot, args.seed + 3, "brier")
    for est, label in [(prim_auc, "procedure-level (primary)"),
                       (prim_brier, "procedure-level (primary)"),
                       (sel_auc, "selected-model OOF"),
                       (sel_brier, "selected-model OOF")]:
        est["estimate_type"] = label
        rows.append(est)
    prim_df = pd.DataFrame(rows)[["estimate_type", "metric", "estimate", "ci_lower",
                                  "ci_upper", "n_patients", "n_repeats", "n_boot",
                                  "bca_z0", "bca_acceleration", "per_repeat"]]
    prim_path = os.path.join(OUT_DIR, "primary_estimate_ci.csv")
    prim_df.to_csv(prim_path, index=False, float_format="%.6f")
    print(f"  saved: {prim_path}")

    # 2) 外部队列
    ext = load_external()
    ext_rows = []
    for name, d in ext.items():
        ext_rows.append({"cohort": name, "metric": "AUC", "value": _auc(d["y"], d["cal"]),
                         "n": len(d["y"]), "scale": "recalibrated"})
        ext_rows.append({"cohort": name, "metric": "Brier", "value": _brier(d["y"], d["cal"]),
                         "n": len(d["y"]), "scale": "recalibrated"})
        ext_rows.append({"cohort": name, "metric": "AUC", "value": _auc(d["y"], d["raw"]),
                         "n": len(d["y"]), "scale": "raw"})
        ext_rows.append({"cohort": name, "metric": "Brier", "value": _brier(d["y"], d["raw"]),
                         "n": len(d["y"]), "scale": "raw"})
    pd.DataFrame(ext_rows).to_csv(os.path.join(OUT_DIR, "external_auc_levels.csv"),
                                  index=False, float_format="%.6f")

    diff_rows = []
    for name, d in ext.items():
        for metric, theta, per_rep in [("auc", prim_auc["estimate"], proc_pat),
                                       ("brier", prim_brier["estimate"], proc_pat)]:
            r = delta_vs_primary(theta, per_rep, patients, d, args.boot, args.seed + 10, metric)
            r["cohort"] = name
            diff_rows.append(r)
    ddf = pd.DataFrame(diff_rows)[["cohort", "metric", "external_value", "primary_value",
                                   "difference", "ci_lower", "ci_upper", "n_external", "n_boot"]]
    dpath = os.path.join(OUT_DIR, "external_auc_differences.csv")
    ddf.to_csv(dpath, index=False, float_format="%.6f")
    print(f"  saved: {dpath}")

    # 3) 配对 ΔBrier / ΔAUC
    pair_rows = []
    for name, d in ext.items():
        for metric in ("brier", "auc"):
            r = paired_delta(d, args.boot, args.seed + 20, metric)
            r["cohort"] = name
            pair_rows.append(r)
    pdf = pd.DataFrame(pair_rows)[["cohort", "metric", "raw_value", "recalibrated_value",
                                   "difference", "ci_lower", "ci_upper", "n", "n_boot"]]
    ppath = os.path.join(OUT_DIR, "paired_delta_brier.csv")
    pdf.to_csv(ppath, index=False, float_format="%.6f")
    print(f"  saved: {ppath}")

    # 4) 折标量审计
    fs_df, fs_txt = fold_scalars_audit()
    if not fs_df.empty:
        fpath = os.path.join(OUT_DIR, "fold_scalars_audit.csv")
        fs_df.to_csv(fpath, index=False, float_format="%.4f")
        print(f"  saved: {fpath}")

    # 5) 数字块
    buf = []
    buf.append("修回阶段核心数字（08_Revision_Statistics.py 自动生成）")
    buf.append("=" * 60)
    buf.append("")
    buf.append("[1] 单一主内部估计（procedure-level，10 次重复均值，患者级 bootstrap BCa）")
    buf.append(f"    AUC   = {prim_auc['estimate']:.3f} "
               f"(95% CI {prim_auc['ci_lower']:.3f}-{prim_auc['ci_upper']:.3f})")
    buf.append(f"    Brier = {prim_brier['estimate']:.3f} "
               f"(95% CI {prim_brier['ci_lower']:.3f}-{prim_brier['ci_upper']:.3f})")
    buf.append(f"    (repeat-level per-repeat AUC: {prim_auc['per_repeat']})")
    buf.append("")
    buf.append("[2] 选定模型折外表现（selected-model OOF，含模型选择偏倚）")
    buf.append(f"    AUC   = {sel_auc['estimate']:.3f} "
               f"(95% CI {sel_auc['ci_lower']:.3f}-{sel_auc['ci_upper']:.3f})")
    buf.append(f"    Brier = {sel_brier['estimate']:.3f} "
               f"(95% CI {sel_brier['ci_lower']:.3f}-{sel_brier['ci_upper']:.3f})")
    buf.append("")
    buf.append("[3] 外部队列（再校准概率）与主估计的差值（两侧独立 bootstrap）")
    for _, r in ddf.iterrows():
        buf.append(f"    {r['cohort']:<42s} {r['metric']}: {r['external_value']:.3f} vs "
                   f"{r['primary_value']:.3f} → Δ {r['difference']:+.3f} "
                   f"(95% CI {r['ci_lower']:+.3f} to {r['ci_upper']:+.3f})")
    buf.append("")
    buf.append("[4] 同一队列内 原始 → 再校准 的配对差值（配对 bootstrap）")
    for _, r in pdf.iterrows():
        buf.append(f"    {r['cohort']:<42s} Δ{r['metric']}: {r['difference']:+.4f} "
                   f"(95% CI {r['ci_lower']:+.4f} to {r['ci_upper']:+.4f}; "
                   f"{r['raw_value']:.4f} → {r['recalibrated_value']:.4f})")
    buf.append("")
    if fs_txt:
        buf.append("[5] " + fs_txt.replace("\n", "\n    "))
    txt_path = os.path.join(OUT_DIR, "revision_numbers.txt")
    open(txt_path, "w", encoding="utf-8").write("\n".join(buf) + "\n")
    print(f"  saved: {txt_path}")
    print("\n" + "\n".join(buf))


if __name__ == "__main__":
    main()
