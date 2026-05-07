# -*- coding: utf-8 -*-
"""基于 processed_total_data.csv 的简单中介分析（Bootstrap）。

默认仅跑「痰湿质」先验路径；若需恢复全量扫描，将 USE_PRIOR_PATHS_ONLY 设为 False。
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_PATH = r"./processed_total_data.csv"
OUT_CSV_FULL = r"./结果/mediation_bootstrap_summary.csv"
OUT_CSV_PRIOR = r"./结果/mediation_bootstrap_痰湿质先验.csv"
RNG = np.random.default_rng(42)
N_BOOT = 250

Y_COL = "高血脂症二分类标签"

# True：只跑先验路径（痰湿质为暴露）；False：穷举原 X 列表
USE_PRIOR_PATHS_ONLY = True

# 先验暴露：痰湿为主；如需与文献对照可将「平和质」一并列入做对比路径
PRIOR_X = ["痰湿质"]

# 先验路径下是否在人口学协变量之外再控制「其余八种体质」得分（削弱体质维度共线性）
PRIOR_ADJUST_OTHER_TIZHI = True

TIZHI_COLS = [
    "平和质",
    "气虚质",
    "阳虚质",
    "阴虚质",
    "痰湿质",
    "湿热质",
    "血瘀质",
    "气郁质",
    "特禀质",
]
BINARY_X = ["性别_1", "吸烟史_1", "饮酒史_1", "年龄组_2", "年龄组_3", "年龄组_4", "年龄组_5"]

# 全量扫描用暴露列表（USE_PRIOR_PATHS_ONLY=False 时生效）
FULL_SCAN_X = TIZHI_COLS + ["dominant_tizhi"] + BINARY_X

# 中介 M：代谢与行为路径（避免与结局标签循环定义的血脂异常计数）
MEDIATORS_SAFE = [
    "BMI",
    "活动量表总分（ADL总分+IADL总分）",
    "空腹血糖",
    "血尿酸",
    "ADL总分",
    "IADL总分",
]

# 扩展：血脂实验室指标（可能与「高血脂症」诊断重叠，单独标注解读）
MEDIATORS_LIPID = [
    "TC（总胆固醇）",
    "TG（甘油三酯）",
    "LDL-C（低密度脂蛋白）",
    "HDL-C（高密度脂蛋白）",
]

COV_BASE = ["年龄组_2", "年龄组_3", "年龄组_4", "年龄组_5", "性别_1", "吸烟史_1", "饮酒史_1"]


def covariates_for_prior(x_col: str) -> list[str]:
    """先验路径协变量：人口学 +（可选）除 X 外的其余体质得分。"""
    cols = [c for c in COV_BASE if c != x_col]
    if PRIOR_ADJUST_OTHER_TIZHI and x_col in TIZHI_COLS:
        cols.extend([t for t in TIZHI_COLS if t != x_col])
    return cols


def load_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    for c in df.columns:
        if df[c].dtype == bool or df[c].dtype == object:
            if df[c].dropna().isin([True, False, "True", "False"]).all():
                df[c] = df[c].map({True: 1, False: 0, "True": 1, "False": 0})
    df[Y_COL] = pd.to_numeric(df[Y_COL], errors="coerce").astype("Int64")
    df = df.dropna(subset=[Y_COL])
    df[Y_COL] = df[Y_COL].astype(int)
    return df


def covariates_for(x_col: str, *, prior: bool) -> list[str]:
    if prior:
        return covariates_for_prior(x_col)
    cols = [c for c in COV_BASE if c != x_col]
    return cols


def fit_mediation_once(
    df: pd.DataFrame,
    x_col: str,
    m_col: str,
    idx: np.ndarray,
    *,
    prior: bool,
) -> tuple[float, float, float, float] | None:
    """返回 a, b, c_prime, indirect；失败返回 None。"""
    sub = df.iloc[idx].copy()
    y = sub[Y_COL].values.astype(float)
    x = sub[x_col].values.astype(float)
    m = sub[m_col].values.astype(float)
    cov_cols = covariates_for(x_col, prior=prior)
    C = sub[cov_cols].values.astype(float)
    if C.ndim == 1:
        C = C.reshape(-1, 1)

    X_a = sm.add_constant(np.column_stack([x, C]))
    try:
        ols = sm.OLS(m, X_a).fit()
        a = float(ols.params[1])
    except Exception:
        return None

    X_y = sm.add_constant(np.column_stack([x, m, C]))
    try:
        logit = sm.Logit(y, X_y).fit(disp=False, maxiter=200)
        c_prime = float(logit.params[1])
        b = float(logit.params[2])
    except Exception:
        return None

    indirect = a * b
    return a, b, c_prime, indirect


def bootstrap_indirect(
    df: pd.DataFrame, x_col: str, m_col: str, *, prior: bool
) -> dict:
    n = len(df)
    idx0 = np.arange(n)
    point = fit_mediation_once(df, x_col, m_col, idx0, prior=prior)
    if point is None:
        return {
            "X": x_col,
            "M": m_col,
            "n": n,
            "a": np.nan,
            "b": np.nan,
            "c_prime": np.nan,
            "indirect": np.nan,
            "IE_p2.5": np.nan,
            "IE_p97.5": np.nan,
            "significant": False,
            "note": "主样本拟合失败",
        }
    a0, b0, cp0, ie0 = point
    samples = []
    for _ in range(N_BOOT):
        boot_idx = RNG.integers(0, n, size=n)
        r = fit_mediation_once(df, x_col, m_col, boot_idx, prior=prior)
        if r is not None:
            samples.append(r[3])
    if len(samples) < 100:
        return {
            "X": x_col,
            "M": m_col,
            "n": n,
            "a": a0,
            "b": b0,
            "c_prime": cp0,
            "indirect": ie0,
            "IE_p2.5": np.nan,
            "IE_p97.5": np.nan,
            "significant": False,
            "note": "Bootstrap 有效次数过少",
        }
    lo, hi = np.percentile(samples, [2.5, 97.5])
    sig = (lo > 0) or (hi < 0)
    return {
        "X": x_col,
        "M": m_col,
        "n": n,
        "a": a0,
        "b": b0,
        "c_prime": cp0,
        "indirect": ie0,
        "IE_p2.5": lo,
        "IE_p97.5": hi,
        "significant": bool(sig),
        "note": "",
    }


def total_effect_logit_coef(df: pd.DataFrame, x_col: str, *, prior: bool) -> float:
    y = df[Y_COL].values.astype(float)
    x = df[x_col].values.astype(float)
    cov_cols = covariates_for(x_col, prior=prior)
    C = df[cov_cols].values.astype(float)
    X_y = sm.add_constant(np.column_stack([x, C]))
    try:
        logit = sm.Logit(y, X_y).fit(disp=False, maxiter=200)
        return float(logit.params[1])
    except Exception:
        return np.nan


def main():
    import os

    df = load_df(DATA_PATH)
    prior = USE_PRIOR_PATHS_ONLY
    out_path = OUT_CSV_PRIOR if prior else OUT_CSV_FULL
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    x_list = PRIOR_X if prior else FULL_SCAN_X
    rows = []

    for x_col in x_list:
        if x_col not in df.columns:
            continue
        for m_col in MEDIATORS_SAFE + MEDIATORS_LIPID:
            if m_col not in df.columns:
                continue
            if x_col == m_col:
                continue
            cov_cols = covariates_for(x_col, prior=prior)
            use = df[[x_col, m_col, Y_COL] + cov_cols].dropna()
            if len(use) < 80:
                rows.append(
                    {
                        "X": x_col,
                        "M": m_col,
                        "n": len(use),
                        "a": np.nan,
                        "b": np.nan,
                        "c_prime": np.nan,
                        "indirect": np.nan,
                        "IE_p2.5": np.nan,
                        "IE_p97.5": np.nan,
                        "significant": False,
                        "note": "有效样本过少",
                        "group": "lipid_mediator"
                        if m_col in MEDIATORS_LIPID
                        else "safe_mediator",
                    }
                )
                continue
            r = bootstrap_indirect(use, x_col, m_col, prior=prior)
            r["group"] = (
                "lipid_mediator" if m_col in MEDIATORS_LIPID else "safe_mediator"
            )
            r["c_total"] = total_effect_logit_coef(use, x_col, prior=prior)
            rows.append(r)

    out = pd.DataFrame(rows)
    out = out.sort_values(
        by=["significant", "group", "indirect"],
        ascending=[False, True, False],
    )
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    mode = "痰湿质先验" if prior else "全量扫描"
    print(f"[{mode}] 已写入 {out_path}，共 {len(out)} 条 X×M 组合。")


if __name__ == "__main__":
    main()
