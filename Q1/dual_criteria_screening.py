# -*- coding: utf-8 -*-
"""双重标准筛选：既与「痰湿质」得分相关，又对「高血脂」二分类有统计关联。

默认（主表）：痰湿端仅调整人口学（年龄组、性别、烟酒），避免与其余七种体质强共线把信号「吃掉」。
稳健性附表：痰湿端另加其余八种体质得分（不含因变量痰湿本身）。

血脂端：Logit 高血脂 ~ 指标(每+1SD) + 人口学（可选 + 其余体质，见 ADJUST_OTHER_TIZHI_LOGIT）。

候选池分「非血脂项」与「含血脂项」（lipid_overlap=1 者与高血脂诊断高度同源，慎作独立预警）。
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_PATH = Path(__file__).resolve().parent / "processed_total_data.csv"
OUT_DIR = Path(__file__).resolve().parent / "结果"

OUT_SAFE_MAIN = OUT_DIR / "dual_criteria_非血脂项_主模型.csv"
OUT_FULL_MAIN = OUT_DIR / "dual_criteria_含血脂项_主模型.csv"
OUT_SAFE_ROB = OUT_DIR / "dual_criteria_非血脂项_稳健性_痰湿另控体质.csv"
OUT_FULL_ROB = OUT_DIR / "dual_criteria_含血脂项_稳健性_痰湿另控体质.csv"
OUT_NOTE = OUT_DIR / "dual_criteria_说明.txt"

Y_COL = "高血脂症二分类标签"
T_COL = "痰湿质"

COV = ["年龄组_2", "年龄组_3", "年龄组_4", "年龄组_5", "性别_1", "吸烟史_1", "饮酒史_1"]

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

ACTIVITY = ["ADL总分", "IADL总分", "活动量表总分（ADL总分+IADL总分）"]
METAB_NON_LIPID = ["空腹血糖", "血尿酸", "BMI"]
LIPID_LABS = [
    "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）",
    "TG（甘油三酯）",
    "TC（总胆固醇）",
]

ADJUST_OTHER_TIZHI_LOGIT = False


def load_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    for c in df.columns:
        if df[c].dtype == bool or df[c].dtype == object:
            if df[c].dropna().isin([True, False, "True", "False"]).all():
                df[c] = df[c].map({True: 1, False: 0, "True": 1, "False": 0})
    df[Y_COL] = pd.to_numeric(df[Y_COL], errors="coerce").astype("Int64")
    df = df.dropna(subset=[Y_COL, T_COL])
    df[Y_COL] = df[Y_COL].astype(int)
    return df


def zscore(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce").astype(float)
    mu, sd = float(v.mean()), float(v.std(ddof=0))
    if sd == 0:
        return v * 0.0
    return (v - mu) / sd


def fit_dual(
    df: pd.DataFrame,
    feat: str,
    *,
    lipid_overlap: int,
    ols_adjust_other_tizhi: bool,
) -> dict:
    other_tizhi = [c for c in TIZHI_COLS if c != T_COL]
    z = zscore(df[feat])
    base = pd.concat([z.rename("_z"), df[[T_COL, Y_COL] + COV + other_tizhi]], axis=1).dropna()

    y_t = base[T_COL].astype(np.float64).values
    y_y = base[Y_COL].astype(int).values
    X_z = base["_z"].astype(np.float64).values

    if ols_adjust_other_tizhi:
        C_ols = base[COV + other_tizhi].astype(np.float64).values
    else:
        C_ols = base[COV].astype(np.float64).values
    X_ols = sm.add_constant(np.column_stack([X_z, C_ols]))

    ols = sm.OLS(y_t, X_ols).fit(cov_type="HC3")
    beta_t = float(np.asarray(ols.params).ravel()[1])
    p_t = float(np.asarray(ols.pvalues).ravel()[1])

    if ADJUST_OTHER_TIZHI_LOGIT:
        C_y = base[COV + other_tizhi].astype(np.float64).values
    else:
        C_y = base[COV].astype(np.float64).values
    X_log = sm.add_constant(np.column_stack([X_z, C_y]))
    logit = sm.Logit(y_y, X_log).fit(disp=False, maxiter=200, cov_type="HC3")
    beta_y = float(np.asarray(logit.params).ravel()[1])
    p_y = float(np.asarray(logit.pvalues).ravel()[1])
    or_sd = float(np.exp(beta_y))
    ci = np.asarray(logit.conf_int())
    ci_low, ci_high = float(np.exp(ci[1, 0])), float(np.exp(ci[1, 1]))

    eps = 1e-300
    geom = float(np.sqrt(-np.log10(max(p_t, eps)) * -np.log10(max(p_y, eps))))
    both_sig = (p_t < 0.05) and (p_y < 0.05)

    return {
        "候选指标": feat,
        "lipid_overlap": lipid_overlap,
        "n": int(len(base)),
        "beta_痰湿_per1SD": beta_t,
        "p_痰湿": p_t,
        "OR_高血脂_per1SD": or_sd,
        "OR_95CI下限": ci_low,
        "OR_95CI上限": ci_high,
        "p_高血脂": p_y,
        "双重p小于0.05": both_sig,
        "综合分_sqrt_neglog10p积": geom,
    }


def run_pool(
    df: pd.DataFrame,
    names: list[str],
    lipid_labels: set[str],
    *,
    ols_adjust_other_tizhi: bool,
) -> pd.DataFrame:
    rows = []
    for name in names:
        flag = 1 if name in lipid_labels else 0
        if name not in df.columns:
            continue
        try:
            rows.append(
                fit_dual(
                    df,
                    name,
                    lipid_overlap=flag,
                    ols_adjust_other_tizhi=ols_adjust_other_tizhi,
                )
            )
        except Exception:
            rows.append(
                {
                    "候选指标": name,
                    "lipid_overlap": flag,
                    "n": 0,
                    "beta_痰湿_per1SD": np.nan,
                    "p_痰湿": np.nan,
                    "OR_高血脂_per1SD": np.nan,
                    "OR_95CI下限": np.nan,
                    "OR_95CI上限": np.nan,
                    "p_高血脂": np.nan,
                    "双重p小于0.05": False,
                    "综合分_sqrt_neglog10p积": np.nan,
                }
            )
    out = pd.DataFrame(rows)
    out = out.sort_values("综合分_sqrt_neglog10p积", ascending=False, na_position="last")
    return out


def _write_note(
    key_main_safe: pd.DataFrame,
    key_main_full: pd.DataFrame,
    key_rob_safe: pd.DataFrame,
    key_rob_full: pd.DataFrame,
) -> None:
    lines = [
        "双重筛选说明（processed_total_data.csv，n≈1000）",
        "",
        "【主模型】痰湿端：痰湿质 ~ 指标(每+1SD) + 人口学。",
        "【主模型】血脂端：高血脂 ~ 指标(每+1SD) + 人口学"
        + (" + 其余七种体质得分" if ADJUST_OTHER_TIZHI_LOGIT else "")
        + "。",
        "",
        "【稳健性】痰湿端改为另控「其余七种体质」得分，检验活动量/代谢指标是否在体质维度上仍独立指向痰湿。",
        "（该设定下常见现象：与痰湿的独立关联变弱，属共线预期，不等同于指标无效。）",
        "",
        "OR 与置信区间为「每升高 1 个标准差」的边际效应（已 exp，不再是 logit 系数尺度）。",
        "lipid_overlap=1：血脂四项与「高血脂」临床定义同源性强，适合机制/关联叙述；独立预警请优先看非血脂项文件。",
        "",
        "主模型 · 非血脂项 · 双重 p<0.05: "
        + ("无" if len(key_main_safe) == 0 else "，".join(key_main_safe["候选指标"].astype(str))),
        "主模型 · 含血脂池 · 双重 p<0.05: "
        + ("无" if len(key_main_full) == 0 else "，".join(key_main_full["候选指标"].astype(str))),
        "",
        "稳健性 · 非血脂项 · 双重 p<0.05: "
        + ("无" if len(key_rob_safe) == 0 else "，".join(key_rob_safe["候选指标"].astype(str))),
        "稳健性 · 含血脂池 · 双重 p<0.05: "
        + ("无" if len(key_rob_full) == 0 else "，".join(key_rob_full["候选指标"].astype(str))),
    ]
    OUT_NOTE.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_df(DATA_PATH)

    lipid_set = set(LIPID_LABS)
    safe_feats = ACTIVITY + METAB_NON_LIPID
    full_feats = safe_feats + LIPID_LABS

    safe_main = run_pool(df, safe_feats, set(), ols_adjust_other_tizhi=False)
    full_main = run_pool(df, full_feats, lipid_set, ols_adjust_other_tizhi=False)
    safe_rob = run_pool(df, safe_feats, set(), ols_adjust_other_tizhi=True)
    full_rob = run_pool(df, full_feats, lipid_set, ols_adjust_other_tizhi=True)

    safe_main.to_csv(OUT_SAFE_MAIN, index=False, encoding="utf-8-sig")
    full_main.to_csv(OUT_FULL_MAIN, index=False, encoding="utf-8-sig")
    safe_rob.to_csv(OUT_SAFE_ROB, index=False, encoding="utf-8-sig")
    full_rob.to_csv(OUT_FULL_ROB, index=False, encoding="utf-8-sig")

    _write_note(
        safe_main[safe_main["双重p小于0.05"]],
        full_main[full_main["双重p小于0.05"]],
        safe_rob[safe_rob["双重p小于0.05"]],
        full_rob[full_rob["双重p小于0.05"]],
    )

    print("已写入:", OUT_SAFE_MAIN)
    print("已写入:", OUT_FULL_MAIN)
    print("已写入:", OUT_SAFE_ROB)
    print("已写入:", OUT_FULL_ROB)
    print("已写入:", OUT_NOTE)


if __name__ == "__main__":
    main()
