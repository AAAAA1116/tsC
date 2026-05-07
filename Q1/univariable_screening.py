# -*- coding: utf-8 -*-
"""
单变量筛选（另一篇默认数据：模拟数据_精致版_体质血脂.xlsx）

对每个候选指标 X 分别计算（完整病例、无协变量调整）：
  ① Spearman ρ：X 与 痰湿质得分
  ② 点二列相关 r_pb：X 与 高血脂(0/1)
  ③ 单因素 Logistic：logit P(高血脂=1) = β0 + β1·X（X 为原单位）
     - 报告 OR=exp(β1)、Wald p（statsmodels 可收敛时）
     - OR 的 95%CI：优先模型 CI；若不收敛则用 Bootstrap
  ④ AUC（单变量作为风险分数）

输出：结果/另一篇/单变量筛选_代谢与活动量.csv
      结果/另一篇/单变量筛选_说明.txt（筛选规则示例句，供正文）
      图片/另一篇/单变量筛选_OR森林图.png
      图片/另一篇/单变量筛选_关联强度条形图.png
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent
OUT_DIR = ROOT / "结果" / "另一篇"
IMG_DIR = ROOT / "图片" / "另一篇"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SHORT_LABEL = {
    "HDL-C（高密度脂蛋白）": "HDL-C",
    "LDL-C（低密度脂蛋白）": "LDL-C",
    "TG（甘油三酯）": "TG",
    "TC（总胆固醇）": "TC",
    "空腹血糖": "空腹血糖",
    "血尿酸": "血尿酸",
    "BMI": "BMI",
    "ADL总分": "ADL总分",
    "IADL总分": "IADL总分",
    "活动量表总分（ADL总分+IADL总分）": "活动量总分",
}

SIM_DEFAULT = ROOT / "模拟数据_精致版_体质血脂.xlsx"
TANSHI = "痰湿质"
Y = "高血脂症二分类标签"

CANDIDATES = [
    "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）",
    "TG（甘油三酯）",
    "TC（总胆固醇）",
    "空腹血糖",
    "血尿酸",
    "BMI",
    "ADL总分",
    "IADL总分",
    "活动量表总分（ADL总分+IADL总分）",
]

LIPID_KEYS = ("TG", "TC", "LDL", "HDL", "胆固醇", "甘油三酯", "脂蛋白")


def lipid_flag(name: str) -> str:
    return "是" if any(k in name for k in LIPID_KEYS) else "否"


def bootstrap_or_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float, float, float]:
    """返回 OR_median, CI_lo, CI_hi, p_bootstrap(H0: OR=1)"""
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) < 1e-12:
            continue
        xsb = (xb - np.mean(xb)) / (np.std(xb) + 1e-12)
        try:
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=400, random_state=0)
            lr.fit(xsb.reshape(-1, 1), yb)
            bo = float(lr.coef_.ravel()[0]) / (np.std(xb) + 1e-12)
            boots.append(np.exp(bo))
        except Exception:
            pass
    if not boots:
        return np.nan, np.nan, np.nan, np.nan
    arr = np.array(boots, dtype=float)
    b = float(np.median(arr))
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_boot = 2 * min(np.mean(arr <= 1.0), np.mean(arr >= 1.0))
    p_boot = min(float(p_boot), 1.0)
    return b, float(lo), float(hi), p_boot


def screen_one(df: pd.DataFrame) -> pd.DataFrame:
    cols = [TANSHI, Y] + [c for c in CANDIDATES if c in df.columns]
    d = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    y = d[Y].values.astype(float)
    ts = d[TANSHI].values.astype(float)
    rows = []

    for col in CANDIDATES:
        if col not in d.columns:
            continue
        x = d[col].values.astype(float)
        rho, p_rho = stats.spearmanr(x, ts, nan_policy="omit")
        r_pb, p_pb = stats.pointbiserialr(y, x)

        or_, p_wald, lo, hi, p_boot = np.nan, np.nan, np.nan, np.nan, np.nan
        X2 = sm.add_constant(x)
        try:
            fit = Logit(y, X2).fit(disp=0, maxiter=120)
            b1 = float(fit.params[1])
            or_ = float(np.exp(b1))
            p_wald = float(fit.pvalues[1])
            ci = fit.conf_int().iloc[1]
            lo, hi = float(np.exp(ci[0])), float(np.exp(ci[1]))
        except Exception:
            pass

        if (not np.isfinite(or_)) or (not np.isfinite(lo)) or (not np.isfinite(hi)):
            or_, lo, hi, p_boot = bootstrap_or_ci(x, y, 600, hash(col) % 10000)
            p_wald = np.nan
        elif not np.isfinite(p_wald):
            _, _, _, p_boot = bootstrap_or_ci(x, y, 600, hash(col) % 10000)
        else:
            *_, p_boot = bootstrap_or_ci(x, y, 400, hash(col) % 10000)

        try:
            auc = float(roc_auc_score(y, x))
            if auc < 0.5:
                auc = 1.0 - auc
        except Exception:
            auc = np.nan

        rows.append(
            {
                "指标": col,
                "n": len(d),
                "Spearmanρ_痰湿": float(rho) if np.isfinite(rho) else np.nan,
                "P_Spearman": float(p_rho) if np.isfinite(p_rho) else np.nan,
                "点二列r_高血脂": float(r_pb) if np.isfinite(r_pb) else np.nan,
                "P_点二列": float(p_pb) if np.isfinite(p_pb) else np.nan,
                "OR_每增1原单位": or_,
                "OR_95CI下限": lo,
                "OR_95CI上限": hi,
                "P_Logistic_Wald": p_wald,
                "P_OR_Bootstrap": p_boot,
                "AUC": auc,
                "血脂项与结局可能重叠": lipid_flag(col),
            }
        )

    tab = pd.DataFrame(rows)
    # 常用：先按「与高血脂」显著性，再按 |ρ| 痰湿
    tab["_key"] = tab["P_点二列"].fillna(1.0)
    tab = tab.sort_values(["_key", "P_Spearman"], ascending=[True, True]).drop(columns="_key")
    return tab


def plot_forest(tab: pd.DataFrame, out_png: pathlib.Path, title: str) -> None:
    t = tab.copy()
    t["label"] = t["指标"].map(lambda x: SHORT_LABEL.get(x, x[:10]))
    t = t.iloc[::-1]
    y = np.arange(len(t))
    orv = t["OR_每增1原单位"].values.astype(float)
    lo = t["OR_95CI下限"].values.astype(float)
    hi = t["OR_95CI上限"].values.astype(float)
    colors = np.where(t["血脂项与结局可能重叠"].values == "是", "#c44e52", "#2c7fb8")

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.45 * len(t) + 1.2)))
    ax.axvline(1.0, color="0.4", ls="--", lw=1, zorder=0)
    err = np.vstack([orv - lo, hi - orv])
    ax.errorbar(orv, y, xerr=err, fmt="none", ecolor="0.35", capsize=3, zorder=1)
    ax.scatter(orv, y, c=colors, s=70, zorder=2, edgecolors="white", linewidths=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(t["label"].tolist(), fontsize=10)
    ax.set_xlabel("OR（每增加 1 原单位）及 95%CI", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xscale("log")
    lo_x = max(0.01, float(np.nanmin(lo) * 0.85))
    hi_x = min(100.0, float(np.nanmax(hi) * 1.15))
    ax.set_xlim(lo_x, hi_x)
    from matplotlib.patches import Patch

    leg = [
        Patch(facecolor="#2c7fb8", label="非血脂项"),
        Patch(facecolor="#c44e52", label="血脂项（与结局可能重叠）"),
    ]
    ax.legend(handles=leg, loc="lower right", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_assoc_bars(tab: pd.DataFrame, out_png: pathlib.Path, title: str) -> None:
    t = tab.copy()
    t["label"] = t["指标"].map(lambda x: SHORT_LABEL.get(x, x[:10]))
    t = t.sort_values("Spearmanρ_痰湿", key=lambda s: s.abs(), ascending=True)
    x = np.arange(len(t))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, max(3.8, 0.42 * len(t) + 1.5)))
    ax.barh(x - w / 2, t["Spearmanρ_痰湿"], height=w, label="Spearman ρ（与痰湿）", color="#3182bd", alpha=0.85)
    ax.barh(x + w / 2, t["点二列r_高血脂"], height=w, label="点二列 r（与高血脂）", color="#31a354", alpha=0.85)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_yticks(x)
    ax.set_yticklabels(t["label"].tolist(), fontsize=10)
    ax.set_xlabel("相关系数", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default=str(SIM_DEFAULT))
    args = ap.parse_args()
    path = pathlib.Path(args.file)
    if not path.is_file():
        sys.exit(f"找不到: {path}")

    df = pd.read_excel(path)
    tab = screen_one(df)
    out_csv = OUT_DIR / "单变量筛选_代谢与活动量.csv"
    tab.to_csv(out_csv, index=False, encoding="utf-8-sig")

    note = f"""单变量筛选说明（可放入方法学）

数据文件：{path.name}
分析集：痰湿质、高血脂及下列指标均无缺失的完整病例，n={tab['n'].iloc[0] if len(tab) else 0}。

筛选逻辑（示例，可按期刊要求改写）：
- 第一步：考察各指标与痰湿质得分的 Spearman 相关（单调关联）。
- 第二步：考察各指标与高血脂的点二列相关及单因素 Logistic（原单位 OR）。
- 第三步：对 TG/TC/LDL/HDL 等项在解释「预警」时注明可能与结局定义存在信息重叠，宜作敏感性分析。

P_Logistic_Wald：未加权单因素 Logit 的 Wald p；若因分离未收敛则为空。
P_OR_Bootstrap：Bootstrap 双侧检验（H0: OR=1）；表中为 0 表示 bootstrap 样本均远离 1，可报告为 p<0.001。

输出表：{out_csv.name}
输出图：图片/另一篇/单变量筛选_OR森林图.png；图片/另一篇/单变量筛选_关联强度条形图.png
"""
    (OUT_DIR / "单变量筛选_说明.txt").write_text(note, encoding="utf-8")

    pforest = IMG_DIR / "单变量筛选_OR森林图.png"
    pbar = IMG_DIR / "单变量筛选_关联强度条形图.png"
    plot_forest(tab, pforest, f"单因素 Logistic：各指标与高血脂（{path.name}）")
    plot_assoc_bars(tab, pbar, f"单变量关联：痰湿得分 / 高血脂（{path.name}）")

    print(note)
    print(tab.to_string(index=False))
    print("图已保存:", pforest)
    print("图已保存:", pbar)


if __name__ == "__main__":
    main()
