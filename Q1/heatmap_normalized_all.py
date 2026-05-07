# -*- coding: utf-8 -*-
"""
九种体质 + 行动能力（仅总分）+ 血脂/代谢/结局/人口学等：Z-score 后 Pearson 相关热力图。

已排除：样本ID、体质标签、ADL/IADL 各分项条目。
坐标使用简短中文标签。
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = pathlib.Path(__file__).resolve().parent
IMG = ROOT / "图片"
IMG.mkdir(parents=True, exist_ok=True)
(IMG / "不用的").mkdir(parents=True, exist_ok=True)

# 期望列顺序（按表中实际列名；缺失则跳过）
COL_ORDER = [
    "平和质",
    "气虚质",
    "阳虚质",
    "阴虚质",
    "痰湿质",
    "湿热质",
    "血瘀质",
    "气郁质",
    "特禀质",
    "ADL总分",
    "IADL总分",
    "活动量表总分（ADL总分+IADL总分）",
    "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）",
    "TG（甘油三酯）",
    "TC（总胆固醇）",
    "空腹血糖",
    "血尿酸",
    "BMI",
    "高血脂症二分类标签",
    "血脂异常分型标签（确诊病例）",
    "年龄组",
    "性别",
    "吸烟史",
    "饮酒史",
]

# 原始列名 -> 热力图短标签
SHORT_LABEL = {
    "平和质": "平和",
    "气虚质": "气虚",
    "阳虚质": "阳虚",
    "阴虚质": "阴虚",
    "痰湿质": "痰湿",
    "湿热质": "湿热",
    "血瘀质": "血瘀",
    "气郁质": "气郁",
    "特禀质": "特禀",
    "ADL总分": "ADL总分",
    "IADL总分": "IADL总分",
    "活动量表总分（ADL总分+IADL总分）": "活动量总分",
    "HDL-C（高密度脂蛋白）": "HDL-C",
    "LDL-C（低密度脂蛋白）": "LDL-C",
    "TG（甘油三酯）": "TG",
    "TC（总胆固醇）": "TC",
    "空腹血糖": "空腹血糖",
    "血尿酸": "血尿酸",
    "BMI": "BMI",
    "高血脂症二分类标签": "高血脂",
    "血脂异常分型标签（确诊病例）": "血脂分型",
    "年龄组": "年龄组",
    "性别": "性别",
    "吸烟史": "吸烟",
    "饮酒史": "饮酒",
}


def main() -> None:
    xlsx = [f for f in ROOT.glob("*.xlsx") if not f.name.startswith("~$")]
    if not xlsx:
        raise SystemExit("未找到 xlsx")
    path = max(xlsx, key=lambda f: f.stat().st_mtime)
    df = pd.read_excel(path)

    use_cols = [c for c in COL_ORDER if c in df.columns]
    if len(use_cols) < 2:
        raise SystemExit("所需列在表中不足，请检查列名是否与 Excel 一致")

    num = df[use_cols].apply(pd.to_numeric, errors="coerce")

    mu = num.mean()
    sd = num.std(ddof=0).replace(0, np.nan)
    scaled = (num - mu) / sd
    scaled = scaled.dropna(axis=1, how="all")

    corr = scaled.corr(method="pearson")
    short = [SHORT_LABEL.get(c, c) for c in corr.columns]
    corr = corr.rename(index=dict(zip(corr.index, short)), columns=dict(zip(corr.columns, short)))

    n = corr.shape[0]
    fig_w = min(16, 6 + n * 0.32)
    fig_h = min(14, 5 + n * 0.32)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.25,
        linecolor="0.92",
        cbar_kws={"shrink": 0.55, "label": "r"},
        ax=ax,
    )
    ax.set_title(
        "九种体质与主要指标（Z-score 后 Pearson 相关，下三角）",
        fontsize=13,
        pad=12,
    )
    plt.xticks(rotation=55, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    out = IMG / "热力图_体质与主要指标_Zscore相关.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("已保存:", out)
    print("使用列数:", len(use_cols))


if __name__ == "__main__":
    main()
