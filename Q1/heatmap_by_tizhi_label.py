# -*- coding: utf-8 -*-
"""
按「体质标签」1～9 分层：各层内 九种体质得分 + 主要指标 的 Z-score Pearson 相关热力图（下三角）。

体质标签常见编码（与九维得分并列用于主型分类）：1平和 2气虚 3阳虚 4阴虚 5痰湿 6湿热 7血瘀 8气郁 9特禀
标签=5（痰湿主型）单独输出「着重」大图，便于正文分类讨论。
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
SUB = IMG / "按体质标签分层热力图"
IMG.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)
(IMG / "不用的").mkdir(parents=True, exist_ok=True)

TAG = "体质标签"

LABEL_NAME = {
    1: "平和质主型",
    2: "气虚质主型",
    3: "阳虚质主型",
    4: "阴虚质主型",
    5: "痰湿质主型",
    6: "湿热质主型",
    7: "血瘀质主型",
    8: "气郁质主型",
    9: "特禀质主型",
}

NINE = [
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
NINE_SHORT = ["平和", "气虚", "阳虚", "阴虚", "痰湿", "湿热", "血瘀", "气郁", "特禀"]

OTHER_COLS = [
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

SHORT = {
    **dict(zip(NINE, NINE_SHORT)),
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

HIGHLIGHT_TAG = 5


def _xlsx() -> pathlib.Path:
    fs = [f for f in ROOT.glob("*.xlsx") if not f.name.startswith("~$")]
    return max(fs, key=lambda f: f.stat().st_mtime)


def plot_one(
    corr: pd.DataFrame,
    out_path: pathlib.Path,
    title: str,
    *,
    fig_scale: float = 1.0,
    dpi: int = 160,
    annot_size: float = 7.0,
) -> None:
    n = corr.shape[0]
    base = 6 + n * 0.32
    fig_w = min(18 * fig_scale, base * fig_scale)
    fig_h = min(15 * fig_scale, (5 + n * 0.32) * fig_scale)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=n <= 26,
        fmt=".2f",
        annot_kws={"size": annot_size},
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.22,
        linecolor="0.92",
        cbar_kws={"shrink": 0.52, "label": "r"},
        ax=ax,
    )
    ax.set_title(title, fontsize=12 * fig_scale**0.5, pad=10)
    plt.xticks(rotation=55, ha="right", fontsize=8 * fig_scale**0.5)
    plt.yticks(rotation=0, fontsize=8 * fig_scale**0.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def subgroup_corr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    # 去掉常数列，避免相关未定义
    std = num.std(ddof=0, numeric_only=True)
    keep = std[std > 1e-12].index.tolist()
    num = num[keep]
    if num.shape[1] < 2:
        raise ValueError("有效变量不足")
    mu = num.mean()
    sd = num.std(ddof=0).replace(0, np.nan)
    scaled = (num - mu) / sd
    corr = scaled.corr(method="pearson")
    short = [SHORT.get(c, c) for c in corr.columns]
    return corr.rename(index=dict(zip(corr.index, short)), columns=dict(zip(corr.columns, short)))


def main() -> None:
    path = _xlsx()
    df = pd.read_excel(path)
    if TAG not in df.columns:
        raise SystemExit(f"缺少列: {TAG}")

    use_cols = [c for c in NINE + OTHER_COLS if c in df.columns]
    summary_lines = [f"数据: {path.name}", f"分层变量: {TAG}", ""]

    for k in range(1, 10):
        sub = df[df[TAG] == k]
        n = len(sub)
        name = LABEL_NAME.get(k, f"标签{k}")
        summary_lines.append(f"标签={k} ({name}) n={n}")

        if n < 25:
            summary_lines.append("  （样本过少，未出图或图不稳定）")
            continue

        try:
            corr = subgroup_corr(sub, use_cols)
        except ValueError as e:
            summary_lines.append(f"  跳过: {e}")
            continue

        title = (
            f"体质标签={k}（{name}）分层  n={n}\n"
            f"九种体质与主要指标 · Z-score 后 Pearson 相关（下三角）"
        )
        out = SUB / f"热力图_体质标签{k}_{name}.png"
        plot_one(corr, out, title, fig_scale=1.0, dpi=160)

        if k == HIGHLIGHT_TAG:
            out_h = SUB / f"【着重】热力图_体质标签{k}_{name}_大图.png"
            plot_one(
                corr,
                out_h,
                f"【着重·分类讨论】体质标签={k}（{name}）  n={n}\n"
                f"九种体质与主要指标 · Z-score Pearson 相关（下三角）",
                fig_scale=1.35,
                dpi=200,
                annot_size=7.5,
            )
            summary_lines.append(f"  → 已出着重图: {out_h.name}")

    summ_path = SUB / "分层说明_各标签样本量.txt"
    summ_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print("目录:", SUB)
    print("说明:", summ_path)


if __name__ == "__main__":
    main()
