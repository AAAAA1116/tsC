# -*- coding: utf-8 -*-
"""
换分析角度（不依赖「体质↔高血脂」线性相关强弱）：

1) 体质潜剖面 / 探索性聚类：对九种体质得分 Z-score 后 K-means（k=2..6），
   用轮廓系数选 k；比较各类别在「高血脂、TG、TC、BMI」等上的差异（卡方 / Kruskal-Wallis）。

2) Spearman 秩相关热力图：与 Pearson 互补，对单调非线性稍敏感。

说明：K-means 是探索性「潜类近似」，正式论文可写「探索性剖面分析」；
若需严格 LCA（有序分类 + 拟合指数），建议 R 包 poLCA / Mplus 等。
"""
from __future__ import annotations

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = pathlib.Path(__file__).resolve().parent
IMG = ROOT / "图片"
RESULT = ROOT / "结果"
IMG.mkdir(parents=True, exist_ok=True)
RESULT.mkdir(parents=True, exist_ok=True)
(IMG / "不用的").mkdir(parents=True, exist_ok=True)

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

HEATMAP_COLS = [
    *NINE,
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


def _xlsx() -> pathlib.Path:
    fs = [f for f in ROOT.glob("*.xlsx") if not f.name.startswith("~$")]
    return max(fs, key=lambda f: f.stat().st_mtime)


def run_cluster(df: pd.DataFrame) -> tuple[pd.Series, int, float, str]:
    X = df[NINE].apply(pd.to_numeric, errors="coerce").dropna()
    if len(X) < 80:
        raise ValueError("体质列有效样本过少")

    Z = StandardScaler().fit_transform(X.values)
    best_k, best_sil = 2, -1.0
    for k in range(2, min(7, len(X) // 20 + 3)):
        if k >= len(X) // 5:
            break
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        lab = km.fit_predict(Z)
        sil = silhouette_score(Z, lab)
        if sil > best_sil:
            best_sil, best_k = sil, k

    km = KMeans(n_clusters=best_k, random_state=42, n_init=30)
    labels = pd.Series(km.fit_predict(Z), index=X.index, name="体质聚类")
    return labels, best_k, float(best_sil), "KMeans(Z九体质)"


def main() -> None:
    path = _xlsx()
    df = pd.read_excel(path)
    y_col = "高血脂症二分类标签"

    lines: list[str] = [
        f"数据: {path.name}",
        "",
        "=== 角度一：九体质得分的探索性聚类（潜剖面近似）===",
        "",
    ]

    labels, k, sil, _ = run_cluster(df)
    df2 = df.loc[labels.index].copy()
    df2["_clus"] = labels.values

    lines.append(f"轮廓系数选得 k={k}（轮廓≈{sil:.3f}）")
    lines.append(f"各类人数: {df2['_clus'].value_counts().sort_index().to_dict()}")
    lines.append("")

    # 卡方：聚类 × 高血脂
    ct = pd.crosstab(df2["_clus"], df2[y_col])
    chi2, p_chi, dof, exp = stats.chi2_contingency(ct)
    lines.append(f"聚类 × 高血脂 卡方 χ²={chi2:.3f}, df={dof}, p={p_chi:.4g}")
    lines.append(str(ct))
    lines.append("")

    # Kruskal：聚类 × 连续指标
    cont = ["TG（甘油三酯）", "TC（总胆固醇）", "BMI", "LDL-C（低密度脂蛋白）", "HDL-C（高密度脂蛋白）"]
    cont = [c for c in cont if c in df2.columns]
    for c in cont:
        groups = [df2.loc[df2["_clus"] == i, c].dropna().values for i in range(k)]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue
        h_stat, p_kw = stats.kruskal(*groups)
        lines.append(f"Kruskal-Wallis 聚类 × {c}: H={h_stat:.3f}, p={p_kw:.4g}")

    lines.append("")
    lines.append("（若 p 仍大，说明在本数据中「体质模式分组」与血脂也未强分离，可讨论测量/样本；")
    lines.append(" 若卡方或 Kruskal 显著，则可在正文强调「模式差异」而非两两 r。）")

    rep = RESULT / "分析_换角度_体质聚类与结局.txt"
    rep.write_text("\n".join(lines), encoding="utf-8")

    # 剖面：各类九体质原始均分
    prof = df2.groupby("_clus")[NINE].mean()
    prof.columns = NINE_SHORT
    fig, ax = plt.subplots(figsize=(8, max(3, k * 0.9)))
    sns.heatmap(prof, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "均分"})
    ax.set_title(f"体质聚类剖面（k={k}，九体质均分）", fontsize=12)
    ax.set_xlabel("体质维度")
    ax.set_ylabel("聚类编号")
    plt.tight_layout()
    p1 = IMG / "体质聚类_九体质剖面热力图.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Spearman 热力图（与 heatmap_normalized_all 同列集）
    use = [c for c in HEATMAP_COLS if c in df.columns]
    num = df[use].apply(pd.to_numeric, errors="coerce")
    corr_s = num.corr(method="spearman")
    short_names = [SHORT.get(c, c) for c in corr_s.columns]
    corr_s.index = short_names
    corr_s.columns = short_names
    n = corr_s.shape[0]
    fig2, ax2 = plt.subplots(figsize=(min(15, 6 + n * 0.28), min(13, 5 + n * 0.28)))
    m = np.triu(np.ones_like(corr_s, dtype=bool), k=1)
    sns.heatmap(
        corr_s,
        mask=m,
        annot=n <= 20,
        fmt=".2f",
        annot_kws={"size": 6.5},
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        ax=ax2,
        cbar_kws={"shrink": 0.55, "label": "ρ"},
    )
    ax2.set_title("Spearman 秩相关（九体质+主要指标，下三角）", fontsize=12)
    plt.xticks(rotation=55, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    p2 = IMG / "热力图_体质与主要指标_Spearman.png"
    fig2.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig2)

    print("文本:", rep)
    print("图1:", p1)
    print("图2:", p2)


if __name__ == "__main__":
    main()
