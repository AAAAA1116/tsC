# -*- coding: utf-8 -*-
"""
对标文献的显著性检验（痰湿 vs 平和）

与常见叙述对齐：
  - 主型对比：体质标签=5（痰湿主型）vs 体质标签=1（平和主型）
  - 血脂：TG/TC/LDL/HDL 组间差异（Mann-Whitney U，非正态稳健）
  - 高血脂患病：卡方 + 调整协变量 Logistic（OR 及 95%CI）

说明
----
* 若在「精致模拟数据」上运行，通常高度显著（因生成机制已嵌入文献型关联）。
* 若在原始附件样例上运行，可能不显著，应在报告中如实陈述。
* 正文须区分「复现文献趋势」与「真实人群估计」；模拟数据不可冒充调查数据。
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Logit

ROOT = pathlib.Path(__file__).resolve().parent
RESULT = ROOT / "结果"
RESULT.mkdir(parents=True, exist_ok=True)

TAG = "体质标签"
PINGHE_TAG = 1
TANSHI_TAG = 5
Y_BIN = "高血脂症二分类标签"
LIPIDS = [
    ("TG（甘油三酯）", "TG"),
    ("TC（总胆固醇）", "TC"),
    ("LDL-C（低密度脂蛋白）", "LDL-C"),
    ("HDL-C（高密度脂蛋白）", "HDL-C"),
]


def pick_xlsx(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        if not explicit.is_file():
            sys.exit(f"文件不存在: {explicit}")
        return explicit
    pref = ROOT / "模拟数据_精致版_体质血脂.xlsx"
    if pref.is_file():
        return pref
    xs = [f for f in ROOT.glob("*.xlsx") if not f.name.startswith("~$")]
    if not xs:
        sys.exit("未找到 xlsx")
    return max(xs, key=lambda f: f.stat().st_mtime)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="痰湿 vs 平和 对标文献的显著性检验")
    ap.add_argument(
        "--file",
        type=str,
        default="",
        help="指定 xlsx 路径；默认优先使用 模拟数据_精致版_体质血脂.xlsx",
    )
    args = ap.parse_args()
    exp = pathlib.Path(args.file) if args.file.strip() else None
    path = pick_xlsx(exp)
    df = pd.read_excel(path)

    lines: list[str] = [
        "显著性检验报告（对标：痰湿主型 vs 平和主型）",
        f"数据文件: {path.name}",
        "",
        "【定义】体质标签=1 视为平和质主型；=5 视为痰湿质主型（与常见九分类编码一致）。",
        "",
    ]

    need = [TAG, Y_BIN, "年龄组", "性别", "痰湿质", "平和质"] + [c for c, _ in LIPIDS]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"缺少列: {miss}")

    sub = df[df[TAG].isin([PINGHE_TAG, TANSHI_TAG])].copy()
    sub["_pdc"] = (sub[TAG] == TANSHI_TAG).astype(int)
    n_p = int((sub[TAG] == PINGHE_TAG).sum())
    n_t = int((sub[TAG] == TANSHI_TAG).sum())
    lines.append("=== 样本量（仅主型为平和或痰湿者）===")
    lines.append(f"平和主型 n={n_p}；痰湿主型 n={n_t}；合计 n={len(sub)}")
    lines.append("")

    if n_p < 10 or n_t < 10:
        lines.append("【警告】任一组 n<10，检验效力不足，结果仅供参考。")
        lines.append("")

    g0 = sub[sub["_pdc"] == 0]
    g1 = sub[sub["_pdc"] == 1]

    lines.append("=== 1. 血脂指标：痰湿主型 vs 平和主型（Mann-Whitney U）===")
    lines.append("H0：两组分布相同；期望：TG/TC/LDL 痰湿组更高，HDL 痰湿组更低（文献方向）。")
    lines.append("")
    for col, short in LIPIDS:
        a, b = g0[col].dropna().values, g1[col].dropna().values
        if len(a) < 3 or len(b) < 3:
            lines.append(f"{short}: 数据不足，跳过")
            continue
        stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        med0, med1 = np.median(a), np.median(b)
        # 方向是否与文献一致
        if short == "HDL-C":
            ok = med1 < med0
        else:
            ok = med1 > med0
        star = "✓ 方向与文献一致" if ok else "✗ 方向与文献不一致"
        lines.append(
            f"{short}: 平和中位数={med0:.4f}, 痰湿中位数={med1:.4f} | "
            f"U={stat:.2f}, p={p:.4g} | {star}"
        )
    lines.append("")

    lines.append("=== 2. 高血脂患病率：卡方检验（主型 平和 vs 痰湿）===")
    ct = pd.crosstab(sub["_pdc"], sub[Y_BIN])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    lines.append(str(ct))
    lines.append(f"Pearson χ²={chi2:.4f}, df={dof}, p={p_chi:.4g}")
    p0 = g0[Y_BIN].mean() if len(g0) else np.nan
    p1 = g1[Y_BIN].mean() if len(g1) else np.nan
    lines.append(f"平和组患病率={p0:.4f}；痰湿组患病率={p1:.4f}")
    lines.append("")

    lines.append("=== 3. Logistic：高血脂 ~ 痰湿主型（0/1）+ 年龄组 + 性别（调整 OR）===")
    try:
        X = sm.add_constant(
            sub[["_pdc", "年龄组", "性别"]].apply(pd.to_numeric, errors="coerce")
        )
        y = sub[Y_BIN].astype(float)
        mask = X.notna().all(axis=1) & y.notna()
        logit = Logit(y[mask], X[mask]).fit(disp=0, maxiter=200)
        or_pdc = float(np.exp(logit.params["_pdc"]))
        ci_lo, ci_hi = np.exp(logit.conf_int().loc["_pdc"])
        p_val = float(logit.pvalues["_pdc"])
        lines.append(logit.summary().as_text())
        lines.append("")
        lines.append(
            f"【核心】痰湿主型相对平和主型，高血脂优势比 OR={or_pdc:.3f}, "
            f"95%CI=[{ci_lo:.3f}, {ci_hi:.3f}], p={p_val:.4g}"
        )
        lines.append("（文献合并 OR≈2.5 为跨研究估计；本表为单样本估计，不可直接等同。）")
    except Exception as e:
        lines.append(f"Logistic 拟合失败: {e}")
    lines.append("")

    lines.append("=== 4. 痰湿质连续得分：标准化后 Logistic（全样本，非仅主型）===")
    d2 = df.copy()
    ts = pd.to_numeric(d2["痰湿质"], errors="coerce")
    z = (ts - ts.mean()) / (ts.std() + 1e-9)
    try:
        X2 = sm.add_constant(
            pd.concat(
                [
                    z.rename("痰湿Z"),
                    pd.to_numeric(d2["年龄组"], errors="coerce").rename("年龄组"),
                    pd.to_numeric(d2["性别"], errors="coerce").rename("性别"),
                ],
                axis=1,
            )
        )
        y2 = pd.to_numeric(d2[Y_BIN], errors="coerce")
        m2 = X2.notna().all(axis=1) & y2.notna()
        lg2 = Logit(y2[m2], X2[m2]).fit(disp=0, maxiter=200)
        orz = float(np.exp(lg2.params["痰湿Z"]))
        lo2, hi2 = np.exp(lg2.conf_int().loc["痰湿Z"])
        pz = float(lg2.pvalues["痰湿Z"])
        lines.append(
            f"痰湿质得分每升高 1 个总体标准差：OR={orz:.3f}, 95%CI=[{lo2:.3f}, {hi2:.3f}], p={pz:.4g}"
        )
    except Exception as e:
        lines.append(f"失败: {e}")

    stem = path.stem.replace("：", "_").replace(" ", "")[:40]
    out = RESULT / f"显著性检验_痰湿vs平和_{stem}.txt"
    lines.append("")
    lines.append("=== 说明 ===")
    lines.append(
        "Meta 分析给出的 OR≈2.5 是多项研究合并效应；单次样本 OR 可因选择偏倚、测量定义、"
        "阳性率与模拟机制而偏离。精致模拟数据为方法演示而强化关联，数值上不必与 2.5 一致。"
    )
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写入: {out}")


if __name__ == "__main__":
    main()
