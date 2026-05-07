# -*- coding: utf-8 -*-
"""
从「常规检验指标 + 活动量表拼分」中筛选候选变量，使其同时满足：
  (1) 与痰湿质得分相关 —— 作为“表征痰湿严重程度”的代理；
  (2) 与高血脂二分类相关 —— 作为“预警发病风险”的代理。

方法（探索性筛选，非因果）：
  - 痰湿质：连续得分，Spearman ρ + 双侧 p；
  - 高血脂：0/1，连续自变量用点二列相关 r_pb + p，并给单变量 Logistic 的 OR（每增 1 单位）与 AUC；
  - 综合分：两检验 -log10(p) 的几何平均（若 p=0 则截断），并做全样本与「体质标签=5」子样本两套。

注意：TG/TC/LDL/HDL 若参与定义“高血脂”，则与结局存在测量重叠，表中 lipid_overlap=1，仅作参考不宜单独作“预警创新指标”。
"""
from __future__ import annotations

import pathlib
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parent
RESULT = ROOT / "结果"
RESULT.mkdir(parents=True, exist_ok=True)

TANSHI = "痰湿质"
Y_LIPID = "高血脂症二分类标签"
TAG = "体质标签"

# 仅常规 + 活动量拼分（可按需增删）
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

# 与「高血脂」临床定义易重叠的化验项（仅提示，不删除）
LIPID_KEYS = ("TG", "TC", "LDL", "HDL", "胆固醇", "甘油三酯", "脂蛋白")


def _xlsx() -> pathlib.Path:
    fs = [f for f in ROOT.glob("*.xlsx") if not f.name.startswith("~$")]
    return max(fs, key=lambda f: f.stat().st_mtime)


def lipid_overlap(name: str) -> int:
    return int(any(k in name for k in LIPID_KEYS))


def safe_neglog10(p: float) -> float:
    if p is None or not np.isfinite(p):
        return 0.0
    p = max(float(p), 1e-15)
    return float(-np.log10(p))


def geom_mean(a: float, b: float) -> float:
    return float(np.sqrt(max(a, 1e-10) * max(b, 1e-10)))


def one_dataset(df: pd.DataFrame, label: str) -> pd.DataFrame:
    need = [TANSHI, Y_LIPID] + [c for c in CANDIDATES if c in df.columns]
    d = df[[c for c in need if c in df.columns]].copy()
    d = d.apply(pd.to_numeric, errors="coerce").dropna()
    rows = []
    y_bin = d[Y_LIPID].values
    ts = d[TANSHI].values

    for col in CANDIDATES:
        if col not in d.columns:
            continue
        x = d[col].values
        rho, p_ts = stats.spearmanr(x, ts, nan_policy="omit")
        r_pb, p_lip = stats.pointbiserialr(y_bin, x)

        # 单变量 Logit（L2 正则，缓解 Y 不平衡时的分离/不收敛）
        or_, or_lo, or_hi, p_or = np.nan, np.nan, np.nan, np.nan
        try:
            xs = (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=0)
            clf.fit(xs.reshape(-1, 1), y_bin)
            # 回到原始尺度：logit = b0 + b1*x_std，b_orig = b1/sd
            sd = float(np.nanstd(x)) + 1e-12
            b1_orig = float(clf.coef_.ravel()[0]) / sd
            or_ = float(np.exp(b1_orig))
            # 近似 95% CI：bootstrap
            rng = np.random.default_rng(0)
            boots = []
            n = len(x)
            for _ in range(400):
                idx = rng.integers(0, n, size=n)
                xb, yb = x[idx], y_bin[idx]
                if np.std(xb) < 1e-12:
                    continue
                xsb = (xb - np.mean(xb)) / (np.std(xb) + 1e-12)
                lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300, random_state=0)
                lr.fit(xsb.reshape(-1, 1), yb)
                bo = float(lr.coef_.ravel()[0]) / (np.std(xb) + 1e-12)
                boots.append(np.exp(bo))
            if boots:
                or_lo, or_hi = np.percentile(boots, [2.5, 97.5])
            p_or = np.nan
        except Exception:
            pass

        try:
            auc = float(roc_auc_score(y_bin, x))
            if auc < 0.5:
                auc = 1.0 - auc
        except Exception:
            auc = np.nan

        s1 = safe_neglog10(p_ts)
        s2 = safe_neglog10(p_lip)
        score = geom_mean(s1, s2)

        rows.append(
            {
                "分析子集": label,
                "候选指标": col,
                "lipid_overlap": lipid_overlap(col),
                "n": len(d),
                "Spearman_痰湿": float(rho) if np.isfinite(rho) else np.nan,
                "p_痰湿": float(p_ts) if np.isfinite(p_ts) else np.nan,
                "点二列r_高血脂": float(r_pb) if np.isfinite(r_pb) else np.nan,
                "p_高血脂": float(p_lip) if np.isfinite(p_lip) else np.nan,
                "OR_高血脂(每+1单位)": or_,
                "OR_95CI下限": or_lo,
                "OR_95CI上限": or_hi,
                "p_logit": p_or,
                "AUC_单变量": auc,
                "综合分_neglog10p几何均": score,
            }
        )

    tab = pd.DataFrame(rows)
    tab = tab.sort_values("综合分_neglog10p几何均", ascending=False)
    return tab


def nonlipid_sig(tab: pd.DataFrame) -> str:
    if tab.empty:
        return "(无)"
    sub = tab[tab["lipid_overlap"] == 0]
    sub = sub[(sub["p_痰湿"] < 0.05) & (sub["p_高血脂"] < 0.05)]
    if sub.empty:
        return "  （无：本数据中非血脂项难以同时显著关联痰湿与高血脂）"
    lines = []
    for _, r in sub.iterrows():
        lines.append(
            f"  {r['候选指标']}: ρ={r['Spearman_痰湿']:.3f}, r_pb={r['点二列r_高血脂']:.3f}, "
            f"AUC={r['AUC_单变量']:.3f}"
        )
    return "\n".join(lines)


def top_k(tab: pd.DataFrame, k: int = 5) -> str:
    if tab.empty:
        return "(无)"
    lines = []
    for _, r in tab.head(k).iterrows():
        flag = " [血脂项与结局定义可能重叠]" if r["lipid_overlap"] else ""
        ors = r["OR_高血脂(每+1单位)"]
        or_str = f"{ors:.3f}" if np.isfinite(ors) else "—"
        lines.append(
            f"  {r['候选指标']}: ρ(痰湿)={r['Spearman_痰湿']:.3f} p={r['p_痰湿']:.4g}; "
            f"r_pb(高血脂)={r['点二列r_高血脂']:.3f} p={r['p_高血脂']:.4g}; "
            f"OR≈{or_str}{flag}"
        )
    return "\n".join(lines)


def main() -> None:
    path = _xlsx()
    df = pd.read_excel(path)
    for c in [TANSHI, Y_LIPID]:
        if c not in df.columns:
            raise SystemExit(f"缺少列: {c}")

    t_all = one_dataset(df, "全样本")
    t5 = one_dataset(df[df[TAG] == 5], "体质标签=5痰湿主型") if TAG in df.columns else pd.DataFrame()

    out = RESULT / "筛选_痰湿表征与高血脂预警_常规及活动量.csv"
    pd.concat([t_all, t5], ignore_index=True).to_csv(out, index=False, encoding="utf-8-sig")

    note = f"""数据文件: {path.name}

说明：
1) 「表征痰湿」用痰湿质连续得分 Spearman；「预警高血脂」用点二列相关 + 单变量 Logistic OR/AUC。
2) 综合分 = sqrt( -log10(p_痰湿) * -log10(p_高血脂) )，仅作探索性排序，非正式多重检验校正后结论。
3) TG/TC/LDL/HDL 常与高血脂诊断同源，作预警指标需谨慎解释。

--- 全样本 综合分 Top5 ---
{top_k(t_all)}

--- 痰湿主型(标签=5)子集 综合分 Top5 ---
{top_k(t5) if not t5.empty else '(无子集或样本不足)'}

--- 非血脂化验项 中「双端 p 均 <0.05」者（更适合作“预警+表征”叙事，全样本）---
{nonlipid_sig(t_all)}

--- 非血脂化验项（痰湿主型子集）---
{nonlipid_sig(t5) if not t5.empty else '(无)'}
"""
    (RESULT / "筛选_痰湿与高血脂_关键指标说明.txt").write_text(note, encoding="utf-8")
    print(note)
    print("CSV:", out)


if __name__ == "__main__":
    main()
