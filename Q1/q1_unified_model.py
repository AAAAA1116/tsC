# -*- coding: utf-8 -*-
"""
赛题 Q1 一条链：指标筛选 → 联合主模型（一次跑完）

(1) 从常规检验 + 活动量表候选指标中，按「与痰湿相关 + 与高血脂相关」探索性排序，
    自动选取 lipid_overlap=0 且综合分最高的前若干个进入主模型（避免血脂项与结局定义重叠）。
(2) 主模型：高血脂 ~ 九种体质(Z) + 入选指标(Z) + 年龄组(Z) + 性别，L2 Logistic（Ridge）。
    输出各变量 OR 及 Bootstrap 95%CI，用于「九体质贡献差异」与「关键指标独立关联」同一框架。

用法：
  python q1_unified_model.py
  python q1_unified_model.py --file 模拟数据_精致版_体质血脂.xlsx --top_markers 3
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = pathlib.Path(__file__).resolve().parent
OUT_DIR = ROOT / "结果" / "Q1"
DEFAULT_XLSX = ROOT / "模拟数据_精致版_体质血脂.xlsx"

NAMES9 = [
    "平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", "湿热质", "血瘀质", "气郁质", "特禀质",
]
Y = "高血脂症二分类标签"
COV = ["年龄组", "性别"]


def load_df(path: pathlib.Path) -> pd.DataFrame:
    if not path.is_file():
        sys.exit(f"找不到数据: {path}")
    return pd.read_excel(path)


def run_q1(
    path: str | pathlib.Path,
    *,
    top_markers: int = 3,
    C: float = 0.25,
    boot: int = 350,
    out_dir: pathlib.Path | None = None,
    marker_pick_override: list[str] | None = None,
    file_tag: str = "Q1",
    write_screening: bool = True,
) -> pathlib.Path:
    """
    Q1：与 screen_tanshi 相同的筛查表 + 非血脂综合分 Top-K 进入联合 Ridge Logistic。
    供 step1_preprocess 续跑或单独 import 调用。返回输出目录路径。

    marker_pick_override: 若给定，则按该顺序取前 top_markers 个（须在 df 中存在），
        不足时用 BMI/血糖/活动量等默认顺序补足；跳过多变量前的「按综合分自动取 Top-K」。
    file_tag: 输出 CSV/说明文件名前缀，默认 Q1。
    write_screening: 是否写出筛查表 CSV（流水线中若已由上游写出可设为 False）。
    """
    path = pathlib.Path(path)
    out = out_dir if out_dir is not None else ROOT / "结果" / "Q1"
    out.mkdir(parents=True, exist_ok=True)
    tag = file_tag.strip() or "Q1"

    df = load_df(path)
    for c in NAMES9 + [Y] + COV:
        if c not in df.columns:
            raise ValueError(f"Q1 需要列缺失: {c}（当前数据无法跑 Q1）")

    from screen_tanshi_hyperlipid_markers import one_dataset

    t_screen = one_dataset(df, "全样本")
    if write_screening:
        t_screen.to_csv(out / f"{tag}_指标筛选_全样本.csv", index=False, encoding="utf-8-sig")

    marker_pick: list[str] = []
    if marker_pick_override is not None:
        for c in marker_pick_override:
            if c in df.columns and c not in marker_pick:
                marker_pick.append(c)
            if len(marker_pick) >= top_markers:
                break
    else:
        sub = t_screen[t_screen["lipid_overlap"] == 0].sort_values(
            "综合分_neglog10p几何均", ascending=False
        )
        for _, r in sub.iterrows():
            col = str(r["候选指标"])
            if col in df.columns and col not in marker_pick:
                marker_pick.append(col)
            if len(marker_pick) >= top_markers:
                break

    fallback = [
        "BMI",
        "空腹血糖",
        "活动量表总分（ADL总分+IADL总分）",
        "血尿酸",
        "ADL总分",
        "IADL总分",
    ]
    if len(marker_pick) < top_markers:
        for c in fallback:
            if c in df.columns and c not in marker_pick:
                marker_pick.append(c)
            if len(marker_pick) >= top_markers:
                break

    cols = NAMES9 + marker_pick + COV + [Y]
    d = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    y_arr = d[Y].values.astype(int)
    Xnum = d[NAMES9 + marker_pick + ["年龄组"]].values.astype(float)
    sex = d["性别"].values.reshape(-1, 1).astype(float)
    sc = StandardScaler()
    Xz = sc.fit_transform(Xnum)
    X = np.hstack([Xz, sex])
    m = np.isfinite(X).all(axis=1) & np.isfinite(y_arr)
    Xb, yb = X[m], y_arr[m]
    n = Xb.shape[0]

    clf = LogisticRegression(C=C, max_iter=900, random_state=0, solver="lbfgs")
    clf.fit(Xb, yb)
    try:
        auc = float(roc_auc_score(yb, clf.predict_proba(Xb)[:, 1]))
    except Exception:
        auc = float("nan")

    names = NAMES9 + marker_pick + ["年龄组(Z)", "性别(0/1)"]
    rng = np.random.default_rng(42)
    rows = []
    for i, name in enumerate(names):
        b = float(clf.coef_.ravel()[i])
        or_ = float(np.exp(b))
        boots: list[float] = []
        for _ in range(boot):
            idx = rng.integers(0, n, size=n)
            Xs, ys = Xb[idx], yb[idx]
            lr = LogisticRegression(C=C, max_iter=600, random_state=0, solver="lbfgs")
            lr.fit(Xs, ys)
            boots.append(float(np.exp(float(lr.coef_.ravel()[i]))))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(
            {
                "变量": name,
                "OR": or_,
                "CI2.5": float(lo),
                "CI97.5": float(hi),
                "n": n,
                "块": ("九体质" if name in NAMES9 else ("活动代谢" if name in marker_pick else "协变量")),
            }
        )

    out_tab = pd.DataFrame(rows)
    out_tab.to_csv(out / f"{tag}_主模型_联合RidgeLogistic_OR.csv", index=False, encoding="utf-8-sig")

    pick_df = pd.DataFrame({"入选主模型的非血脂指标": marker_pick})
    pick_df.to_csv(out / f"{tag}_入选指标名单.csv", index=False, encoding="utf-8-sig")

    rule = (
        "由 marker_pick_override 指定顺序，取前若干列进入模型；不足时按 BMI/血糖/活动量默认顺序补足。"
        if marker_pick_override is not None
        else (
            f"在筛查表中 lipid_overlap=0，按「综合分_neglog10p几何均」降序取前 {top_markers} 个；"
            "若不足则用 BMI/血糖/活动量等默认顺序补足。"
        )
    )
    screen_line = (
        f"- {tag}_指标筛选_全样本.csv  （与 screen_tanshi 逻辑一致）\n"
        if write_screening
        else "- （本运行未写出筛查表 CSV，write_screening=False）\n"
    )
    note = f"""Q1 联合主模型说明（自动生成）

数据文件: {path.name}
样本量（完整病例）: n={n}
结局: {Y}
主模型: LogisticRegression(penalty='l2', C={C}, solver=lbfgs)
自变量: 九体质得分(Z) + 入选指标(Z): {", ".join(marker_pick)} + 年龄组(Z) + 性别
训练集 AUC（同数据内拟合概率）: {auc:.4f}

入选非血脂指标规则: {rule}

输出文件:
{screen_line}- {tag}_入选指标名单.csv
- {tag}_主模型_联合RidgeLogistic_OR.csv  （Q1 主结论：体质贡献 + 指标独立方向）

注意: 探索性筛选后再建模，系数解释需谨慎；血脂项未强制进入主模型以降低与结局定义重叠。
"""
    (out / f"{tag}_主模型说明.txt").write_text(note, encoding="utf-8")

    print(note)
    print("已写入:", out.resolve())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Q1 筛查 + 联合 Ridge Logistic")
    ap.add_argument("--file", type=str, default=str(DEFAULT_XLSX))
    ap.add_argument("--top_markers", type=int, default=3, help="非血脂指标按综合分取前 K 个进入主模型")
    ap.add_argument("--C", type=float, default=0.25, help="Ridge Logistic 的 1/lambda（越小正则越强）")
    ap.add_argument("--boot", type=int, default=350, help="Bootstrap 次数")
    args = ap.parse_args()

    run_q1(
        args.file,
        top_markers=args.top_markers,
        C=args.C,
        boot=args.boot,
    )


if __name__ == "__main__":
    main()
