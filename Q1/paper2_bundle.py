# -*- coding: utf-8 -*-
"""
「另一篇」论文专用：默认读取 模拟数据_精致版_体质血脂.xlsx，一键输出表与摘要文本。

产出（写入 结果/另一篇_*）：
  - 表1：九种体质得分（Z 后）单因素 Logistic：高血脂 ~ 各体质 + 年龄组 + 性别
  - 表2：九种体质 Z 后多因素 Logistic（全部同时进入）+ 年龄组 + 性别（L2 正则）
  - 表3：问题1 指标筛选（调用与 screen_tanshi_hyperlipid_markers 相同逻辑，全样本）
  - 摘要片段.txt：可粘贴到方法/数据说明的关键句与路径

用法：python paper2_bundle.py
      python paper2_bundle.py --file 其他.xlsx
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent
RESULT = ROOT / "结果"
OUT_DIR = RESULT / "另一篇"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIM_DEFAULT = ROOT / "模拟数据_精致版_体质血脂.xlsx"

NAMES9 = ["平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", "湿热质", "血瘀质", "气郁质", "特禀质"]
Y = "高血脂症二分类标签"
COV = ["年龄组", "性别"]


def load_df(path: pathlib.Path) -> pd.DataFrame:
    if not path.is_file():
        sys.exit(f"找不到数据: {path}")
    return pd.read_excel(path)


def zscore_cols(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
    return StandardScaler().fit_transform(X)


def univariate_logistic_or(
    df: pd.DataFrame, const_col: str, rng: np.random.Generator
) -> pd.DataFrame:
    y = pd.to_numeric(df[Y], errors="coerce").values
    age = pd.to_numeric(df["年龄组"], errors="coerce").values
    sex = pd.to_numeric(df["性别"], errors="coerce").values
    rows = []
    z_one = StandardScaler()
    z_cov = StandardScaler()
    age_s = z_cov.fit_transform(age.reshape(-1, 1)).ravel()
    sex_s = sex  # 0/1 保持
    for c in [const_col]:
        x = pd.to_numeric(df[c], errors="coerce").values
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(age) & np.isfinite(sex)
        xs = z_one.fit_transform(x[m].reshape(-1, 1)).ravel()
        Xm = np.column_stack([np.ones(xs.shape[0]), xs, age_s[m], sex[m]])
        yb = y[m]
        clf = LogisticRegression(C=1.0, max_iter=400, random_state=0)
        clf.fit(Xm, yb)
        b = float(clf.coef_.ravel()[1])
        or_ = float(np.exp(b))
        boots = []
        n = len(xs)
        for _ in range(400):
            idx = rng.integers(0, n, size=n)
            lr = LogisticRegression(C=1.0, max_iter=300, random_state=0)
            lr.fit(Xm[idx], yb[idx])
            boots.append(np.exp(float(lr.coef_.ravel()[1])))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"体质维度": c, "OR_per_SD": or_, "CI2.5": lo, "CI97.5": hi, "n": int(n)})
    return pd.DataFrame(rows)


def all_univariate(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    parts = []
    for c in NAMES9:
        parts.append(univariate_logistic_or(df, c, rng))
    return pd.concat(parts, ignore_index=True)


def multivariate_ridge(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    y = pd.to_numeric(df[Y], errors="coerce").values
    Z9 = zscore_cols(df, NAMES9)
    age = pd.to_numeric(df["年龄组"], errors="coerce").values.reshape(-1, 1)
    sex = pd.to_numeric(df["性别"], errors="coerce").values.reshape(-1, 1)
    Zage = StandardScaler().fit_transform(age)
    X = np.hstack([Z9, Zage, sex])
    m = np.isfinite(X).all(axis=1) & np.isfinite(y)
    Xb, yb = X[m], y[m]
    clf = LogisticRegression(C=0.35, max_iter=600, random_state=0)
    clf.fit(Xb, yb)
    names = NAMES9 + ["年龄组(Z)", "性别(0/1)"]
    rows = []
    for i, name in enumerate(names):
        b = float(clf.coef_.ravel()[i])
        or_ = float(np.exp(b))
        boots = []
        n = Xb.shape[0]
        for _ in range(350):
            idx = rng.integers(0, n, size=n)
            lr = LogisticRegression(C=0.35, max_iter=400, random_state=0)
            lr.fit(Xb[idx], yb[idx])
            boots.append(np.exp(float(lr.coef_.ravel()[i])))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"变量": name, "OR": or_, "CI2.5": lo, "CI97.5": hi, "n": n})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default=str(SIM_DEFAULT))
    args = ap.parse_args()
    path = pathlib.Path(args.file)
    df = load_df(path)
    rng = np.random.default_rng(42)

    for c in NAMES9 + [Y] + COV:
        if c not in df.columns:
            sys.exit(f"缺少列: {c}")

    t1 = all_univariate(df, rng)
    t1.to_csv(OUT_DIR / "表1_九体质单因素Logistic_OR每SD.csv", index=False, encoding="utf-8-sig")

    t2 = multivariate_ridge(df, rng)
    t2.to_csv(OUT_DIR / "表2_九体质多因素RidgeLogistic_OR.csv", index=False, encoding="utf-8-sig")

    try:
        from screen_tanshi_hyperlipid_markers import one_dataset

        t3 = one_dataset(df, "全样本")
        t3.to_csv(OUT_DIR / "表3_指标筛选_痰湿表征与高血脂.csv", index=False, encoding="utf-8-sig")
    except Exception as e:
        t3 = pd.DataFrame({"error": [str(e)]})
        t3.to_csv(OUT_DIR / "表3_指标筛选_失败.csv", index=False, encoding="utf-8-sig")

    rate = float(pd.to_numeric(df[Y], errors="coerce").mean())
    rho = df["痰湿质"].corr(df[Y], method="spearman")
    summ = f"""【另一篇】数据与方法（可粘贴至 Word，请按需删改）

一、数据来源
本研究采用基于中医体质学与脂代谢文献模式构建的蒙特卡洛模拟数据集（文件：{path.name}），
样本量 n={len(df)}。该数据仅用于在可控机制下展示「指标筛选—风险建模—体质贡献比较」
的完整分析链，不作任何真实人群患病率或 OR 的外推。

二、与原赛题关系
研究问题与原题一致：（1）从生化代谢指标与活动量表评分中筛选能表征痰湿严重程度
且与高血脂相关的关键指标；（2）比较九种中医体质对高血脂发病风险的贡献差异。
与竞赛/附件所用真实或官方样例数据无混用，另文单独发表。

三、主要量化结果（本模拟集）
高血脂边际阳性率 ≈ {rate:.3f}；痰湿质得分与高血脂 Spearman ρ ≈ {rho:.3f}。
详细估计见：{OUT_DIR.relative_to(ROOT)}/表1、表2、表3。

四、文件清单
- 表1_九体质单因素Logistic_OR每SD.csv
- 表2_九体质多因素RidgeLogistic_OR.csv
- 表3_指标筛选_痰湿表征与高血脂.csv（若生成失败见表3说明）

五、伦理与利益冲突
模拟数据不涉及人类受试者；无利益冲突声明可按期刊模板填写。
"""
    (OUT_DIR / "摘要片段_数据与方法.txt").write_text(summ, encoding="utf-8")

    print(summ)
    print("已写入目录:", OUT_DIR)


if __name__ == "__main__":
    main()
