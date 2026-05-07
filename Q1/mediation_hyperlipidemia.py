# -*- coding: utf-8 -*-
"""
中介效应（Bootstrap）检验：X → M → 高血脂(二分类)

模型（常见设定）：
  (1) M ~ X + C     （OLS，连续型中介）
  (2) Y ~ X + M + C （Logit，二分类结局）

间接效应（系数乘积）：ab = a * b
  a：方程(1)中 X 的系数
  b：方程(2)中 M 的系数（控制 X 与协变量）

显著性：对 ab 做非参数 Bootstrap（百分位置信区间），若 95% CI 不含 0 则间接效应在 0.05 水平显著。

注意：
  - 「显著的中介」≠「X 与高血脂强相关」：前者指 X→M→Y 的间接路径 ab 在统计上异于 0；强度应结合效应量（如 OR、标准化系数）与专业意义表述。
  - ab 在 Logit 下为对数尺度上的乘积解释；正式报告可配合 OR、边际效应或 R 的 mediate 等工具。
  - 若 X/M 与「高血脂」在定义上重叠（如 TG/TC 与诊断标准同源），易构成测量重叠；中介宜选机制变量（体质、行为、代谢中间表型等），且先检查 X→Y 总效应与单变量关联是否合理。
  - 若结局严重不平衡（如阳性率很高），Logit 可能不稳定，可考虑 Firth 矫正、重抽样或分层。
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Logit


def _find_xlsx(root: pathlib.Path) -> pathlib.Path:
    files = [f for f in root.glob("*.xlsx") if not f.name.startswith("~$")]
    if not files:
        raise FileNotFoundError(root)
    return max(files, key=lambda f: f.stat().st_mtime)


def mediation_bootstrap_logit_y(
    df: pd.DataFrame,
    x: str,
    m: str,
    y: str,
    covariates: Iterable[str] | None = None,
    n_boot: int = 5000,
    seed: int = 42,
    *,
    bootstrap_c: bool = True,
) -> dict:
    covariates = list(covariates or [])
    use = [x, m, y, *covariates]
    d = df[use].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 50:
        raise ValueError("有效样本过少，请检查缺失值")

    rng = np.random.default_rng(seed)
    Xv = d[x].to_numpy(dtype=float)
    Mv = d[m].to_numpy(dtype=float)
    Yv = d[y].to_numpy(dtype=float)
    if set(np.unique(Yv[~np.isnan(Yv)])) - {0.0, 1.0}:
        raise ValueError("结局 Y 需为 0/1 二分类")

    Cmat = d[covariates].to_numpy(dtype=float) if covariates else None

    def design_m(Xb: np.ndarray, Cb: np.ndarray | None) -> np.ndarray:
        if Cb is None:
            return sm.add_constant(Xb.reshape(-1, 1), has_constant="add")
        return np.column_stack([np.ones(len(Xb)), Xb.reshape(-1, 1), Cb])

    def design_y(Xb: np.ndarray, Mb: np.ndarray, Cb: np.ndarray | None) -> np.ndarray:
        if Cb is None:
            return np.column_stack([np.ones(len(Xb)), Xb.reshape(-1, 1), Mb.reshape(-1, 1)])
        return np.column_stack([np.ones(len(Xb)), Xb.reshape(-1, 1), Mb.reshape(-1, 1), Cb])

    n = len(d)
    idx_full = np.arange(n)

    def fit_point(
        idx: np.ndarray,
    ) -> tuple[float, float, float, float, object | None, object | None]:
        Xb, Mb, Yb = Xv[idx], Mv[idx], Yv[idx]
        Cb = Cmat[idx] if Cmat is not None else None
        X_m = design_m(Xb, Cb)
        try:
            ols = sm.OLS(Mb, X_m).fit()
        except Exception:
            return float("nan"), float("nan"), float("nan"), float("nan"), None, None
        # 第一列 const，第二列是 X
        a = float(ols.params[1])

        X_y = design_y(Xb, Mb, Cb)
        try:
            logit = Logit(Yb, X_y).fit(disp=0, maxiter=200)
        except Exception:
            return float("nan"), float("nan"), float("nan"), float("nan"), ols, None
        # params: const, X, M, ...
        b = float(logit.params[2])
        c_prime = float(logit.params[1])
        ab = a * b
        return ab, a, b, c_prime, ols, logit

    ab0, a0, b0, c_prime0, ols0, logit0 = fit_point(idx_full)
    if ols0 is None or logit0 is None or not np.isfinite(ab0):
        raise RuntimeError("点估计拟合失败，请换变量或检查共线性")

    boots: list[float] = []
    fails = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ab, *_rest = fit_point(idx)
        if np.isfinite(ab):
            boots.append(ab)
        else:
            fails += 1

    boots_arr = np.array(boots, dtype=float)
    lo, hi = np.percentile(boots_arr, [2.5, 97.5])
    # 双侧 Bootstrap p：2 * min(P(ab<=0), P(ab>=0)) 在 ab 连续时
    p_two = 2 * min(np.mean(boots_arr <= 0), np.mean(boots_arr >= 0))
    p_two = min(float(p_two), 1.0)

    # 总效应 c：Y ~ X (+C) logit
    def total_c(idx: np.ndarray) -> float:
        Xb, Yb = Xv[idx], Yv[idx]
        Cb = Cmat[idx] if Cmat is not None else None
        if Cb is None:
            Xd = sm.add_constant(Xb.reshape(-1, 1))
        else:
            Xd = np.column_stack([np.ones(len(Xb)), Xb.reshape(-1, 1), Cb])
        try:
            lg = Logit(Yb, Xd).fit(disp=0, maxiter=200)
            return float(lg.params[1])
        except Exception:
            return float("nan")

    c_total = total_c(idx_full)
    if bootstrap_c:
        boots_c = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            cc = total_c(idx)
            if np.isfinite(cc):
                boots_c.append(cc)
        boots_c = np.array(boots_c, dtype=float)
        c_lo, c_hi = np.percentile(boots_c, [2.5, 97.5])
        p_c = 2 * min(np.mean(boots_c <= 0), np.mean(boots_c >= 0))
        p_c = min(float(p_c), 1.0)
    else:
        c_lo, c_hi, p_c = float("nan"), float("nan"), float("nan")

    return {
        "n": n,
        "a": a0,
        "b": b0,
        "ab": ab0,
        "c_prime": c_prime0,
        "c_total": c_total,
        "boot_ab_lo": lo,
        "boot_ab_hi": hi,
        "p_ab_boot": p_two,
        "c_boot_lo": c_lo,
        "c_boot_hi": c_hi,
        "p_c_boot": p_c,
        "boot_fail_rate": fails / n_boot,
        "ols_m_summary": str(ols0.summary()),
        "logit_y_summary": str(logit0.summary()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="中介效应 Bootstrap（X→M→高血脂）")
    parser.add_argument("--x", type=str, default="痰湿质", help="自变量 X 列名")
    parser.add_argument("--m", type=str, default="BMI", help="中介变量 M 列名")
    parser.add_argument(
        "--y",
        type=str,
        default="高血脂症二分类标签",
        help="结局 Y 列名（0/1）",
    )
    parser.add_argument(
        "--cov",
        type=str,
        default="年龄组,性别",
        help="协变量，逗号分隔；留空表示不加",
    )
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent
    path = _find_xlsx(root)
    df = pd.read_excel(path)

    cov = [c.strip() for c in args.cov.split(",") if c.strip()] if args.cov.strip() else []
    for col in [args.x, args.m, args.y, *cov]:
        if col not in df.columns:
            print("可用列名:", list(df.columns), file=sys.stderr)
            raise SystemExit(f"列不存在: {col}")

    out = mediation_bootstrap_logit_y(
        df,
        x=args.x,
        m=args.m,
        y=args.y,
        covariates=cov or None,
        n_boot=args.boot,
        seed=args.seed,
    )

    lines = [
        f"数据文件: {path}",
        f"样本量 n={out['n']}",
        f"模型: {args.m} ~ {args.x}" + (f" + {'+'.join(cov)}" if cov else ""),
        f"      {args.y} ~ {args.x} + {args.m}" + (f" + {'+'.join(cov)}" if cov else ""),
        "",
        f"path a (X→M):     a = {out['a']:.6f}",
        f"path b (M→Y|X):  b = {out['b']:.6f}",
        f"path c' (X→Y|M): c' = {out['c_prime']:.6f}",
        f"间接效应 ab:      ab = {out['ab']:.6f}",
        f"Bootstrap 95% CI for ab: [{out['boot_ab_lo']:.6f}, {out['boot_ab_hi']:.6f}]",
        f"Bootstrap 双侧 p(间接): p = {out['p_ab_boot']:.6f}",
        "",
        f"总效应 c (X→Y):   c = {out['c_total']:.6f}",
        f"Bootstrap 95% CI for c: [{out['c_boot_lo']:.6f}, {out['c_boot_hi']:.6f}]",
        f"Bootstrap 双侧 p(总效应): p = {out['p_c_boot']:.6f}",
        "",
        f"Bootstrap 失败率: {out['boot_fail_rate']:.4%}",
        "",
        "--- OLS: M ~ X (+C) ---",
        out["ols_m_summary"],
        "",
        "--- Logit: Y ~ X + M (+C) ---",
        out["logit_y_summary"],
    ]
    text = "\n".join(lines)
    print(text)

    out_dir = root / "结果"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = out_dir / f"中介效应_{args.x}_经_{args.m}_至_{args.y}.txt"
    rep.write_text(text, encoding="utf-8")
    print(f"\n已写入: {rep}")


if __name__ == "__main__":
    main()
