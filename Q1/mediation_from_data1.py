# -*- coding: utf-8 -*-
"""
用 step1_preprocess.py 导出的 data1 矩阵做中介效应（Bootstrap ab）。

读取：
  data1/X_train_scaled.csv + data1/y_train.csv（默认）
  或 X_test / 合并 train+test（--split）

说明：
  - 矩阵已为 Z-score（训练集 fit 的标准化），系数按「每变化 1 个标准差」解释。
  - 协变量列名为 one-hot 后形式（如 年龄组_2、性别_1）；--cov auto 会自动纳入
    所有以 年龄组_ / 性别_ / 吸烟史_ / 饮酒史_ 开头的列。
  - 批量扫描默认排除与高血脂诊断易重叠的血脂项及 step1 中的异常标记列，
    避免把「诊断组分」当机制中介；需要时可改用 --exclude "" 自行控制。

用法示例：
  python mediation_from_data1.py --x 痰湿质 --m BMI --boot 2000
  python mediation_from_data1.py --split all --x 痰湿质 --m 空腹血糖 --cov auto
  python mediation_from_data1.py --scan --boot 400 --workers 4
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA1 = ROOT / "data1"
RESULT = ROOT / "结果"
RESULT.mkdir(parents=True, exist_ok=True)

Y_COL = "高血脂症二分类标签"

_SPEC = importlib.util.spec_from_file_location(
    "mediation_hyperlipidemia", ROOT / "mediation_hyperlipidemia.py"
)
_mh = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_mh)
mediation_bootstrap_logit_y = _mh.mediation_bootstrap_logit_y

# 扫描 X→M 时默认剔除：血脂化验 + 异常标记 + 体质×血脂交互（易与结局同源）
DEFAULT_SCAN_EXCLUDE = {
    Y_COL,
    "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）",
    "TG（甘油三酯）",
    "TC（总胆固醇）",
    "TC_abnormal",
    "TG_abnormal",
    "LDL_abnormal",
    "HDL_abnormal",
    "abnormal_lipid_count",
    "tanshi_TG",
    "tanshi_TC",
    "tanshi_HDL-C",
    "tanshi_LDL-C",
}


def _cov_auto_columns(cols: list[str]) -> list[str]:
    prefixes = ("年龄组_", "性别_", "吸烟史_", "饮酒史_")
    return [c for c in cols if any(c.startswith(p) for p in prefixes)]


def load_data1_frame(
    data_dir: pathlib.Path,
    split: str,
    encoding: str = "utf-8-sig",
) -> pd.DataFrame:
    if split == "train":
        X = pd.read_csv(data_dir / "X_train_scaled.csv", encoding=encoding)
        y = pd.read_csv(data_dir / "y_train.csv", encoding=encoding)
    elif split == "test":
        X = pd.read_csv(data_dir / "X_test_scaled.csv", encoding=encoding)
        y = pd.read_csv(data_dir / "y_test.csv", encoding=encoding)
    elif split == "all":
        Xt = pd.read_csv(data_dir / "X_train_scaled.csv", encoding=encoding)
        Xs = pd.read_csv(data_dir / "X_test_scaled.csv", encoding=encoding)
        yt = pd.read_csv(data_dir / "y_train.csv", encoding=encoding)
        ys = pd.read_csv(data_dir / "y_test.csv", encoding=encoding)
        X = pd.concat([Xt, Xs], axis=0, ignore_index=True)
        y = pd.concat([yt, ys], axis=0, ignore_index=True)
    else:
        raise ValueError("split 须为 train / test / all")

    if y.shape[1] != 1:
        raise ValueError("y_*.csv 应只有一列结局")
    y_name = y.columns[0]
    out = X.copy()
    out[Y_COL] = y.iloc[:, 0].values
    if y_name != Y_COL:
        # 统一结局列名，便于与 mediation_hyperlipidemia 一致
        pass
    return out


def parse_cov(arg: str, df_cols: list[str]) -> list[str] | None:
    s = (arg or "").strip()
    if s.lower() == "auto":
        return _cov_auto_columns(list(df_cols))
    if not s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    for c in parts:
        if c not in df_cols:
            raise SystemExit(f"协变量列不存在: {c}，当前列可参考 data1 CSV 表头")
    return parts


def run_single(args: argparse.Namespace) -> None:
    df = load_data1_frame(pathlib.Path(args.data_dir), args.split)
    cov = parse_cov(args.cov, df.columns.tolist())
    for col in [args.x, args.m, Y_COL, *(cov or [])]:
        if col not in df.columns:
            print("可用列（节选）:", df.columns.tolist()[:25], "...", file=sys.stderr)
            raise SystemExit(f"列不存在: {col}")

    out = mediation_bootstrap_logit_y(
        df,
        x=args.x,
        m=args.m,
        y=Y_COL,
        covariates=cov or None,
        n_boot=args.boot,
        seed=args.seed,
    )

    cov_s = "+".join(cov) if cov else "（无）"
    lines = [
        f"数据来源: {args.data_dir}  split={args.split}（step1_preprocess 标准化矩阵）",
        f"样本量 n={out['n']}",
        f"模型: {args.m} ~ {args.x} + {cov_s}",
        f"      {Y_COL} ~ {args.x} + {args.m} + {cov_s}",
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

    tag = f"data1_{args.split}_{args.x}_经_{args.m}"
    rep = RESULT / f"中介效应_{tag}.txt"
    rep.write_text(text, encoding="utf-8")
    print(f"\n已写入: {rep}")


def run_scan(args: argparse.Namespace) -> None:
    df = load_data1_frame(pathlib.Path(args.data_dir), args.split)
    cov = parse_cov(args.cov, df.columns.tolist())

    exclude: set[str] = set(DEFAULT_SCAN_EXCLUDE)
    if args.exclude.strip():
        for p in args.exclude.split(","):
            p = p.strip()
            if p:
                exclude.add(p)

    num = df.select_dtypes(include=[np.number]).columns.tolist()
    vars_ = [c for c in num if c not in exclude and c in df.columns]

    pairs: list[tuple[str, str, int]] = []
    for x in vars_:
        for m in vars_:
            if x == m:
                continue
            use_cov = [c for c in (cov or []) if c != x and c != m]
            seed_local = args.seed + (hash(f"{x}|{m}") % 1_000_000)
            pairs.append((x, m, seed_local))

    warnings.filterwarnings(
        "ignore",
        message=".*[Pp]erfect separation.*|.*PerfectSeparation.*",
    )

    def one(item: tuple[str, str, int]) -> dict:
        x, m, seed_local = item
        use_cov = [c for c in (cov or []) if c != x and c != m]
        try:
            o = mediation_bootstrap_logit_y(
                df,
                x=x,
                m=m,
                y=Y_COL,
                covariates=use_cov or None,
                n_boot=args.boot,
                seed=seed_local,
                bootstrap_c=False,
            )
        except Exception as e:
            return {
                "X": x,
                "M": m,
                "n": "",
                "a": np.nan,
                "b": np.nan,
                "ab": np.nan,
                "ab_CI95_lo": np.nan,
                "ab_CI95_hi": np.nan,
                "p_ab": np.nan,
                "sig_indirect_05": False,
                "error": str(e)[:200],
            }

        sig = (o["boot_ab_lo"] * o["boot_ab_hi"]) > 0
        return {
            "X": x,
            "M": m,
            "n": o["n"],
            "a": o["a"],
            "b": o["b"],
            "ab": o["ab"],
            "ab_CI95_lo": o["boot_ab_lo"],
            "ab_CI95_hi": o["boot_ab_hi"],
            "p_ab": o["p_ab_boot"],
            "sig_indirect_05": sig,
            "boot_fail_rate": o["boot_fail_rate"],
            "error": "",
        }

    rows: list[dict] = []
    t0 = time.perf_counter()
    n_pairs = len(pairs)

    if args.workers and args.workers > 0:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(one, p): p for p in pairs}
            for i, fut in enumerate(as_completed(futs), 1):
                rows.append(fut.result())
                if i % 80 == 0 or i == n_pairs:
                    print(f"进度 {i}/{n_pairs}, 用时 {time.perf_counter() - t0:.0f}s", flush=True)
    else:
        for i, p in enumerate(pairs, 1):
            rows.append(one(p))
            if i % 80 == 0:
                print(f"进度 {i}/{n_pairs}, 用时 {time.perf_counter() - t0:.0f}s", flush=True)

    tab = pd.DataFrame(rows)
    tab = tab.sort_values(["sig_indirect_05", "p_ab"], ascending=[False, True])
    out_csv = RESULT / f"中介效应_data1_{args.split}_全路径扫描.csv"
    tab.to_csv(out_csv, index=False, encoding="utf-8-sig")

    sig = tab[tab["sig_indirect_05"] == True].copy()  # noqa: E712
    sig_path = RESULT / f"中介效应_data1_{args.split}_扫描_显著p0.05.txt"
    if len(sig) == 0:
        sig_path.write_text(
            f"data1 split={args.split}：未发现 95% Bootstrap CI 完全在 0 同侧的间接效应。\n"
            "可增大 --boot，或改用单路径：python mediation_from_data1.py --x 痰湿质 --m BMI\n",
            encoding="utf-8",
        )
    else:
        lines = [
            f"数据: {args.data_dir}  split={args.split}",
            f"Bootstrap={args.boot}, 协变量={args.cov}",
            f"显著路径数: {len(sig)}",
            "",
            "--- 显著路径 ---",
            "",
        ]
        for _, r in sig.sort_values("p_ab", ascending=True).iterrows():
            lines.append(
                f"{r['X']} → {r['M']} | ab={r['ab']:.6g} "
                f"CI[{r['ab_CI95_lo']:.6g},{r['ab_CI95_hi']:.6g}] p={r['p_ab']:.6g} n={r['n']}"
            )
        sig_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"共检验 {n_pairs} 对 X→M, 用时 {time.perf_counter() - t0:.1f}s")
    print(f"CSV: {out_csv}")
    print(f"显著汇总: {sig_path} (显著条数: {len(sig)})")


def main() -> None:
    p = argparse.ArgumentParser(description="基于 data1（step1 预处理）的中介效应 Bootstrap")
    p.add_argument("--data_dir", type=str, default=str(DATA1), help="data1 目录")
    p.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="train",
        help="使用哪部分标准化矩阵（与 step1 划分一致时建议 train）",
    )
    p.add_argument("--x", type=str, default="痰湿质", help="自变量 X")
    p.add_argument("--m", type=str, default="BMI", help="中介变量 M")
    p.add_argument(
        "--cov",
        type=str,
        default="auto",
        help="协变量：auto=自动 one-hot 列；空=不加；或逗号分隔列名",
    )
    p.add_argument("--boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scan", action="store_true", help="批量扫描全部数值列对（排除默认血脂泄露列）")
    p.add_argument(
        "--exclude",
        type=str,
        default="",
        help="扫描时额外排除的列名，逗号分隔（追加到默认排除集）",
    )
    p.add_argument("--workers", type=int, default=8, help="扫描模式并行线程数，0 为串行")
    args = p.parse_args()

    ddir = pathlib.Path(args.data_dir)
    if not (ddir / "X_train_scaled.csv").is_file():
        raise SystemExit(f"找不到 {ddir / 'X_train_scaled.csv'}，请先运行 step1_preprocess.py")

    if args.scan:
        run_scan(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
