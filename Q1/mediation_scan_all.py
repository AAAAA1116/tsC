# -*- coding: utf-8 -*-
"""
批量扫描 X→M→高血脂 的中介路径（Bootstrap ab）。

默认：协变量为 年龄组、性别（若与 X/M 重名则自动从协变量中剔除，避免重复列）。
输出：结果/中介效应_全路径扫描.csv；显著路径另存 结果/中介效应_扫描_显著p0.05.txt
"""
from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
RESULT = ROOT / "结果"
RESULT.mkdir(parents=True, exist_ok=True)

_SPEC = importlib.util.spec_from_file_location(
    "mediation_hyperlipidemia", ROOT / "mediation_hyperlipidemia.py"
)
_mh = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_mh)
_find_xlsx = _mh._find_xlsx
mediation_bootstrap_logit_y = _mh.mediation_bootstrap_logit_y

Y_DEFAULT = "高血脂症二分类标签"
EXCLUDE_ALWAYS = {"样本ID", Y_DEFAULT}
COV_BASE = ["年龄组", "性别"]


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--y", default=Y_DEFAULT)
    p.add_argument("--boot", type=int, default=300, help="Bootstrap 次数（全表扫描建议 300–800）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8, help="并行线程数（0 表示串行）")
    args = p.parse_args()

    warnings.filterwarnings(
        "ignore",
        message=".*[Pp]erfect separation.*|.*PerfectSeparation.*",
    )

    path = _find_xlsx(ROOT)
    df = pd.read_excel(path)
    if args.y not in df.columns:
        sys.exit(f"无结局列: {args.y}")

    num = df.select_dtypes(include=[np.number]).columns.tolist()
    vars_ = [c for c in num if c not in EXCLUDE_ALWAYS and c in df.columns]

    pairs: list[tuple[str, str, list[str], int]] = []
    for x in vars_:
        for m in vars_:
            if x == m:
                continue
            cov = [c for c in COV_BASE if c in df.columns and c != x and c != m]
            h = int(hashlib.md5(f"{x}|{m}".encode()).hexdigest()[:8], 16)
            pairs.append((x, m, cov, args.seed + h % 1_000_000))

    def one(pair: tuple[str, str, list[str], int]) -> dict:
        x, m, cov, seed_local = pair
        try:
            o = mediation_bootstrap_logit_y(
                df,
                x=x,
                m=m,
                y=args.y,
                covariates=cov or None,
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
                "c_total": np.nan,
                "p_c_total": np.nan,
                "boot_fail_rate": np.nan,
                "lipid_note": _lipid_note(x, m),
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
            "c_total": o["c_total"],
            "p_c_total": o["p_c_boot"],
            "boot_fail_rate": o["boot_fail_rate"],
            "lipid_note": _lipid_note(x, m),
            "error": "",
        }

    rows: list[dict] = []
    t0 = time.perf_counter()
    n_pairs = len(pairs)
    done = 0

    if args.workers and args.workers > 0:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(one, p): p for p in pairs}
            for fut in as_completed(futs):
                rows.append(fut.result())
                done += 1
                if done % 50 == 0 or done == n_pairs:
                    print(
                        f"进度 {done}/{n_pairs}, 用时 {time.perf_counter() - t0:.0f}s",
                        flush=True,
                    )
    else:
        for p in pairs:
            rows.append(one(p))
            done += 1
            if done % 50 == 0:
                print(
                    f"进度 {done}/{n_pairs}, 用时 {time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

    out_csv = RESULT / "中介效应_全路径扫描.csv"
    tab = pd.DataFrame(rows)
    tab = tab.sort_values(["sig_indirect_05", "p_ab"], ascending=[False, True])
    tab.to_csv(out_csv, index=False, encoding="utf-8-sig")

    sig = tab[tab["sig_indirect_05"] == True].copy()  # noqa: E712
    sig_path = RESULT / "中介效应_扫描_显著p0.05.txt"
    if len(sig) == 0:
        sig_path.write_text(
            "未发现 95% Bootstrap CI 完全在 0 同侧的间接效应（α=0.05）。\n"
            "可增大 --boot 重试，或换真实数据/调整变量。\n",
            encoding="utf-8",
        )
    else:
        lines = [
            f"数据: {path}",
            f"Bootstrap={args.boot}, 结局={args.y}",
            f"显著路径数（95% CI 不含 0）: {len(sig)}",
            "",
            "【说明】",
            "1. 已对全部数值列两两组合（X≠M）做扫描；协变量默认：年龄组、性别（与 X/M 重名时自动剔除）。",
            "2. 间接效应显著以 Bootstrap 95% CI 是否完全在 0 的同侧为准；p_ab 为近似双侧 Bootstrap p。",
            "3. X、M 若均为血脂/脂蛋白指标，与「高血脂」结局易存在测量重叠，适合作为代谢链描述，不宜单独作为机制创新主结论。",
            "4. 论文主结论建议固定理论路径并用更大 Bootstrap（如 5000）复核：python mediation_hyperlipidemia.py --x ... --m ... --boot 5000",
            "",
            "--- 显著路径 ---",
            "",
        ]
        sig_sorted = sig.sort_values("p_ab", ascending=True)
        for _, r in sig_sorted.iterrows():
            note = r.get("lipid_note", "") or ""
            tail = f"  [{note}]" if note else ""
            lines.append(
                f"{r['X']} → {r['M']} | ab={r['ab']:.6g} "
                f"CI[{r['ab_CI95_lo']:.6g},{r['ab_CI95_hi']:.6g}] p={r['p_ab']:.6g} n={r['n']}{tail}"
            )
        sig_path.write_text("\n".join(lines), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"共检验 {n_pairs} 对 X→M, 用时 {elapsed:.1f}s")
    print(f"CSV: {out_csv}")
    print(f"显著汇总: {sig_path} (显著条数: {len(sig)})")


def _lipid_note(x: str, m: str) -> str:
    lip = ("TC", "TG", "LDL", "HDL", "胆固醇", "甘油三酯", "脂蛋白")
    if any(k in x for k in lip) or any(k in m for k in lip):
        return "含血脂化验指标，解释需谨慎"
    return ""


if __name__ == "__main__":
    main()
