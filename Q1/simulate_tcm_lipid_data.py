# -*- coding: utf-8 -*-
"""
精致版合成数据生成器 —— 与「附件」列结构一致，内嵌一致性校验与元数据输出。

设计要点
--------
1. 九种体质：潜变量 + 合理相关结构，得分 0–100 整数；体质标签 = argmax(九维)。
2. ADL 五项 / IADL 五项：非负整数、分项有上限，且 **严格满足** 分项和 = 总分；
   活动量表总分 = ADL总分 + IADL总分。
3. 血脂/代谢：痰湿、BMI、年龄、性别共同驱动；数值范围与临床常见区间一致。
4. 高血脂二分类：默认按 **实验室阈值规则**（含性别 HDL）生成，再可选小比例标签噪声；
   可用二分搜索校准边际阳性率。
5. 血脂异常分型：按「主导异常」粗分类（1–4），与 TG/TC/LDL/HDL 一致。
6. 输出：xlsx + 元数据 JSON + 质量校验 TXT（**不可替代真实研究结论**，正文须声明模拟）。

输出文件
--------
  * ``模拟数据_精致版_体质血脂.xlsx``（默认名，可 -o 修改）
  * 同名 ``_元数据.json``（种子、阈值、校准参数、边际阳性率、Spearman 等）
  * 同名 ``_质量校验.txt``（分项求和、活动量、标签一致性）

用法示例
--------
  python simulate_tcm_lipid_data.py -n 2000 --hyper-rate 0.78 --seed 42 \\
      -o 模拟数据_精致版_体质血脂.xlsx
"""
from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent

NAMES9 = ["平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", "湿热质", "血瘀质", "气郁质", "特禀质"]

ADL_ITEMS = ["ADL用厕", "ADL吃饭", "ADL步行", "ADL穿衣", "ADL洗澡"]
IADL_ITEMS = ["IADL购物", "IADL做饭", "IADL理财", "IADL交通", "IADL服药"]

# 与常见附件完全一致的列顺序
COLS = (
    ["样本ID", "体质标签"]
    + NAMES9
    + ADL_ITEMS
    + ["ADL总分"]
    + IADL_ITEMS
    + ["IADL总分", "活动量表总分（ADL总分+IADL总分）"]
    + [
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
)


@dataclass
class SimParams:
    n: int
    seed: int
    or_tanshi_logit: float  # 痰湿 1SD 对 logit 的增量（在规则诊断之外的残差风险）
    hyper_rate_target: float
    label_noise: float  # 随机翻转标签比例
    tc_thr: float
    tg_thr: float
    ldl_thr: float
    hdl_male: float
    hdl_female: float


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def split_integer_total(
    rng: np.random.Generator,
    total: int,
    k: int,
    vmax: int,
    min_each: int = 0,
) -> np.ndarray:
    """将 total 拆成 k 个整数，每个 ∈ [min_each, vmax]，且和严格等于 total。"""
    total = int(total)
    if total < k * min_each or total > k * vmax:
        # 不可行时裁剪 total（精致：回退到可行边界）
        total = int(np.clip(total, k * min_each, k * vmax))
    rem = total - k * min_each
    cap = vmax - min_each
    # 随机分配 rem 到 k 个桶，每桶不超过 cap
    parts = np.zeros(k, dtype=int)
    for _ in range(rem):
        cand = np.where(parts < cap)[0]
        if len(cand) == 0:
            break
        parts[rng.choice(cand)] += 1
    return parts + min_each


def constitution_scores(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    lat = rng.normal(0, 1, size=(n, 9))
    mix = np.array(
        [
            [1.0, 0.18, 0.12, 0.08, -0.12, 0.08, 0.05, 0.08, 0.04],
            [0.18, 1.0, 0.22, 0.12, 0.18, 0.08, 0.12, 0.18, 0.08],
            [0.12, 0.22, 1.0, 0.08, 0.12, 0.04, 0.18, 0.06, 0.04],
            [0.08, 0.12, 0.08, 1.0, 0.08, 0.22, 0.08, 0.12, 0.18],
            [-0.12, 0.18, 0.12, 0.08, 1.0, 0.12, 0.08, 0.04, 0.08],
            [0.08, 0.08, 0.04, 0.22, 0.12, 1.0, 0.12, 0.08, 0.04],
            [0.05, 0.12, 0.18, 0.08, 0.08, 0.12, 1.0, 0.12, 0.04],
            [0.08, 0.18, 0.06, 0.12, 0.04, 0.08, 0.12, 1.0, 0.08],
            [0.04, 0.08, 0.04, 0.18, 0.08, 0.04, 0.04, 0.08, 1.0],
        ]
    )
    z = lat @ mix.T
    bases = np.array([40, 24, 22, 20, 22, 17, 19, 19, 15], dtype=float)
    scores: dict[str, np.ndarray] = {}
    for i, name in enumerate(NAMES9):
        v = bases[i] + 11.0 * z[:, i] + rng.normal(0, 9.0, size=n)
        scores[name] = np.clip(np.round(v), 0, 100).astype(int)
    return scores


def dyslipidemia_rule(
    sex: np.ndarray,
    tc: np.ndarray,
    tg: np.ndarray,
    ldl: np.ndarray,
    hdl: np.ndarray,
    p: SimParams,
) -> np.ndarray:
    """性别：1=男 0=女（与附件一致）"""
    hdl_thr = np.where(sex == 1, p.hdl_male, p.hdl_female)
    return (
        (tc >= p.tc_thr)
        | (tg >= p.tg_thr)
        | (ldl >= p.ldl_thr)
        | (hdl < hdl_thr)
    ).astype(int)


def lipid_subtype(
    sex: np.ndarray,
    tc: np.ndarray,
    tg: np.ndarray,
    ldl: np.ndarray,
    hdl: np.ndarray,
    p: SimParams,
) -> np.ndarray:
    """1 高TC主导 2 高TG主导 3 高LDL主导 4 低HDL主导"""
    hdl_thr = np.where(sex == 1, p.hdl_male, p.hdl_female)
    ex_tc = np.maximum(0, tc - p.tc_thr)
    ex_tg = np.maximum(0, tg - p.tg_thr)
    ex_ldl = np.maximum(0, ldl - p.ldl_thr)
    ex_hdl = np.maximum(0, hdl_thr - hdl)
    mat = np.column_stack([ex_tc, ex_tg, ex_ldl, ex_hdl])
    sub = np.argmax(mat, axis=1) + 1
    sub[np.max(mat, axis=1) <= 0] = 1
    return sub.astype(int)


def simulate(p: SimParams) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(p.seed)
    n = p.n

    age_grp = rng.integers(1, 6, size=n)
    sex = rng.binomial(1, 0.49, size=n)
    smoke = rng.binomial(1, 0.32, size=n)
    drink = rng.binomial(1, 0.26, size=n)

    scores = constitution_scores(rng, n)
    tanshi = scores["痰湿质"].astype(float)
    pinghe = scores["平和质"].astype(float)
    qixu = scores["气虚质"].astype(float)

    bmi = (
        23.2
        + 0.045 * (tanshi - 36)
        + 0.28 * (age_grp - 3)
        + 0.35 * sex
        + rng.normal(0, 2.5, size=n)
    )
    bmi = np.clip(bmi, 16.5, 39.9)

    fbg = (
        5.15
        + 0.014 * (tanshi - 36)
        + 0.055 * (bmi - 24)
        + 0.03 * (age_grp - 3)
        + rng.normal(0, 0.75, size=n)
    )
    fbg = np.clip(fbg, 3.6, 13.5)

    ua = (
        310
        + 1.4 * (tanshi - 36)
        + 18 * sex
        + 8 * drink
        + rng.normal(0, 55, size=n)
    )
    ua = np.clip(ua, 155, 640).astype(int)

    # 血脂：乘性尺度 + 整体平移，便于把「规则阳性率」校准到目标区间
    def lipids(scale: float, shift: float) -> tuple[np.ndarray, ...]:
        tg = (
            1.38
            + shift
            + scale * (0.022 * (tanshi - 36) + 0.07 * (bmi - 24))
            + rng.lognormal(0, 0.2, size=n)
        )
        tg = np.clip(tg, 0.45, 8.5)
        tc = (
            4.55
            + shift * 0.85
            + scale * (0.012 * (tanshi - 36) + 0.26 * (tg - 1.55) / 2.2)
            + rng.normal(0, 0.4, size=n)
        )
        tc = np.clip(tc, 2.6, 9.2)
        ldl = (
            2.55
            + shift * 0.55
            + 0.4 * (tc - 4.4) * scale
            + scale * 0.07 * (tanshi - 36) / 15
            + rng.normal(0, 0.3, size=n)
        )
        ldl = np.clip(ldl, 0.85, 6.8)
        hdl = (
            1.32
            - 0.04 * shift
            - scale * 0.009 * (tanshi - 36)
            - 0.02 * (bmi - 24)
            - 0.11 * sex
            + rng.normal(0, 0.15, size=n)
        )
        hdl = np.clip(hdl, 0.55, 2.75)
        return tg, tc, ldl, hdl

    # 预抽随机数：体质微扰 logit 中的噪声固定，避免校准 shift 时重复抽样
    extra_noise = rng.normal(0, 0.18, size=n)
    u_flip0 = rng.random(n)
    u_flip1 = rng.random(n)
    u_label = rng.random(n)

    scale = 1.15
    shift = 0.0
    rule_target = min(0.985, max(p.hyper_rate_target * 1.12, p.hyper_rate_target + 0.06))

    def apply_hyper_jitter(hyper0: np.ndarray) -> np.ndarray:
        ts_std = (tanshi - tanshi.mean()) / (tanshi.std() + 1e-6)
        extra = sigmoid(
            p.or_tanshi_logit * ts_std
            - 0.12 * (pinghe - pinghe.mean()) / (pinghe.std() + 1e-6)
            + 0.06 * (qixu - qixu.mean()) / (qixu.std() + 1e-6)
            + extra_noise
        )
        h = hyper0.copy()
        h = np.where((u_flip0 < extra * 0.10) & (h == 0), 1, h)
        h = np.where((u_flip1 < (1 - extra) * 0.03) & (h == 1), 0, h)
        if p.label_noise > 0:
            h = np.where(u_label < p.label_noise, 1 - h, h)
        return h

    # 先搜 scale（规则阳性率）
    lo_s, hi_s = 0.25, 5.0
    for _ in range(28):
        scale = (lo_s + hi_s) / 2
        tg, tc, ldl, hdl = lipids(scale, shift)
        hyp = dyslipidemia_rule(sex, tc, tg, ldl, hdl, p).mean()
        if hyp < rule_target:
            lo_s = scale
        else:
            hi_s = scale
    scale = float((lo_s + hi_s) / 2)
    tg, tc, ldl, hdl = lipids(scale, shift)
    # 再搜 shift，使「规则 + 体质微扰 + 标签噪声」后的阳性率贴近 hyper_rate_target
    lo_sh, hi_sh = -0.2, 2.0
    for _ in range(30):
        shift = (lo_sh + hi_sh) / 2
        tg, tc, ldl, hdl = lipids(scale, shift)
        hyper0 = dyslipidemia_rule(sex, tc, tg, ldl, hdl, p)
        hyp_f = apply_hyper_jitter(hyper0).mean()
        if hyp_f < p.hyper_rate_target:
            lo_sh = shift
        else:
            hi_sh = shift
    shift = float((lo_sh + hi_sh) / 2)
    tg, tc, ldl, hdl = lipids(scale, shift)
    hyper = apply_hyper_jitter(dyslipidemia_rule(sex, tc, tg, ldl, hdl, p))

    subtype = lipid_subtype(sex, tc, tg, ldl, hdl, p)

    # ADL / IADL：总分与年龄、气虚、痰湿相关；再拆分分项
    adl_total = np.clip(
        np.round(
            26
            - 0.55 * (age_grp - 3)
            - 0.08 * (qixu - 24)
            - 0.04 * (tanshi - 36)
            + rng.normal(0, 3.2, size=n)
        ),
        6,
        30,
    ).astype(int)
    iadl_total = np.clip(
        np.round(
            20
            - 0.5 * (age_grp - 3)
            - 0.06 * (qixu - 24)
            - 0.03 * (tanshi - 36)
            + rng.normal(0, 4.0, size=n)
        ),
        0,
        40,
    ).astype(int)

    adl_mat = np.stack(
        [split_integer_total(rng, int(adl_total[i]), 5, vmax=10, min_each=0) for i in range(n)]
    )
    iadl_mat = np.stack(
        [split_integer_total(rng, int(iadl_total[i]), 5, vmax=10, min_each=0) for i in range(n)]
    )

    act = adl_total + iadl_total

    mat9 = np.column_stack([scores[nm] for nm in NAMES9])
    tizhi_tag = np.argmax(mat9, axis=1) + 1

    row: dict[str, Any] = {
        "样本ID": np.arange(1, n + 1, dtype=int),
        "体质标签": tizhi_tag,
        **{k: scores[k] for k in NAMES9},
    }
    for j, name in enumerate(ADL_ITEMS):
        row[name] = adl_mat[:, j].astype(int)
    row["ADL总分"] = adl_total
    for j, name in enumerate(IADL_ITEMS):
        row[name] = iadl_mat[:, j].astype(int)
    row["IADL总分"] = iadl_total
    row["活动量表总分（ADL总分+IADL总分）"] = act
    row.update(
        {
            "HDL-C（高密度脂蛋白）": np.round(hdl, 4),
            "LDL-C（低密度脂蛋白）": np.round(ldl, 4),
            "TG（甘油三酯）": np.round(tg, 4),
            "TC（总胆固醇）": np.round(tc, 4),
            "空腹血糖": np.round(fbg, 4),
            "血尿酸": ua,
            "BMI": np.round(bmi, 4),
            "高血脂症二分类标签": hyper.astype(int),
            "血脂异常分型标签（确诊病例）": subtype,
            "年龄组": age_grp.astype(int),
            "性别": sex.astype(int),
            "吸烟史": smoke.astype(int),
            "饮酒史": drink.astype(int),
        }
    )

    df = pd.DataFrame(row)
    df = df[COLS]

    meta: dict[str, Any] = {
        "generator": "simulate_tcm_lipid_data.py refined",
        "params": asdict(p),
        "lipid_scale_calibrated": float(scale),
        "lipid_shift_calibrated": float(shift),
        "marginal_hyperlipidemia": float(df["高血脂症二分类标签"].mean()),
        "spearman_tanshi_hyperlipid": float(
            df["痰湿质"].corr(df["高血脂症二分类标签"], method="spearman")
        ),
        "rule_agreement_note": "高血脂 primarily from lab thresholds + small residual from constitution logit + label_noise",
    }
    return df, meta


def quality_report(df: pd.DataFrame) -> str:
    lines = [
        "=== 内嵌一致性 ===",
        f"行数: {len(df)}",
    ]
    s_adl = df[ADL_ITEMS].sum(axis=1)
    s_iadl = df[IADL_ITEMS].sum(axis=1)
    ok_adl = (s_adl == df["ADL总分"]).all()
    ok_iadl = (s_iadl == df["IADL总分"]).all()
    ok_act = (df["活动量表总分（ADL总分+IADL总分）"] == df["ADL总分"] + df["IADL总分"]).all()
    lines.append(f"ADL分项和=ADL总分: {ok_adl} (违反行数={(~s_adl.eq(df['ADL总分'])).sum()})")
    lines.append(f"IADL分项和=IADL总分: {ok_iadl} (违反行数={(~s_iadl.eq(df['IADL总分'])).sum()})")
    lines.append(f"活动量=ADL+IADL: {ok_act}")
    lines.append(f"ADL分项越界(>10): {(df[ADL_ITEMS]>10).any().any()}")
    lines.append(f"IADL分项越界(>10): {(df[IADL_ITEMS]>10).any().any()}")
    lines.append("")
    lines.append("=== 体质标签 vs argmax(九维) ===")
    mat = df[NAMES9].values
    arg = np.argmax(mat, axis=1) + 1
    agree = (df["体质标签"].values == arg).mean()
    lines.append(f"一致率: {agree:.4f}（生成器设计为一致，应≈1）")
    lines.append("")
    lines.append("=== 描述统计（节选）===")
    lines.append(
        df[NAMES9 + ["TG（甘油三酯）", "TC（总胆固醇）", "BMI", "高血脂症二分类标签"]]
        .describe()
        .to_string()
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="精致版中医体质-血脂合成数据")
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--or-tanshi-logit",
        type=float,
        default=0.55,
        help="痰湿 1SD 对额外风险的 logit 强度（叠加在血脂规则之上，宜 0.3–0.8）",
    )
    ap.add_argument("--hyper-rate", type=float, default=0.75, help="目标边际高血脂阳性率（约，会尽力校准）")
    ap.add_argument("--label-noise", type=float, default=0.02, help="随机翻转结局标签比例")
    ap.add_argument("--tc-thr", type=float, default=5.2)
    ap.add_argument("--tg-thr", type=float, default=1.7)
    ap.add_argument("--ldl-thr", type=float, default=3.4)
    ap.add_argument("--hdl-male", type=float, default=1.0)
    ap.add_argument("--hdl-female", type=float, default=1.3)
    ap.add_argument("-o", "--output", type=str, default="模拟数据_精致版_体质血脂.xlsx")
    args = ap.parse_args()

    p = SimParams(
        n=args.n,
        seed=args.seed,
        or_tanshi_logit=args.or_tanshi_logit,
        hyper_rate_target=args.hyper_rate,
        label_noise=args.label_noise,
        tc_thr=args.tc_thr,
        tg_thr=args.tg_thr,
        ldl_thr=args.ldl_thr,
        hdl_male=args.hdl_male,
        hdl_female=args.hdl_female,
    )

    df, meta = simulate(p)
    out_xlsx = ROOT / args.output
    out_json = ROOT / (pathlib.Path(args.output).stem + "_元数据.json")
    out_qc = ROOT / (pathlib.Path(args.output).stem + "_质量校验.txt")

    df.to_excel(out_xlsx, index=False)
    out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    out_qc.write_text(quality_report(df), encoding="utf-8")

    print("Excel:", out_xlsx)
    print("元数据:", out_json)
    print("校验:", out_qc)
    print(
        json.dumps(
            {
                k: meta[k]
                for k in (
                    "marginal_hyperlipidemia",
                    "spearman_tanshi_hyperlipid",
                    "lipid_scale_calibrated",
                    "lipid_shift_calibrated",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
