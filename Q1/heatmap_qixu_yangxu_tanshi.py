# -*- coding: utf-8 -*-
"""气虚质、阳虚质、痰湿质与主要指标的相关性热力图"""
import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

root = pathlib.Path(__file__).resolve().parent
img_dir = root / "图片"
img_dir.mkdir(parents=True, exist_ok=True)
(img_dir / "不用的").mkdir(parents=True, exist_ok=True)

xlsx_files = [f for f in root.glob("*.xlsx") if not f.name.startswith("~$")]
if not xlsx_files:
    raise SystemExit("未找到 xlsx 文件")
data_path = max(xlsx_files, key=lambda f: f.stat().st_mtime)

df = pd.read_excel(data_path)
cols = list(df.columns)

# 按附件列顺序：平和、气虚、阳虚、阴虚、痰湿、湿热、血瘀、气郁、特禀
idx = {
    "平和质": 2,
    "气虚质": 3,
    "阳虚质": 4,
    "阴虚质": 5,
    "痰湿质": 6,
    "湿热质": 7,
    "血瘀质": 8,
    "气郁质": 9,
    "特禀质": 10,
    "ADL总分": 16,
    "IADL总分": 22,
    "活动量表总分": 23,
    "HDL-C": 24,
    "LDL-C": 25,
    "TG": 26,
    "TC": 27,
    "空腹血糖": 28,
    "血尿酸": 29,
    "BMI": 30,
}

def col_at(i):
    return cols[i]

core = [col_at(idx["气虚质"]), col_at(idx["阳虚质"]), col_at(idx["痰湿质"])]
constitution_all = [col_at(idx[k]) for k in (
    "平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", "湿热质", "血瘀质", "气郁质", "特禀质"
)]
clinical = [
    col_at(idx["活动量表总分"]),
    col_at(idx["BMI"]),
    col_at(idx["TC"]),
    col_at(idx["TG"]),
    col_at(idx["LDL-C"]),
    col_at(idx["HDL-C"]),
    col_at(idx["空腹血糖"]),
    col_at(idx["血尿酸"]),
]

# ---------- 图1：气虚、阳虚、痰湿 三者及与全部体质得分 ----------
sub1 = core + [c for c in constitution_all if c not in core]
sub1_data = df[sub1].apply(pd.to_numeric, errors="coerce")
corr1 = sub1_data.corr(method="pearson")
label_map1 = {
    col_at(idx["气虚质"]): "气虚质",
    col_at(idx["阳虚质"]): "阳虚质",
    col_at(idx["痰湿质"]): "痰湿质",
    col_at(idx["平和质"]): "平和质",
    col_at(idx["阴虚质"]): "阴虚质",
    col_at(idx["湿热质"]): "湿热质",
    col_at(idx["血瘀质"]): "血瘀质",
    col_at(idx["气郁质"]): "气郁质",
    col_at(idx["特禀质"]): "特禀质",
}
corr1 = corr1.rename(index=label_map1, columns=label_map1)

# ---------- 图2：气虚、阳虚、痰湿 × 活动与代谢指标 ----------
sub2_cols = core + clinical
sub2_data = df[sub2_cols].apply(pd.to_numeric, errors="coerce")
corr2 = sub2_data.corr(method="pearson")
label_map2 = {
    col_at(idx["气虚质"]): "气虚质",
    col_at(idx["阳虚质"]): "阳虚质",
    col_at(idx["痰湿质"]): "痰湿质",
    col_at(idx["活动量表总分"]): "活动量表总分",
    col_at(idx["BMI"]): "BMI",
    col_at(idx["TC"]): "TC",
    col_at(idx["TG"]): "TG",
    col_at(idx["LDL-C"]): "LDL-C",
    col_at(idx["HDL-C"]): "HDL-C",
    col_at(idx["空腹血糖"]): "空腹血糖",
    col_at(idx["血尿酸"]): "血尿酸",
}
corr2 = corr2.rename(index=label_map2, columns=label_map2)

# 只保留「气虚、阳虚、痰湿」为行，全部列为列（便于阅读横向关联）
corr2_block = corr2.loc[["气虚质", "阳虚质", "痰湿质"], :]

out1 = img_dir / "热力图_气虚阳虚痰湿_体质间相关.png"
out2 = img_dir / "热力图_气虚阳虚痰湿_与临床指标相关.png"

fig1, ax1 = plt.subplots(figsize=(10, 8))
sns.heatmap(
    corr1,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    ax=ax1,
)
ax1.set_title("气虚质、阳虚质、痰湿质与各体质得分 Pearson 相关", fontsize=14)
plt.tight_layout()
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close(fig1)

fig2, ax2 = plt.subplots(figsize=(12, 4))
sns.heatmap(
    corr2_block,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    ax=ax2,
)
ax2.set_title("气虚质 / 阳虚质 / 痰湿质 与活动量及血脂代谢指标 Pearson 相关", fontsize=14)
plt.tight_layout()
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig2)

# 合并一张图（上下排列）
fig, axes = plt.subplots(2, 1, figsize=(10, 12))
sns.heatmap(
    corr1,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    ax=axes[0],
)
axes[0].set_title("体质得分间相关（含气虚、阳虚、痰湿）", fontsize=13)
sns.heatmap(
    corr2_block,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    ax=axes[1],
)
axes[1].set_title("气虚 / 阳虚 / 痰湿 与活动及代谢指标", fontsize=13)
plt.tight_layout()
out3 = img_dir / "热力图_气虚阳虚痰湿_合并.png"
fig.savefig(out3, dpi=150, bbox_inches="tight")
plt.close(fig)

print("数据文件:", data_path)
print("输出目录:", img_dir)
print("已保存:", out1.name, out2.name, out3.name)
