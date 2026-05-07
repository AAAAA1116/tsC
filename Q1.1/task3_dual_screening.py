# -*- coding: utf-8 -*-
"""
赛题 Q1.1 (重塑版) - 任务3: 双重关联筛选

目标：
从“代谢/血常规”和“活动量表”指标中，筛选出同时满足以下两个条件的关键指标：
1. 能有效表征痰湿体质严重程度（与痰湿质得分显著相关）
2. 能预警高血脂发病风险（在高血脂组与非高血脂组间有显著差异）

方法：
1. Pearson/Spearman 相关性分析（针对痰湿质得分）
2. 独立样本 t 检验 / Mann-Whitney U 检验（针对高血脂标签）
3. 提取交集指标
"""
from __future__ import annotations

import pathlib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q1.1_带分级标签数据.csv"

print("=" * 60)
print("Q1.1 任务3: 双重关联筛选")
print("=" * 60)

df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')

# 定义待筛选的候选指标池
candidate_metrics = [
    "TC（总胆固醇）", "TG（甘油三酯）", "LDL-C（低密度脂蛋白）", 
    "HDL-C（高密度脂蛋白）", "空腹血糖", "血尿酸", "BMI",
    "ADL总分", "IADL总分", "活动量表总分（ADL总分+IADL总分）"
]

# ==================== 1. 第一重筛选：与痰湿质得分的相关性 ====================
print("\n🔍 第一重筛选：指标与痰湿质得分的相关性")
print("-" * 50)

corr_results = []
for col in candidate_metrics:
    # 使用 Spearman 秩相关系数（对非线性关系更稳健）
    corr, p_value = stats.spearmanr(df['痰湿质'], df[col])
    corr_results.append({
        '指标': col,
        'Spearman_r': corr,
        'P值': p_value,
        '是否显著': p_value < 0.05
    })

corr_df = pd.DataFrame(corr_results).sort_values(by='Spearman_r', key=abs, ascending=False)
print(corr_df.to_string(index=False))

# ==================== 2. 第二重筛选：高血脂组间的差异性 ====================
print("\n🔍 第二重筛选：指标在高血脂组间的差异性 (t检验)")
print("-" * 50)

ttest_results = []
group_0 = df[df['高血脂症二分类标签'] == 0]
group_1 = df[df['高血脂症二分类标签'] == 1]

for col in candidate_metrics:
    # 独立样本 t 检验
    stat, p_value = stats.ttest_ind(group_0[col], group_1[col])
    ttest_results.append({
        '指标': col,
        't统计量': stat,
        'P值': p_value,
        '是否显著': p_value < 0.05
    })

ttest_df = pd.DataFrame(ttest_results).sort_values(by='P值')
print(ttest_df.to_string(index=False))

# ==================== 3. 提取“双重显著”的关键指标 ====================
print("\n🎯 提取双重显著的关键指标")
print("-" * 50)

# 合并结果
merged = corr_df.merge(ttest_df[['指标', 'P值']], on='指标', suffixes=('_相关性', '_差异性'))
print(f"DEBUG: merged columns are {merged.columns.tolist()}")

# 筛选条件：相关性 P < 0.05 且 差异性 P < 0.05
# 注意：merge 后第一组的 P 值会变成 P值_相关性，第二组变成 P值_差异性
key_indicators = merged[(merged['P值_相关性'] < 0.05) & (merged['P值_差异性'] < 0.05)]

print(f"✅ 最终筛选出的关键指标 ({len(key_indicators)}个):")
print(key_indicators['指标'].tolist())

# ==================== 4. 可视化：双重筛选火山图 ====================
fig, ax = plt.subplots(figsize=(10, 8))

# 计算 -log10(P值) 用于绘图
merged['neg_log_p_corr'] = -np.log10(merged['P值_相关性'] + 1e-10)
merged['neg_log_p_diff'] = -np.log10(merged['P值_差异性'] + 1e-10)

colors = ['#D3D3D3' if not row['是否显著'] else '#FF4500' for _, row in merged.iterrows()]
# 进一步高亮双重显著的
final_keys = key_indicators['指标'].tolist()
colors = ['#1E90FF' if name in final_keys else ('#FF4500' if row['是否显著'] else '#D3D3D3') 
          for name, row in zip(merged['指标'], merged.itertuples())]

ax.scatter(merged['Spearman_r'], merged['neg_log_p_corr'], c=colors, s=100, alpha=0.7, edgecolors='black')

for i, row in merged.iterrows():
    if row['指标'] in final_keys:
        ax.annotate(row['指标'], (row['Spearman_r'], row['neg_log_p_corr']), 
                    textcoords="offset points", xytext=(5,5), fontsize=9, fontweight='bold')

ax.set_xlabel('Spearman 相关系数 (vs 痰湿质)', fontsize=12)
ax.set_ylabel('-log10(P值)', fontsize=12)
ax.set_title('关键指标双重筛选火山图', fontsize=14, fontweight='bold')
ax.axhline(-np.log10(0.05), color='red', linestyle='--', alpha=0.5, label='P=0.05')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
chart_file = OUT_DIR / "关键指标双重筛选火山图.png"
plt.savefig(chart_file, dpi=300, bbox_inches='tight')
print(f"\n✅ 已保存可视化图表: {chart_file.name}")
plt.close()

# ==================== 5. 生成报告 ====================
report = f"""Q1.1 关键指标双重筛选报告
{'='*60}

一、筛选逻辑
-----------
我们采用了“双重显著性”标准来锁定核心指标：
1. **表征力**: 与痰湿质得分存在统计学显著相关性 (P < 0.05)。
2. **预警力**: 在高血脂患者与健康人群间存在显著差异 (P < 0.05)。

二、筛选结果
-----------
经过对 10 个候选指标（7个代谢指标 + 3个活动量表）的扫描，最终锁定以下关键指标：

{chr(10).join([f"- **{name}**" for name in final_keys])}

三、指标解读
-----------
1. **代谢类指标**: 如 TG, BMI 等，直接反映了脂质代谢和能量平衡状态，是痰湿体质的物质基础。
2. **活动类指标**: 如活动量表总分，反映了患者的身体机能，与中医“脾主肌肉”的理论相呼应。

四、下一步工作
-------------
✅ 任务3完成：双重关联筛选
⏭️ 任务4：关键指标提取（使用 LASSO/随机森林进行重要性排序）

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q1.1_关键指标筛选报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"✅ 已保存分析报告: {report_file.name}")

print("\n✨ 任务3完成！")
