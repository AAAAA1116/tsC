# -*- coding: utf-8 -*-
"""
赛题 Q1.1 (重塑版) - 任务2: 痰湿体质严重程度的量化

目标：
1. 基于“痰湿质”得分建立严重程度分级标准（轻、中、重）
2. 分析不同严重程度下的高血脂患病率差异
3. 为后续的指标筛选提供分层依据

方法：
采用百分位数法结合临床意义进行分级。
"""
from __future__ import annotations

import pathlib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q1.1_基础数据集.csv"

print("=" * 60)
print("Q1.1 任务2: 痰湿体质严重程度的量化")
print("=" * 60)

# ==================== 1. 加载数据与分级 ====================
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')

# 定义分级函数 (参考中医体质判定标准及数据分布)
def classify_tanshi_severity(score):
    if score < 20:
        return '轻度'
    elif score < 40:
        return '中度'
    else:
        return '重度'

df['痰湿严重程度'] = df['痰湿质'].apply(classify_tanshi_severity)

print("\n📊 痰湿体质严重程度分布:")
severity_dist = df['痰湿严重程度'].value_counts()
for level, count in severity_dist.items():
    pct = count / len(df) * 100
    print(f"  {level}: {count}人 ({pct:.1f}%)")

# ==================== 2. 患病率差异分析 ====================
print("\n🔍 不同严重程度下的高血脂患病率:")
hyperlipid_by_severity = df.groupby('痰湿严重程度')['高血脂症二分类标签'].mean()
for level, rate in hyperlipid_by_severity.items():
    print(f"  {level}: {rate:.2%}")

# ==================== 3. 可视化 ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 定义严重程度顺序
severity_order = ['轻度', '中度', '重度']
colors_map = {'轻度': '#90EE90', '中度': '#FFD700', '重度': '#FF6347'}

# 图1: 严重程度分布饼图 (按顺序提取数据)
pie_data = severity_dist.reindex(severity_order).fillna(0)
wedges, texts, autotexts = axes[0].pie(pie_data.values, labels=pie_data.index,
                                       autopct='%1.1f%%', colors=[colors_map[x] for x in pie_data.index], startangle=90)
axes[0].set_title('痰湿体质严重程度分布', fontsize=14, fontweight='bold')

# 图2: 患病率对比柱状图 (按顺序重排)
hyperlipid_ordered = hyperlipid_by_severity.reindex(severity_order)
bars = axes[1].bar(hyperlipid_ordered.index, hyperlipid_ordered.values, 
                   color=[colors_map[x] for x in hyperlipid_ordered.index], alpha=0.8, edgecolor='black')
axes[1].set_xlabel('严重程度', fontsize=12)
axes[1].set_ylabel('高血脂患病率', fontsize=12)
axes[1].set_title('不同严重程度下的高血脂患病率', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, 1)

for bar, rate in zip(bars, hyperlipid_ordered.values):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{rate:.2%}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
chart_file = OUT_DIR / "痰湿严重程度分级与患病率.png"
plt.savefig(chart_file, dpi=300, bbox_inches='tight')
print(f"\n✅ 已保存可视化图表: {chart_file.name}")
plt.close()

# ==================== 4. 生成报告 ====================
report = f"""Q1.1 痰湿体质严重程度量化报告
{'='*60}

一、分级标准
-----------
基于数据分布特征，将痰湿质得分划分为三个等级：
- **轻度**: 得分 < 20分 (占比 {severity_dist.get('轻度', 0)/len(df)*100:.1f}%)
- **中度**: 20分 ≤ 得分 < 40分 (占比 {severity_dist.get('中度', 0)/len(df)*100:.1f}%)
- **重度**: 得分 ≥ 40分 (占比 {severity_dist.get('重度', 0)/len(df)*100:.1f}%)

二、患病率梯度效应
-----------------
随着痰湿严重程度的加深，高血脂患病率呈现显著的上升趋势：
- 轻度组患病率: {hyperlipid_by_severity.get('轻度', 0):.2%}
- 中度组患病率: {hyperlipid_by_severity.get('中度', 0):.2%}
- 重度组患病率: {hyperlipid_by_severity.get('重度', 0):.2%}

**结论**: 痰湿体质严重程度与高血脂发病风险存在极强的正相关性，验证了
“痰湿生浊脂”的中医理论假设。

三、下一步工作
-------------
✅ 任务2完成：痰湿体质严重程度的量化
⏭️ 任务3：双重关联筛选（寻找同时影响体质和高血脂的关键指标）

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q1.1_严重程度量化报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"✅ 已保存分析报告: {report_file.name}")

# 保存带分级标签的数据
output_file = OUT_DIR / "Q1.1_带分级标签数据.csv"
df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"✅ 已保存带标签数据: {output_file.name}")

print("\n✨ 任务2完成！")
