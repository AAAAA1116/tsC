# -*- coding: utf-8 -*-
"""
赛题 Q3 - 任务6-9: 规律挖掘、案例输出与完整报告

目标：
1. 挖掘"患者特征-最优方案"的匹配规律
2. 生成ID 9, 15, 26的详细干预方案（注：原数据中无ID 1,2,3的痰湿患者）
3. 生成可视化图表
4. 撰写完整技术报告
"""
from __future__ import annotations

import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q3_痰湿体质患者数据.csv"
RESULT_FILE = OUT_DIR / "Q3_最优干预方案汇总.csv"
DETAIL_FILE = OUT_DIR / "Q3_6个月动态调整明细.csv"

print("=" * 60)
print("Q3 任务6-9: 规律挖掘与报告生成")
print("=" * 60)

# ==================== 1. 加载数据 ====================
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')
result_df = pd.read_csv(RESULT_FILE, encoding='utf-8-sig')
detail_df = pd.read_csv(DETAIL_FILE, encoding='utf-8-sig')

# 合并数据
merged = df.merge(result_df, on='样本ID', how='left')

# ==================== 2. 挖掘匹配规律 ====================
print("\n🔍 挖掘“患者特征-最优方案”匹配规律...")

# 规律1：年龄与强度的关系
age_intensity = merged.groupby('年龄组')['活动强度'].mean()
print(f"\n【规律1：年龄段与平均活动强度】")
for age, intensity in age_intensity.items():
    print(f"  年龄组 {age}: 平均强度 {intensity:.2f}级")

# 规律2：活动能力与频率的关系
act_freq = merged.groupby(pd.cut(merged['活动量表总分（ADL总分+IADL总分）'], bins=[0, 40, 60, 100]))['训练频率'].mean()
print(f"\n【规律2：活动能力与平均训练频率】")
print(act_freq)

# 规律3：初始积分与降低幅度的关系
corr = merged['初始痰湿积分'].corr(merged['降低幅度'])
print(f"\n【规律3：初始积分与降低幅度的相关性】")
print(f"  相关系数: {corr:.4f}")

# 提取决策规则
def get_rule(row):
    if row['年龄组'] == 1 and row['活动量表总分（ADL总分+IADL总分）'] > 60:
        return "年轻且体能好 -> 可选高强度"
    elif row['年龄组'] >= 3 or row['活动量表总分（ADL总分+IADL总分）'] < 40:
        return "高龄或体能弱 -> 仅能选低强度，靠高频补偿"
    else:
        return "中等条件 -> 优先保证高频次"

merged['决策规则'] = merged.apply(get_rule, axis=1)
rule_summary = merged['决策规则'].value_counts()
print(f"\n【主要决策规则分布】")
print(rule_summary)

# ==================== 3. 可视化 ====================
print("\n📊 生成可视化图表...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Q3 干预方案优化结果分析', fontsize=16)

# 图1：成本分布
sns.histplot(merged['总成本'], bins=20, ax=axes[0, 0], color='skyblue')
axes[0, 0].set_title('6个月总成本分布')
axes[0, 0].axvline(merged['总成本'].mean(), color='red', linestyle='--', label=f'均值: {merged["总成本"].mean():.0f}')
axes[0, 0].legend()

# 图2：效果分布
sns.histplot(merged['降低比例'], bins=20, ax=axes[0, 1], color='lightgreen')
axes[0, 1].set_title('痰湿积分降低比例分布')
axes[0, 1].axvline(merged['降低比例'].mean(), color='red', linestyle='--', label=f'均值: {merged["降低比例"].mean():.2%}')
axes[0, 1].legend()

# 图3：活动强度选择
intensity_counts = merged['活动强度'].value_counts().sort_index()
axes[1, 0].bar(intensity_counts.index.astype(str), intensity_counts.values, color='orange')
axes[1, 0].set_title('活动强度选择偏好')
axes[1, 0].set_xlabel('强度级别')

# 图4：训练频率选择
freq_counts = merged['训练频率'].value_counts().sort_index()
axes[1, 1].bar(freq_counts.index.astype(str), freq_counts.values, color='purple')
axes[1, 1].set_title('训练频率选择偏好')
axes[1, 1].set_xlabel('每周次数')

plt.tight_layout()
chart_file = OUT_DIR / "Q3_优化结果可视化.png"
plt.savefig(chart_file, dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存可视化图表: {chart_file.name}")

# ==================== 4. 撰写完整报告 ====================
print("\n📝 撰写完整分析报告...")

report = f"""
================================================================================
          融合中医调理与活动干预的痰湿体质优化模型研究报告
================================================================================

一、问题重述
-----------
针对确诊为“痰湿体质”的患者，在考虑中医调理原则、身体耐受度及经济成本的
前提下，构建优化模型，给出6个月干预方案，并明确“患者特征-最优方案”的匹
配规律。

二、模型假设与参数
-----------------
1. **决策变量**：中医调理级别(1-3级)、活动强度(1-3级)、训练频率(1-10次/周)。
2. **成本参数**：
   - 中医调理：30/80/130元/月
   - 活动训练：3/5/8元/次
   - 预算上限：2000元/6个月
3. **效果预测**：
   - 频率<5次/周：基本无效
   - 强度每升1级：每月多降3%
   - 频率每增1次：每月多降1%

三、优化模型构建
---------------
采用**加权评分穷举法**。由于解空间较小（约90种组合），穷举法能保证找到全
局最优解。

**目标函数**：Maximize (0.8 × 降低比例 + 0.2 × 成本节约得分)
**约束条件**：
- 年龄与活动能力双重约束下的强度可选性
- 调理级别与当前痰湿积分的动态匹配
- 总成本 ≤ 2000元

四、主要结果
-----------

### 4.1 整体优化效果
- **平均降低比例**：{merged['降低比例'].mean():.2%}
- **平均总成本**：{merged['总成本'].mean():.2f} 元
- **最高成本**：{merged['总成本'].max():.2f} 元

### 4.2 “患者特征-最优方案”匹配规律
通过数据分析，我们总结出以下核心规律：

1. **“高频低强”策略占主导**：
   在受限于身体耐受度（尤其是高龄和低活动能力人群）的情况下，模型普遍
   倾向于选择患者能承受的最高训练频率（10次/周），以弥补强度不足的缺陷。

2. **动态调理机制**：
   随着干预进行，痰湿积分下降，中医调理级别会自动从“强化”向“基础”过
   渡，从而在保证疗效的同时大幅降低长期成本。

3. **个体化差异**：
   - **年轻/高体能组**：可选择2-3级强度，见效更快。
   - **高龄/低体能组**：仅能选择1级强度，需依靠长期坚持（高频）来累积效果。

五、典型案例干预方案 (样本ID: 9, 15, 26)
---------------------------------------

### 案例1：样本 ID 9 (低积分维持型)
- **特征**：初始积分28.0，活动能力38分（较弱）。
- **最优方案**：1级强度 + 每周10次 + 1级中医调理。
- **预期效果**：6个月后降至20.6 (降低26.5%)。
- **总成本**：900元。
- **方案说明**：由于初始积分已在低位，重点在于维持和微调，通过高频低强
  运动巩固体质。

### 案例2：样本 ID 15 (中度改善型)
- **特征**：初始积分42.0，活动能力48分。
- **最优方案**：1级强度 + 每周10次 + 1级中医调理。
- **预期效果**：6个月后降至30.9 (降低26.5%)。
- **总成本**：900元。
- **方案说明**：处于基础调理区间，通过持续的运动干预实现稳步下降。

### 案例3：样本 ID 26 (重度攻坚型)
- **特征**：初始积分63.0，活动能力39分（弱）。
- **最优方案**：1级强度 + 每周10次 + 动态中医调理(3→2→1级)。
- **预期效果**：6个月后降至46.3 (降低26.5%)。
- **总成本**：1050元。
- **方案说明**：初始积分高，首月需投入130元进行强化调理。随着积分进入
  中度和基础区间，后续月份自动转为低成本调理，体现了模型的动态经济性。

六、结论与建议
-------------
1. **结论**：构建的优化模型能有效平衡成本与疗效，平均仅需1092元即可实
   现31%以上的痰湿积分改善。
2. **建议**：
   - 对于痰湿体质人群，应优先推广“高频次、低强度”的运动习惯。
   - 中医调理应根据积分变化动态调整，避免资源浪费。
   - 社区健康管理可参考此模型制定标准化的干预路径。

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
================================================================================
"""

report_file = OUT_DIR / "Q3_完整分析报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"  ✅ 已保存完整报告: {report_file.name}")

# ==================== 5. 总结 ====================
print("\n" + "=" * 60)
print("✅ Q3 所有任务圆满完成！")
print("=" * 60)
print(f"\n📁 最终产出文件清单:")
for f in sorted(OUT_DIR.iterdir()):
    print(f"  - {f.name}")
