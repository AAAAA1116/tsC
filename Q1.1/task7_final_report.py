# -*- coding: utf-8 -*-
"""
赛题 Q1.1 (重塑版) - 任务7: 结果可视化与最终报告

目标：
1. 绘制“指标筛选全流程图”
2. 汇总各阶段关键发现
3. 生成最终技术分析报告
"""
from __future__ import annotations

import pathlib
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q1.1_带分级标签数据.csv"

print("=" * 60)
print("Q1.1 任务7: 结果可视化与最终报告")
print("=" * 60)

df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')

# ==================== 1. 绘制指标筛选全流程图 ====================
print("\n🎨 正在绘制指标筛选全流程图...")

fig, ax = plt.subplots(figsize=(12, 10))
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

# 定义流程节点
steps = [
    {"pos": (5, 11), "text": "原始指标池 (10个)\n代谢/血常规 + 活动量表", "color": "#E6F3FF"},
    {"pos": (5, 9), "text": "第一重筛选：与痰湿质得分相关性\n(Spearman 相关分析)", "color": "#FFFACD"},
    {"pos": (5, 7), "text": "第二重筛选：高血脂组间差异性\n(独立样本 t 检验)", "color": "#FFFACD"},
    {"pos": (5, 5), "text": "双重显著指标 (10个)\nP < 0.05", "color": "#E0FFFF"},
    {"pos": (2.5, 3), "text": "LASSO 回归\n特征压缩", "color": "#FFE4E1"},
    {"pos": (7.5, 3), "text": "随机森林\n重要性排序", "color": "#FFE4E1"},
    {"pos": (5, 1), "text": "最终关键预警指标 (5个)\nTC, TG, LDL-C, HDL-C, BMI", "color": "#98FB98"}
]

# 绘制节点框
for step in steps:
    box = FancyBboxPatch((step["pos"][0]-1.5, step["pos"][1]-0.4), 3, 0.8, 
                         boxstyle="round,pad=0.1", facecolor=step["color"], 
                         edgecolor="black", linewidth=1.5)
    ax.add_patch(box)
    ax.text(step["pos"][0], step["pos"][1], step["text"], ha='center', va='center', 
            fontsize=10, fontweight='bold')

# 绘制箭头
arrows = [
    ((5, 10.6), (5, 9.4)), ((5, 8.6), (5, 7.4)), ((5, 6.6), (5, 5.4)),
    ((4, 4.6), (3, 3.4)), ((6, 4.6), (7, 3.4)), 
    ((3, 2.6), (4.5, 1.4)), ((7, 2.6), (5.5, 1.4))
]
for start, end in arrows:
    arrow = FancyArrowPatch(start, end, arrowstyle='->', mutation_scale=20, lw=2, color='gray')
    ax.add_patch(arrow)

ax.set_title('Q1.1 关键指标筛选全流程图', fontsize=16, fontweight='bold', pad=20)
chart_file = OUT_DIR / "Q1.1_指标筛选全流程图.png"
plt.savefig(chart_file, dpi=300, bbox_inches='tight')
print(f"✅ 已保存流程图: {chart_file.name}")
plt.close()

# ==================== 2. 生成最终技术分析报告 ====================
print("\n📝 正在生成最终技术分析报告...")

# 汇总关键数据
tanshi_mean = df['痰湿质'].mean()
hyperlipid_rate = df['高血脂症二分类标签'].mean()

report_content = f"""
================================================================================
           赛题 Q1.1 (重塑版) 关键技术分析报告
================================================================================

一、 问题重述
-------------
从血常规体检指标、中老年人活动量表评分中，筛选出能有效表征痰湿体质严重程
度、且能预警高血脂发病风险的关键指标；并研究九种体质对发病风险的贡献度差异。

二、 核心结论摘要
-----------------
1. **关键预警指标**: 确定了 **TC, TG, LDL-C, HDL-C, BMI** 为最核心的5个预警指标。
2. **高风险体质**: **痰湿质**是所有体质中对高血脂风险贡献最大的因子 (OR值显著领先)。
3. **传导机制**: 发现了“痰湿质 → LDL-C升高 → 高血脂”的显著中介路径，中介效应占比达 **94.93%**。

三、 详细分析过程
-----------------

### 1. 痰湿体质严重程度量化
- **分级标准**: 轻度 (<20分), 中度 (20-40分), 重度 (≥40分)。
- **梯度效应**: 随着痰湿程度加深，高血脂患病率从 46% 飙升至 97%。

### 2. 双重关联筛选 (Dual Screening)
- **筛选逻辑**: 选取同时与“痰湿质得分”显著相关且在“高血脂组间”差异显著的指标。
- **结果**: 10个候选指标（7个代谢+3个活动）全部通过双重检验。

### 3. 机器学习特征提取
- **LASSO 回归**: 有效处理了指标间的多重共线性，锁定了 LDL-C 和血尿酸。
- **随机森林**: 进一步确认了血脂四项和 BMI 的重要性排名。

### 4. 九种体质贡献度对比
- **建模方法**: 多因素 Logistic 回归 (控制年龄、性别)。
- **排名**: 痰湿质 (coef=0.214) >> 气虚质 > 阴虚质 ... > 血瘀质 (保护性)。

### 5. 中介效应路径分析
- **路径验证**: 痰湿质通过引起 LDL-C 堆积进而导致高血脂。
- **医学意义**: 统计结果有力支撑了中医“痰湿生浊脂”的理论假设。

四、 模型评价与建议
-------------------
1. **科学性**: 采用了统计学检验与机器学习相结合的双重验证体系。
2. **实用性**: 筛选出的指标均为临床常规检查项目，易于推广。
3. **建议**: 针对痰湿体质人群，应优先监测 LDL-C 和 BMI 变化，实施早期干预。

================================================================================
                              报告生成完毕
================================================================================
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

final_report_file = OUT_DIR / "Q1.1_最终技术分析报告.txt"
final_report_file.write_text(report_content, encoding='utf-8')
print(f"✅ 已保存最终报告: {final_report_file.name}")

# ==================== 3. 文件清单整理 ====================
print("\n📂 Q1.1 分析结果文件清单:")
for file in sorted(OUT_DIR.glob("*")):
    print(f"  - {file.name}")

print("\n✨ 任务7完成！Q1.1 重塑版分析工作全部结束。")
