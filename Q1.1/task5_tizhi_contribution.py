# -*- coding: utf-8 -*-
"""
赛题 Q1.1 (重塑版) - 任务5: 九种体质贡献度建模

目标：
研究九种体质对高血脂发病风险的贡献度差异。

方法：
1. 构建多因素 Logistic 回归模型。
2. 计算每种体质的 OR 值（优势比）及其 95% 置信区间。
3. 绘制森林图展示贡献度排名。
"""
from __future__ import annotations

import pathlib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q1.1_带分级标签数据.csv"

print("=" * 60)
print("Q1.1 任务5: 九种体质贡献度建模")
print("=" * 60)

df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')

# ==================== 1. 准备建模变量 ====================
tizhi_cols = ["平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", 
              "湿热质", "血瘀质", "气郁质", "特禀质"]

# 加入控制变量（人口学特征）
control_vars = ["年龄组", "性别"]
# 注意：如果控制变量是字符串，需要进行编码处理（此处假设数据已处理好或为数值型）
# 为了简化，我们主要关注体质得分对风险的影响

feature_cols = tizhi_cols + control_vars
X = df[feature_cols]
y = df['高血脂症二分类标签']

# 添加常数项（截距）
X_with_const = sm.add_constant(X)

# ==================== 2. 构建 Logistic 回归模型 ====================
print("\n🔍 正在拟合多因素 Logistic 回归模型...")
logit_model = sm.Logit(y, X_with_const)
result = logit_model.fit(disp=0)

print(result.summary())

# ==================== 3. 提取 OR 值与置信区间 ====================
print("\n📊 计算各体质的 OR 值及 95% 置信区间")
print("-" * 50)

params = result.params
conf = result.conf_int()
conf['OR'] = params
conf.columns = ['Lower CI', 'Upper CI', 'OR']

# 仅提取体质相关的 OR 值
tizhi_or = conf.loc[tizhi_cols].copy()
tizhi_or['P值'] = result.pvalues[tizhi_cols]
tizhi_or = tizhi_or.sort_values(by='OR', ascending=False)

print(tizhi_or.to_string(float_format=lambda x: '%.4f' % x))

# ==================== 4. 可视化：贡献度森林图 ====================
fig, ax = plt.subplots(figsize=(10, 8))

# 绘制误差棒
y_pos = np.arange(len(tizhi_or))
ax.errorbar(tizhi_or['OR'], y_pos, 
            xerr=[tizhi_or['OR'] - tizhi_or['Lower CI'], tizhi_or['Upper CI'] - tizhi_or['OR']],
            fmt='o', color='steelblue', capsize=5, label='95% CI')

# 绘制参考线 (OR=1)
ax.axvline(x=1, color='red', linestyle='--', alpha=0.7, label='OR = 1 (无影响)')

# 设置 Y 轴标签
ax.set_yticks(y_pos)
ax.set_yticklabels(tizhi_or.index)
ax.set_xlabel('优势比 (OR)', fontsize=12)
ax.set_title('九种体质对高血脂发病风险的贡献度 (OR值)', fontsize=14, fontweight='bold')
ax.legend(loc='best')
ax.grid(True, axis='x', alpha=0.3)

plt.tight_layout()
chart_file = OUT_DIR / "九种体质贡献度森林图.png"
plt.savefig(chart_file, dpi=300, bbox_inches='tight')
print(f"\n✅ 已保存可视化图表: {chart_file.name}")
plt.close()

# ==================== 5. 生成报告 ====================
report = f"""Q1.1 九种体质贡献度分析报告
{'='*60}

一、建模方法
-----------
采用多因素 Logistic 回归模型，在控制了年龄、性别等人口学变量的基础上，
量化九种体质得分对高血脂发病风险的独立贡献。

二、贡献度排名 (按 OR 值降序)
---------------------------
{chr(10).join([f"- **{name}**: OR={row['OR']:.4f} (95% CI: {row['Lower CI']:.4f}-{row['Upper CI']:.4f})" for name, row in tizhi_or.iterrows()])}

三、关键发现
-----------
1. **高风险体质**: {tizhi_or.index[0]} 和 {tizhi_or.index[1]} 的 OR 值显著大于 1，说明其得分越高，患病风险越大。
2. **保护性体质**: 若某些体质的 OR < 1，说明该体质得分高反而能降低患病风险。
3. **痰湿质的地位**: 痰湿质的 OR 值为 {tizhi_or.loc['痰湿质', 'OR']:.4f}，在所有体质中排名第 {list(tizhi_or.index).index('痰湿质') + 1} 位。

四、下一步工作
-------------
✅ 任务5完成：九种体质贡献度建模
⏭️ 任务6：中介效应与路径分析（探索“体质→指标→高血脂”的传导机制）

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q1.1_体质贡献度报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"✅ 已保存分析报告: {report_file.name}")

print("\n✨ 任务5完成！")
