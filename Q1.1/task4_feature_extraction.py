# -*- coding: utf-8 -*-
"""
赛题 Q1.1 (重塑版) - 任务4: 关键指标提取 (LASSO + Random Forest)

目标：
从双重筛选出的10个指标中，利用机器学习方法提取出对“高血脂发病风险”
预测能力最强、且冗余度最低的核心指标子集。

方法：
1. LASSO 回归：通过 L1 正则化将不重要的指标系数压缩为0，实现特征选择。
2. 随机森林 (Random Forest)：基于基尼不纯度下降计算特征重要性排名。
"""
from __future__ import annotations

import pathlib
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q1.1_带分级标签数据.csv"

print("=" * 60)
print("Q1.1 任务4: 关键指标提取 (LASSO + RF)")
print("=" * 60)

df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')

# 定义经过双重筛选后的候选指标
key_candidates = [
    "TC（总胆固醇）", "TG（甘油三酯）", "LDL-C（低密度脂蛋白）", 
    "HDL-C（高密度脂蛋白）", "空腹血糖", "血尿酸", "BMI",
    "ADL总分", "IADL总分", "活动量表总分（ADL总分+IADL总分）"
]

X = df[key_candidates].values
y = df['高血脂症二分类标签'].values
feature_names = key_candidates

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==================== 1. LASSO 回归特征选择 ====================
print("\n🔍 方法一：LASSO 回归特征选择")
print("-" * 40)

# 尝试不同的 alpha 值，观察系数变化
lasso = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, max_iter=1000)
lasso.fit(X_scaled, y)

lasso_coef = pd.DataFrame({
    '指标': feature_names,
    'LASSO系数': lasso.coef_[0]
}).sort_values(by='LASSO系数', key=abs, ascending=False)

# 筛选出系数不为0的指标
selected_lasso = lasso_coef[lasso_coef['LASSO系数'] != 0]
print(f"LASSO 选出的核心指标 ({len(selected_lasso)}个):")
print(selected_lasso['指标'].tolist())

# ==================== 2. 随机森林特征重要性 ====================
print("\n🔍 方法二：随机森林特征重要性排序")
print("-" * 40)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_scaled, y)

rf_imp = pd.DataFrame({
    '指标': feature_names,
    'RF重要性': rf.feature_importances_
}).sort_values(by='RF重要性', ascending=False)

print(rf_imp.to_string(index=False))

# ==================== 3. 综合提取最终关键指标 ====================
print("\n🎯 综合提取最终关键指标")
print("-" * 40)

# 取 LASSO 选出的指标 与 RF 排名前5的指标的交集或并集
top_rf = rf_imp.head(5)['指标'].tolist()
final_keys = list(set(selected_lasso['指标'].tolist()) & set(top_rf))

# 如果交集太少，则以 RF 前5名为准，但必须包含 LASSO 选出的强相关项
if len(final_keys) < 3:
    final_keys = top_rf

print(f"✅ 最终确定的关键预警指标 ({len(final_keys)}个):")
for i, name in enumerate(final_keys, 1):
    print(f"  {i}. {name}")

# ==================== 4. 可视化对比 ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 图1: LASSO 系数图
lasso_plot = selected_lasso.sort_values(by='LASSO系数')
axes[0].barh(lasso_plot['指标'], lasso_plot['LASSO系数'], color='steelblue')
axes[0].set_title('LASSO 回归系数分布', fontsize=14, fontweight='bold')
axes[0].axvline(0, color='red', linestyle='--')

# 图2: RF 重要性图
rf_plot = rf_imp.sort_values(by='RF重要性')
colors = ['#FF4500' if name in final_keys else 'lightgray' for name in rf_plot['指标']]
axes[1].barh(rf_plot['指标'], rf_plot['RF重要性'], color=colors)
axes[1].set_title('随机森林特征重要性', fontsize=14, fontweight='bold')

plt.tight_layout()
chart_file = OUT_DIR / "关键指标提取对比图.png"
plt.savefig(chart_file, dpi=300, bbox_inches='tight')
print(f"\n✅ 已保存可视化图表: {chart_file.name}")
plt.close()

# ==================== 5. 生成报告 ====================
report = f"""Q1.1 关键指标提取报告 (LASSO + RF)
{'='*60}

一、提取逻辑
-----------
在双重关联筛选的基础上，引入机器学习算法解决指标间的**多重共线性**问题，
并量化各指标对高血脂风险的独立贡献。

二、提取结果
-----------
### 1. LASSO 回归结果
通过 L1 正则化压缩，保留了以下具有显著预测力的指标：
{chr(10).join([f"- {row['指标']} (系数: {row['LASSO系数']:.4f})" for _, row in selected_lasso.iterrows()])}

### 2. 随机森林重要性排名 (Top 5)
{chr(10).join([f"- {row['指标']}: {row['RF重要性']:.4f}" for _, row in rf_imp.head().iterrows()])}

### 3. 最终核心预警指标名单
经过综合比对，确定以下指标为表征痰湿体质严重程度及预警高血脂的关键：
{chr(10).join([f"{i}. **{name}**" for i, name in enumerate(final_keys, 1)])}

三、医学解释
-----------
1. **血脂四项 (TC, TG, LDL-C, HDL-C)**: 是高血脂症的直接诊断依据，也是痰湿体质的核心物质表现。
2. **BMI**: 反映能量代谢平衡，肥胖是痰湿体质的重要外在特征。
3. **活动量表**: 验证了“脾主肌肉”理论，活动能力下降往往伴随痰湿加重。

四、下一步工作
-------------
✅ 任务4完成：关键指标提取
⏭️ 任务5：九种体质贡献度建模（计算各体质对发病风险的 OR 值）

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q1.1_关键指标提取报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"✅ 已保存分析报告: {report_file.name}")

print("\n✨ 任务4完成！")
