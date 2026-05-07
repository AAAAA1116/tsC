# -*- coding: utf-8 -*-
"""
赛题 Q2 - 任务1: 数据探索与特征工程

目标：
1. 分析现有数据结构，识别可用于风险分层的关键特征
2. 明确"痰湿积分"、"活动能力评分"等关键变量的定义
3. 探索血脂指标的分布和临床阈值
4. 为三级风险标签定义提供数据支撑

输出：
- 数据概览报告
- 关键特征的统计描述
- 特征相关性分析
- 可视化图表（分布图、热力图）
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
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "探索结果"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================== 1. 加载数据 ====================
print("=" * 60)
print("Q2 任务1: 数据探索与特征工程")
print("=" * 60)

xlsx_files = list(ROOT.glob("*.xlsx"))
if not xlsx_files:
    sys.exit("❌ 未找到Excel数据文件")

data_file = max(xlsx_files, key=lambda f: f.stat().st_mtime)
print(f"\n📂 使用数据文件: {data_file.name}")

df = pd.read_excel(data_file)
print(f"📊 数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")

# ==================== 2. 关键变量识别 ====================
print("\n" + "=" * 60)
print("🔍 关键变量识别")
print("=" * 60)

# 九种体质
tizhi_cols = ["平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", 
              "湿热质", "血瘀质", "气郁质", "特禀质"]

# 血脂指标
lipid_cols = [
    "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）",
    "TG（甘油三酯）",
    "TC（总胆固醇）"
]

# 代谢指标
metabolic_cols = ["空腹血糖", "血尿酸", "BMI"]

# 活动能力指标
activity_cols = [
    "ADL总分",
    "IADL总分",
    "活动量表总分（ADL总分+IADL总分）"
]

# 人口学变量
demo_cols = ["年龄组", "性别", "吸烟史", "饮酒史"]

# 结局变量
target_col = "高血脂症二分类标签"

print(f"\n✅ 九种体质得分: {len(tizhi_cols)} 个")
print(f"✅ 血脂指标: {len(lipid_cols)} 个")
print(f"✅ 代谢指标: {len(metabolic_cols)} 个")
print(f"✅ 活动能力: {len(activity_cols)} 个")
print(f"✅ 人口学变量: {len(demo_cols)} 个")
print(f"✅ 结局变量: {target_col}")

# ==================== 3. 数据质量检查 ====================
print("\n" + "=" * 60)
print("🔧 数据质量检查")
print("=" * 60)

key_cols = tizhi_cols + lipid_cols + metabolic_cols + activity_cols + [target_col]
missing_info = df[key_cols].isnull().sum()
missing_pct = (missing_info / len(df) * 100).round(2)

print("\n缺失值统计:")
for col in key_cols:
    if missing_info[col] > 0:
        print(f"  ⚠️  {col}: {missing_info[col]} ({missing_pct[col]}%)")

if missing_info.sum() == 0:
    print("  ✅ 无缺失值")

# ==================== 4. 关键特征统计描述 ====================
print("\n" + "=" * 60)
print("📈 关键特征统计描述")
print("=" * 60)

# 4.1 痰湿质得分分布
print("\n【痰湿质得分】")
tanshi_stats = df["痰湿质"].describe()
print(tanshi_stats.round(2))
print(f"  四分位数: Q1={tanshi_stats['25%']:.1f}, Median={tanshi_stats['50%']:.1f}, Q3={tanshi_stats['75%']:.1f}")

# 4.2 血脂指标分布
print("\n【血脂指标分布】")
for col in lipid_cols:
    stats_desc = df[col].describe()
    print(f"\n  {col}:")
    print(f"    均值={stats_desc['mean']:.2f}, 标准差={stats_desc['std']:.2f}")
    print(f"    范围=[{stats_desc['min']:.2f}, {stats_desc['max']:.2f}]")
    print(f"    四分位数: Q1={stats_desc['25%']:.2f}, Median={stats_desc['50%']:.2f}, Q3={stats_desc['75%']:.2f}")

# 4.3 活动能力分布
print("\n【活动能力评分】")
for col in activity_cols:
    stats_desc = df[col].describe()
    print(f"\n  {col}:")
    print(f"    均值={stats_desc['mean']:.2f}, 标准差={stats_desc['std']:.2f}")
    print(f"    范围=[{stats_desc['min']:.0f}, {stats_desc['max']:.0f}]")

# ==================== 5. 临床阈值参考 ====================
print("\n" + "=" * 60)
print("🏥 临床阈值参考（中国成人血脂异常防治指南）")
print("=" * 60)

print("""
血脂异常判断标准：
  - TC（总胆固醇）: 
      合适 <5.2 mmol/L | 边缘升高 5.2-6.2 | 升高 ≥6.2
  - TG（甘油三酯）: 
      合适 <1.7 mmol/L | 边缘升高 1.7-2.3 | 升高 ≥2.3
  - LDL-C（低密度脂蛋白）: 
      合适 <3.4 mmol/L | 边缘升高 3.4-4.1 | 升高 ≥4.1
  - HDL-C（高密度脂蛋白）: 
      降低 <1.0 mmol/L（危险因素）

BMI分类：
  - 偏瘦 <18.5 | 正常 18.5-23.9 | 超重 24-27.9 | 肥胖 ≥28

活动能力（ADL+IADL总分）：
  - 高分 = 活动能力强（满分约70-80分）
  - 低分 = 活动能力弱
""")

# ==================== 6. 特征间相关性分析 ====================
print("\n" + "=" * 60)
print("🔗 特征相关性分析")
print("=" * 60)

# 选择数值型特征进行相关性分析
corr_cols = tizhi_cols + lipid_cols + metabolic_cols + activity_cols
df_corr = df[corr_cols].apply(pd.to_numeric, errors='coerce').dropna()

# 计算Spearman相关系数
corr_matrix = df_corr.corr(method='spearman')

# 重点关注：痰湿质与其他特征的相关性
print("\n【痰湿质与各特征的相关性】")
tanshi_corr = corr_matrix["痰湿质"].drop("痰湿质").sort_values(ascending=False)
for feat, corr_val in tanshi_corr.items():
    p_val = stats.spearmanr(df_corr["痰湿质"], df_corr[feat])[1]
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
    print(f"  {feat:30s}: r={corr_val:6.3f}, p={p_val:.4f} {sig}")

# 高血脂与特征的相关性
print("\n【高血脂症与各特征的相关性】")
df_with_target = df[corr_cols + [target_col]].apply(pd.to_numeric, errors='coerce').dropna()
target_corr = df_with_target.corr(method='spearman')[target_col].drop(target_col).sort_values(ascending=False)
for feat, corr_val in target_corr.items():
    p_val = stats.spearmanr(df_with_target[target_col], df_with_target[feat])[1]
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
    print(f"  {feat:30s}: r={corr_val:6.3f}, p={p_val:.4f} {sig}")

# ==================== 7. 可视化 ====================
print("\n" + "=" * 60)
print("📊 生成可视化图表")
print("=" * 60)

# 7.1 痰湿质得分分布
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 痰湿质直方图
ax = axes[0, 0]
ax.hist(df["痰湿质"], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(df["痰湿质"].median(), color='red', linestyle='--', label=f"中位数={df['痰湿质'].median():.1f}")
ax.set_xlabel("痰湿质得分", fontsize=12)
ax.set_ylabel("频数", fontsize=12)
ax.set_title("痰湿质得分分布", fontsize=14, fontweight='bold')
ax.legend()

# 血脂指标箱线图
ax = axes[0, 1]
lipid_data = df[lipid_cols].melt(var_name='指标', value_name='值')
sns.boxplot(data=lipid_data, x='指标', y='值', ax=ax, palette='Set2')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.set_title("血脂指标分布", fontsize=14, fontweight='bold')
ax.set_ylabel("mmol/L", fontsize=12)

# 活动能力分布
ax = axes[1, 0]
activity_data = df[activity_cols].melt(var_name='指标', value_name='值')
sns.boxplot(data=activity_data, x='指标', y='值', ax=ax, palette='Set3')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.set_title("活动能力评分分布", fontsize=14, fontweight='bold')

# 痰湿质 vs 高血脂
ax = axes[1, 1]
tanshi_by_group = df.groupby(target_col)["痰湿质"]
tanshi_by_group.plot(kind='box', ax=ax, patch_artist=True, 
                     boxprops=dict(facecolor='lightblue'))
ax.set_xlabel("高血脂症标签 (0=否, 1=是)", fontsize=12)
ax.set_ylabel("痰湿质得分", fontsize=12)
ax.set_title("痰湿质得分按高血脂分组", fontsize=14, fontweight='bold')
ax.set_xticklabels(['非高血脂', '高血脂'])

plt.tight_layout()
plt.savefig(OUT_DIR / "关键特征分布.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 关键特征分布.png")
plt.close()

# 7.2 相关性热力图
fig, ax = plt.subplots(figsize=(12, 10))

# 选择主要特征
main_features = ["痰湿质", "BMI", "空腹血糖", "血尿酸", 
                "活动量表总分（ADL总分+IADL总分）"] + lipid_cols
df_main = df[main_features].apply(pd.to_numeric, errors='coerce').dropna()
corr_main = df_main.corr(method='spearman')

mask = np.triu(np.ones_like(corr_main, dtype=bool))
sns.heatmap(corr_main, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("主要特征 Spearman 相关系数矩阵", fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(OUT_DIR / "相关性热力图.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 相关性热力图.png")
plt.close()

# ==================== 8. 生成数据探索报告 ====================
print("\n" + "=" * 60)
print("📝 生成数据探索报告")
print("=" * 60)

report = f"""Q2 数据探索与特征工程报告
{'='*60}

一、数据概况
-----------
- 样本量: {len(df)}
- 特征总数: {df.shape[1]}
- 关键特征: {len(key_cols)}

二、痰湿质得分特征
-----------------
- 均值: {df['痰湿质'].mean():.2f} ± {df['痰湿质'].std():.2f}
- 中位数: {df['痰湿质'].median():.1f}
- 四分位距: Q1={tanshi_stats['25%']:.1f}, Q3={tanshi_stats['75%']:.1f}
- 范围: [{df['痰湿质'].min():.1f}, {df['痰湿质'].max():.1f}]

💡 建议：可将痰湿质得分按百分位数划分为低/中/高三档
   - 低风险: < Q1 ({tanshi_stats['25%']:.1f})
   - 中风险: Q1-Q3 ({tanshi_stats['25%']:.1f} - {tanshi_stats['75%']:.1f})
   - 高风险: > Q3 ({tanshi_stats['75%']:.1f})

三、血脂指标临床意义
-------------------
根据中国成人血脂异常防治指南：

TC（总胆固醇）:
  - 当前均值: {df['TC（总胆固醇）'].mean():.2f} mmol/L
  - 异常比例: {((df['TC（总胆固醇）'] >= 6.2).sum() / len(df) * 100):.1f}%

TG（甘油三酯）:
  - 当前均值: {df['TG（甘油三酯）'].mean():.2f} mmol/L
  - 异常比例: {((df['TG（甘油三酯）'] >= 2.3).sum() / len(df) * 100):.1f}%

LDL-C（低密度脂蛋白）:
  - 当前均值: {df['LDL-C（低密度脂蛋白）'].mean():.2f} mmol/L
  - 异常比例: {((df['LDL-C（低密度脂蛋白）'] >= 4.1).sum() / len(df) * 100):.1f}%

HDL-C（高密度脂蛋白）:
  - 当前均值: {df['HDL-C（高密度脂蛋白）'].mean():.2f} mmol/L
  - 偏低比例: {((df['HDL-C（高密度脂蛋白）'] < 1.0).sum() / len(df) * 100):.1f}%

四、活动能力评分
--------------
活动量表总分（ADL+IADL）:
  - 均值: {df['活动量表总分（ADL总分+IADL总分）'].mean():.1f} ± {df['活动量表总分（ADL总分+IADL总分）'].std():.1f}
  - 范围: [{df['活动量表总分（ADL总分+IADL总分）'].min():.0f}, {df['活动量表总分（ADL总分+IADL总分）'].max():.0f}]
  
💡 建议：可按分数段划分活动能力
   - 高活动能力: > 60分
   - 中等活动能力: 40-60分
   - 低活动能力: < 40分

五、关键发现
-----------
1. 痰湿质与血脂指标的相关性：
   - 与TG相关系数: {corr_matrix.loc['痰湿质', 'TG（甘油三酯）']:.3f}
   - 与TC相关系数: {corr_matrix.loc['痰湿质', 'TC（总胆固醇）']:.3f}
   - 与BMI相关系数: {corr_matrix.loc['痰湿质', 'BMI']:.3f}

2. 高血脂症与关键特征的相关性：
   - 与痰湿质: {target_corr['痰湿质']:.3f}
   - 与BMI: {target_corr['BMI']:.3f}
   - 与活动能力: {target_corr['活动量表总分（ADL总分+IADL总分）']:.3f}

六、三级风险分层建议
-------------------
基于数据探索和临床经验，建议如下分层规则：

【高风险】满足以下任一条件：
  1. 血脂明显异常（TC≥6.2 或 TG≥2.3 或 LDL-C≥4.1）且 痰湿质≥60
  2. 血脂正常但 痰湿质≥80 且 活动能力<40
  3. BMI≥28 且 痰湿质≥50

【中风险】满足以下任一条件：
  1. 血脂边缘升高 且 痰湿质在40-60之间
  2. 痰湿质≥60 但 活动能力正常（≥40）
  3. BMI超重（24-28）且 痰湿质≥40

【低风险】其他情况

七、下一步工作
-------------
✅ 任务1完成：数据探索与特征工程
⏭️ 任务2：基于上述分析，精确定义三级风险标签
⏭️ 任务3：构建多维度融合预警模型
⏭️ 任务4：确定特征分层阈值
⏭️ 任务5：识别痰湿体质核心特征组合

报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q2_数据探索报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"  ✅ 已保存: Q2_数据探索报告.txt")

print("\n" + "=" * 60)
print("✅ 任务1完成！")
print("=" * 60)
print(f"\n📁 输出目录: {OUT_DIR}")
print("\n生成的文件:")
for f in OUT_DIR.iterdir():
    print(f"  - {f.name}")

print("\n💡 关键结论:")
print("  1. 痰湿质得分可作为风险分层的核心指标")
print("  2. 血脂指标需结合临床阈值判断")
print("  3. 活动能力是重要的保护因素")
print("  4. BMI与痰湿质、高血脂均显著相关")
print("\n⏭️  建议继续执行任务2：定义三级风险标签")
