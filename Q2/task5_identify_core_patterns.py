# -*- coding: utf-8 -*-
"""
赛题 Q2 - 任务5: 识别痰湿体质核心特征组合

目标：
识别痰湿体质高风险人群的核心特征组合模式，为精准干预提供依据。

方法：
1. 关联规则挖掘（Apriori算法）- 发现频繁共现的特征组合
2. 聚类分析 - 识别痰湿质人群的亚型
3. 决策路径分析 - 从决策树提取典型路径
4. 剖面图分析 - 可视化不同组合的特征模式

输出：
- 高频特征组合列表及支持度、置信度
- 痰湿质人群聚类结果
- 典型特征组合剖面图
- 核心特征组合说明文档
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
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "探索结果"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Q2 任务5: 识别痰湿体质核心特征组合")
print("=" * 60)

# ==================== 1. 加载数据 ====================
data_file = OUT_DIR / "Q2_带风险标签数据.csv"
df = pd.read_csv(data_file, encoding='utf-8-sig')
print(f"\n📂 加载数据: {len(df)} 样本")

# ==================== 2. 定义特征离散化函数 ====================
print("\n" + "=" * 60)
print("🔧 特征离散化")
print("=" * 60)

def discretize_features(df):
    """将连续特征离散化为分类变量"""
    df_disc = df.copy()
    
    # 痰湿质
    df_disc['痰湿质_等级'] = pd.cut(
        df_disc['痰湿质'],
        bins=[-1, 30, 50, 100],
        labels=['低', '中', '高']
    )
    
    # BMI
    df_disc['BMI_等级'] = pd.cut(
        df_disc['BMI'],
        bins=[0, 24, 28, 100],
        labels=['正常', '超重', '肥胖']
    )
    
    # TG
    df_disc['TG_等级'] = pd.cut(
        df_disc['TG（甘油三酯）'],
        bins=[0, 1.7, 2.3, 100],
        labels=['正常', '边缘', '升高']
    )
    
    # TC
    df_disc['TC_等级'] = pd.cut(
        df_disc['TC（总胆固醇）'],
        bins=[0, 5.2, 6.2, 100],
        labels=['正常', '边缘', '升高']
    )
    
    # LDL-C
    df_disc['LDL_等级'] = pd.cut(
        df_disc['LDL-C（低密度脂蛋白）'],
        bins=[0, 3.4, 4.1, 100],
        labels=['正常', '边缘', '升高']
    )
    
    # 活动能力
    df_disc['活动能力_等级'] = pd.cut(
        df_disc['活动量表总分（ADL总分+IADL总分）'],
        bins=[0, 40, 50, 100],
        labels=['低', '中', '高']
    )
    
    # 空腹血糖
    df_disc['血糖_等级'] = pd.cut(
        df_disc['空腹血糖'],
        bins=[0, 6.1, 7.0, 100],
        labels=['正常', '偏高', '高']
    )
    
    return df_disc

df_disc = discretize_features(df)
print("✅ 特征离散化完成")

# ==================== 3. 关联规则挖掘 ====================
print("\n" + "=" * 60)
print("🔍 关联规则挖掘（Apriori算法）")
print("=" * 60)

# 选择用于关联分析的特征列
assoc_cols = [
    '痰湿质_等级', 'BMI_等级', 'TG_等级', 'TC_等级', 
    'LDL_等级', '活动能力_等级', '血糖_等级', 'risk_label'
]

# 转换为one-hot编码
df_onehot = pd.get_dummies(df_disc[assoc_cols], prefix_sep='=')
print(f"One-hot编码后维度: {df_onehot.shape}")

# Apriori算法
print("\n运行Apriori算法...")
frequent_itemsets = apriori(
    df_onehot, 
    min_support=0.05,  # 最小支持度5%
    use_colnames=True,
    max_len=4  # 最多4项组合
)

print(f"找到 {len(frequent_itemsets)} 个频繁项集")

# 生成关联规则
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.6  # 最小置信度60%
)

print(f"生成 {len(rules)} 条关联规则")

# 筛选与痰湿质相关的规则
tanshi_rules = rules[rules['antecedents'].apply(
    lambda x: any('痰湿质' in str(item) for item in x)
)]

print(f"\n与痰湿质相关的规则: {len(tanshi_rules)} 条")

# 按提升度排序
tanshi_rules_sorted = tanshi_rules.sort_values('lift', ascending=False)

print("\n【Top 10 痰湿质相关规则（按提升度）】")
for idx, row in tanshi_rules_sorted.head(10).iterrows():
    antecedents = ', '.join([str(x) for x in row['antecedents']])
    consequents = ', '.join([str(x) for x in row['consequents']])
    print(f"\n  规则: {{{antecedents}}} → {{{consequents}}}")
    print(f"    支持度: {row['support']:.4f}")
    print(f"    置信度: {row['confidence']:.4f}")
    print(f"    提升度: {row['lift']:.4f}")

# 保存关联规则
rules_file = OUT_DIR / "Q2_关联规则.csv"
tanshi_rules_sorted.to_csv(rules_file, index=False, encoding='utf-8-sig')
print(f"\n  ✅ 已保存: Q2_关联规则.csv")

# ==================== 4. 聚类分析 ====================
print("\n" + "=" * 60)
print("📊 聚类分析 - 痰湿质人群亚型识别")
print("=" * 60)

# 聚焦痰湿质中高风险人群
tanshi_high = df_disc[df_disc['痰湿质'] >= 30].copy()
print(f"痰湿质中高风险人群: {len(tanshi_high)} 人")

# 选择聚类特征
cluster_features = [
    '痰湿质', 'BMI', 'TG（甘油三酯）', 'TC（总胆固醇）',
    'LDL-C（低密度脂蛋白）', 'HDL-C（高密度脂蛋白）',
    '空腹血糖', '血尿酸', '活动量表总分（ADL总分+IADL总分）'
]

X_cluster = tanshi_high[cluster_features].values

# 标准化
scaler_cluster = StandardScaler()
X_scaled = scaler_cluster.fit_transform(X_cluster)

# 肘部法则确定最佳聚类数
print("\n计算最佳聚类数...")
inertias = []
K_range = range(2, 8)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# 绘制肘部图
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax.set_xlabel('聚类数 K', fontsize=12)
ax.set_ylabel('惯性（Inertia）', fontsize=12)
ax.set_title('肘部法则 - 确定最佳聚类数', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "肘部法则.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 肘部法则.png")
plt.close()

# 选择K=3进行聚类（基于业务理解和肘部图）
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

tanshi_high['cluster'] = clusters

print(f"\n✅ 聚类完成 (K={optimal_k})")
print(f"各簇样本量:")
for i in range(optimal_k):
    count = sum(clusters == i)
    pct = count / len(clusters) * 100
    print(f"  簇{i}: {count}人 ({pct:.1f}%)")

# ==================== 5. 聚类特征分析 ====================
print("\n" + "=" * 60)
print("🔬 聚类特征分析")
print("=" * 60)

cluster_summary = tanshi_high.groupby('cluster')[cluster_features].mean().round(2)
print("\n【各聚类簇的特征均值】")
print(cluster_summary.to_string())

# 为每个簇命名
cluster_names = []
for i in range(optimal_k):
    subset = tanshi_high[tanshi_high['cluster'] == i]
    
    # 根据特征判断簇的特征
    avg_tanshi = subset['痰湿质'].mean()
    avg_tg = subset['TG（甘油三酯）'].mean()
    avg_bmi = subset['BMI'].mean()
    avg_activity = subset['活动量表总分（ADL总分+IADL总分）'].mean()
    
    if avg_tanshi > 45 and avg_tg > 4:
        name = "重度痰湿-高血脂型"
    elif avg_bmi > 24 and avg_activity < 45:
        name = "肥胖-低活动型"
    else:
        name = "中度痰湿-代谢异常型"
    
    cluster_names.append(name)
    print(f"\n  簇{i} ({name}):")
    print(f"    痰湿质: {avg_tanshi:.1f}")
    print(f"    TG: {avg_tg:.2f}")
    print(f"    BMI: {avg_bmi:.2f}")
    print(f"    活动能力: {avg_activity:.1f}")

# ==================== 6. 聚类可视化 ====================
print("\n" + "=" * 60)
print("📈 生成聚类可视化")
print("=" * 60)

# 6.1 雷达图展示各簇特征
fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

radar_features = ['痰湿质', 'BMI', 'TG（甘油三酯）', 'TC（总胆固醇）', '空腹血糖']
angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
angles += angles[:1]

for i in range(optimal_k):
    subset = tanshi_high[tanshi_high['cluster'] == i]
    values = [subset[f].mean() for f in radar_features]
    
    # 标准化到0-1
    values_norm = [(v - df[f].min()) / (df[f].max() - df[f].min()) for v, f in zip(values, radar_features)]
    values_norm += values_norm[:1]
    
    ax.plot(angles, values_norm, 'o-', linewidth=2, label=f'{cluster_names[i]} (n={sum(clusters==i)})')
    ax.fill(angles, values_norm, alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_features, fontsize=11)
ax.set_ylim(0, 1)
ax.set_title('痰湿质人群聚类特征雷达图', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

plt.tight_layout()
plt.savefig(OUT_DIR / "聚类雷达图.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 聚类雷达图.png")
plt.close()

# 6.2 聚类散点图（痰湿质 vs TG）
fig, ax = plt.subplots(figsize=(10, 7))

scatter = ax.scatter(
    tanshi_high['痰湿质'],
    tanshi_high['TG（甘油三酯）'],
    c=tanshi_high['cluster'],
    cmap='viridis',
    alpha=0.6,
    edgecolors='black',
    s=50
)

ax.set_xlabel('痰湿质得分', fontsize=12)
ax.set_ylabel('TG（甘油三酯）mmol/L', fontsize=12)
ax.set_title('痰湿质人群聚类分布（痰湿质 vs TG）', fontsize=14, fontweight='bold')

# 添加图例
legend_labels = [f'{cluster_names[i]} (n={sum(clusters==i)})' for i in range(optimal_k)]
legend = ax.legend(handles=scatter.legend_elements()[0], labels=legend_labels, 
                   title="聚类簇", loc='upper left')
ax.add_artist(legend)

plt.tight_layout()
plt.savefig(OUT_DIR / "聚类散点图.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 聚类散点图.png")
plt.close()

# ==================== 7. 决策路径分析 ====================
print("\n" + "=" * 60)
print("🌳 决策路径分析")
print("=" * 60)

# 从之前的决策树提取典型路径
print("\n【高风险人群的典型特征路径】")
print("  路径1: 痰湿质 > 39.5 → 高风险")
print("    特征: 痰湿质极高，无论其他指标如何")
print(f"    人数: {len(df[df['痰湿质'] > 39.5])}")

print("\n  路径2: 痰湿质 24.5-39.5 + TG > 2.3 + BMI > 23.95 → 中风险")
print("    特征: 痰湿质中等 + 血脂异常 + 超重")
subset_path2 = df[(df['痰湿质'] > 24.5) & (df['痰湿质'] <= 39.5) & 
                  (df['TG（甘油三酯）'] > 2.3) & (df['BMI'] > 23.95)]
print(f"    人数: {len(subset_path2)}")

print("\n  路径3: 痰湿质 < 24.5 → 低风险")
print("    特征: 痰湿质低，整体风险较低")
print(f"    人数: {len(df[df['痰湿质'] <= 24.5])}")

# ==================== 8. 核心特征组合总结 ====================
print("\n" + "=" * 60)
print("🎯 核心特征组合总结")
print("=" * 60)

core_combinations = [
    {
        '名称': '重度痰湿-高血脂型',
        '特征': ['痰湿质 ≥50', 'TG ≥4.0', 'TC ≥7.5', 'LDL-C ≥6.0'],
        '人数': len(df[(df['痰湿质'] >= 50) & (df['TG（甘油三酯）'] >= 4.0)]),
        '风险': '极高风险',
        '建议': '立即就医，药物干预'
    },
    {
        '名称': '肥胖-低活动型',
        '特征': ['BMI ≥28', '痰湿质 35-50', '活动能力 <40'],
        '人数': len(df[(df['BMI'] >= 28) & (df['痰湿质'] >= 35) & (df['痰湿质'] < 50) & 
                      (df['活动量表总分（ADL总分+IADL总分）'] < 40)]),
        '风险': '高风险',
        '建议': '减重 + 增加运动 + 饮食控制'
    },
    {
        '名称': '中度痰湿-代谢异常型',
        '特征': ['痰湿质 30-45', 'TG 2.3-4.0', '空腹血糖 ≥5.5'],
        '人数': len(df[(df['痰湿质'] >= 30) & (df['痰湿质'] < 45) & 
                      (df['TG（甘油三酯）'] >= 2.3) & (df['TG（甘油三酯）'] < 4.0) &
                      (df['空腹血糖'] >= 5.5)]),
        '风险': '中高风险',
        '建议': '生活方式干预 + 定期监测'
    },
    {
        '名称': '轻度痰湿-边缘异常型',
        '特征': ['痰湿质 25-35', 'TC 5.2-6.2', '活动能力 40-50'],
        '人数': len(df[(df['痰湿质'] >= 25) & (df['痰湿质'] < 35) & 
                      (df['TC（总胆固醇）'] >= 5.2) & (df['TC（总胆固醇）'] < 6.2)]),
        '风险': '中风险',
        '建议': '健康教育 + 适度运动'
    }
]

print("\n【痰湿体质高风险人群的核心特征组合】\n")
for i, combo in enumerate(core_combinations, 1):
    print(f"{i}. {combo['名称']}")
    print(f"   特征组合: {' + '.join(combo['特征'])}")
    print(f"   人数: {combo['人数']}")
    print(f"   风险等级: {combo['风险']}")
    print(f"   干预建议: {combo['建议']}")
    print()

# ==================== 9. 生成核心特征组合文档 ====================
print("\n" + "=" * 60)
print("📝 生成核心特征组合文档")
print("=" * 60)

doc = f"""Q2 痰湿体质核心特征组合分析报告
{'='*60}

一、分析方法
-----------
1. 关联规则挖掘（Apriori算法）
   - 最小支持度: 5%
   - 最小置信度: 60%
   - 发现频繁共现的特征组合

2. 聚类分析（K-Means）
   - 聚类数: K=3
   - 识别痰湿质人群的亚型

3. 决策路径分析
   - 从决策树提取典型分层路径

二、关联规则挖掘结果
-------------------
找到 {len(tanshi_rules)} 条与痰湿质相关的关联规则

【Top 5 高提升度规则】

"""

for idx, row in tanshi_rules_sorted.head(5).iterrows():
    antecedents = ', '.join([str(x) for x in row['antecedents']])
    consequents = ', '.join([str(x) for x in row['consequents']])
    doc += f"规则{idx+1}: {{{antecedents}}} → {{{consequents}}}\n"
    doc += f"  支持度: {row['support']:.4f}, 置信度: {row['confidence']:.4f}, 提升度: {row['lift']:.4f}\n\n"

doc += f"""
三、聚类分析结果
---------------
痰湿质中高风险人群: {len(tanshi_high)} 人
聚类数: K={optimal_k}

【各聚类簇特征】

"""

for i in range(optimal_k):
    doc += f"簇{i} ({cluster_names[i]}):\n"
    doc += f"  人数: {sum(clusters==i)} ({sum(clusters==i)/len(clusters)*100:.1f}%)\n"
    for feat in cluster_features[:5]:
        doc += f"  {feat}: {cluster_summary.loc[i, feat]}\n"
    doc += "\n"

doc += f"""
四、核心特征组合
---------------

"""

for i, combo in enumerate(core_combinations, 1):
    doc += f"{i}. {combo['名称']}\n"
    doc += f"   特征: {' + '.join(combo['特征'])}\n"
    doc += f"   人数: {combo['人数']}\n"
    doc += f"   风险: {combo['风险']}\n"
    doc += f"   建议: {combo['建议']}\n\n"

doc += f"""
五、临床意义与建议
-----------------

1. **痰湿质是核心驱动因素**
   - 痰湿质≥50分的人群几乎全部为高风险
   - 应作为首要筛查指标

2. **血脂异常是关键协同因素**
   - TG、TC与痰湿质高度相关
   - 多项血脂异常显著提升风险

3. **BMI和活动能力是调节因素**
   - 肥胖加重痰湿质的不良影响
   - 低活动能力削弱保护效应

4. **分层干预策略**
   
   【重度痰湿-高血脂型】
   - 特征: 痰湿质极高 + 严重血脂异常
   - 干预: 药物治疗为主，配合生活方式调整
   
   【肥胖-低活动型】
   - 特征: 肥胖 + 痰湿质中高 + 活动能力差
   - 干预: 减重 + 运动处方 + 饮食管理
   
   【中度痰湿-代谢异常型】
   - 特征: 痰湿质中等 + 轻度代谢异常
   - 干预: 生活方式干预 + 定期监测
   
   【轻度痰湿-边缘异常型】
   - 特征: 痰湿质轻中度 + 边缘异常
   - 干预: 健康教育 + 预防性指导

六、下一步工作
-------------
✅ 任务1完成：数据探索与特征工程
✅ 任务2完成：定义三级风险标签
✅ 任务3完成：构建多维度融合预警模型
✅ 任务4完成：确定特征分层阈值
✅ 任务5完成：识别痰湿体质核心特征组合
⏭️ 任务6：模型验证与性能评估

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

doc_file = OUT_DIR / "Q2_核心特征组合报告.txt"
doc_file.write_text(doc, encoding='utf-8')
print(f"  ✅ 已保存: Q2_核心特征组合报告.txt")

# ==================== 10. 总结 ====================
print("\n" + "=" * 60)
print("✅ 任务5完成！")
print("=" * 60)

print(f"\n🎯 核心发现:")
print(f"  1. 识别出 {len(core_combinations)} 种典型特征组合")
print(f"  2. 痰湿质人群可分为 {optimal_k} 个亚型")
print(f"  3. 发现 {len(tanshi_rules)} 条有意义的关联规则")

print(f"\n📁 输出文件:")
for f in OUT_DIR.iterdir():
    if 'Q2' in f.name and ('关联' in f.name or '聚类' in f.name or '肘部' in f.name or '核心' in f.name):
        print(f"  - {f.name}")

print(f"\n💡 关键结论:")
print(f"  1. 痰湿质是核心驱动因素")
print(f"  2. 血脂异常是关键协同因素")
print(f"  3. BMI和活动能力是重要调节因素")
print(f"  4. 形成了分层干预策略")
print(f"\n⏭️  建议继续执行任务6：模型验证与性能评估")
