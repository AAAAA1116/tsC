# -*- coding: utf-8 -*-
"""
赛题 Q3 - 任务1: 数据筛选与特征分析

目标：
1. 提取体质标签=5的痰湿体质患者
2. 分析ID 1、2、3的具体特征
3. 统计痰湿体质人群的整体分布

输出：
- 痰湿体质患者数据集
- ID 1、2、3的详细特征表
- 统计分析结果
"""
from __future__ import annotations

import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# 设置显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Q3 任务1: 数据筛选与特征分析")
print("=" * 60)

# ==================== 1. 加载数据 ====================
xlsx_files = list(ROOT.glob("*.xlsx"))
data_file = max(xlsx_files, key=lambda f: f.stat().st_mtime)
df = pd.read_excel(data_file)
print(f"\n📂 加载数据: {data_file.name}")
print(f"   总样本数: {len(df)}")

# ==================== 2. 检查数据结构 ====================
print("\n" + "=" * 60)
print("🔍 数据结构检查")
print("=" * 60)

print(f"\n列名列表:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2d}. {col}")

# 查找体质标签列
tizhi_label_col = None
for col in df.columns:
    if '体质' in col and '标签' in col:
        tizhi_label_col = col
        break

if tizhi_label_col is None:
    # 尝试其他可能的列名
    for col in df.columns:
        if '标签' in col or 'label' in col.lower():
            tizhi_label_col = col
            break

print(f"\n✅ 体质标签列: {tizhi_label_col}")

# 查找样本ID列
id_col = None
for col in df.columns:
    if 'ID' in col.upper() or '编号' in col or '样本' in col:
        id_col = col
        break

if id_col is None:
    id_col = df.columns[0]  # 默认第一列为ID

print(f"✅ 样本ID列: {id_col}")

# ==================== 3. 筛选痰湿体质患者 ====================
print("\n" + "=" * 60)
print("🎯 筛选痰湿体质患者（体质标签=5）")
print("=" * 60)

# 筛选体质标签=5的患者
df_tanshi = df[df[tizhi_label_col] == 5].copy()

print(f"\n✅ 痰湿体质患者数量: {len(df_tanshi)}")
print(f"   占比: {len(df_tanshi)/len(df)*100:.2f}%")

if len(df_tanshi) == 0:
    print("\n❌ 未找到体质标签=5的患者，请检查列名或数据")
    sys.exit(1)

# ==================== 4. 查看ID 1、2、3的数据 ====================
print("\n" + "=" * 60)
print("👤 ID 1、2、3 患者详细特征")
print("=" * 60)

# 查找ID为1、2、3的行
target_ids = [1, 2, 3]
samples_123 = df_tanshi[df_tanshi[id_col].isin(target_ids)].copy()

if len(samples_123) > 0:
    print(f"\n找到 {len(samples_123)} 个目标样本\n")
    
    # 关键特征列
    key_features = [
        id_col,
        '年龄组',
        '性别',
        'BMI',
        '痰湿质',
        '活动量表总分（ADL总分+IADL总分）',
        'ADL总分',
        'IADL总分',
        'TC（总胆固醇）',
        'TG（甘油三酯）',
        'LDL-C（低密度脂蛋白）',
        'HDL-C（高密度脂蛋白）',
        '空腹血糖',
        '血尿酸',
        tizhi_label_col
    ]
    
    # 确保所有列都存在
    available_cols = [col for col in key_features if col in samples_123.columns]
    
    print("【ID 1、2、3 关键特征】")
    print(samples_123[available_cols].to_string(index=False))
    
    # 保存为CSV
    csv_file = OUT_DIR / "Q3_ID123_详细特征.csv"
    samples_123.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"\n  ✅ 已保存: {csv_file.name}")
else:
    print(f"\n⚠️  未找到ID为{target_ids}的痰湿体质患者")
    print(f"   可用的ID范围: {df_tanshi[id_col].min()} - {df_tanshi[id_col].max()}")
    
    # 关键特征列
    key_features = [
        id_col,
        '年龄组',
        '性别',
        'BMI',
        '痰湿质',
        '活动量表总分（ADL总分+IADL总分）',
        'ADL总分',
        'IADL总分',
        'TC（总胆固醇）',
        'TG（甘油三酯）',
        'LDL-C（低密度脂蛋白）',
        'HDL-C（高密度脂蛋白）',
        '空腹血糖',
        '血尿酸',
        tizhi_label_col
    ]
    
    # 确保所有列都存在
    available_cols = [col for col in key_features if col in df_tanshi.columns]
    
    # 显示前3个样本
    print(f"\n【前3个痰湿体质样本】")
    print(df_tanshi.head(3)[available_cols].to_string(index=False))

# ==================== 5. 痰湿体质整体统计分析 ====================
print("\n" + "=" * 60)
print("📊 痰湿体质患者整体统计")
print("=" * 60)

# 基本统计
print(f"\n【基本统计信息】")
print(f"  样本数: {len(df_tanshi)}")

# 年龄分布
if '年龄组' in df_tanshi.columns:
    age_dist = df_tanshi['年龄组'].value_counts().sort_index()
    print(f"\n【年龄分布】")
    for age_group, count in age_dist.items():
        pct = count / len(df_tanshi) * 100
        print(f"  {age_group}: {count}人 ({pct:.1f}%)")

# 性别分布
if '性别' in df_tanshi.columns:
    gender_dist = df_tanshi['性别'].value_counts()
    print(f"\n【性别分布】")
    for gender, count in gender_dist.items():
        pct = count / len(df_tanshi) * 100
        print(f"  {gender}: {count}人 ({pct:.1f}%)")

# 痰湿质得分分布
if '痰湿质' in df_tanshi.columns:
    tanshi_stats = df_tanshi['痰湿质'].describe()
    print(f"\n【痰湿质得分分布】")
    print(f"  均值: {tanshi_stats['mean']:.2f}")
    print(f"  标准差: {tanshi_stats['std']:.2f}")
    print(f"  最小值: {tanshi_stats['min']:.2f}")
    print(f"  最大值: {tanshi_stats['max']:.2f}")
    print(f"  四分位数: Q1={tanshi_stats['25%']:.2f}, Q2={tanshi_stats['50%']:.2f}, Q3={tanshi_stats['75%']:.2f}")
    
    # 按调理分级统计
    def get_tcm_level(score):
        if score <= 58:
            return '1级(基础)'
        elif score <= 61:
            return '2级(中度)'
        else:
            return '3级(强化)'
    
    df_tanshi['中医调理级别'] = df_tanshi['痰湿质'].apply(get_tcm_level)
    level_dist = df_tanshi['中医调理级别'].value_counts()
    print(f"\n【中医调理级别分布】")
    for level, count in level_dist.items():
        pct = count / len(df_tanshi) * 100
        print(f"  {level}: {count}人 ({pct:.1f}%)")

# 活动能力分布
activity_col = '活动量表总分（ADL总分+IADL总分）'
if activity_col in df_tanshi.columns:
    activity_stats = df_tanshi[activity_col].describe()
    print(f"\n【活动能力分布】")
    print(f"  均值: {activity_stats['mean']:.2f}")
    print(f"  标准差: {activity_stats['std']:.2f}")
    print(f"  最小值: {activity_stats['min']:.2f}")
    print(f"  最大值: {activity_stats['max']:.2f}")
    
    # 按强度可选性统计
    def get_intensity_options(score):
        if score < 40:
            return '仅1级'
        elif score <= 60:
            return '1/2级'
        else:
            return '1/2/3级'
    
    df_tanshi['可选强度'] = df_tanshi[activity_col].apply(get_intensity_options)
    intensity_dist = df_tanshi['可选强度'].value_counts()
    print(f"\n【可选活动强度分布】")
    for option, count in intensity_dist.items():
        pct = count / len(df_tanshi) * 100
        print(f"  {option}: {count}人 ({pct:.1f}%)")

# BMI分布
if 'BMI' in df_tanshi.columns:
    bmi_stats = df_tanshi['BMI'].describe()
    print(f"\n【BMI分布】")
    print(f"  均值: {bmi_stats['mean']:.2f}")
    print(f"  标准差: {bmi_stats['std']:.2f}")
    
    # BMI分类
    def bmi_category(bmi):
        if bmi < 18.5:
            return '偏瘦'
        elif bmi < 24:
            return '正常'
        elif bmi < 28:
            return '超重'
        else:
            return '肥胖'
    
    df_tanshi['BMI分类'] = df_tanshi['BMI'].apply(bmi_category)
    bmi_dist = df_tanshi['BMI分类'].value_counts()
    print(f"\n【BMI分类分布】")
    for cat, count in bmi_dist.items():
        pct = count / len(df_tanshi) * 100
        print(f"  {cat}: {count}人 ({pct:.1f}%)")

# ==================== 6. 保存完整数据集 ====================
print("\n" + "=" * 60)
print("💾 保存数据集")
print("=" * 60)

# 保存痰湿体质完整数据
output_file = OUT_DIR / "Q3_痰湿体质患者数据.csv"
df_tanshi.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  ✅ 已保存: {output_file.name}")
print(f"     样本数: {len(df_tanshi)}")
print(f"     特征数: {df_tanshi.shape[1]}")

# ==================== 7. 生成分析报告 ====================
print("\n" + "=" * 60)
print("📝 生成分析报告")
print("=" * 60)

report = f"""Q3 数据筛选与特征分析报告
{'='*60}

一、数据概况
-----------
总样本数: {len(df)}
痰湿体质患者数: {len(df_tanshi)} (占比{len(df_tanshi)/len(df)*100:.2f}%)

二、ID 1、2、3 患者特征
----------------------
"""

if len(samples_123) > 0:
    report += samples_123[available_cols].to_string(index=False)
else:
    report += "未找到ID 1、2、3的痰湿体质患者"

report += f"""

三、痰湿体质整体特征
-------------------

1. 痰湿质得分
   - 均值: {df_tanshi['痰湿质'].mean():.2f}
   - 标准差: {df_tanshi['痰湿质'].std():.2f}
   - 范围: [{df_tanshi['痰湿质'].min():.2f}, {df_tanshi['痰湿质'].max():.2f}]

2. 中医调理级别分布
"""

for level, count in level_dist.items():
    pct = count / len(df_tanshi) * 100
    report += f"   - {level}: {count}人 ({pct:.1f}%)\n"

report += f"""
3. 活动能力分布
   - 均值: {df_tanshi[activity_col].mean():.2f}
   - 标准差: {df_tanshi[activity_col].std():.2f}
   - 范围: [{df_tanshi[activity_col].min():.2f}, {df_tanshi[activity_col].max():.2f}]

4. 可选活动强度分布
"""

for option, count in intensity_dist.items():
    pct = count / len(df_tanshi) * 100
    report += f"   - {option}: {count}人 ({pct:.1f}%)\n"

report += f"""
5. BMI分布
   - 均值: {df_tanshi['BMI'].mean():.2f}
   - 标准差: {df_tanshi['BMI'].std():.2f}

四、关键发现
-----------
1. 痰湿体质患者的痰湿质得分普遍较高
2. 需要根据个体特征（年龄、活动能力）制定个性化方案
3. 大部分患者可能需要2级或3级中医调理
4. 活动干预强度选择受活动能力和年龄双重约束

五、下一步工作
-------------
✅ 任务1完成：数据筛选与特征分析
⏭️ 任务2：构建决策变量体系
⏭️ 任务3：建立目标函数
⏭️ 任务4：量化约束条件

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q3_数据筛选报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"  ✅ 已保存: {report_file.name}")

# ==================== 8. 总结 ====================
print("\n" + "=" * 60)
print("✅ 任务1完成！")
print("=" * 60)

print(f"\n📊 关键数据:")
print(f"  痰湿体质患者: {len(df_tanshi)}人")
print(f"  平均痰湿积分: {df_tanshi['痰湿质'].mean():.2f}")
print(f"  平均活动能力: {df_tanshi[activity_col].mean():.2f}")

print(f"\n📁 输出文件:")
for f in OUT_DIR.iterdir():
    if 'Q3' in f.name:
        print(f"  - {f.name}")

print(f"\n⏭️  建议继续执行任务2：构建决策变量体系")
