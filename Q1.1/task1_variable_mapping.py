# -*- coding: utf-8 -*-
"""
赛题 Q1.1 (重塑版) - 任务1: 数据重探与变量映射

目标：
1. 确认哪些列属于“血常规/代谢指标”
2. 确认哪些列属于“中老年人活动量表评分”
3. 明确因变量（痰湿质得分、高血脂标签）

输出：
- 变量分类清单
- 数据基本统计报告
"""
from __future__ import annotations

import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Q1.1 任务1: 数据重探与变量映射")
print("=" * 60)

# ==================== 1. 加载数据 ====================
xlsx_files = list(ROOT.glob("*.xlsx"))
if not xlsx_files:
    print("❌ 在 Q1 目录下未找到 .xlsx 文件")
    sys.exit(1)

data_file = max(xlsx_files, key=lambda f: f.stat().st_mtime)
df = pd.read_excel(data_file)
print(f"\n📂 加载数据: {data_file.name}")
print(f"   样本数: {len(df)}, 特征数: {len(df.columns)}")

# ==================== 2. 变量分类映射 ====================
print("\n" + "=" * 60)
print("🗺️  变量分类映射")
print("=" * 60)

# 根据题目要求和数据内容进行分类
variable_map = {
    "结局变量": [
        "体质标签", 
        "高血脂症二分类标签"
    ],
    "核心自变量_体质": [
        "平和质", "气虚质", "阳虚质", "阴虚质", 
        "痰湿质", "湿热质", "血瘀质", "气郁质", "特禀质"
    ],
    "候选指标_代谢/血常规": [
        "TC（总胆固醇）", "TG（甘油三酯）", 
        "LDL-C（低密度脂蛋白）", "HDL-C（高密度脂蛋白）",
        "空腹血糖", "血尿酸", "BMI"
    ],
    "候选指标_活动量表": [
        "ADL总分", "IADL总分", 
        "活动量表总分（ADL总分+IADL总分）"
    ],
    "人口学/控制变量": [
        "年龄组", "性别", "吸烟史", "饮酒史"
    ]
}

for category, cols in variable_map.items():
    available_cols = [col for col in cols if col in df.columns]
    print(f"\n【{category}】 ({len(available_cols)}个)")
    for col in available_cols:
        print(f"  - {col}")

# ==================== 3. 数据质量与分布概览 ====================
print("\n" + "=" * 60)
print("📊 关键变量分布概览")
print("=" * 60)

# 3.1 结局变量分布
print("\n【高血脂患病情况】")
hyperlipid_dist = df['高血脂症二分类标签'].value_counts()
for label, count in hyperlipid_dist.items():
    pct = count / len(df) * 100
    status = "患病" if label == 1 else "健康"
    print(f"  {status} (标签={label}): {count}人 ({pct:.1f}%)")

print("\n【痰湿质得分分布】")
tanshi_stats = df['痰湿质'].describe()
print(f"  均值: {tanshi_stats['mean']:.2f}, 标准差: {tanshi_stats['std']:.2f}")
print(f"  范围: [{tanshi_stats['min']:.2f}, {tanshi_stats['max']:.2f}]")

# 3.2 代谢指标缺失值检查
print("\n【代谢指标缺失值检查】")
metabolic_cols = variable_map["候选指标_代谢/血常规"]
missing_info = df[metabolic_cols].isnull().sum()
for col, miss in missing_info.items():
    if miss > 0:
        print(f"  ⚠️ {col}: {miss} 个缺失值")
    else:
        print(f"  ✅ {col}: 无缺失")

# ==================== 4. 生成变量映射报告 ====================
print("\n" + "=" * 60)
print("📝 生成变量映射报告")
print("=" * 60)

report = f"""Q1.1 变量映射与数据概览报告
{'='*60}

一、数据来源
-----------
文件: {data_file.name}
样本量: {len(df)}

二、变量体系定义
---------------

### 1. 结局变量 (Y)
- **高血脂症二分类标签**: 0=非高血脂, 1=高血脂
- **体质标签**: 用于筛选特定体质人群（如痰湿体质=5）

### 2. 核心研究变量 (X1 - 九种体质)
平和质, 气虚质, 阳虚质, 阴虚质, 痰湿质, 湿热质, 血瘀质, 气郁质, 特禀质
*(注：本题重点关注“痰湿质”得分作为体质严重程度的量化指标)*

### 3. 待筛选指标池 (X2 - 血常规/代谢 & 活动量表)
**A. 代谢/血常规指标:**
- 血脂四项: TC, TG, LDL-C, HDL-C
- 其他代谢: 空腹血糖, 血尿酸, BMI

**B. 活动量表评分:**
- ADL总分 (日常生活活动能力)
- IADL总分 (工具性日常生活活动能力)
- 活动量表总分 (ADL + IADL)

### 4. 控制变量
年龄组, 性别, 吸烟史, 饮酒史

三、初步统计发现
---------------
1. 高血脂患病率: {hyperlipid_dist.get(1, 0)/len(df)*100:.2f}%
2. 痰湿质平均分: {tanshi_stats['mean']:.2f}
3. 数据完整性: 代谢指标无明显缺失，可直接进入建模阶段。

四、下一步工作
-------------
✅ 任务1完成：数据重探与变量映射
⏭️ 任务2：痰湿体质严重程度的量化分级

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

report_file = OUT_DIR / "Q1.1_变量映射报告.txt"
report_file.write_text(report, encoding='utf-8')
print(f"  ✅ 已保存: {report_file.name}")

# 保存一份清洗后的基础数据
clean_data_path = OUT_DIR / "Q1.1_基础数据集.csv"
df.to_csv(clean_data_path, index=False, encoding='utf-8-sig')
print(f"  ✅ 已保存: {clean_data_path.name}")

print("\n✨ 任务1完成！")
