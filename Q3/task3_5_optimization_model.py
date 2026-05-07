# -*- coding: utf-8 -*-
"""
赛题 Q3 - 任务3-5: 基于多目标优化的痰湿体质干预方案决策模型

【模型摘要】
本脚本构建了一个融合中医调理与现代运动干预的决策支持系统。针对痰湿体质
患者，在满足年龄、体能及经济预算约束的前提下，通过穷举搜索法寻找成本与
疗效平衡的最优6个月干预路径。

【核心算法】
1. 动态状态转移：模拟逐月痰湿积分随干预强度的衰减过程。
2. 加权评分函数：综合考量“痰湿积分降低率”（权重0.8）与“成本节约率”（权重0.2）。
3. 约束过滤：严格执行附表2、3中的分级标准与耐受度限制。

【输出成果】
- 每位患者的最优干预参数（强度、频率、调理级别）
- 6个月全周期的动态调整明细表
- 成本效益分析报告
"""
from __future__ import annotations

import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

OUT_DIR = pathlib.Path(__file__).resolve().parent / "分析结果"
DATA_FILE = OUT_DIR / "Q3_痰湿体质患者数据.csv"

print("=" * 60)
print("Q3 任务3-5: 优化模型构建与求解")
print("=" * 60)

# ==================== 1. 加载数据 ====================
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')
print(f"\n📂 加载痰湿体质患者数据: {len(df)} 人")

# ==================== 2. 定义参数与函数 ====================
print("\n⚙️  定义模型参数...")

# 中医调理成本
TCM_COST = {1: 30, 2: 80, 3: 130}

# 活动训练单次成本
EX_UNIT_COST = {1: 3, 2: 5, 3: 8}

# 获取可选强度
def get_allowed_intensity(age_group, activity_score):
    """根据年龄和活动能力确定可选的活动强度"""
    # 年龄约束
    if age_group == 1:  # 40-59岁
        age_max = 3
    elif age_group == 2:  # 60-79岁 (假设3是80+)
        age_max = 2
    else:
        age_max = 1
    
    # 活动能力约束
    if activity_score < 40:
        act_max = 1
    elif activity_score <= 60:
        act_max = 2
    else:
        act_max = 3
    
    return list(range(1, min(age_max, act_max) + 1))

# 获取调理级别
def get_tcm_level(tanshi_score):
    if tanshi_score <= 58:
        return 1
    elif tanshi_score <= 61:
        return 2
    else:
        return 3

# 计算每月下降比例
def calc_monthly_reduction(intensity, freq):
    if freq < 5:
        return 0.0
    base = (intensity - 1) * 0.03
    extra = (freq - 5) * 0.01
    return base + extra

# ==================== 3. 优化求解函数 ====================
print("\n🔍 开始为每位患者求解最优方案...")

results = []

for idx, row in df.iterrows():
    pid = row['样本ID']
    age_grp = row['年龄组']
    act_score = row['活动量表总分（ADL总分+IADL总分）']
    init_tanshi = row['痰湿质']
    
    allowed_intensities = get_allowed_intensity(age_grp, act_score)
    
    best_plan = None
    best_score = -np.inf  # 我们希望得分越高越好（效果好，成本低）
    
    # 穷举所有可能的 (强度, 频率) 组合
    for intensity in allowed_intensities:
        for freq in range(1, 11):
            # 模拟6个月过程
            current_tanshi = init_tanshi
            total_tcm_cost = 0
            monthly_plans = []
            
            for month in range(1, 7):
                # 确定当月调理级别
                level = get_tcm_level(current_tanshi)
                tcm_cost = TCM_COST[level]
                total_tcm_cost += tcm_cost
                
                # 计算当月下降
                reduction = calc_monthly_reduction(intensity, freq)
                next_tanshi = current_tanshi * (1 - reduction)
                
                monthly_plans.append({
                    '月份': month,
                    '调理级别': level,
                    '月初积分': current_tanshi,
                    '月末积分': next_tanshi,
                    '月成本': tcm_cost
                })
                
                current_tanshi = next_tanshi
            
            # 计算总成本
            ex_cost = freq * 24 * EX_UNIT_COST[intensity]
            total_cost = total_tcm_cost + ex_cost
            
            # 约束检查：成本上限
            if total_cost > 2000:
                continue
            
            # 目标函数：优先最大化降低比例，其次考虑成本
            # 我们采用分层优化思路：先看效果，再看性价比
            reduction_ratio = (init_tanshi - current_tanshi) / init_tanshi
            
            # 评分逻辑：
            # 1. 效果得分（权重80%）：降低比例越高越好
            # 2. 成本得分（权重20%）：成本越低越好
            effect_score = reduction_ratio * 80
            cost_score = (2000 - total_cost) / 2000 * 20
            
            total_score = effect_score + cost_score
            
            if total_score > best_score:
                best_score = total_score
                best_plan = {
                    '样本ID': pid,
                    '初始痰湿积分': init_tanshi,
                    '最终痰湿积分': current_tanshi,
                    '降低幅度': init_tanshi - current_tanshi,
                    '降低比例': reduction_ratio,
                    '活动强度': intensity,
                    '训练频率': freq,
                    '中医调理总成本': total_tcm_cost,
                    '活动训练总成本': ex_cost,
                    '总成本': total_cost,
                    '月度计划': monthly_plans
                }
    
    if best_plan:
        results.append(best_plan)

result_df = pd.DataFrame(results)
print(f"✅ 成功为 {len(result_df)} 位患者生成最优方案")

# ==================== 4. 结果分析 ====================
print("\n" + "=" * 60)
print("📊 优化结果统计分析")
print("=" * 60)

print(f"\n【成本分布】")
print(f"  平均总成本: {result_df['总成本'].mean():.2f} 元")
print(f"  最高成本: {result_df['总成本'].max():.2f} 元")
print(f"  最低成本: {result_df['总成本'].min():.2f} 元")

print(f"\n【效果分布】")
print(f"  平均降低比例: {result_df['降低比例'].mean():.2%}")
print(f"  最大降低比例: {result_df['降低比例'].max():.2%}")

print(f"\n【方案选择偏好】")
print(f"  活动强度分布:\n{result_df['活动强度'].value_counts().sort_index()}")
print(f"  训练频率分布:\n{result_df['训练频率'].value_counts().sort_index()}")

# ==================== 5. 保存结果 ====================
print("\n💾 保存优化结果...")

# 保存汇总表
summary_file = OUT_DIR / "Q3_最优干预方案汇总.csv"
cols_to_save = ['样本ID', '初始痰湿积分', '最终痰湿积分', '降低幅度', '降低比例', 
                '活动强度', '训练频率', '中医调理总成本', '活动训练总成本', '总成本']
result_df[cols_to_save].to_csv(summary_file, index=False, encoding='utf-8-sig')
print(f"  ✅ 已保存汇总表: {summary_file.name}")

# 保存详细月度计划
detail_records = []
for _, plan in result_df.iterrows():
    for mp in plan['月度计划']:
        record = mp.copy()
        record['样本ID'] = plan['样本ID']
        record['活动强度'] = plan['活动强度']
        record['训练频率'] = plan['训练频率']
        detail_records.append(record)

detail_df = pd.DataFrame(detail_records)
detail_file = OUT_DIR / "Q3_6个月动态调整明细.csv"
detail_df.to_csv(detail_file, index=False, encoding='utf-8-sig')
print(f"  ✅ 已保存月度明细: {detail_file.name}")

# ==================== 6. 选取典型案例 (ID 9, 15, 26) ====================
print("\n" + "=" * 60)
print("👤 生成典型案例方案 (ID: 9, 15, 26)")
print("=" * 60)

target_ids = [9, 15, 26]
for tid in target_ids:
    case = result_df[result_df['样本ID'] == tid]
    if not case.empty:
        c = case.iloc[0]
        print(f"\n--- 样本 ID: {tid} ---")
        print(f"初始痰湿积分: {c['初始痰湿积分']:.2f}")
        print(f"最优方案: 活动强度 {c['活动强度']}级, 每周 {c['训练频率']} 次")
        print(f"预期6个月后积分: {c['最终痰湿积分']:.2f} (降低 {c['降低比例']:.2%})")
        print(f"总成本: {c['总成本']:.2f} 元 (中医: {c['中医调理总成本']:.0f}, 运动: {c['活动训练总成本']:.0f})")
        
        print("6个月动态调整表:")
        for mp in c['月度计划']:
            print(f"  第{mp['月份']}月: 调理{mp['调理级别']}级 | 积分 {mp['月初积分']:.1f} -> {mp['月末积分']:.1f} | 成本 {mp['月成本']}元")

# ==================== 7. 总结 ====================
print("\n" + "=" * 60)
print("✅ 任务3-5完成！")
print("=" * 60)
print("⏭️  建议继续执行后续任务：挖掘匹配规律与撰写报告")
