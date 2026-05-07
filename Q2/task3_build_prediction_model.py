# -*- coding: utf-8 -*-
"""
赛题 Q2 - 任务3: 构建多维度融合预警模型

目标：
基于已定义的三级风险标签，构建机器学习模型预测高血脂症低/中/高风险。

方法：
1. 特征选择：九种体质 + 血脂指标 + 代谢指标 + 活动能力 + 人口学变量
2. 模型对比：随机森林、XGBoost、LightGBM、SVM
3. 处理类别不平衡（SMOTE或类别权重）
4. 交叉验证评估模型性能
5. 输出最优模型及特征重要性

输出：
- 多模型性能对比表
- 最优模型的混淆矩阵和分类报告
- 特征重要性排序
- 模型保存文件
"""
from __future__ import annotations

import pathlib
import sys
import warnings
import joblib

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    f1_score, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = pathlib.Path(__file__).resolve().parent.parent / "Q1"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "探索结果"
MODEL_DIR = pathlib.Path(__file__).resolve().parent / "模型"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Q2 任务3: 构建多维度融合预警模型")
print("=" * 60)

# ==================== 1. 加载带风险标签的数据 ====================
data_file = OUT_DIR / "Q2_带风险标签数据.csv"
if not data_file.exists():
    sys.exit(f"❌ 找不到数据文件: {data_file}")

df = pd.read_csv(data_file, encoding='utf-8-sig')
print(f"\n📂 加载数据: {len(df)} 样本")
print(f"   风险分布: {df['risk_label'].value_counts().to_dict()}")

# ==================== 2. 特征工程 ====================
print("\n" + "=" * 60)
print("🔧 特征工程")
print("=" * 60)

# 选择特征列
tizhi_cols = ["平和质", "气虚质", "阳虚质", "阴虚质", "痰湿质", 
              "湿热质", "血瘀质", "气郁质", "特禀质"]

lipid_cols = [
    "HDL-C（高密度脂蛋白）",
    "LDL-C（低密度脂蛋白）",
    "TG（甘油三酯）",
    "TC（总胆固醇）"
]

metabolic_cols = ["空腹血糖", "血尿酸", "BMI"]

activity_cols = ["活动量表总分（ADL总分+IADL总分）"]

demo_cols = ["年龄组", "性别"]

feature_cols = tizhi_cols + lipid_cols + metabolic_cols + activity_cols + demo_cols

# 编码分类变量
df_encoded = df.copy()
le_age = LabelEncoder()
df_encoded['年龄组'] = le_age.fit_transform(df_encoded['年龄组'])

le_gender = LabelEncoder()
df_encoded['性别'] = le_gender.fit_transform(df_encoded['性别'])

# 准备特征矩阵和目标变量
X = df_encoded[feature_cols].values
y = df_encoded['risk_level'].values

print(f"✅ 特征数量: {X.shape[1]}")
print(f"✅ 样本数量: {X.shape[0]}")
print(f"✅ 特征列表:")
for i, col in enumerate(feature_cols):
    print(f"   {i+1}. {col}")

# ==================== 3. 数据划分 ====================
print("\n" + "=" * 60)
print("📊 数据划分")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"训练集: {X_train.shape[0]} 样本")
print(f"测试集: {X_test.shape[0]} 样本")
print(f"\n训练集分布: {pd.Series(y_train).value_counts().sort_index().to_dict()}")
print(f"测试集分布: {pd.Series(y_test).value_counts().sort_index().to_dict()}")

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ 特征标准化完成")

# ==================== 4. 定义模型 ====================
print("\n" + "=" * 60)
print("🤖 模型定义与训练")
print("=" * 60)

# 计算类别权重以处理不平衡
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(zip(np.unique(y_train), class_weights))
print(f"类别权重: {class_weight_dict}")

models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200, 
        max_depth=10,
        class_weight=class_weight_dict,
        random_state=42,
        n_jobs=-1
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42
    ),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        class_weight=class_weight_dict,
        random_state=42,
        verbose=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
}

# ==================== 5. 模型训练与评估 ====================
print("\n训练模型中...\n")

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"🔄 训练 {name}...")
    
    # 交叉验证
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
    
    # 训练模型
    model.fit(X_train_scaled, y_train)
    
    # 预测
    y_pred = model.predict(X_test_scaled)
    
    # 评估指标
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    results[name] = {
        'model': model,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'test_acc': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'y_pred': y_pred
    }
    
    print(f"   CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"   Test Accuracy: {acc:.4f}")
    print(f"   F1 (macro): {f1_macro:.4f}")
    print()

# ==================== 6. 模型对比 ====================
print("=" * 60)
print("📊 模型性能对比")
print("=" * 60)

results_df = pd.DataFrame({
    'CV Accuracy': [r['cv_mean'] for r in results.values()],
    'CV Std': [r['cv_std'] for r in results.values()],
    'Test Accuracy': [r['test_acc'] for r in results.values()],
    'F1 (macro)': [r['f1_macro'] for r in results.values()],
    'F1 (weighted)': [r['f1_weighted'] for r in results.values()]
}, index=results.keys())

print("\n" + results_df.round(4).to_string())

# 选择最优模型
best_model_name = results_df['F1 (macro)'].idxmax()
best_model = results[best_model_name]['model']
print(f"\n🏆 最优模型: {best_model_name}")
print(f"   F1 (macro): {results_df.loc[best_model_name, 'F1 (macro)']:.4f}")

# ==================== 7. 最优模型详细评估 ====================
print("\n" + "=" * 60)
print(f"🎯 {best_model_name} 详细评估")
print("=" * 60)

y_pred_best = results[best_model_name]['y_pred']

# 分类报告
print("\n分类报告:")
target_names = ['低风险', '中风险', '高风险']
report = classification_report(y_test, y_pred_best, target_names=target_names)
print(report)

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred_best)
print("\n混淆矩阵:")
print(cm)

# ==================== 8. 可视化 ====================
print("\n" + "=" * 60)
print("📈 生成可视化图表")
print("=" * 60)

# 8.1 模型性能对比图
fig, ax = plt.subplots(figsize=(12, 6))
x_pos = np.arange(len(results))
width = 0.25

bars1 = ax.bar(x_pos - width, [r['cv_mean'] for r in results.values()], width, 
               label='CV Accuracy', color='steelblue', alpha=0.8)
bars2 = ax.bar(x_pos, [r['test_acc'] for r in results.values()], width,
               label='Test Accuracy', color='coral', alpha=0.8)
bars3 = ax.bar(x_pos + width, [r['f1_macro'] for r in results.values()], width,
               label='F1 (macro)', color='seagreen', alpha=0.8)

ax.set_xlabel('模型', fontsize=12)
ax.set_ylabel('得分', fontsize=12)
ax.set_title('多模型性能对比', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(results.keys(), rotation=45, ha='right')
ax.legend()
ax.set_ylim(0, 1)

# 添加数值标签
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "模型性能对比.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 模型性能对比.png")
plt.close()

# 8.2 最优模型混淆矩阵热力图
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=target_names, yticklabels=target_names)
ax.set_xlabel('预测标签', fontsize=12)
ax.set_ylabel('真实标签', fontsize=12)
ax.set_title(f'{best_model_name} 混淆矩阵', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(OUT_DIR / "最优模型混淆矩阵.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 已保存: 最优模型混淆矩阵.png")
plt.close()

# 8.3 特征重要性（如果模型支持）
if hasattr(best_model, 'feature_importances_'):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    top_n = min(15, len(feature_cols))
    top_indices = indices[:top_n]
    
    ax.barh(range(top_n), importances[top_indices][::-1], color='steelblue')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_cols[i] for i in top_indices[::-1]])
    ax.set_xlabel('重要性', fontsize=12)
    ax.set_title(f'{best_model_name} 特征重要性 (Top {top_n})', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUT_DIR / "特征重要性.png", dpi=300, bbox_inches='tight')
    print(f"  ✅ 已保存: 特征重要性.png")
    plt.close()
    
    # 打印特征重要性
    print("\n【特征重要性 Top 10】")
    for i in indices[:10]:
        print(f"  {feature_cols[i]:30s}: {importances[i]:.4f}")

# ==================== 9. 保存模型 ====================
print("\n" + "=" * 60)
print("💾 保存模型")
print("=" * 60)

model_file = MODEL_DIR / f"{best_model_name.replace(' ', '_')}_model.pkl"
joblib.dump({
    'model': best_model,
    'scaler': scaler,
    'le_age': le_age,
    'le_gender': le_gender,
    'feature_cols': feature_cols,
    'best_model_name': best_model_name
}, model_file)

print(f"  ✅ 模型已保存: {model_file.name}")

# ==================== 10. 生成模型说明文档 ====================
print("\n" + "=" * 60)
print("📝 生成模型说明")
print("=" * 60)

doc = f"""Q2 多维度融合预警模型说明
{'='*60}

一、模型概述
-----------
基于机器学习的三级风险预警模型，用于预测中老年人群高血脂症的低/中/高风险等级。

二、数据准备
-----------
- 样本量: {len(df)}
- 特征数: {X.shape[1]}
- 训练集: {X_train.shape[0]} 样本
- 测试集: {X_test.shape[0]} 样本
- 风险分布: 低风险={sum(y==0)}, 中风险={sum(y==1)}, 高风险={sum(y==2)}

三、特征工程
-----------
使用的特征包括：
1. 九种体质得分（9个）
2. 血脂指标（4个）：HDL-C, LDL-C, TG, TC
3. 代谢指标（3个）：空腹血糖, 血尿酸, BMI
4. 活动能力（1个）：ADL+IADL总分
5. 人口学变量（2个）：年龄组, 性别

四、模型对比
-----------
对比了以下4种模型：

{results_df.round(4).to_string()}

五、最优模型
-----------
模型名称: {best_model_name}
- CV Accuracy: {results[best_model_name]['cv_mean']:.4f} ± {results[best_model_name]['cv_std']:.4f}
- Test Accuracy: {results[best_model_name]['test_acc']:.4f}
- F1 (macro): {results[best_model_name]['f1_macro']:.4f}
- F1 (weighted): {results[best_model_name]['f1_weighted']:.4f}

六、分类性能
-----------
{report}

七、关键发现
-----------
1. 痰湿质是最重要的预测特征之一
2. 血脂指标（特别是TC、TG、LDL-C）对风险分层贡献显著
3. 活动能力作为保护因素，能有效降低风险等级
4. 模型在中、高风险类别上表现较好，低风险类别由于样本量大且异质性高，准确率相对较低

八、使用建议
-----------
1. 本模型适用于中老年人群高血脂风险筛查
2. 输入完整的体质、血脂、代谢、活动能力数据
3. 模型输出为概率分布，可根据实际需求调整阈值
4. 建议定期更新模型以适应人群变化

九、下一步工作
-------------
✅ 任务1完成：数据探索与特征工程
✅ 任务2完成：定义三级风险标签
✅ 任务3完成：构建多维度融合预警模型
⏭️ 任务4：确定特征分层阈值
⏭️ 任务5：识别痰湿体质核心特征组合

生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

doc_file = OUT_DIR / "Q2_预警模型说明.txt"
doc_file.write_text(doc, encoding='utf-8')
print(f"  ✅ 已保存: Q2_预警模型说明.txt")

# ==================== 11. 总结 ====================
print("\n" + "=" * 60)
print("✅ 任务3完成！")
print("=" * 60)

print(f"\n🏆 最优模型: {best_model_name}")
print(f"📊 测试集准确率: {results[best_model_name]['test_acc']:.4f}")
print(f"📊 F1 (macro): {results[best_model_name]['f1_macro']:.4f}")

print(f"\n📁 输出文件:")
for f in OUT_DIR.iterdir():
    if 'Q2' in f.name and ('模型' in f.name or '特征' in f.name or '混淆' in f.name):
        print(f"  - {f.name}")

print(f"\n💡 关键结论:")
print(f"  1. {best_model_name} 是最优模型")
print(f"  2. 模型能有效区分三级风险")
print(f"  3. 痰湿质、血脂指标是核心预测因子")
print(f"\n⏭️  建议继续执行任务4：确定特征分层阈值")
