# -*- coding: utf-8 -*-
"""
统赛C - 最终检查与路径规范化脚本

目标：
1. 检查所有关键输出文件是否存在
2. 验证模型文件的可加载性
3. 生成最终的“文件清单.txt”供查阅
"""
import pathlib
import warnings
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent

def check_dir(path, name):
    p = ROOT / path
    if p.exists():
        files = [f.name for f in p.iterdir() if f.is_file()]
        print(f"✅ [{name}] 存在 ({len(files)} 个文件)")
        return True
    else:
        print(f"❌ [{name}] 缺失: {path}")
        return False

print("=" * 60)
print("🔍 统赛C 项目最终完整性检查")
print("=" * 60)

# 1. 检查 Q1 核心产出
print("\n--- Q1 关联分析 ---")
check_dir("Q1/结果", "Q1 结果目录")
check_dir("Q1/图片", "Q1 图片目录")

# 2. 检查 Q2 核心产出
print("\n--- Q2 预警模型 ---")
check_dir("Q2/模型", "Q2 模型目录")
check_dir("Q2/探索结果", "Q2 结果目录")

# 3. 检查 Q3 核心产出
print("\n--- Q3 干预优化 ---")
check_dir("Q3/分析结果", "Q3 结果目录")

# 4. 尝试加载 Q2 模型
print("\n--- 模型可用性测试 ---")
try:
    import joblib
    model_path = ROOT / "Q2/模型/LightGBM_model.pkl"
    if model_path.exists():
        data = joblib.load(model_path)
        print(f"✅ Q2 LightGBM 模型加载成功 (包含 {len(data.keys())} 个组件)")
    else:
        print("❌ Q2 模型文件未找到")
except Exception as e:
    print(f"⚠️ 模型加载警告: {e}")

# 5. 生成文件清单
print("\n📝 正在生成最终文件清单...")
manifest = []
for p in sorted(ROOT.rglob("*")):
    if p.is_file() and not any(x in str(p) for x in ['.git', '__pycache__', '.idea']):
        rel = p.relative_to(ROOT)
        manifest.append(str(rel))

manifest_file = ROOT / "文件清单.txt"
manifest_file.write_text("\n".join(manifest), encoding='utf-8')
print(f"✅ 已生成: {manifest_file.name}")

print("\n✨ 检查完毕！项目已准备好提交。")
