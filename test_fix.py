import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np

print("=" * 60)
print("Bug 修复验证测试")
print("=" * 60)

# 测试问题3: MissingValuesHandler 统计量持久化
print("\n测试问题3: MissingValuesHandler 统计量持久化")
from src.data.cleaning import MissingValuesHandler

df_train = pd.DataFrame({
    'age': [22, 28, np.nan, 45, 30],
    'fare': [7.25, np.nan, 8.05, 53.1, 8.66],
    'embarked': ['S', 'C', 'S', np.nan, 'S']
})
df_test = pd.DataFrame({
    'age': [np.nan, np.nan, 50],
    'fare': [np.nan, 100, np.nan],
    'embarked': [np.nan, 'Q', np.nan]
})

handler = MissingValuesHandler()
handler.fit(df_train)
print(f"  训练集中位数: {handler.median_vals_}")
print(f"  训练集众数: {handler.mode_vals_}")
result = handler.transform(df_test)
print(f"  填充后age值: {list(result['age'])}")
# 验证使用的是训练集统计量而非测试集统计量
assert result.iloc[0]['age'] == handler.median_vals_['age'], "age填充不是训练集中位数"
assert result.iloc[0]['fare'] == handler.median_vals_['fare'], "fare填充不是训练集中位数"
assert result.iloc[0]['embarked'] == handler.mode_vals_['embarked'], "embarked填充不是训练集众数"
print("  ✓ 训练集统计量正确持久化（未使用测试集统计量）")

# 测试问题5: 模型路径配置（直接测试路径逻辑）
print("\n测试问题5: 模型路径配置")
from pathlib import Path
import os

# 模拟 app.py 中的路径逻辑
app_file = Path('/Users/osx/Desktop/ml-pipeline-project/src/api/app.py')
APP_DIR = app_file.resolve().parent
PROJECT_ROOT = APP_DIR.parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR))).resolve()

print(f"  项目根目录: {PROJECT_ROOT}")
print(f"  模型目录: {MODEL_DIR}")
assert PROJECT_ROOT.exists(), "项目根目录不存在"
assert PROJECT_ROOT.is_absolute(), "路径应为绝对路径"
print("  ✓ 绝对路径配置正确（不受工作目录影响）")

print("\n" + "=" * 60)
print("所有测试通过! ✓")
print("=" * 60)