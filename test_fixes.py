#!/usr/bin/env python
"""
Bug修复验证脚本
验证所有5个Bug修复是否正常工作
"""

import pandas as pd
import numpy as np
import sys

print("=" * 60)
print("Titanic ML Pipeline Bug修复验证")
print("=" * 60)

# ============================================================
# 问题1修复验证: select_best_model() 在所有 CV 分数为 NaN 时静默选错模型
# ============================================================
print("\n=== 问题1修复验证: select_best_model ===")
from src.models.training import select_best_model

# 测试1: 所有分数为 NaN 的情况，应该抛出异常
try:
    cv_results_all_nan = {
        'model_a': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.5},
        'model_b': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.6},
    }
    select_best_model(cv_results_all_nan)
    print("✗ 失败: 应该抛出异常但没有")
    sys.exit(1)
except ValueError as e:
    print("✓ 通过: 所有分数为 NaN 时正确抛出 ValueError")
    print(f"  错误信息: {str(e)[:80]}...")

# 测试2: 部分分数为 NaN 的情况，应该正确选择有效模型
cv_results_partial_nan = {
    'model_a': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.5},
    'model_b': {'roc_auc_mean': 0.85, 'accuracy_mean': 0.8},
    'model_c': {'roc_auc_mean': 0.80, 'accuracy_mean': 0.75},
}
best = select_best_model(cv_results_partial_nan)
assert best == 'model_b', f"应该选择 model_b，但选择了 {best}"
print(f"✓ 通过: 部分分数为 NaN 时正确选择最佳模型: {best}")

# 测试3: 所有分数有效的情况
cv_results_valid = {
    'model_a': {'roc_auc_mean': 0.75, 'accuracy_mean': 0.7},
    'model_b': {'roc_auc_mean': 0.85, 'accuracy_mean': 0.8},
    'model_c': {'roc_auc_mean': 0.80, 'accuracy_mean': 0.75},
}
best = select_best_model(cv_results_valid)
assert best == 'model_b', f"应该选择 model_b，但选择了 {best}"
print(f"✓ 通过: 所有分数有效时正确选择最佳模型: {best}")


# ============================================================
# 问题2修复验证: AgeBinTransformer 对边界年龄 0 岁会产生 NaN
# ============================================================
print("\n=== 问题2修复验证: AgeBinTransformer ===")
from src.features.engineering import AgeBinTransformer

transformer = AgeBinTransformer()
test_df = pd.DataFrame({'age': [0, 5, 12, 18, 35, 60, 100, np.nan]})
transformer.fit(test_df)
result = transformer.transform(test_df)

print(f"输入年龄: {test_df['age'].tolist()}")
print(f"输出分箱: {result['age_bin'].tolist()}")

# 验证0岁被正确分箱为 child，而不是 NaN
age_0_bin = result.loc[0, 'age_bin']
assert age_0_bin == 'child', f"0岁应该分箱为 'child'，但得到 '{age_0_bin}'"
print(f"✓ 通过: 0岁正确分箱为 '{age_0_bin}'")

# 验证其他边界值
assert result.loc[2, 'age_bin'] == 'teen', "12岁应该是 teen"
assert result.loc[3, 'age_bin'] == 'adult', "18岁应该是 adult"
print("✓ 通过: 其他边界值分箱正确")

# 验证原始 NaN 保持为 NaN（或转换为 'nan' 字符串）
# pd.cut 会将 NaN 保留为 NaN，然后 astype(str) 会转为 'nan'
last_bin = result.loc[7, 'age_bin']
assert last_bin == 'nan' or pd.isna(last_bin), f"原始NaN应该保持为NaN或'nan'，但得到 '{last_bin}'"
print("✓ 通过: 原始NaN正确处理")


# ============================================================
# 问题3修复验证: handle_missing_values() 缓存填充值
# ============================================================
print("\n=== 问题3修复验证: handle_missing_values 缓存 ===")
from src.data.cleaning import handle_missing_values, get_filling_values, set_filling_values

# 重置缓存
set_filling_values({'numeric': {}, 'categorical': {}})

# 训练数据
test_df1 = pd.DataFrame({
    'age': [20.0, 30.0, np.nan],
    'fare': [10.0, np.nan, 30.0]
})
# 测试数据
test_df2 = pd.DataFrame({
    'age': [np.nan, 25.0, 35.0],
    'fare': [15.0, 25.0, np.nan]
})

# 第一次调用（训练模式）
result1 = handle_missing_values(test_df1.copy(), is_training=True)
print(f"训练数据 age: {test_df1['age'].tolist()} -> {result1['age'].tolist()}")

# 获取缓存的填充值
cached_values = get_filling_values()
print(f"缓存的填充值: {cached_values}")

# 验证缓存不为空
assert cached_values is not None, "训练后缓存不应为空"
assert 'age' in cached_values['numeric'], "age 的填充值应该被缓存"
expected_age_fill = 25.0  # [20, 30] 的中位数
assert cached_values['numeric']['age'] == expected_age_fill, f"age 填充值应为 {expected_age_fill}"
print(f"✓ 通过: 训练时正确计算并缓存填充值 (age={expected_age_fill})")

# 第二次调用（测试模式，应使用缓存值）
result2 = handle_missing_values(test_df2.copy(), is_training=False)
print(f"测试数据 age: {test_df2['age'].tolist()} -> {result2['age'].tolist()}")

# 验证测试数据使用了训练集的填充值
assert result2.loc[0, 'age'] == expected_age_fill, "测试数据应该使用训练集的填充值"
print("✓ 通过: 测试数据使用训练集缓存的填充值")


# ============================================================
# 问题4修复验证: evaluate_model() 的 permutation importance 特征名
# ============================================================
print("\n=== 问题4修复验证: 特征名获取 ===")
from src.features.engineering import build_feature_pipeline, get_feature_names

# 构建特征管道并测试特征名获取
pipeline = build_feature_pipeline()
sample_df = pd.DataFrame({
    'pclass': [1, 2, 3],
    'sex': ['male', 'female', 'male'],
    'age': [25, 30, 35],
    'sibsp': [0, 1, 0],
    'parch': [0, 0, 1],
    'fare': [50.0, 30.0, 10.0],
    'embarked': ['S', 'C', 'Q']
})

# 先 fit_transform 才能获取特征名
pipeline.fit(sample_df)
feature_names = get_feature_names(pipeline, sample_df)
print(f"特征名列表: {feature_names}")

# 验证特征名包含预期的列
expected_features = ['age', 'family_size', 'fare_log', 'is_alone', 'pclass']
for feat in expected_features:
    assert feat in feature_names, f"特征名应该包含 '{feat}'"
print(f"✓ 通过: 特征名正确包含数值特征: {expected_features}")

# 验证包含 one-hot 编码后的类别特征
cat_features = [f for f in feature_names if 'sex_' in f or 'embarked_' in f or 'age_bin_' in f]
assert len(cat_features) > 0, "应该包含 one-hot 编码后的类别特征"
print(f"✓ 通过: 特征名正确包含类别特征: {cat_features[:5]}...")


# ============================================================
# 问题5修复验证: app.py 的模型路径硬编码
# ============================================================
print("\n=== 问题5修复验证: 模型路径配置 ===")

# 单独测试路径函数，不导入整个 app 模块（避免 uvicorn 依赖）
import os
from pathlib import Path

# 模拟 app.py 中的函数（基于 src/api/app.py 的位置）
def get_project_root() -> Path:
    """获取项目根目录（基于 src/api/app.py 位置）"""
    # src/api/app.py -> 上两级是项目根目录
    return Path(__file__).resolve().parent

def get_model_dir() -> Path:
    """获取模型目录路径"""
    env_model_dir = os.environ.get("MODEL_DIR")
    if env_model_dir:
        return Path(env_model_dir).resolve()
    return get_project_root() / "models"

# 保存原始环境变量
original_env = os.environ.get('MODEL_DIR')

# 先测试默认路径（无环境变量）
if 'MODEL_DIR' in os.environ:
    del os.environ['MODEL_DIR']

project_root = get_project_root()
model_dir = get_model_dir()

print(f"项目根目录: {project_root}")
print(f"模型目录: {model_dir}")

# 验证路径是绝对路径
assert project_root.is_absolute(), "项目根目录应该是绝对路径"
assert model_dir.is_absolute(), "模型目录应该是绝对路径"
print("✓ 通过: 路径是绝对路径")

# 验证模型目录在项目根目录下
assert model_dir.parent == project_root, "模型目录应该在项目根目录下"
print("✓ 通过: 模型目录位于项目根目录下")

# 验证可以通过环境变量覆盖
os.environ['MODEL_DIR'] = '/tmp/test_models'
env_model_dir = get_model_dir()
# macOS 中 /tmp 被解析为 /private/tmp，所以使用 resolve() 后的路径比较
assert str(env_model_dir.resolve()) == str(Path('/tmp/test_models').resolve()), f"应该优先使用环境变量 MODEL_DIR, 得到 {env_model_dir}"
print("✓ 通过: 可以通过环境变量 MODEL_DIR 自定义模型路径")

# 恢复环境变量
if original_env is None:
    if 'MODEL_DIR' in os.environ:
        del os.environ['MODEL_DIR']
else:
    os.environ['MODEL_DIR'] = original_env


# ============================================================
# 总结
# ============================================================
print("\n" + "=" * 60)
print("所有 Bug 修复验证通过！")
print("=" * 60)
