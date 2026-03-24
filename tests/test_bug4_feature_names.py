"""
测试用例：Bug 4 - evaluate_model() 的 permutation importance 特征名显示错误

验证内容: permutation importance 特征名显示错误
修复: 使用 get_feature_names 获取真实特征名称
"""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from src.features.engineering import get_feature_names, build_feature_pipeline


def test_get_feature_names_function():
    """测试：get_feature_names函数应返回正确的特征名称列表"""
    pipeline = build_feature_pipeline()
    
    # 创建模拟数据
    X_sample = pd.DataFrame({
        'pclass': [1, 2, 3],
        'sex': ['male', 'female', 'male'],
        'age': [22, 28, 35],
        'sibsp': [0, 1, 0],
        'parch': [0, 0, 2],
        'fare': [7.25, 71.28, 8.05],
        'embarked': ['S', 'C', 'S']
    })
    
    # 先fit pipeline
    pipeline.fit(X_sample)
    
    feature_names = get_feature_names(pipeline, X_sample)
    
    # 验证结果是列表
    assert isinstance(feature_names, list), "应返回列表"
    
    # 验证列表不为空
    assert len(feature_names) > 0, "特征名列表不应为空"
    
    # 验证包含预期的特征名前缀
    has_sex = any('sex' in name for name in feature_names)
    has_pclass = any('pclass' in name or name == 'pclass' for name in feature_names)
    has_age = any('age' in name or name == 'age' for name in feature_names)
    
    assert has_sex, "应包含sex相关特征"
    assert has_pclass or has_age, "应包含pclass或age等特征"
    
    # 验证没有"Feature X"这样的占位符名称
    for name in feature_names:
        assert not name.startswith('Feature '), f"特征名不应是占位符: {name}"
    
    print(f"✓ get_feature_names返回 {len(feature_names)} 个特征名称")
    print(f"  特征列表: {feature_names[:5]}..." if len(feature_names) > 5 else f"  特征列表: {feature_names}")


def test_feature_names_in_evaluation_context():
    """测试：在评估上下文中特征名称应正确关联"""
    from sklearn.inspection import permutation_importance
    
    pipeline = build_feature_pipeline()
    classifier = RandomForestClassifier(n_estimators=10, random_state=42)
    
    full_pipeline = Pipeline([
        ("feature_engineering", pipeline),
        ("classifier", classifier),
    ])
    
    # 创建模拟数据
    X_sample = pd.DataFrame({
        'pclass': [1, 2, 3, 1, 2],
        'sex': ['male', 'female', 'male', 'female', 'male'],
        'age': [22, 28, 35, 45, 50],
        'sibsp': [0, 1, 0, 1, 0],
        'parch': [0, 0, 2, 0, 0],
        'fare': [7.25, 71.28, 8.05, 100.0, 15.0],
        'embarked': ['S', 'C', 'S', 'S', 'C']
    })
    y_sample = pd.Series([0, 1, 0, 1, 0])
    
    full_pipeline.fit(X_sample, y_sample)
    
    # 模拟evaluation.py中的特征重要性计算
    feature_eng_step = full_pipeline.named_steps["feature_engineering"]
    X_transformed = feature_eng_step.transform(X_sample)
    clf = full_pipeline.named_steps["classifier"]
    
    perm = permutation_importance(
        clf, X_transformed, y_sample,
        n_repeats=2, random_state=42, scoring="roc_auc"
    )
    
    feature_names = get_feature_names(feature_eng_step, X_sample)
    
    # 验证特征数量匹配
    assert len(feature_names) == X_transformed.shape[1], \
        f"特征名称数量({len(feature_names)})应与转换后特征数量({X_transformed.shape[1]})匹配"
    
    # 验证特征重要性DataFrame可以正确创建
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    
    # 验证没有占位符名称
    assert not any(importance_df['feature'].str.startswith('Feature ')), "特征名不应是'Feature X'格式"
    
    print("✓ 特征名称与转换后特征数量匹配")
    print("✓ 特征重要性DataFrame可正确创建，无'Feature X'占位符")
    print(f"  特征重要性排名前3:")
    for _, row in importance_df.head(3).iterrows():
        print(f"    - {row['feature']}: {row['importance_mean']:.4f}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("测试 Bug 4: permutation importance 特征名显示错误")
    print("=" * 60)
    test_get_feature_names_function()
    print()
    test_feature_names_in_evaluation_context()
    print("\n✓ Bug 4 所有测试通过!")
    print("=" * 60)
