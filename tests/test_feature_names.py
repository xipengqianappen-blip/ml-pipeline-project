#!/usr/bin/env python
"""
Bug 4 测试: evaluate_model() 的 permutation importance 特征名显示错误

测试内容:
1. get_feature_names() 应返回正确的特征名列表
2. 特征名应包含数值特征和 one-hot 编码后的类别特征
3. 特征名顺序应与 ColumnTransformer 输出一致

修复说明:
- 原问题: 特征重要性图使用 "Feature {i}" 作为标签，无法识别实际特征
- 修复方案: 调用 get_feature_names() 获取真实的特征名，与 importance 索引对应
- 验证要求: 特征重要性图显示真实的特征名（如 "age", "sex_male" 等）
"""

import pandas as pd
import pytest
from src.features.engineering import build_feature_pipeline, get_feature_names


class TestFeatureNames:
    """测试 get_feature_names 函数的正确性"""

    @pytest.fixture
    def sample_data(self):
        """提供样本数据"""
        return pd.DataFrame({
            'pclass': [1, 2, 3],
            'sex': ['male', 'female', 'male'],
            'age': [25, 30, 35],
            'sibsp': [0, 1, 0],
            'parch': [0, 0, 1],
            'fare': [50.0, 30.0, 10.0],
            'embarked': ['S', 'C', 'Q'],
        })

    @pytest.fixture
    def fitted_pipeline(self, sample_data):
        """提供已拟合的 pipeline"""
        pipeline = build_feature_pipeline()
        pipeline.fit(sample_data)
        return pipeline

    def test_feature_names_not_empty(self, fitted_pipeline, sample_data):
        """
        测试: get_feature_names 应返回非空列表

        验证要求: 应返回特征名列表，且不为空
        """
        feature_names = get_feature_names(fitted_pipeline, sample_data)

        assert isinstance(feature_names, list)
        assert len(feature_names) > 0

    def test_feature_names_contains_numeric(self, fitted_pipeline, sample_data):
        """
        测试: 特征名应包含数值特征

        验证要求: 应包含 age, family_size, fare_log, is_alone, pclass 等数值特征
        """
        feature_names = get_feature_names(fitted_pipeline, sample_data)

        expected_numeric = ['age', 'family_size', 'fare_log', 'is_alone', 'pclass']
        for feat in expected_numeric:
            assert feat in feature_names, f"特征名应包含 '{feat}'"

    def test_feature_names_contains_categorical(self, fitted_pipeline, sample_data):
        """
        测试: 特征名应包含 one-hot 编码后的类别特征

        验证要求: 应包含 sex_female, sex_male, embarked_S/C/Q, age_bin_xxx 等类别特征
        """
        feature_names = get_feature_names(fitted_pipeline, sample_data)

        # 检查 one-hot 编码后的类别特征
        cat_indicators = ['sex_', 'embarked_', 'age_bin_']
        found_categorical = False
        for feat in feature_names:
            if any(indicator in feat for indicator in cat_indicators):
                found_categorical = True
                break

        assert found_categorical, "特征名应包含 one-hot 编码后的类别特征"

    def test_feature_names_count_matches_transformed_shape(self, fitted_pipeline, sample_data):
        """
        测试: 特征名数量应与转换后的特征数量一致

        验证要求: len(feature_names) 应等于 transform 后的列数
        """
        feature_names = get_feature_names(fitted_pipeline, sample_data)
        transformed = fitted_pipeline.transform(sample_data)

        assert len(feature_names) == transformed.shape[1], \
            f"特征名数量 {len(feature_names)} 应与转换后列数 {transformed.shape[1]} 一致"

    def test_feature_names_are_strings(self, fitted_pipeline, sample_data):
        """
        测试: 所有特征名应为字符串类型

        验证要求: 特征名列表中的每个元素都应是字符串
        """
        feature_names = get_feature_names(fitted_pipeline, sample_data)

        for name in feature_names:
            assert isinstance(name, str), f"特征名 '{name}' 应为字符串类型"

    def test_feature_names_unique(self, fitted_pipeline, sample_data):
        """
        测试: 特征名应唯一

        验证要求: 不应有重复的特征名
        """
        feature_names = get_feature_names(fitted_pipeline, sample_data)

        assert len(feature_names) == len(set(feature_names)), "特征名应唯一，不应有重复"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
