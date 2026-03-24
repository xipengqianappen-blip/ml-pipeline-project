"""
Bug 4 修复测试: evaluate_model() 的 permutation importance 特征名显示错误

修复文件: src/models/evaluation.py
修复说明:
- 原问题根因: 特征重要性图表使用 [f"Feature {i}" for i in importance_df.index] 作为标签，
  显示的是索引而非真实特征名
- 修复方案: 
  1. 导入并调用 get_feature_names() 获取真实特征名
  2. 将特征名添加到 importance_df 中
  3. 使用真实特征名作为 Y 轴标签
- 验证要求满足: 特征重要性图表将显示真实特征名（如 age, sex_female, pclass 等）

运行: pytest tests/test_bug4_feature_names.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from src.features.engineering import get_feature_names, build_feature_pipeline


class TestBug4FeatureNames:
    """
    Bug 4 测试: evaluate_model() 的 permutation importance 特征名显示错误
    
    验证要求:
    - get_feature_names 应返回真实特征名
    - 特征名应包含数值特征和编码后的类别特征
    """
    
    def test_get_feature_names_returns_real_names(self):
        """测试: get_feature_names 应返回真实特征名"""
        df = pd.DataFrame({
            "pclass": [1, 2, 3],
            "sex": ["male", "female", "male"],
            "age": [25, 30, 35],
            "sibsp": [0, 1, 0],
            "parch": [0, 0, 1],
            "fare": [100, 50, 25],
            "embarked": ["S", "C", "Q"],
        })
        
        pipeline = build_feature_pipeline()
        pipeline.fit(df)
        
        feature_names = get_feature_names(pipeline, df)
        
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert "age" in feature_names
        assert "pclass" in feature_names
    
    def test_feature_names_include_one_hot_encoded(self):
        """测试: 特征名应包含 One-Hot 编码后的类别特征"""
        df = pd.DataFrame({
            "pclass": [1, 2, 3],
            "sex": ["male", "female", "male"],
            "age": [25, 30, 35],
            "sibsp": [0, 1, 0],
            "parch": [0, 0, 1],
            "fare": [100, 50, 25],
            "embarked": ["S", "C", "Q"],
        })
        
        pipeline = build_feature_pipeline()
        pipeline.fit(df)
        
        feature_names = get_feature_names(pipeline, df)
        
        sex_features = [f for f in feature_names if f.startswith("sex_")]
        embarked_features = [f for f in feature_names if f.startswith("embarked_")]
        
        assert len(sex_features) > 0
        assert len(embarked_features) > 0
    
    def test_feature_names_match_transformed_shape(self):
        """测试: 特征名数量应与转换后的特征数量匹配"""
        df = pd.DataFrame({
            "pclass": [1, 2, 3],
            "sex": ["male", "female", "male"],
            "age": [25, 30, 35],
            "sibsp": [0, 1, 0],
            "parch": [0, 0, 1],
            "fare": [100, 50, 25],
            "embarked": ["S", "C", "Q"],
        })
        
        pipeline = build_feature_pipeline()
        X_transformed = pipeline.fit_transform(df)
        feature_names = get_feature_names(pipeline, df)
        
        assert len(feature_names) == X_transformed.shape[1]
    
    def test_feature_names_no_generic_labels(self):
        """测试: 特征名不应包含 'Feature 0', 'Feature 1' 等通用标签"""
        df = pd.DataFrame({
            "pclass": [1, 2, 3],
            "sex": ["male", "female", "male"],
            "age": [25, 30, 35],
            "sibsp": [0, 1, 0],
            "parch": [0, 0, 1],
            "fare": [100, 50, 25],
            "embarked": ["S", "C", "Q"],
        })
        
        pipeline = build_feature_pipeline()
        pipeline.fit(df)
        
        feature_names = get_feature_names(pipeline, df)
        
        for name in feature_names:
            assert not name.startswith("Feature ")
    
    def test_feature_names_consistent_across_calls(self):
        """测试: 多次调用返回相同的特征名"""
        df = pd.DataFrame({
            "pclass": [1, 2, 3],
            "sex": ["male", "female", "male"],
            "age": [25, 30, 35],
            "sibsp": [0, 1, 0],
            "parch": [0, 0, 1],
            "fare": [100, 50, 25],
            "embarked": ["S", "C", "Q"],
        })
        
        pipeline = build_feature_pipeline()
        pipeline.fit(df)
        
        names1 = get_feature_names(pipeline, df)
        names2 = get_feature_names(pipeline, df)
        
        assert names1 == names2
    
    def test_feature_names_include_derived_features(self):
        """测试: 特征名应包含派生特征"""
        df = pd.DataFrame({
            "pclass": [1, 2, 3],
            "sex": ["male", "female", "male"],
            "age": [25, 30, 35],
            "sibsp": [0, 1, 0],
            "parch": [0, 0, 1],
            "fare": [100, 50, 25],
            "embarked": ["S", "C", "Q"],
        })
        
        pipeline = build_feature_pipeline()
        pipeline.fit(df)
        
        feature_names = get_feature_names(pipeline, df)
        
        assert "family_size" in feature_names
        assert "is_alone" in feature_names
        assert "fare_log" in feature_names
