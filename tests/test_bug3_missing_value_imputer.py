"""
Bug 3 修复测试: handle_missing_values() 用训练集中位数填充，但每次调用重新计算

修复文件: src/data/cleaning.py
修复说明:
- 原问题根因: handle_missing_values() 函数每次调用都重新计算中位数/众数，
  导致训练集和测试集使用不同的填充值，违反机器学习原则
- 修复方案: 
  1. 将函数改为 sklearn Transformer 类
  2. 在 fit() 时计算并保存训练集的中位数/众数
  3. 在 transform() 时使用保存的填充值，确保一致性
- 验证要求满足: 训练集和测试集将使用相同的填充值，符合 sklearn Pipeline 规范

运行: pytest tests/test_bug3_missing_value_imputer.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.data.cleaning import MissingValueImputer, handle_missing_values


class TestBug3MissingValueImputer:
    """
    Bug 3 测试: handle_missing_values() 用训练集中位数填充，但每次调用重新计算
    
    验证要求:
    - MissingValueImputer 应在 fit 时保存填充值
    - transform 时应使用保存的填充值
    - 训练集和测试集应使用相同的填充值
    """
    
    def test_imputer_stores_fill_values_on_fit(self):
        """测试: fit 时应保存填充值"""
        df = pd.DataFrame({
            "age": [10, 20, 30, np.nan, 50],
            "fare": [100, 200, np.nan, 400, 500],
            "sex": ["male", "female", np.nan, "male", "female"]
        })
        
        imputer = MissingValueImputer()
        imputer.fit(df)
        
        fill_values = imputer.get_fill_values()
        
        assert "age" in fill_values["numeric"]
        assert "fare" in fill_values["numeric"]
        assert "sex" in fill_values["categorical"]
        assert fill_values["numeric"]["age"] == 25.0
        assert fill_values["numeric"]["fare"] == 300.0
        assert fill_values["categorical"]["sex"] in ["male", "female"]
    
    def test_imputer_uses_stored_values_on_transform(self):
        """测试: transform 时应使用保存的填充值"""
        train_df = pd.DataFrame({
            "age": [10, 20, 30, np.nan, 50],
        })
        
        imputer = MissingValueImputer()
        imputer.fit(train_df)
        stored_median = imputer.get_fill_values()["numeric"]["age"]
        
        test_df = pd.DataFrame({
            "age": [5, np.nan, 100],
        })
        result = imputer.transform(test_df)
        
        assert result["age"].iloc[1] == stored_median
    
    def test_train_test_use_same_fill_values(self):
        """测试: 训练集和测试集应使用相同的填充值"""
        train_df = pd.DataFrame({
            "age": [10, 20, 30, np.nan, 50],
            "embarked": ["S", "C", "S", np.nan, "Q"]
        })
        
        test_df = pd.DataFrame({
            "age": [5, np.nan, 100],
            "embarked": ["S", np.nan, "C"]
        })
        
        imputer = MissingValueImputer()
        imputer.fit(train_df)
        
        train_result = imputer.transform(train_df.copy())
        test_result = imputer.transform(test_df.copy())
        
        train_age_fill = train_result["age"].iloc[3]
        test_age_fill = test_result["age"].iloc[1]
        
        assert train_age_fill == test_age_fill
    
    def test_imputer_sklearn_compatible(self):
        """测试: MissingValueImputer 符合 sklearn Transformer 规范"""
        from sklearn.base import BaseEstimator, TransformerMixin
        
        imputer = MissingValueImputer()
        
        assert isinstance(imputer, BaseEstimator)
        assert isinstance(imputer, TransformerMixin)
        assert hasattr(imputer, 'fit')
        assert hasattr(imputer, 'transform')
        assert hasattr(imputer, 'fit_transform')
    
    def test_handle_missing_values_backward_compatible(self):
        """测试: handle_missing_values 函数保持向后兼容"""
        df = pd.DataFrame({
            "age": [10, 20, np.nan, 40],
            "sex": ["male", np.nan, "female", "male"]
        })
        
        result = handle_missing_values(df.copy())
        
        assert result.isnull().sum().sum() == 0
    
    def test_handle_missing_values_with_imputer(self):
        """测试: handle_missing_values 可接受已拟合的 imputer"""
        train_df = pd.DataFrame({
            "age": [10, 20, 30, np.nan, 50],
        })
        
        imputer = MissingValueImputer()
        imputer.fit(train_df)
        
        test_df = pd.DataFrame({
            "age": [5, np.nan, 100],
        })
        
        result = handle_missing_values(test_df.copy(), imputer=imputer)
        
        assert result["age"].iloc[1] == 25.0
    
    def test_imputer_handles_no_missing_values(self):
        """测试: 无缺失值时 imputer 正常工作"""
        df = pd.DataFrame({
            "age": [10, 20, 30],
            "sex": ["male", "female", "male"]
        })
        
        imputer = MissingValueImputer()
        imputer.fit(df)
        result = imputer.transform(df.copy())
        
        assert result["age"].tolist() == [10, 20, 30]
        assert result["sex"].tolist() == ["male", "female", "male"]
    
    def test_imputer_in_pipeline(self):
        """测试: MissingValueImputer 可用于 sklearn Pipeline"""
        from sklearn.pipeline import Pipeline
        
        df = pd.DataFrame({
            "age": [10, 20, np.nan, 40],
        })
        
        pipeline = Pipeline([
            ("imputer", MissingValueImputer()),
        ])
        
        result = pipeline.fit_transform(df)
        
        assert not result["age"].isnull().any()
