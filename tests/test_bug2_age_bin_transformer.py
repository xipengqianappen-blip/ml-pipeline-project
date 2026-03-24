"""
Bug 2 修复测试: AgeBinTransformer 对边界年龄 0 岁会产生 NaN

修复文件: src/features/engineering.py
修复说明:
- 原问题根因: pd.cut 使用 right=False 时，第一个区间为 (0, 12] 不包含边界值 0，
  导致 age=0 时返回 NaN
- 修复方案: 
  1. 添加 include_lowest=True 参数，确保第一个区间包含最小边界值
  2. 对 NaN 值填充为 "unknown" 类别，避免后续处理出错
- 验证要求满足: age=0 会正确分入 "child" 区间，NaN 值会被标记为 "unknown"

运行: pytest tests/test_bug2_age_bin_transformer.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import AgeBinTransformer


class TestBug2AgeBinTransformer:
    """
    Bug 2 测试: AgeBinTransformer 对边界年龄 0 岁会产生 NaN
    
    验证要求:
    - age=0 应正确分入 "child" 区间
    - NaN 值应被标记为 "unknown"
    """
    
    def test_age_zero_gets_child_bin(self):
        """测试: age=0 应正确分入 'child' 区间"""
        df = pd.DataFrame({"age": [0.0]})
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        assert result["age_bin"].iloc[0] == "child"
        assert not result["age_bin"].isnull().any()
    
    def test_age_nan_gets_unknown_label(self):
        """测试: age=NaN 应被标记为 'unknown'"""
        df = pd.DataFrame({"age": [np.nan]})
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        assert result["age_bin"].iloc[0] == "unknown"
    
    def test_boundary_ages_correctly_binned(self):
        """测试: 边界年龄应正确分箱"""
        df = pd.DataFrame({
            "age": [0, 12, 18, 35, 60, 119]
        })
        expected_bins = ["child", "teen", "adult", "middle_age", "senior", "senior"]
        
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        assert result["age_bin"].tolist() == expected_bins
    
    def test_no_nan_in_output(self):
        """测试: 输出不应包含 NaN 值"""
        df = pd.DataFrame({
            "age": [0, 5, 15, 25, 45, 80, np.nan, 0.5]
        })
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        assert not result["age_bin"].isnull().any()
        assert "unknown" in result["age_bin"].values
    
    def test_all_age_bins_present(self):
        """测试: 所有年龄段都应正确分箱"""
        df = pd.DataFrame({
            "age": [0, 5, 15, 25, 50, 80]
        })
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        expected_bins = ["child", "child", "teen", "adult", "middle_age", "senior"]
        assert result["age_bin"].tolist() == expected_bins
    
    def test_negative_age_gets_unknown(self):
        """测试: 负年龄应被标记为 'unknown'"""
        df = pd.DataFrame({"age": [-1, -10]})
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        for val in result["age_bin"].values:
            assert val == "unknown"
    
    def test_transformer_sklearn_compatible(self):
        """测试: AgeBinTransformer 符合 sklearn Transformer 规范"""
        from sklearn.base import BaseEstimator, TransformerMixin
        
        transformer = AgeBinTransformer()
        
        assert isinstance(transformer, BaseEstimator)
        assert isinstance(transformer, TransformerMixin)
        assert hasattr(transformer, 'fit')
        assert hasattr(transformer, 'transform')
        assert hasattr(transformer, 'fit_transform')
    
    def test_fit_transform_returns_dataframe(self):
        """测试: fit_transform 返回 DataFrame"""
        df = pd.DataFrame({"age": [25, 30, 35]})
        transformer = AgeBinTransformer()
        result = transformer.fit_transform(df)
        
        assert isinstance(result, pd.DataFrame)
        assert "age_bin" in result.columns
