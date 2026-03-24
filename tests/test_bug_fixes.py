"""
Bug 修复测试套件
Bug Fix Test Suite

针对 5 个 Bug 修复的验证测试
运行: pytest tests/test_bug_fixes.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import tempfile
import json

from src.models.training import select_best_model
from src.features.engineering import AgeBinTransformer, get_feature_names, build_feature_pipeline
from src.data.cleaning import MissingValueImputer, handle_missing_values


# ─────────────────────────────────────────────
#  Bug 1: select_best_model() 在所有 CV 分数为 NaN 时静默选错模型
# ─────────────────────────────────────────────

class TestBug1SelectBestModel:
    """
    Bug 1 测试: select_best_model() 在所有 CV 分数为 NaN 时静默选错模型
    
    验证要求:
    - 当所有模型的指标均为 NaN 时，应抛出 ValueError 异常
    - 当部分模型指标为 NaN 时，应正确选择有效模型中的最佳者
    """
    
    def test_all_nan_scores_raises_error(self):
        """测试: 所有 CV 分数为 NaN 时应抛出 ValueError"""
        cv_results = {
            "model_a": {"roc_auc_mean": np.nan, "accuracy_mean": np.nan},
            "model_b": {"roc_auc_mean": np.nan, "accuracy_mean": np.nan},
            "model_c": {"roc_auc_mean": np.nan, "accuracy_mean": np.nan},
        }
        
        with pytest.raises(ValueError) as excinfo:
            select_best_model(cv_results, metric="roc_auc_mean")
        
        assert "所有模型" in str(excinfo.value)
        assert "NaN" in str(excinfo.value)
    
    def test_partial_nan_scores_selects_valid_model(self):
        """测试: 部分模型分数为 NaN 时应正确选择有效模型"""
        cv_results = {
            "model_a": {"roc_auc_mean": np.nan},
            "model_b": {"roc_auc_mean": 0.85},
            "model_c": {"roc_auc_mean": 0.75},
        }
        
        best = select_best_model(cv_results, metric="roc_auc_mean")
        assert best == "model_b"
    
    def test_all_valid_scores_normal_selection(self):
        """测试: 所有分数有效时正常选择最佳模型"""
        cv_results = {
            "model_a": {"roc_auc_mean": 0.80},
            "model_b": {"roc_auc_mean": 0.90},
            "model_c": {"roc_auc_mean": 0.85},
        }
        
        best = select_best_model(cv_results, metric="roc_auc_mean")
        assert best == "model_b"
    
    def test_missing_metric_in_results(self):
        """测试: 指标不存在于结果中时视为 NaN"""
        cv_results = {
            "model_a": {"accuracy_mean": 0.80},
            "model_b": {"accuracy_mean": 0.85},
        }
        
        with pytest.raises(ValueError):
            select_best_model(cv_results, metric="roc_auc_mean")


# ─────────────────────────────────────────────
#  Bug 2: AgeBinTransformer 对边界年龄 0 岁会产生 NaN
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
#  Bug 3: handle_missing_values() 用训练集中位数填充，但每次调用重新计算
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
#  Bug 4: evaluate_model() 的 permutation importance 特征名显示错误
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
#  Bug 5: app.py 的模型路径硬编码为相对路径
# ─────────────────────────────────────────────

class TestBug5ModelPath:
    """
    Bug 5 测试: app.py 的模型路径硬编码为相对路径
    
    验证要求:
    - 默认模型路径应为项目根目录下的 models
    - 环境变量 MODEL_DIR 应能覆盖默认路径
    """
    
    def test_default_model_dir_is_absolute(self):
        """测试: 默认模型路径应为绝对路径"""
        import os
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import DEFAULT_MODEL_DIR
            
            assert DEFAULT_MODEL_DIR.is_absolute()
            assert DEFAULT_MODEL_DIR.name == "models"
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_default_model_dir_points_to_project_root(self):
        """测试: 默认模型路径指向项目根目录"""
        import os
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import DEFAULT_MODEL_DIR
            
            assert "ml-pipeline-project" in str(DEFAULT_MODEL_DIR)
            assert "src" not in DEFAULT_MODEL_DIR.parts[-3:]
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_model_dir_from_environment_variable(self, monkeypatch):
        """测试: 环境变量 MODEL_DIR 应能覆盖默认路径"""
        import sys
        
        custom_path = "/custom/model/path"
        monkeypatch.setenv("MODEL_DIR", custom_path)
        
        if "src.utils" in sys.modules:
            del sys.modules["src.utils"]
        
        import importlib
        import src.utils as utils_module
        importlib.reload(utils_module)
        
        assert str(utils_module.DEFAULT_MODEL_DIR) == custom_path
    
    def test_get_default_model_dir_function(self):
        """测试: get_default_model_dir 函数返回正确路径"""
        import os
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import get_default_model_dir
            
            result = get_default_model_dir()
            
            assert result.is_absolute()
            assert result.name == "models"
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_get_default_model_dir_with_env(self, monkeypatch):
        """测试: 环境变量设置时 get_default_model_dir 返回正确路径"""
        custom_path = "/custom/model/path"
        monkeypatch.setenv("MODEL_DIR", custom_path)
        
        from src.utils import get_default_model_dir
        
        result = get_default_model_dir()
        
        assert str(result) == custom_path
