"""
Bug 1 修复测试: select_best_model() 在所有 CV 分数为 NaN 时静默选错模型

修复文件: src/models/training.py
修复说明:
- 原问题根因: 当所有 CV 分数为 NaN 时，max() 会因 NaN 比较行为返回第一个模型，
  导致静默选错模型
- 修复方案: 
  1. 先过滤掉指标值为 NaN 的模型
  2. 若所有模型指标均为 NaN，抛出 ValueError 异常
  3. 对有效模型进行正常选择
- 验证要求满足: 所有 CV 分数为 NaN 时会抛出明确异常，不会静默选择错误模型

运行: pytest tests/test_bug1_select_best_model.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.models.training import select_best_model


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
    
    def test_single_valid_model_selected(self):
        """测试: 只有一个有效模型时应选择该模型"""
        cv_results = {
            "model_a": {"roc_auc_mean": np.nan},
            "model_b": {"roc_auc_mean": 0.75},
            "model_c": {"roc_auc_mean": np.nan},
        }
        
        best = select_best_model(cv_results, metric="roc_auc_mean")
        assert best == "model_b"
    
    def test_different_metric_selection(self):
        """测试: 使用不同指标时正确选择"""
        cv_results = {
            "model_a": {"roc_auc_mean": 0.90, "f1_mean": 0.70},
            "model_b": {"roc_auc_mean": 0.80, "f1_mean": 0.85},
            "model_c": {"roc_auc_mean": 0.85, "f1_mean": 0.80},
        }
        
        best_by_auc = select_best_model(cv_results, metric="roc_auc_mean")
        best_by_f1 = select_best_model(cv_results, metric="f1_mean")
        
        assert best_by_auc == "model_a"
        assert best_by_f1 == "model_b"
