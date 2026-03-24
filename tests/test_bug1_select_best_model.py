"""
测试用例：Bug 1 - select_best_model() NaN处理

验证内容: 问题：select_best_model() 在所有 CV 分数为 NaN 时静默选错模型
修复: 添加NaN校验，无有效模型时抛出明确错误
"""
import sys
sys.path.insert(0, '.')
import pytest
import numpy as np
from src.models.training import select_best_model


def test_select_best_model_with_all_nan():
    """测试：所有模型分数均为NaN时应抛出ValueError"""
    cv_results_nan = {
        'model_a': {'roc_auc_mean': np.nan, 'accuracy_mean': np.nan},
        'model_b': {'roc_auc_mean': np.nan, 'accuracy_mean': np.nan}
    }
    
    try:
        select_best_model(cv_results_nan)
        assert False, "应该抛出异常"
    except ValueError as e:
        assert "NaN" in str(e) or "有效" in str(e)
        print("✓ 所有模型为NaN时正确抛出异常")


def test_select_best_model_with_partial_nan():
    """测试部分模型为NaN时应忽略NaN，仅从有效模型中选择"""
    cv_results_mixed = {
        'model_a': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.85},
        'model_b': {'roc_auc_mean': 0.92, 'accuracy_mean': 0.88}
    }
    best = select_best_model(cv_results_mixed)
    assert best == 'model_b'
    print("✓ 部分模型为NaN时从有效模型中选择正确")


def test_select_best_model_with_valid_scores():
    """测试正常场景选择分数最高的模型"""
    cv_results_valid = {
        'model_a': {'roc_auc_mean': 0.85},
        'model_b': {'roc_auc_mean': 0.92},
        'model_c': {'roc_auc_mean': 0.88}
    }
    best = select_best_model(cv_results_valid, metric='roc_auc_mean')
    assert best == 'model_b'
    print("✓ 有效场景正确选择分数最高的模型")


def test_select_best_model_with_different_metric():
    """测试按不同指标选择"""
    cv_results = {
        'model_a': {'accuracy_mean': 0.85, 'f1_mean': 0.82},
        'model_b': {'accuracy_mean': 0.82, 'f1_mean': 0.88}
    }
    best_acc = select_best_model(cv_results, metric='accuracy_mean')
    best_f1 = select_best_model(cv_results, metric='f1_mean')
    assert best_acc == 'model_a'
    assert best_f1 == 'model_b'
    print("✓ 按不同指标选择正确")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("测试 Bug 1: select_best_model() NaN处理")
    print("=" * 60)
    test_select_best_model_with_all_nan()
    test_select_best_model_with_partial_nan()
    test_select_best_model_with_valid_scores()
    test_select_best_model_with_different_metric()
    print("\n✓ Bug 1 所有测试通过!")
    print("=" * 60)
