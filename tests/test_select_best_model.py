#!/usr/bin/env python
"""
Bug 1 测试: select_best_model() 在所有 CV 分数为 NaN 时静默选错模型

测试内容:
1. 所有模型 CV 分数为 NaN 时，应抛出 ValueError
2. 部分模型 CV 分数为 NaN 时，应从有效模型中选择最佳
3. 所有模型 CV 分数有效时，应正常选择最佳模型

修复说明:
- 原问题: max() 函数在处理全 NaN 时会静默返回第一个元素，导致选错模型
- 修复方案: 增加 NaN 检查，过滤出有效分数后再选择，全为 NaN 时抛出 ValueError
- 验证要求: 所有 CV 分数为 NaN 时抛出异常；部分为 NaN 时从有效模型中选择
"""

import numpy as np
import pytest
from src.models.training import select_best_model


class TestSelectBestModel:
    """测试 select_best_model 函数的 NaN 处理逻辑"""

    def test_all_nan_scores_raises_error(self):
        """
        测试: 所有模型的 CV 分数均为 NaN 时，应抛出 ValueError

        验证要求: 当所有模型的 'roc_auc_mean' 均为 NaN 时，
                 函数应抛出 ValueError 而不是静默选择第一个模型
        """
        cv_results_all_nan = {
            'model_a': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.5},
            'model_b': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.6},
            'model_c': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.7},
        }

        with pytest.raises(ValueError) as exc_info:
            select_best_model(cv_results_all_nan)

        assert "均为 NaN" in str(exc_info.value) or "NaN" in str(exc_info.value)

    def test_partial_nan_selects_from_valid(self):
        """
        测试: 部分模型 CV 分数为 NaN 时，应从有效模型中选择最佳

        验证要求: 当部分模型分数为 NaN 时，
                 应忽略 NaN 模型，从有效分数的模型中选择最佳
        """
        cv_results_partial_nan = {
            'model_a': {'roc_auc_mean': np.nan, 'accuracy_mean': 0.5},   # 无效
            'model_b': {'roc_auc_mean': 0.85, 'accuracy_mean': 0.8},    # 最佳
            'model_c': {'roc_auc_mean': 0.80, 'accuracy_mean': 0.75},   # 次佳
        }

        best = select_best_model(cv_results_partial_nan)

        assert best == 'model_b', f"应选择 model_b (0.85)，但选择了 {best}"

    def test_all_valid_selects_best(self):
        """
        测试: 所有模型 CV 分数有效时，应正常选择最佳模型

        验证要求: 当所有模型分数有效时，应选择分数最高的模型
        """
        cv_results_valid = {
            'model_a': {'roc_auc_mean': 0.75, 'accuracy_mean': 0.7},
            'model_b': {'roc_auc_mean': 0.85, 'accuracy_mean': 0.8},  # 最佳
            'model_c': {'roc_auc_mean': 0.80, 'accuracy_mean': 0.75},
        }

        best = select_best_model(cv_results_valid)

        assert best == 'model_b', f"应选择 model_b (0.85)，但选择了 {best}"

    def test_different_metric(self):
        """
        测试: 使用不同指标选择最佳模型

        验证要求: 可以通过 metric 参数指定其他指标进行选择
        """
        cv_results = {
            'model_a': {'roc_auc_mean': 0.90, 'accuracy_mean': 0.75},  # AUC 最佳
            'model_b': {'roc_auc_mean': 0.85, 'accuracy_mean': 0.85},  # Accuracy 最佳
        }

        # 使用 roc_auc_mean 选择
        best_auc = select_best_model(cv_results, metric='roc_auc_mean')
        assert best_auc == 'model_a'

        # 使用 accuracy_mean 选择
        best_acc = select_best_model(cv_results, metric='accuracy_mean')
        assert best_acc == 'model_b'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
