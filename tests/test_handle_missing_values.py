#!/usr/bin/env python
"""
Bug 3 测试: handle_missing_values() 用训练集中位数填充，但每次调用重新计算

测试内容:
1. 训练时计算的填充值应被缓存
2. 测试时应使用训练集缓存的填充值
3. 多次调用应返回一致的填充结果

修复说明:
- 原问题: 每次调用 handle_missing_values 都重新计算中位数/众数，效率低且测试集可能使用不同值
- 修复方案:
  1. 使用全局变量 _FILLING_VALUES 缓存训练集的填充值
  2. 增加 is_training 参数，训练时计算并缓存填充值
  3. 提供 get_filling_values() 和 set_filling_values() 接口
- 验证要求: 多次调用使用相同填充值，测试集使用训练集计算的值
"""

import numpy as np
import pandas as pd
import pytest
from src.data.cleaning import (
    handle_missing_values,
    get_filling_values,
    set_filling_values,
    compute_filling_values,
)


class TestHandleMissingValues:
    """测试 handle_missing_values 的缓存机制"""

    def setup_method(self):
        """每个测试方法前重置缓存"""
        set_filling_values({'numeric': {}, 'categorical': {}})

    def test_training_caches_filling_values(self):
        """
        测试: 训练时应计算并缓存填充值

        验证要求: is_training=True 时，应计算填充值并缓存到全局变量
        """
        train_df = pd.DataFrame({
            'age': [20.0, 30.0, np.nan],  # 中位数应为 25.0
            'fare': [10.0, np.nan, 30.0],  # 中位数应为 20.0
        })

        # 训练模式
        result = handle_missing_values(train_df.copy(), is_training=True)

        # 验证缓存
        cached = get_filling_values()
        assert cached is not None, "训练后缓存不应为空"
        assert 'age' in cached['numeric'], "age 的填充值应被缓存"
        assert cached['numeric']['age'] == 25.0, f"age 填充值应为 25.0，但为 {cached['numeric']['age']}"
        assert cached['numeric']['fare'] == 20.0, f"fare 填充值应为 20.0，但为 {cached['numeric']['fare']}"

    def test_testing_uses_cached_values(self):
        """
        测试: 测试时应使用训练集缓存的填充值

        验证要求: is_training=False 时，应使用训练集计算的填充值，而非测试集自身的中位数
        """
        # 先训练
        train_df = pd.DataFrame({
            'age': [20.0, 30.0, np.nan],  # 中位数 25.0
        })
        handle_missing_values(train_df.copy(), is_training=True)

        # 再测试（使用不同的数据分布）
        test_df = pd.DataFrame({
            'age': [np.nan, 100.0, 200.0],  # 如果重新计算，中位数会是 150.0
        })
        result = handle_missing_values(test_df.copy(), is_training=False)

        # 应使用训练集的填充值 25.0，而非测试集的中位数 150.0
        assert result.loc[0, 'age'] == 25.0, f"应使用训练集填充值 25.0，但得到 {result.loc[0, 'age']}"

    def test_explicit_filling_values_override_cache(self):
        """
        测试: 传入 filling_values 参数应覆盖缓存

        验证要求: 可以通过 filling_values 参数显式指定填充值
        """
        # 先设置缓存
        set_filling_values({'numeric': {'age': 100.0}, 'categorical': {}})

        # 使用显式填充值
        custom_values = {'numeric': {'age': 50.0}, 'categorical': {}}
        test_df = pd.DataFrame({'age': [np.nan]})

        result = handle_missing_values(test_df.copy(), filling_values=custom_values, is_training=False)

        # 应使用显式指定的 50.0，而非缓存的 100.0
        assert result.loc[0, 'age'] == 50.0, f"应使用显式填充值 50.0，但得到 {result.loc[0, 'age']}"

    def test_compute_filling_values_function(self):
        """
        测试: compute_filling_values 函数正确计算填充值

        验证要求: 应正确计算数值列的中位数和类别列的众数
        """
        df = pd.DataFrame({
            'age': [10.0, 20.0, 30.0, np.nan],  # 中位数 20.0
            'fare': [5.0, np.nan, 15.0, 35.0],  # 中位数 10.0 (排序后 [5, 15, 35])
            'embarked': ['S', 'C', np.nan, 'S'],  # 众数 'S'
        })

        filling_values = compute_filling_values(df)

        assert filling_values['numeric']['age'] == 20.0
        assert filling_values['numeric']['fare'] == 15.0  # [5, 15, 35] 的中位数是 15
        assert filling_values['categorical']['embarked'] == 'S'

    def test_get_set_filling_values(self):
        """
        测试: get_filling_values 和 set_filling_values 接口

        验证要求: 可以获取和设置填充值缓存
        """
        custom_values = {'numeric': {'age': 99.0}, 'categorical': {'embarked': 'Q'}}

        set_filling_values(custom_values)
        retrieved = get_filling_values()

        assert retrieved == custom_values


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
