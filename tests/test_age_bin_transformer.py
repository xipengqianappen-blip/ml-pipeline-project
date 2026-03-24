#!/usr/bin/env python
"""
Bug 2 测试: AgeBinTransformer 对边界年龄 0 岁会产生 NaN

测试内容:
1. 0 岁应正确分箱为 "child"，而不是 NaN
2. 其他边界值（12, 18, 35, 60）应正确分箱
3. 原始数据中的 NaN 应正确处理

修复说明:
- 原问题: pd.cut 使用 right=False 时，边界值 0 岁会被排除在第一个区间外，产生 NaN
- 修复方案: 将第一个区间边界改为 -0.1，确保 0 岁被包含在第一个区间内
- 验证要求: 0 岁乘客的 age_bin 应为 "child"，而非 NaN
"""

import numpy as np
import pandas as pd
import pytest
from src.features.engineering import AgeBinTransformer


class TestAgeBinTransformer:
    """测试 AgeBinTransformer 的边界值处理"""

    def test_age_zero_bins_correctly(self):
        """
        测试: 0 岁应正确分箱为 "child"，而不是 NaN

        验证要求: 0 岁乘客的 age_bin 应为 "child"
        """
        transformer = AgeBinTransformer()
        test_df = pd.DataFrame({'age': [0.0]})

        transformer.fit(test_df)
        result = transformer.transform(test_df)

        age_0_bin = result.loc[0, 'age_bin']
        assert age_0_bin == 'child', f"0岁应该分箱为 'child'，但得到 '{age_0_bin}'"

    def test_boundary_values(self):
        """
        测试: 各区间边界值应正确分箱

        区间定义: [-0.1, 12), [12, 18), [18, 35), [35, 60), [60, 120)
        验证要求:
        - 0-11 岁 -> child
        - 12-17 岁 -> teen
        - 18-34 岁 -> adult
        - 35-59 岁 -> middle_age
        - 60+ 岁 -> senior
        """
        transformer = AgeBinTransformer()
        test_df = pd.DataFrame({
            'age': [0.0, 5.0, 11.9, 12.0, 17.9, 18.0, 34.9, 35.0, 59.9, 60.0, 100.0]
        })

        transformer.fit(test_df)
        result = transformer.transform(test_df)

        expected_bins = ['child', 'child', 'child', 'teen', 'teen', 'adult', 'adult', 'middle_age', 'middle_age', 'senior', 'senior']
        actual_bins = result['age_bin'].tolist()

        for i, (expected, actual) in enumerate(zip(expected_bins, actual_bins)):
            assert actual == expected, f"年龄 {test_df.loc[i, 'age']} 应分箱为 '{expected}'，但得到 '{actual}'"

    def test_nan_preserved(self):
        """
        测试: 原始数据中的 NaN 应正确处理

        验证要求: 原始 age 为 NaN 的行，age_bin 应为 'nan' 或 NaN
        """
        transformer = AgeBinTransformer()
        test_df = pd.DataFrame({'age': [25.0, np.nan, 30.0]})

        transformer.fit(test_df)
        result = transformer.transform(test_df)

        # 有效的年龄应正常分箱
        assert result.loc[0, 'age_bin'] == 'adult'
        assert result.loc[2, 'age_bin'] == 'adult'

        # NaN 应保持为 'nan' 字符串或 NaN
        nan_bin = result.loc[1, 'age_bin']
        assert nan_bin == 'nan' or pd.isna(nan_bin), f"原始NaN应处理为 'nan' 或 NaN，但得到 '{nan_bin}'"

    def test_transform_does_not_modify_original(self):
        """
        测试: transform 不应修改原始 DataFrame

        验证要求: transform 应返回新的 DataFrame，不修改输入
        """
        transformer = AgeBinTransformer()
        original_df = pd.DataFrame({'age': [10.0, 20.0, 30.0]})
        original_copy = original_df.copy()

        transformer.fit(original_df)
        result = transformer.transform(original_df)

        # 原始 DataFrame 不应被修改
        pd.testing.assert_frame_equal(original_df, original_copy)

        # 结果应包含新列
        assert 'age_bin' in result.columns
        assert 'age_bin' not in original_df.columns


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
