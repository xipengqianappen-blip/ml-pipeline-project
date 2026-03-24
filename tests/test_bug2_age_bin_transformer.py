"""
测试用例：Bug 2 - AgeBinTransformer 边界年龄NaN

验证内容: AgeBinTransformer 对边界年龄 0 岁会产生 NaN
修复: 添加 include_lowest=True 确保0岁包含在第一个bin中
"""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from src.features.engineering import AgeBinTransformer


def test_age_bin_boundary_zero():
    """测试：0岁年龄应正确分到child bin"""
    transformer = AgeBinTransformer()
    X = pd.DataFrame({'age': [0, 0.0, 0.5]})
    result = transformer.transform(X)
    for idx in range(len(result)):
        assert result.iloc[idx]['age_bin'] == 'child', f"0岁应分到child bin，实际: {result.iloc[idx]['age_bin']}"
    print("✓ 0岁年龄正确分到child bin")


def test_age_bin_boundaries():
    """测试各边界年龄的分箱正确性"""
    transformer = AgeBinTransformer()
    # 各区间边界点测试
    boundary_ages = [0, 11.999, 12, 17.999, 18, 34.999, 35, 59.999, 60, 119.999]
    expected_bins = ['child', 'child', 'teen', 'teen', 'adult', 'adult', 'middle_age', 'middle_age', 'senior', 'senior']
    
    X = pd.DataFrame({'age': boundary_ages})
    result = transformer.transform(X)
    
    for age, expected, actual in zip(boundary_ages, expected_bins, result['age_bin']):
        assert actual == expected, f"年龄{age}应为{expected}，实际{actual}"
    print("✓ 各边界年龄分箱正确")


def test_age_bin_no_nan():
    """测试：无论输入如何，结果中不应有nan字符串"""
    transformer = AgeBinTransformer()
    X = pd.DataFrame({'age': [-1, 0, 12, 35, 60, 120, 200, np.nan]})
    result = transformer.transform(X)
    
    # 结果不应包含字符串'nan'
    assert 'nan' not in result['age_bin'].values, "分箱结果不应有字符串nan"
    
    # 异常值应标记为unknown
    assert result.iloc[0]['age_bin'] == 'unknown', "负年龄应标记为unknown"
    assert result.iloc[-1]['age_bin'] == 'unknown', "NaN值应标记为unknown"
    
    print("✓ 结果中无NaN，异常值正确标记为unknown")


def test_age_bin_normal_cases():
    """测试常规年龄分箱"""
    transformer = AgeBinTransformer()
    test_cases = [
        (5, 'child'),
        (15, 'teen'),
        (25, 'adult'),
        (45, 'middle_age'),
        (70, 'senior'),
    ]
    
    ages = [age for age, _ in test_cases]
    expected = [exp for _, exp in test_cases]
    
    X = pd.DataFrame({'age': ages})
    result = transformer.transform(X)
    
    for (age, exp), actual in zip(test_cases, result['age_bin']):
        assert actual == exp, f"年龄{age}应为{exp}，实际{actual}"
    print("✓ 常规年龄分箱正确")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("测试 Bug 2: AgeBinTransformer 边界年龄NaN")
    print("=" * 60)
    test_age_bin_boundary_zero()
    test_age_bin_boundaries()
    test_age_bin_no_nan()
    test_age_bin_normal_cases()
    print("\n✓ Bug 2 所有测试通过!")
    print("=" * 60)
