"""
测试用例：Bug 3 - handle_missing_values() 统计量持久化

验证内容: 用训练集中位数填充，但每次调用重新计算
修复: Transformer类，fit时保存训练集统计量，transform时复用
"""
import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from src.data.cleaning import MissingValuesHandler, handle_missing_values


def test_missing_values_handler_persistence():
    """测试：训练集统计量在fit后应持久化，transform时复用"""
    # 创建训练数据
    df_train = pd.DataFrame({
        'age': [22, 28, np.nan, 45, 30],  # 中位数: 29.0 (排序后:22,28,30,45)
        'fare': [7.25, np.nan, 8.05, 53.1, 8.66],  # 中位数: 8.355
        'embarked': ['S', 'C', 'S', np.nan, 'S']  # 众数: 'S'
    })
    
    # 创建测试数据（故意用不同分布的数据）
    df_test = pd.DataFrame({
        'age': [np.nan, np.nan, 50],  # 如果重新计算中位数，测试集的中位数是50
        'fare': [np.nan, 100, np.nan],  # 重新计算中位数会是100
        'embarked': [np.nan, 'Q', np.nan]  # 重新计算众数会是'Q'
    })
    
    handler = MissingValuesHandler()
    handler.fit(df_train)
    
    # 验证训练集统计量已保存
    assert handler.median_vals_['age'] == 29.0, "age中位数应为29.0"
    assert 'fare' in handler.median_vals_, "fare中位数应保存"
    assert handler.mode_vals_['embarked'] == 'S', "embarked众数应为'S'"
    
    # 验证transform使用训练集统计量
    result = handler.transform(df_test)
    
    # 验证使用训练集中位数，不是测试集中位数(50)
    assert result.iloc[0]['age'] == 29.0, f"age应使用训练集中位数29.0，实际{result.iloc[0]['age']}"
    assert result.iloc[0]['embarked'] == 'S', "embarked应使用训练集众数'S'"
    
    print("✓ 训练集统计量正确持久化，transform复用训练集统计量")


def test_missing_values_handler_not_fitted_error():
    """测试：未fit就调用transform应抛出错误"""
    df = pd.DataFrame({'age': [np.nan, 20, 30]})
    handler = MissingValuesHandler()
    
    try:
        handler.transform(df)
        assert False, "未fit应抛出错误"
    except ValueError as e:
        assert "未 fit" in str(e) or "fitted" in str(e).lower()
        print("✓ 未fit调用transform正确抛出错误")


def test_handle_missing_values_backward_compatibility():
    """测试：旧接口函数仍能正常工作"""
    df = pd.DataFrame({
        'age': [22, 28, np.nan, 45, 30],
        'fare': [7.25, np.nan, 8.05, 53.1, 8.66],
    })
    
    result = handle_missing_values(df)
    assert result['age'].isnull().sum() == 0, "缺失值应被填充"
    assert result['fare'].isnull().sum() == 0, "缺失值应被填充"
    print("✓ 旧接口函数向下兼容")


def test_multiple_transform_consistency():
    """测试：多次调用transform结果一致（使用相同统计量）"""
    df_train = pd.DataFrame({
        'age': [22, 28, np.nan, 45, 30],
        'fare': [7.25, np.nan, 8.05, 53.1, 8.66],
        'embarked': ['S', 'C', 'S', np.nan, 'S']
    })
    
    df_test1 = pd.DataFrame({'age': [np.nan, 20], 'fare': [np.nan, 100], 'embarked': [np.nan, 'C']})
    df_test2 = pd.DataFrame({'age': [np.nan, 40], 'fare': [np.nan, 200], 'embarked': [np.nan, 'Q']})
    
    handler = MissingValuesHandler()
    handler.fit(df_train)
    
    result1 = handler.transform(df_test1)
    result2 = handler.transform(df_test2)
    
    # 两次transform应使用相同的统计量
    assert result1.iloc[0]['age'] == result2.iloc[0]['age'], "多次transform应使用相同统计量"
    print("✓ 多次transform结果一致，统计量正确持久化")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("测试 Bug 3: MissingValuesHandler 统计量持久化")
    print("=" * 60)
    test_missing_values_handler_persistence()
    test_missing_values_handler_not_fitted_error()
    test_handle_missing_values_backward_compatibility()
    test_multiple_transform_consistency()
    print("\n✓ Bug 3 所有测试通过!")
    print("=" * 60)
