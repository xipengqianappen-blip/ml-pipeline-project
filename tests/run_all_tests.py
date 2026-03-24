"""
运行所有Bug修复测试用例
"""
import sys
sys.path.insert(0, '.')

print("\n" + "=" * 70)
print("运行所有 Bug 修复测试用例")
print("=" * 70)

# Bug 1 测试
print("\n📋 测试 Bug 1: select_best_model() NaN处理")
print("-" * 50)
try:
    from tests.test_bug1_select_best_model import (
        test_select_best_model_with_all_nan,
        test_select_best_model_with_partial_nan,
        test_select_best_model_with_valid_scores,
        test_select_best_model_with_different_metric
    )
    test_select_best_model_with_all_nan()
    test_select_best_model_with_partial_nan()
    test_select_best_model_with_valid_scores()
    test_select_best_model_with_different_metric()
    print("✅ Bug 1 测试通过!")
except Exception as e:
    print(f"❌ Bug 1 测试失败: {e}")

# Bug 2 测试
print("\n📋 测试 Bug 2: AgeBinTransformer 边界年龄NaN")
print("-" * 50)
try:
    from tests.test_bug2_age_bin_transformer import (
        test_age_bin_boundary_zero,
        test_age_bin_boundaries,
        test_age_bin_no_nan,
        test_age_bin_normal_cases
    )
    test_age_bin_boundary_zero()
    test_age_bin_boundaries()
    test_age_bin_no_nan()
    test_age_bin_normal_cases()
    print("✅ Bug 2 测试通过!")
except Exception as e:
    print(f"❌ Bug 2 测试失败: {e}")

# Bug 3 测试
print("\n📋 测试 Bug 3: MissingValuesHandler 统计量持久化")
print("-" * 50)
try:
    from tests.test_bug3_missing_values_handler import (
        test_missing_values_handler_persistence,
        test_missing_values_handler_not_fitted_error,
        test_handle_missing_values_backward_compatibility,
        test_multiple_transform_consistency
    )
    test_missing_values_handler_persistence()
    test_missing_values_handler_not_fitted_error()
    test_handle_missing_values_backward_compatibility()
    test_multiple_transform_consistency()
    print("✅ Bug 3 测试通过!")
except Exception as e:
    print(f"❌ Bug 3 测试失败: {e}")

# Bug 4 测试
print("\n📋 测试 Bug 4: permutation importance 特征名显示错误")
print("-" * 50)
try:
    from tests.test_bug4_feature_names import (
        test_get_feature_names_function,
        test_feature_names_in_evaluation_context
    )
    test_get_feature_names_function()
    test_feature_names_in_evaluation_context()
    print("✅ Bug 4 测试通过!")
except Exception as e:
    print(f"❌ Bug 4 测试失败: {e}")

# Bug 5 测试
print("\n📋 测试 Bug 5: app.py 模型路径硬编码")
print("-" * 50)
try:
    from tests.test_bug5_model_path import (
        test_abs_path_logic,
        test_env_var_override,
        test_path_independence,
        test_error_message_contains_path
    )
    test_abs_path_logic()
    test_env_var_override()
    test_path_independence()
    test_error_message_contains_path()
    print("✅ Bug 5 测试通过!")
except Exception as e:
    print(f"❌ Bug 5 测试失败: {e}")

print("\n" + "=" * 70)
print("🎉 所有测试完成!")
print("=" * 70)
