"""
特征工程模块
Feature Engineering Module

使用 scikit-learn 的自定义 Transformer，可无缝嵌入 Pipeline
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  自定义 Transformer：从 sex/pclass 派生新特征
# ─────────────────────────────────────────────

class FamilySizeTransformer(BaseEstimator, TransformerMixin):
    """sibsp + parch → family_size，并生成 is_alone 标志"""

    def fit(self, X, y=None):
        self.fitted_ = True   # sklearn 1.8+ 要求 fit 后设置带 _ 后缀的属性
        return self

    def transform(self, X):
        X = X.copy()
        X["family_size"] = X["sibsp"] + X["parch"] + 1
        X["is_alone"] = (X["family_size"] == 1).astype(int)
        return X


class AgeBinTransformer(BaseEstimator, TransformerMixin):
    """
    将连续年龄离散化为 5 个区间

    修复说明:
    - 原问题: pd.cut 使用 right=False 时，边界值 0 岁会被排除在第一个区间外，产生 NaN
    - 修复方案: 将第一个区间边界改为 -0.1，确保 0 岁被包含在第一个区间内
    - 验证要求: 0 岁乘客的 age_bin 应为 "child"，而非 NaN
    """

    # 修复: 第一个边界改为 -0.1，确保 0 岁被包含在第一个区间 [0, 12) 内
    BINS = [-0.1, 12, 18, 35, 60, 120]
    LABELS = ["child", "teen", "adult", "middle_age", "senior"]

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        age_bins = pd.cut(
            X["age"],
            bins=self.BINS,
            labels=self.LABELS,
            right=False,  # 左闭右开区间
        )

        # 防御性检查: 确保没有 NaN 值（除原始 age 列本身为 NaN 的情况）
        if age_bins.isnull().any() and X["age"].notna().any():
            null_mask = age_bins.isnull() & X["age"].notna()
            if null_mask.any():
                invalid_ages = X.loc[null_mask, "age"].unique()
                logger.warning(
                    f"AgeBinTransformer: 以下年龄值无法分箱: {invalid_ages}"
                )

        X["age_bin"] = age_bins.astype(str)
        return X


class FareLogTransformer(BaseEstimator, TransformerMixin):
    """对 fare 做 log1p 变换，消除右偏"""

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X["fare_log"] = np.log1p(X["fare"])
        return X


class DropRawColumnsTransformer(BaseEstimator, TransformerMixin):
    """删除已被派生特征替代的原始列"""

    def __init__(self, cols_to_drop=None):
        self.cols_to_drop = cols_to_drop or ["sibsp", "parch", "fare"]

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        existing = [c for c in self.cols_to_drop if c in X.columns]
        return X.drop(columns=existing)


# ─────────────────────────────────────────────
#  特征定义（在所有自定义变换后使用）
# ─────────────────────────────────────────────

NUMERIC_FEATURES = ["age", "family_size", "fare_log", "is_alone"]
CATEGORICAL_FEATURES = ["sex", "embarked", "age_bin"]
PCLASS_FEATURE = ["pclass"]      # 有序类别，也可直接作数值用

TARGET = "survived"


def build_feature_pipeline() -> Pipeline:
    """
    构建完整的特征工程 Pipeline

    步骤:
      1. FamilySizeTransformer  — 家庭规模
      2. AgeBinTransformer      — 年龄分箱
      3. FareLogTransformer     — 票价对数
      4. DropRawColumnsTransformer — 清理原始列
      5. ColumnTransformer      — 数值标准化 + 类别编码
    """
    # 步骤 1-4：自定义特征衍生（作用在 DataFrame 上）
    derive_features = Pipeline([
        ("family_size",   FamilySizeTransformer()),
        ("age_bin",       AgeBinTransformer()),
        ("fare_log",      FareLogTransformer()),
        ("drop_raw_cols", DropRawColumnsTransformer()),
    ])

    # 步骤 5：标准化 & 编码（ColumnTransformer 输出 numpy array）
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    col_transformer = ColumnTransformer(
        transformers=[
            ("num",   numeric_transformer,    NUMERIC_FEATURES + PCLASS_FEATURE),
            ("cat",   categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    feature_pipeline = Pipeline([
        ("derive",  derive_features),
        ("encode",  col_transformer),
    ])

    return feature_pipeline


def get_feature_names(feature_pipeline: Pipeline, X_sample: pd.DataFrame) -> list:
    """获取 ColumnTransformer 输出的完整特征名"""
    ct = feature_pipeline.named_steps["encode"]
    num_names = NUMERIC_FEATURES + PCLASS_FEATURE
    cat_names = ct.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    return num_names + cat_names


if __name__ == "__main__":
    from src.data.cleaning import clean_data

    df = clean_data("data/raw/passengers.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    pipeline = build_feature_pipeline()
    X_transformed = pipeline.fit_transform(X)
    print(f"特征工程后维度: {X_transformed.shape}")
    print(f"特征名: {get_feature_names(pipeline, X)}")
