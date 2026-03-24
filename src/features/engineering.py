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
    
    修复说明（问题2）：
    - 原问题根因：pd.cut 使用 right=False 时，0 值不包含在第一个 bin [0, 12) 中，
      导致边界年龄 0 岁产生 NaN，astype(str) 后变成 "nan" 字符串
    - 修复方案：1) 添加 include_lowest=True 确保边界值包含；2) 处理 NaN 默认值
    - 验证要求：0 岁年龄能正确分到 "child" bin，无 NaN 产生
    """

    BINS = [0, 12, 18, 35, 60, 120]
    LABELS = ["child", "teen", "adult", "middle_age", "senior"]
    DEFAULT_LABEL = "unknown"

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X["age_bin"] = pd.cut(
            X["age"],
            bins=self.BINS,
            labels=self.LABELS,
            right=False,
            include_lowest=True,  # 确保包含左边界值 (0岁)
        )
        # Categorical 类型需要先转字符串再 fillna，避免类别不匹配错误
        X["age_bin"] = X["age_bin"].astype(str).replace("nan", self.DEFAULT_LABEL)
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
