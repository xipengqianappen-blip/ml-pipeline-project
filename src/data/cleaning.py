"""
数据清洗模块
Data Cleaning Module

职责: 加载原始数据、处理缺失值、删除无效列、基础类型转换
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_raw_data(path: str) -> pd.DataFrame:
    """加载原始 CSV 数据"""
    df = pd.read_csv(path)
    logger.info(f"原始数据加载完成: {df.shape[0]} 行, {df.shape[1]} 列")
    return df


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """删除与建模无关的列"""
    cols_to_drop = ["passenger_id", "name", "ticket", "cabin"]
    existing = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=existing)
    logger.info(f"已删除列: {existing}")
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """修正数据类型"""
    if "survived" in df.columns:
        df["survived"] = df["survived"].astype(int)
    if "pclass" in df.columns:
        df["pclass"] = df["pclass"].astype(int)
    return df


from sklearn.base import BaseEstimator, TransformerMixin


class MissingValuesHandler(BaseEstimator, TransformerMixin):
    """
    缺失值处理器（符合 sklearn Transformer 规范，可嵌入 Pipeline）
    
    修复说明（问题3）：
    - 原问题根因：原函数 handle_missing_values() 每次调用都重新计算中位数/众数，
      未持久化训练集统计量，导致交叉验证或预测时可能使用测试集统计量（数据泄露风险）
    - 修复方案：改造为 Transformer 类，fit 时保存训练集统计量，transform 时复用
    - 验证要求：fit 后统计量固定，transform 时不再重新计算；支持独立训练/预测场景
    """

    def __init__(self):
        self.median_vals_ = {}  # fit 时计算的训练集中位数
        self.mode_vals_ = {}    # fit 时计算的训练集众数
        self.fitted_ = False

    def fit(self, X: pd.DataFrame, y=None):
        """在训练集上计算并保存中位数/众数（仅执行一次）"""
        self.num_cols_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols_ = X.select_dtypes(include=["object"]).columns.tolist()

        for col in self.num_cols_:
            if X[col].isnull().any():
                self.median_vals_[col] = X[col].median()
                logger.info(f"  数值列 [{col}] 训练集中位数: {self.median_vals_[col]:.2f}")

        for col in self.cat_cols_:
            if X[col].isnull().any():
                self.mode_vals_[col] = X[col].mode()[0]
                logger.info(f"  类别列 [{col}] 训练集众数: '{self.mode_vals_[col]}'")

        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """使用训练集统计量填充缺失值（可重复调用，统计量固定）"""
        if not self.fitted_:
            raise ValueError("MissingValuesHandler 未 fit！请先调用 fit()")

        X = X.copy()
        before = X.isnull().sum().sum()

        # 用训练集保存的中位数填充
        for col, median_val in self.median_vals_.items():
            if col in X.columns and X[col].isnull().any():
                X[col] = X[col].fillna(median_val)

        # 用训练集保存的众数填充
        for col, mode_val in self.mode_vals_.items():
            if col in X.columns and X[col].isnull().any():
                X[col] = X[col].fillna(mode_val)

        after = X.isnull().sum().sum()
        if before > 0:
            logger.info(f"缺失值处理（复用训练集统计量）: {before} → {after}")
        return X


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    处理缺失值（兼容旧接口，独立调用场景使用）
    
    注：新代码建议使用 MissingValuesHandler 类以支持训练/预测分离场景
    """
    handler = MissingValuesHandler()
    return handler.fit_transform(df)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """删除重复行"""
    before = len(df)
    df = df.drop_duplicates()
    logger.info(f"删除重复行: {before - len(df)} 行")
    return df


def clean_data(raw_path: str, save_path: str = None) -> pd.DataFrame:
    """
    完整数据清洗流程

    Args:
        raw_path: 原始数据路径
        save_path: 清洗后数据保存路径（可选）

    Returns:
        清洗后的 DataFrame
    """
    logger.info("=" * 50)
    logger.info("开始数据清洗")
    logger.info("=" * 50)

    df = load_raw_data(raw_path)
    df = drop_irrelevant_columns(df)
    df = fix_dtypes(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)

    logger.info(f"清洗完成: {df.shape[0]} 行, {df.shape[1]} 列")
    logger.info(f"列名: {df.columns.tolist()}")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info(f"已保存到: {save_path}")

    return df


if __name__ == "__main__":
    clean_data(
        raw_path="data/raw/passengers.csv",
        save_path="data/processed/passengers_cleaned.csv",
    )
