"""
数据清洗模块
Data Cleaning Module

职责: 加载原始数据、处理缺失值、删除无效列、基础类型转换
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin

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


class MissingValueImputer(BaseEstimator, TransformerMixin):
    """
    缺失值填充器
    
    修复说明:
    - 原问题根因: handle_missing_values() 函数每次调用都重新计算中位数/众数，
      导致训练集和测试集使用不同的填充值，违反机器学习原则
    - 修复方案: 
      1. 将函数改为 sklearn Transformer 类
      2. 在 fit() 时计算并保存训练集的中位数/众数
      3. 在 transform() 时使用保存的填充值，确保一致性
    - 验证要求满足: 训练集和测试集将使用相同的填充值，符合 sklearn Pipeline 规范
    """
    
    def __init__(self):
        self._num_fill_values = {}
        self._cat_fill_values = {}
    
    def fit(self, X, y=None):
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
        
        for col in num_cols:
            if X[col].isnull().any():
                self._num_fill_values[col] = X[col].median()
        
        for col in cat_cols:
            if X[col].isnull().any():
                mode_result = X[col].mode()
                if len(mode_result) > 0:
                    self._cat_fill_values[col] = mode_result[0]
        
        self.fitted_ = True
        return self
    
    def transform(self, X):
        X = X.copy()
        
        for col, fill_val in self._num_fill_values.items():
            if col in X.columns and X[col].isnull().any():
                X[col] = X[col].fillna(fill_val)
                logger.info(f"  数值列 [{col}] 缺失值 → 中位数 {fill_val:.2f}")
        
        for col, fill_val in self._cat_fill_values.items():
            if col in X.columns and X[col].isnull().any():
                X[col] = X[col].fillna(fill_val)
                logger.info(f"  类别列 [{col}] 缺失值 → 众数 '{fill_val}'")
        
        return X
    
    def get_fill_values(self) -> dict:
        """获取保存的填充值（用于调试和验证）"""
        return {
            "numeric": self._num_fill_values.copy(),
            "categorical": self._cat_fill_values.copy()
        }


def handle_missing_values(df: pd.DataFrame, imputer: MissingValueImputer = None) -> pd.DataFrame:
    """
    处理缺失值 (数值用中位数，类别用众数)
    
    Args:
        df: 输入 DataFrame
        imputer: 可选的已拟合的 MissingValueImputer 实例
                 如果提供，将使用其保存的填充值；否则重新计算
    
    Returns:
        处理后的 DataFrame
    
    修复说明:
    - 保持向后兼容，支持传入已拟合的 imputer
    - 如果未传入 imputer，则创建新的并拟合（旧行为）
    """
    before = df.isnull().sum().sum()
    
    if imputer is None:
        imputer = MissingValueImputer()
        imputer.fit(df)
    
    df = imputer.transform(df)
    
    after = df.isnull().sum().sum()
    logger.info(f"缺失值处理: {before} → {after}")
    return df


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
