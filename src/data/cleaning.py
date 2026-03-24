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


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """处理缺失值 (数值用中位数，类别用众数)"""
    before = df.isnull().sum().sum()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in num_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info(f"  数值列 [{col}] 缺失值 → 中位数 {median_val:.2f}")

    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.info(f"  类别列 [{col}] 缺失值 → 众数 '{mode_val}'")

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
