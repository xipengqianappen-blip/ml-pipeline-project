"""
数据清洗模块
Data Cleaning Module

职责: 加载原始数据、处理缺失值、删除无效列、基础类型转换
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 全局缓存: 存储从训练数据计算得到的填充值
# 修复说明:
# - 原问题: 每次调用 handle_missing_values 都重新计算中位数/众数，效率低且测试集可能使用不同值
# - 修复方案: 使用全局变量缓存训练集的填充值，确保训练和测试使用一致的填充值
# - 验证要求: 多次调用使用相同填充值，测试集使用训练集计算的值
_FILLING_VALUES: Optional[Dict[str, Dict[str, float]]] = None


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


def compute_filling_values(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    从训练数据计算填充值（中位数和众数）

    修复说明:
    - 新增函数: 将填充值的计算逻辑独立出来，便于缓存和复用
    - 计算数值列的中位数和类别列的众数
    - 返回字典格式: {"numeric": {col: median_val}, "categorical": {col: mode_val}}
    """
    filling_values = {"numeric": {}, "categorical": {}}

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in num_cols:
        if df[col].isnull().any():
            filling_values["numeric"][col] = df[col].median()

    for col in cat_cols:
        if df[col].isnull().any():
            filling_values["categorical"][col] = df[col].mode()[0] if not df[col].mode().empty else None

    return filling_values


def handle_missing_values(
    df: pd.DataFrame,
    filling_values: Optional[Dict[str, Dict[str, float]]] = None,
    is_training: bool = True
) -> pd.DataFrame:
    """
    处理缺失值 (数值用中位数，类别用众数)

    修复说明:
    - 原问题: 每次调用都重新计算中位数/众数，导致测试集可能使用与训练集不同的填充值
    - 修复方案:
      1. 增加 filling_values 参数，允许传入预计算的填充值
      2. 增加 is_training 参数，训练时计算并缓存填充值
      3. 使用全局变量 _FILLING_VALUES 缓存训练集的填充值
    - 验证要求:
      1. 训练时计算的填充值被缓存
      2. 测试时使用训练集计算的填充值
      3. 多次调用返回一致的填充结果
    """
    global _FILLING_VALUES

    before = df.isnull().sum().sum()

    # 训练模式: 计算填充值并缓存
    if is_training:
        _FILLING_VALUES = compute_filling_values(df)
        logger.info("训练模式: 已计算并缓存填充值")

    # 使用传入的填充值，或全局缓存的填充值
    values_to_use = filling_values if filling_values is not None else _FILLING_VALUES

    if values_to_use is None:
        logger.warning("未提供填充值且缓存为空，将使用当前数据计算填充值")
        values_to_use = compute_filling_values(df)

    # 应用数值列填充
    for col, val in values_to_use.get("numeric", {}).items():
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(val)
            logger.info(f"  数值列 [{col}] 缺失值 → 中位数 {val:.2f}")

    # 应用类别列填充
    for col, val in values_to_use.get("categorical", {}).items():
        if col in df.columns and val is not None and df[col].isnull().any():
            df[col] = df[col].fillna(val)
            logger.info(f"  类别列 [{col}] 缺失值 → 众数 '{val}'")

    after = df.isnull().sum().sum()
    logger.info(f"缺失值处理: {before} → {after}")
    return df


def get_filling_values() -> Optional[Dict[str, Dict[str, float]]]:
    """
    获取当前缓存的填充值

    修复说明:
    - 新增函数: 允许外部获取缓存的填充值，用于保存/加载或验证
    - 验证要求: 可以获取训练时计算的填充值，用于测试集或持久化
    """
    return _FILLING_VALUES


def set_filling_values(filling_values: Dict[str, Dict[str, float]]) -> None:
    """
    设置填充值缓存

    修复说明:
    - 新增函数: 允许外部设置填充值，用于从文件加载或手动指定
    - 验证要求: 可以从文件加载填充值并应用到测试集
    """
    global _FILLING_VALUES
    _FILLING_VALUES = filling_values
    logger.info("已手动设置填充值缓存")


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
