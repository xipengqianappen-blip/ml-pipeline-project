"""
模型训练模块
Model Training Module

使用 scikit-learn Pipeline 串联特征工程 + 模型，支持多模型对比
"""

import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.features.engineering import TARGET, build_feature_pipeline

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  候选模型注册表
# ─────────────────────────────────────────────

CANDIDATE_MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, random_state=42
    ),
    "svm": SVC(probability=True, random_state=42, class_weight="balanced"),
}

CV_METRICS = ["accuracy", "f1", "roc_auc", "precision", "recall"]


def build_full_pipeline(model_name: str = "random_forest") -> Pipeline:
    """
    构建 特征工程 + 分类器 的完整 Pipeline

    Args:
        model_name: CANDIDATE_MODELS 中的键名

    Returns:
        sklearn.pipeline.Pipeline
    """
    if model_name not in CANDIDATE_MODELS:
        raise ValueError(f"未知模型: {model_name}。可选: {list(CANDIDATE_MODELS.keys())}")

    classifier = CANDIDATE_MODELS[model_name]
    full_pipeline = Pipeline([
        ("feature_engineering", build_feature_pipeline()),
        ("classifier", classifier),
    ])
    logger.info(f"Pipeline 构建完成: feature_engineering → {model_name}")
    return full_pipeline


def cross_validate_all(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
) -> dict:
    """
    对所有候选模型做 K 折交叉验证，返回汇总结果

    Args:
        X: 特征 DataFrame（清洗后，含 TARGET 列已去除）
        y: 目标列
        cv_folds: 折数

    Returns:
        dict，键为模型名，值为各指标均值/标准差
    """
    logger.info(f"=" * 50)
    logger.info(f"开始 {cv_folds} 折交叉验证（{len(CANDIDATE_MODELS)} 个模型）")
    logger.info(f"=" * 50)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}

    for name in CANDIDATE_MODELS:
        from sklearn.base import clone
        pipeline = build_full_pipeline(name)
        scores = cross_validate(
            clone(pipeline), X, y, cv=cv, scoring=CV_METRICS,
            return_train_score=False, error_score="raise"
        )
        summary = {}
        for metric in CV_METRICS:
            key = f"test_{metric}"
            summary[f"{metric}_mean"] = round(float(np.mean(scores[key])), 4)
            summary[f"{metric}_std"]  = round(float(np.std(scores[key])), 4)

        results[name] = summary
        logger.info(
            f"  {name:25s} | "
            f"Acc={summary['accuracy_mean']:.3f}±{summary['accuracy_std']:.3f} | "
            f"F1={summary['f1_mean']:.3f}±{summary['f1_std']:.3f} | "
            f"AUC={summary['roc_auc_mean']:.3f}±{summary['roc_auc_std']:.3f}"
        )

    return results


def select_best_model(cv_results: dict, metric: str = "roc_auc_mean") -> str:
    """
    按指定指标选择最佳模型

    修复说明:
    - 原问题: 当所有 CV 分数为 NaN 时，max() 会静默选择第一个模型，导致选错模型
    - 修复方案: 增加 NaN 检查，当所有分数无效时抛出异常，避免静默错误
    - 验证要求: 所有 CV 分数为 NaN 时抛出 ValueError，确保问题被显式暴露
    """
    # 检查是否存在任何有效的分数
    valid_scores = {
        k: v[metric] for k, v in cv_results.items()
        if not np.isnan(v[metric])
    }

    if not valid_scores:
        raise ValueError(
            f"所有模型的 '{metric}' 分数均为 NaN，无法选择最佳模型。"
            f"CV 结果: {cv_results}"
        )

    # 如果有部分模型分数有效，只从有效模型中选择
    if len(valid_scores) < len(cv_results):
        invalid_models = set(cv_results.keys()) - set(valid_scores.keys())
        logger.warning(
            f"以下模型 '{metric}' 为 NaN，已排除: {invalid_models}"
        )

    best = max(valid_scores, key=lambda k: valid_scores[k])
    logger.info(f"最佳模型: {best}（{metric}={valid_scores[best]:.4f}）")
    return best


def train_final_model(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    save_dir: str = "models",
) -> Pipeline:
    """
    在全量数据上训练最终模型并持久化

    Args:
        X, y: 全量训练数据
        model_name: 模型名称
        save_dir: 模型保存目录

    Returns:
        训练好的 Pipeline
    """
    logger.info(f"使用全量数据训练最终模型: {model_name}")
    pipeline = build_full_pipeline(model_name)
    pipeline.fit(X, y)

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model_path = Path(save_dir) / "model.pkl"
    meta_path  = Path(save_dir) / "model_meta.json"

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    meta = {"model_name": model_name, "n_samples": len(y), "features": X.columns.tolist()}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info(f"模型已保存: {model_path}")
    return pipeline


def run_training(df: pd.DataFrame, save_dir: str = "models") -> tuple:
    """
    完整训练流程的入口函数

    Returns:
        (trained_pipeline, best_model_name, cv_results)
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    cv_results = cross_validate_all(X, y)
    best_name  = select_best_model(cv_results)
    pipeline   = train_final_model(X, y, best_name, save_dir)

    return pipeline, best_name, cv_results


if __name__ == "__main__":
    from src.data.cleaning import clean_data

    df = clean_data("data/raw/passengers.csv")
    pipeline, best, results = run_training(df, save_dir="models")
    print(f"\n✅ 最终模型: {best}")
