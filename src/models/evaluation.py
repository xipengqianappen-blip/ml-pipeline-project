"""
模型评估模块
Model Evaluation Module

生成完整评估报告：混淆矩阵、分类报告、ROC/PR 曲线、特征重要性
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # 无显示器环境
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features.engineering import TARGET

logger = logging.getLogger(__name__)


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str = "reports",
    model_name: str = "model",
) -> dict:
    """
    全面评估模型，生成报告与图表

    Args:
        pipeline: 训练好的完整 Pipeline
        X_test: 测试集特征
        y_test: 测试集标签
        output_dir: 报告输出目录
        model_name: 用于文件命名

    Returns:
        评估指标字典
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"评估模型: {model_name}，测试集大小: {len(y_test)}")

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # ── 分类报告 ──────────────────────────────
    report = classification_report(y_test, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)

    metrics = {
        "accuracy":          round(report["accuracy"], 4),
        "precision":         round(report["1"]["precision"], 4),
        "recall":            round(report["1"]["recall"], 4),
        "f1":                round(report["1"]["f1-score"], 4),
        "roc_auc":           round(roc_auc, 4),
        "average_precision": round(avg_prec, 4),
        "test_samples":      int(len(y_test)),
        "positive_rate":     round(float(y_test.mean()), 4),
    }

    report_path = Path(output_dir) / "metrics.json"
    with open(report_path, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logger.info(f"  Accuracy : {metrics['accuracy']:.4f}")
    logger.info(f"  F1       : {metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    logger.info(f"  Avg Prec : {metrics['average_precision']:.4f}")

    # ── 可视化图表 ────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Model Evaluation — {model_name}", fontsize=14, fontweight="bold")

    # 1. 混淆矩阵
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Not Survived", "Survived"],
        ax=axes[0], colorbar=False, cmap="Blues"
    )
    axes[0].set_title("Confusion Matrix")

    # 2. ROC 曲线
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}", color="#2563EB")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].legend(loc="lower right")
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.02])

    # 3. PR 曲线
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
    axes[2].plot(recall_vals, precision_vals, lw=2, label=f"AP = {avg_prec:.3f}", color="#16A34A")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_title("Precision-Recall Curve")
    axes[2].legend(loc="upper right")
    axes[2].set_xlim([0, 1])
    axes[2].set_ylim([0, 1.02])

    plt.tight_layout()
    plot_path = Path(output_dir) / "evaluation_plots.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"评估图表已保存: {plot_path}")

    # ── 特征重要性（使用 Permutation Importance）────
    try:
        from src.features.engineering import get_feature_names

        feature_eng_step = pipeline.named_steps["feature_engineering"]
        X_transformed = feature_eng_step.transform(X_test)
        classifier = pipeline.named_steps["classifier"]

        perm = permutation_importance(
            classifier, X_transformed, y_test,
            n_repeats=10, random_state=42, scoring="roc_auc"
        )

        # 修复说明:
        # - 原问题: 特征重要性图使用 "Feature {i}" 作为标签，无法识别实际特征
        # - 修复方案: 调用 get_feature_names() 获取真实的特征名，与 importance 索引对应
        # - 验证要求: 特征重要性图显示真实的特征名（如 "age", "sex_male" 等）
        feature_names = get_feature_names(feature_eng_step, X_test)

        importance_df = pd.DataFrame({
            "feature": [feature_names[i] for i in range(len(perm.importances_mean))],
            "importance_mean": perm.importances_mean,
            "importance_std":  perm.importances_std,
        }).sort_values("importance_mean", ascending=False).head(10)

        fig2, ax2 = plt.subplots(figsize=(8, 5))
        colors = ["#2563EB" if v >= 0 else "#DC2626" for v in importance_df["importance_mean"]]
        ax2.barh(
            range(len(importance_df)),
            importance_df["importance_mean"],
            xerr=importance_df["importance_std"],
            color=colors, alpha=0.8
        )
        ax2.set_yticks(range(len(importance_df)))
        # 修复: 使用真实的特征名而非 "Feature {i}"
        ax2.set_yticklabels(importance_df["feature"].tolist())
        ax2.set_xlabel("Permutation Importance (ROC-AUC)")
        ax2.set_title("Top 10 Feature Importances")
        ax2.axvline(0, color="black", linewidth=0.8)
        ax2.invert_yaxis()  # 让最重要的特征显示在顶部
        plt.tight_layout()
        fi_path = Path(output_dir) / "feature_importance.png"
        plt.savefig(fi_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"特征重要性图已保存: {fi_path}")
    except Exception as e:
        logger.warning(f"特征重要性计算跳过: {e}")

    return metrics


def run_evaluation(df: pd.DataFrame, pipeline: Pipeline, output_dir: str = "reports", model_name: str = "model") -> dict:
    """评估流程入口，自动做 train/test split"""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return evaluate_model(pipeline, X_test, y_test, output_dir=output_dir, model_name=model_name)


if __name__ == "__main__":
    import pickle
    from src.data.cleaning import clean_data

    df = clean_data("data/raw/passengers.csv")
    with open("models/model.pkl", "rb") as f:
        pipeline = pickle.load(f)

    metrics = run_evaluation(df, pipeline, output_dir="reports")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
