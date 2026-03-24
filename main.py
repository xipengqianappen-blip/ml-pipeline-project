"""
主入口 — 完整 ML Pipeline 执行脚本
Main Entry Point

运行方式:
    python main.py                    # 完整流程（清洗→特征→训练→评估）
    python main.py --step clean       # 仅数据清洗
    python main.py --step train       # 仅训练
    python main.py --step evaluate    # 仅评估
    python main.py --step api         # 启动 API 服务
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def step_clean():
    logger.info("▶ STEP 1 / 4 — 数据清洗")
    from src.data.cleaning import clean_data

    df = clean_data(
        raw_path="data/raw/passengers.csv",
        save_path="data/processed/passengers_cleaned.csv",
    )
    logger.info(f"  清洗结果: {df.shape[0]} 行 × {df.shape[1]} 列\n")
    return df


def step_train(df=None):
    logger.info("▶ STEP 2-3 / 4 — 特征工程 + 模型训练")
    if df is None:
        import pandas as pd
        df = pd.read_csv("data/processed/passengers_cleaned.csv")

    from src.models.training import run_training

    pipeline, best_name, cv_results = run_training(df, save_dir="models")
    logger.info(f"  最佳模型: {best_name}\n")
    return pipeline, best_name, cv_results


def step_evaluate(df=None, pipeline=None, model_name="model"):
    logger.info("▶ STEP 4 / 4 — 模型评估")
    if df is None:
        import pandas as pd
        df = pd.read_csv("data/processed/passengers_cleaned.csv")

    if pipeline is None:
        import pickle
        with open("models/model.pkl", "rb") as f:
            pipeline = pickle.load(f)

        import json
        try:
            with open("models/model_meta.json") as f:
                meta = json.load(f)
                model_name = meta.get("model_name", "model")
        except FileNotFoundError:
            pass

    from src.models.evaluation import run_evaluation

    metrics = run_evaluation(df, pipeline, output_dir="reports", model_name=model_name)

    logger.info("\n" + "=" * 50)
    logger.info("📊 最终评估报告")
    logger.info("=" * 50)
    for k, v in metrics.items():
        logger.info(f"  {k:30s}: {v}")
    logger.info("=" * 50)
    return metrics


def step_api():
    logger.info("▶ 启动 FastAPI 推理服务 (http://localhost:8000)")
    import uvicorn
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)


def run_full_pipeline():
    logger.info("\n" + "═" * 60)
    logger.info("  🚀  scikit-learn Pipeline — 完整 ML 工作流")
    logger.info("═" * 60 + "\n")

    df                    = step_clean()
    pipeline, best, cv    = step_train(df)
    metrics               = step_evaluate(df, pipeline, best)

    logger.info("\n✅ 完整流程执行完毕!")
    logger.info("  模型文件:     models/model.pkl")
    logger.info("  模型元信息:   models/model_meta.json")
    logger.info("  评估报告:     reports/metrics.json")
    logger.info("  评估图表:     reports/evaluation_plots.png")
    logger.info("  特征重要性:   reports/feature_importance.png")
    logger.info("  启动 API:     uvicorn src.api.app:app --port 8000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Pipeline Runner")
    parser.add_argument(
        "--step",
        choices=["clean", "train", "evaluate", "api", "all"],
        default="all",
        help="执行指定步骤（默认: all）",
    )
    args = parser.parse_args()

    step_map = {
        "all":      run_full_pipeline,
        "clean":    step_clean,
        "train":    step_train,
        "evaluate": step_evaluate,
        "api":      step_api,
    }
    step_map[args.step]()
