"""
模型部署模块 — FastAPI 推理服务
Model Deployment Module

提供 REST API 供生产环境调用，支持单条 & 批量预测
运行方式: uvicorn src.api.app:app --reload --port 8000
"""

import json
import logging
import pickle
from pathlib import Path
from typing import List, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  FastAPI 应用初始化
# ─────────────────────────────────────────────

app = FastAPI(
    title="乘客生存预测 API",
    description="基于 scikit-learn Pipeline 的 Titanic 生存率预测服务",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# 全局模型缓存
_pipeline = None
_model_meta = {}

# 模型路径配置（支持环境变量覆盖，使用绝对路径避免工作目录问题）
"""
修复说明（问题5）：
- 原问题根因：模型路径硬编码为相对路径 "models"，当服务在不同工作目录启动时
 （如从项目根目录以外的地方运行）会找不到模型文件
- 修复方案：1) 使用基于 src/api/app.py 所在位置的绝对路径定位项目根目录，
           2) 支持 MODEL_DIR 环境变量灵活配置，
           3) 默认路径为项目根目录下的 "models"
- 验证要求：无论从哪个目录启动 uvicorn，都能正确找到模型文件
"""
import os

# 项目根目录 = src/api/app.py 的上三级目录
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR))).resolve()


def load_model(model_dir: Path = MODEL_DIR):
    """懒加载模型（首次请求时加载）"""
    global _pipeline, _model_meta
    if _pipeline is not None:
        return _pipeline

    model_path = model_dir / "model.pkl"
    meta_path  = model_dir / "model_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"模型文件不存在: {model_path}\n"
            f"项目根目录: {PROJECT_ROOT}\n"
            f"请先运行 python main.py 训练模型，或通过 MODEL_DIR 环境变量指定正确路径。"
        )

    with open(model_path, "rb") as f:
        _pipeline = pickle.load(f)

    if meta_path.exists():
        with open(meta_path) as f:
            _model_meta = json.load(f)

    logger.info(f"模型加载成功: {_model_meta.get('model_name', 'unknown')}")
    logger.info(f"模型路径: {model_path}")
    return _pipeline


# ─────────────────────────────────────────────
#  Pydantic 数据模型（请求/响应 Schema）
# ─────────────────────────────────────────────

class PassengerFeatures(BaseModel):
    """单个乘客的特征输入"""
    pclass:   int   = Field(..., ge=1, le=3, description="舱位等级 (1/2/3)")
    sex:      str   = Field(..., description="性别 ('male' / 'female')")
    age:      float = Field(..., ge=0, le=120, description="年龄")
    sibsp:    int   = Field(0,  ge=0, description="同行兄弟姐妹/配偶数")
    parch:    int   = Field(0,  ge=0, description="同行父母/子女数")
    fare:     float = Field(..., ge=0, description="票价")
    embarked: str   = Field("S", description="登船港口 ('S'/'C'/'Q')")

    @field_validator("sex")
    @classmethod
    def validate_sex(cls, v):
        if v.lower() not in {"male", "female"}:
            raise ValueError("sex 必须为 'male' 或 'female'")
        return v.lower()

    @field_validator("embarked")
    @classmethod
    def validate_embarked(cls, v):
        if v.upper() not in {"S", "C", "Q"}:
            raise ValueError("embarked 必须为 'S', 'C' 或 'Q'")
        return v.upper()

    model_config = {
        "json_schema_extra": {
            "example": {
                "pclass": 1, "sex": "female", "age": 29,
                "sibsp": 0, "parch": 0, "fare": 211.3375, "embarked": "S"
            }
        }
    }


class BatchPassengerFeatures(BaseModel):
    """批量预测请求"""
    passengers: List[PassengerFeatures] = Field(..., min_length=1, max_length=100)


class PredictionResult(BaseModel):
    """单条预测结果"""
    survived:    int
    survived_label: str
    probability_survived:     float
    probability_not_survived: float


class BatchPredictionResult(BaseModel):
    """批量预测结果"""
    predictions: List[PredictionResult]
    total:       int
    model_name:  str


# ─────────────────────────────────────────────
#  API 端点
# ─────────────────────────────────────────────

@app.get("/", tags=["健康检查"])
def root():
    return {"status": "running", "docs": "/docs"}


@app.get("/health", tags=["健康检查"])
def health():
    try:
        pipeline = load_model()
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_name": _model_meta.get("model_name", "unknown"),
        }
    except FileNotFoundError as e:
        return JSONResponse(status_code=503, content={"status": "model_not_ready", "detail": str(e)})


@app.get("/model/info", tags=["模型信息"])
def model_info():
    """返回当前部署模型的元信息"""
    try:
        load_model()
        return _model_meta
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/predict", response_model=PredictionResult, tags=["预测"])
def predict(passenger: PassengerFeatures):
    """
    单条乘客生存预测

    返回: survived (0/1), 存活概率
    """
    try:
        pipeline = load_model()
        df = pd.DataFrame([passenger.model_dump()])
        pred = int(pipeline.predict(df)[0])
        prob = float(pipeline.predict_proba(df)[0][1])

        return PredictionResult(
            survived=pred,
            survived_label="survived" if pred == 1 else "not_survived",
            probability_survived=round(prob, 4),
            probability_not_survived=round(1 - prob, 4),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {e}")


@app.post("/predict/batch", response_model=BatchPredictionResult, tags=["预测"])
def predict_batch(request: BatchPassengerFeatures):
    """
    批量乘客生存预测（最多 100 条）
    """
    try:
        pipeline = load_model()
        df = pd.DataFrame([p.model_dump() for p in request.passengers])
        preds = pipeline.predict(df)
        probs = pipeline.predict_proba(df)[:, 1]

        results = [
            PredictionResult(
                survived=int(p),
                survived_label="survived" if p == 1 else "not_survived",
                probability_survived=round(float(pr), 4),
                probability_not_survived=round(1 - float(pr), 4),
            )
            for p, pr in zip(preds, probs)
        ]

        return BatchPredictionResult(
            predictions=results,
            total=len(results),
            model_name=_model_meta.get("model_name", "unknown"),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量预测失败: {e}")


# ─────────────────────────────────────────────
#  直接运行入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)
