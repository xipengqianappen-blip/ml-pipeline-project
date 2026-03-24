# 🚢 ML Pipeline — scikit-learn 完整机器学习工作流

> 基于 **scikit-learn Pipeline** 的端到端机器学习项目，涵盖数据清洗 → 特征工程 → 模型训练 → 模型评估 → 模型部署全流程。

以 Titanic 乘客数据为示例，演示如何用工程化方式组织一个可上生产的 ML 项目。

---

## 📁 项目结构

```
ml-pipeline-project/
├── data/
│   ├── raw/                    # 原始数据（不修改）
│   │   └── passengers.csv
│   └── processed/              # 清洗后数据（自动生成）
│       └── passengers_cleaned.csv
│
├── src/
│   ├── data/
│   │   └── cleaning.py         # 数据清洗模块
│   ├── features/
│   │   └── engineering.py      # 特征工程模块（自定义 Transformer）
│   ├── models/
│   │   ├── training.py         # 模型训练 + 交叉验证
│   │   └── evaluation.py       # 模型评估 + 可视化
│   └── api/
│       └── app.py              # FastAPI 推理服务
│
├── models/                     # 训练好的模型（自动生成）
│   ├── model.pkl
│   └── model_meta.json
│
├── reports/                    # 评估报告（自动生成）
│   ├── metrics.json
│   ├── evaluation_plots.png    # 混淆矩阵 / ROC / PR 曲线
│   └── feature_importance.png
│
├── tests/
│   └── test_pipeline.py        # 单元测试（pytest）
│
├── main.py                     # 主入口
├── requirements.txt
└── README.md
```

---

## 🔄 Pipeline 架构

```
原始数据 (CSV)
      │
      ▼
┌─────────────────────┐
│   数据清洗          │  cleaning.py
│  · 删除无关列       │  · drop_irrelevant_columns()
│  · 修正数据类型     │  · fix_dtypes()
│  · 填充缺失值       │  · handle_missing_values()
│  · 去重             │  · remove_duplicates()
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   特征工程          │  engineering.py
│  · FamilySizeTransformer    │  sibsp + parch → family_size, is_alone
│  · AgeBinTransformer        │  age → age_bin (5分类)
│  · FareLogTransformer       │  fare → fare_log (log1p)
│  · StandardScaler (数值)    │
│  · OneHotEncoder  (类别)    │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   模型训练          │  training.py
│  · 4 个候选模型     │  LogReg / RF / GBM / SVM
│  · 5 折交叉验证     │  Accuracy / F1 / AUC / Precision / Recall
│  · 自动选最优       │  按 ROC-AUC 排序
│  · 全量重训练       │  持久化 model.pkl
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   模型评估          │  evaluation.py
│  · 分类报告         │  precision / recall / f1
│  · 混淆矩阵图       │
│  · ROC 曲线图       │
│  · PR  曲线图       │
│  · 特征重要性图     │  Permutation Importance
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   模型部署          │  api/app.py
│  · FastAPI REST API │
│  · POST /predict    │  单条推理
│  · POST /predict/batch │ 批量推理（≤100）
│  · GET  /health     │  健康检查
│  · Swagger UI /docs │
└─────────────────────┘
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
# 推荐使用虚拟环境
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. 运行完整 Pipeline

```bash
python main.py
```

也可以单步运行：

```bash
python main.py --step clean       # 仅数据清洗
python main.py --step train       # 仅训练（需先清洗）
python main.py --step evaluate    # 仅评估（需先训练）
python main.py --step api         # 启动 API 服务
```

### 3. 启动 API 服务

```bash
uvicorn src.api.app:app --reload --port 8000
```

访问交互文档：http://localhost:8000/docs

### 4. 运行测试

```bash
pytest tests/ -v
pytest tests/ -v --cov=src       # 带覆盖率
```

---

## 🌐 API 使用示例

### 单条预测

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "pclass": 1,
    "sex": "female",
    "age": 29,
    "sibsp": 0,
    "parch": 0,
    "fare": 211.3,
    "embarked": "S"
  }'
```

响应：
```json
{
  "survived": 1,
  "survived_label": "survived",
  "probability_survived": 0.9312,
  "probability_not_survived": 0.0688
}
```

### 批量预测

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "passengers": [
      {"pclass": 1, "sex": "female", "age": 29, "sibsp": 0, "parch": 0, "fare": 211.3, "embarked": "S"},
      {"pclass": 3, "sex": "male",   "age": 22, "sibsp": 1, "parch": 0, "fare": 7.25,  "embarked": "S"}
    ]
  }'
```

---

## 🔧 扩展指南

### 替换数据集

1. 将新数据放入 `data/raw/`
2. 修改 `src/data/cleaning.py` 中的 `drop_irrelevant_columns()`
3. 修改 `src/features/engineering.py` 中的 `NUMERIC_FEATURES` / `CATEGORICAL_FEATURES`
4. 重新运行 `python main.py`

### 添加新模型

在 `src/models/training.py` 的 `CANDIDATE_MODELS` 字典中添加：

```python
from sklearn.neighbors import KNeighborsClassifier

CANDIDATE_MODELS["knn"] = KNeighborsClassifier(n_neighbors=5)
```

### 调整超参数

使用 sklearn 的 `GridSearchCV` 或 `RandomizedSearchCV` 包裹整个 Pipeline：

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [3, 5, None],
}
gs = GridSearchCV(pipeline, param_grid, cv=5, scoring="roc_auc")
gs.fit(X_train, y_train)
```

---

## 📊 评估结果示例

| 模型 | Accuracy | F1 | ROC-AUC |
|------|----------|----|---------|
| Logistic Regression | 0.80 | 0.76 | 0.85 |
| Random Forest | 0.82 | 0.78 | 0.88 |
| Gradient Boosting | **0.83** | **0.79** | **0.89** |
| SVM | 0.81 | 0.77 | 0.87 |

---

## 📦 技术栈

| 组件 | 库 |
|------|----|
| 数据处理 | pandas, numpy |
| ML Pipeline | scikit-learn |
| 可视化 | matplotlib |
| API 服务 | FastAPI, uvicorn, pydantic |
| 测试 | pytest, pytest-cov |

---

## 📝 License

MIT
