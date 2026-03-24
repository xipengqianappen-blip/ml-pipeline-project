"""
单元测试套件
Unit Test Suite

运行: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data.cleaning import (
    clean_data,
    drop_irrelevant_columns,
    fix_dtypes,
    handle_missing_values,
    remove_duplicates,
)
from src.features.engineering import (
    AgeBinTransformer,
    FamilySizeTransformer,
    FareLogTransformer,
    build_feature_pipeline,
)
from src.models.training import build_full_pipeline, CANDIDATE_MODELS


# ─────────────────────────────────────────────
#  Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "survived": [1, 0, 1, 0, 1],
        "pclass":   [1, 3, 2, 1, 3],
        "sex":      ["female", "male", "female", "male", "female"],
        "age":      [29.0, 22.0, np.nan, 54.0, 14.0],
        "sibsp":    [0, 1, 0, 0, 1],
        "parch":    [0, 0, 1, 0, 0],
        "fare":     [211.3, 7.25, 13.0, 51.9, 7.8],
        "embarked": ["S", "S", "C", "S", np.nan],
    })


@pytest.fixture
def clean_df(sample_df):
    df = drop_irrelevant_columns(sample_df.copy())
    df = fix_dtypes(df)
    df = handle_missing_values(df)
    return df


# ─────────────────────────────────────────────
#  数据清洗测试
# ─────────────────────────────────────────────

class TestDataCleaning:
    def test_drop_irrelevant_columns(self, sample_df):
        sample_df["passenger_id"] = range(5)
        sample_df["name"] = "test"
        result = drop_irrelevant_columns(sample_df)
        assert "passenger_id" not in result.columns
        assert "name" not in result.columns

    def test_handle_missing_values_no_nulls(self, sample_df):
        df = handle_missing_values(sample_df.copy())
        assert df.isnull().sum().sum() == 0

    def test_fix_dtypes(self, sample_df):
        df = fix_dtypes(sample_df.copy())
        assert df["survived"].dtype == int
        assert df["pclass"].dtype == int

    def test_remove_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
        result = remove_duplicates(df)
        assert len(result) == 2

    def test_clean_data_end_to_end(self, tmp_path):
        raw = tmp_path / "raw.csv"
        pd.DataFrame({
            "passenger_id": [1, 2],
            "survived":     [1, 0],
            "pclass":       [1, 3],
            "name":         ["Alice", "Bob"],
            "sex":          ["female", "male"],
            "age":          [29.0, np.nan],
            "sibsp":        [0, 1],
            "parch":        [0, 0],
            "ticket":       ["T1", "T2"],
            "fare":         [100.0, 7.25],
            "cabin":        [np.nan, np.nan],
            "embarked":     ["S", "S"],
        }).to_csv(raw, index=False)

        df = clean_data(str(raw))
        assert "passenger_id" not in df.columns
        assert df.isnull().sum().sum() == 0


# ─────────────────────────────────────────────
#  特征工程测试
# ─────────────────────────────────────────────

class TestFeatureEngineering:
    def test_family_size_transformer(self, clean_df):
        t = FamilySizeTransformer()
        result = t.fit_transform(clean_df)
        assert "family_size" in result.columns
        assert "is_alone" in result.columns
        expected_family = clean_df["sibsp"] + clean_df["parch"] + 1
        pd.testing.assert_series_equal(result["family_size"], expected_family, check_names=False)

    def test_age_bin_transformer(self, clean_df):
        t = AgeBinTransformer()
        result = t.fit_transform(clean_df)
        assert "age_bin" in result.columns
        valid_bins = {"child", "teen", "adult", "middle_age", "senior"}
        assert set(result["age_bin"].unique()).issubset(valid_bins)

    def test_fare_log_transformer(self, clean_df):
        t = FareLogTransformer()
        result = t.fit_transform(clean_df)
        assert "fare_log" in result.columns
        expected = np.log1p(clean_df["fare"])
        np.testing.assert_allclose(result["fare_log"].values, expected.values)

    def test_feature_pipeline_shape(self, clean_df):
        X = clean_df.drop(columns=["survived"])
        pipeline = build_feature_pipeline()
        X_out = pipeline.fit_transform(X)
        assert X_out.ndim == 2
        assert X_out.shape[0] == len(X)
        assert X_out.shape[1] > 0

    def test_feature_pipeline_no_nans(self, clean_df):
        X = clean_df.drop(columns=["survived"])
        pipeline = build_feature_pipeline()
        X_out = pipeline.fit_transform(X)
        assert not np.isnan(X_out).any()


# ─────────────────────────────────────────────
#  模型训练测试
# ─────────────────────────────────────────────

class TestModelTraining:
    def test_build_full_pipeline_returns_pipeline(self):
        for name in CANDIDATE_MODELS:
            p = build_full_pipeline(name)
            assert isinstance(p, Pipeline)

    def test_build_full_pipeline_invalid_model(self):
        with pytest.raises(ValueError):
            build_full_pipeline("nonexistent_model")

    def test_pipeline_fit_predict(self, clean_df):
        X = clean_df.drop(columns=["survived"])
        y = clean_df["survived"]
        pipeline = build_full_pipeline("logistic_regression")
        pipeline.fit(X, y)
        preds = pipeline.predict(X)
        assert len(preds) == len(y)
        assert set(preds).issubset({0, 1})

    def test_pipeline_predict_proba(self, clean_df):
        X = clean_df.drop(columns=["survived"])
        y = clean_df["survived"]
        pipeline = build_full_pipeline("random_forest")
        pipeline.fit(X, y)
        probs = pipeline.predict_proba(X)
        assert probs.shape == (len(y), 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    def test_full_pipeline_all_models(self, clean_df):
        """所有模型均能在示例数据上完成训练"""
        X = clean_df.drop(columns=["survived"])
        y = clean_df["survived"]
        for name in CANDIDATE_MODELS:
            pipeline = build_full_pipeline(name)
            pipeline.fit(X, y)
            preds = pipeline.predict(X)
            assert len(preds) == len(y)


# ─────────────────────────────────────────────
#  API Schema 测试
# ─────────────────────────────────────────────

class TestAPISchema:
    @pytest.fixture(autouse=True)
    def check_uvicorn(self):
        """检查 uvicorn 是否可用，不可用则跳过整个测试类"""
        pytest.importorskip("uvicorn")
    
    def test_passenger_features_valid(self):
        from src.api.app import PassengerFeatures
        p = PassengerFeatures(pclass=1, sex="female", age=29, sibsp=0, parch=0, fare=100, embarked="S")
        assert p.sex == "female"
        assert p.embarked == "S"

    def test_passenger_features_sex_case_insensitive(self):
        from src.api.app import PassengerFeatures
        p = PassengerFeatures(pclass=1, sex="FEMALE", age=29, sibsp=0, parch=0, fare=100, embarked="S")
        assert p.sex == "female"

    def test_passenger_features_invalid_sex(self):
        from src.api.app import PassengerFeatures
        with pytest.raises(Exception):
            PassengerFeatures(pclass=1, sex="alien", age=29, sibsp=0, parch=0, fare=100, embarked="S")

    def test_passenger_features_invalid_pclass(self):
        from src.api.app import PassengerFeatures
        with pytest.raises(Exception):
            PassengerFeatures(pclass=5, sex="male", age=29, sibsp=0, parch=0, fare=100, embarked="S")
