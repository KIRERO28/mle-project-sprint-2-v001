"""Данные, оценки и регистрация моделей для всех этапов."""

import hashlib
import os
from pathlib import Path
from time import perf_counter

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT = Path(__file__).resolve().parents[1]
REQUIREMENTS = PROJECT / "requirements.txt"
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "apartment-price-sprint-2")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "apartment-price-regressor")
EXCLUDED = ["flat_id", "building_id", "price"]
SEED = 42


def connect_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    return mlflow.set_experiment(EXPERIMENT)


def load_split():
    source = Path(os.environ["SPRINT1_PROJECT"]).expanduser() / "part2_dvc"
    train_file, test_file = (source / "data" / f"{split}.csv" for split in ("train", "test"))
    train, test = (pd.read_csv(path) for path in (train_file, test_file))
    if train.empty or test.empty:
        raise ValueError("Both splits must contain observations")
    if set(train.building_id).intersection(test.building_id):
        raise ValueError("A building occurs in both splits")
    if not pd.concat([train.flat_id, test.flat_id]).is_unique:
        raise ValueError("Apartment IDs must be unique")
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (train_file, test_file)]
    return source, train, test, hashlib.sha256(":".join(hashes).encode()).hexdigest()


def features(frame):
    return frame.drop(columns=EXCLUDED)


def quality(target, predicted):
    return {
        "test_mae_rub": float(mean_absolute_error(target, predicted)),
        "test_rmse_rub": float(np.sqrt(mean_squared_error(target, predicted))),
        "test_r2": float(r2_score(target, predicted)),
    }


def fit_and_measure(model, train, test):
    started = perf_counter()
    model.fit(features(train), train.price)
    elapsed = perf_counter() - started
    predicted, metrics = predict_and_measure(model, test)
    return predicted, {"fit_seconds": elapsed, **metrics}


def predict_and_measure(model, test):
    started = perf_counter()
    predicted = model.predict(features(test))
    elapsed = perf_counter() - started
    return predicted, {
        "predict_seconds": elapsed,
        "predict_ms_per_1000_rows": elapsed * 1_000_000 / len(test),
        **quality(test.price, predicted),
    }


def log_source(*paths):
    mlflow.log_artifact(str(REQUIREMENTS), artifact_path="environment")
    for path in paths:
        mlflow.log_artifact(str(path), artifact_path="source")


def register_pipeline(model, example, stage, *, custom_code=False):
    result = mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name=MODEL_NAME,
        signature=infer_signature(example, model.predict(example)),
        input_example=example,
        pip_requirements=str(REQUIREMENTS),
        code_paths=[str(Path(__file__).with_name("features_pipeline.py"))] if custom_code else None,
    )
    if result.registered_model_version is None:
        raise RuntimeError(f"No registry version returned for {stage}")
    version = str(result.registered_model_version)
    mlflow.MlflowClient().set_model_version_tag(MODEL_NAME, version, "stage", stage)
    return version
