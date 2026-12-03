"""Регистрирует именно обученную модель первого спринта и проверяет её MAE."""

import json
import sys
from pathlib import Path

import joblib
import mlflow
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_improvement"))
from experiment import (  # noqa: E402
    connect_mlflow, features, load_split, log_source, predict_and_measure, register_pipeline,
)


def main():
    source, train, test, fingerprint = load_split()
    model = joblib.load(source / "models/model.joblib")
    _, metrics = predict_and_measure(model, test)
    historical = json.loads((source / "cv_results/metrics.json").read_text())
    if abs(metrics["test_mae_rub"] - historical["model"]["mae_rub"]) > 0.02:
        raise ValueError("Baseline MAE differs from the original DVC result")
    experiment = connect_mlflow()
    client = mlflow.MlflowClient()
    completed = client.search_runs(
        [experiment.experiment_id],
        f"tags.stage = 'baseline' AND tags.split_sha256 = '{fingerprint}' AND attributes.status = 'FINISHED'",
        max_results=1,
    )
    if completed and completed[0].data.tags.get("model_version"):
        print(f"Baseline already registered as version {completed[0].data.tags['model_version']}")
        return
    with mlflow.start_run(run_name="01-baseline", tags={"stage": "baseline", "split_sha256": fingerprint}):
        params = yaml.safe_load((source / "params.yaml").read_text())
        mlflow.log_params(params["model"])
        mlflow.log_params({"train_rows": len(train), "test_rows": len(test), "split_group": "building_id"})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(source / "dvc.lock"), artifact_path="source")
        mlflow.log_artifact(str(source / "cv_results/metrics.json"), artifact_path="evaluation")
        log_source(Path(__file__), source / "scripts/train.py", source / "scripts/split.py")
        version = register_pipeline(model, features(train).head(8), "baseline")
        mlflow.set_tag("model_version", version)
    print(f"Baseline version {version}, test MAE {metrics['test_mae_rub']:,.2f} RUB")


if __name__ == "__main__":
    main()
