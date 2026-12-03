"""Прикладывает исполненный блокнот к запускам EDA и итоговой модели."""

import argparse
import json
from pathlib import Path

import mlflow

from experiment import PROJECT, connect_mlflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if not code or any(cell["execution_count"] is None for cell in code):
        raise ValueError("The notebook must be fully executed")
    if any(output["output_type"] == "error" for cell in code for output in cell["outputs"]):
        raise ValueError("The notebook contains an execution error")
    runs = json.loads((PROJECT / "results/latest_runs.json").read_text(encoding="utf-8"))
    connect_mlflow()
    client = mlflow.MlflowClient()
    for key in ("eda_run_id", "final_run_id"):
        client.log_artifact(runs[key], str(args.notebook), artifact_path="notebook")
        print(f"Logged {args.notebook.name} to {runs[key]}")


if __name__ == "__main__":
    main()
