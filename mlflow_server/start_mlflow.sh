#!/usr/bin/env bash
set -euo pipefail

: "${MLFLOW_BACKEND_STORE_URI:?Set a PostgreSQL URI for MLflow}"
: "${MLFLOW_S3_ENDPOINT_URL:?Set your S3 endpoint}"
: "${S3_BUCKET:?Set your S3 bucket}"

export MLFLOW_DEFAULT_ARTIFACT_ROOT="s3://${S3_BUCKET}/sprint-2/mlflow"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-ru-central1}"

exec mlflow server --no-serve-artifacts \
    --host "${MLFLOW_HOST:-127.0.0.1}" --port "${MLFLOW_PORT:-5000}" \
    --workers "${MLFLOW_WORKERS:-2}"
