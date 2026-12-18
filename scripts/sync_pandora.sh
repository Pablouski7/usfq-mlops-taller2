#!/usr/bin/env bash
# Copia el repo al workspace de lab (sin .git, .venv ni el store MLflow remoto, que se conserva).
set -euo pipefail
cd "$(dirname "$0")/.."
rsync -a --delete --exclude '.git' --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
  --exclude '*.egg-info' --exclude 'mlflow/' --exclude 'optuna/' --exclude '.ipynb_checkpoints' \
  ./ pandora-vpn:Projects/usfq-mlops/workspace/taller1/
