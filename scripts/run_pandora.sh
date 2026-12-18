#!/usr/bin/env bash
# Ejecuta en el contenedor lab de Pandora contra el MLflow DEDICADO de la entrega (127.0.0.1:5001 dentro de lab).
# Uso: scripts/run_pandora.sh taller1.train.sweep [args] | pytest | nb <ipynb...> | py <script.py> [args]
set -euo pipefail
case "$1" in
  pytest) CMD="python -m pytest -q -p no:cacheprovider" ;;
  nb) shift; CMD="jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 $*" ;;
  py) shift; CMD="python $*" ;;
  *) CMD="python -m $*" ;;
esac
ssh pandora-vpn "cd ~/Projects/usfq-mlops && docker compose exec -T -e PYTHONPATH=/work/taller1/src \
  -e MLFLOW_TRACKING_URI=http://127.0.0.1:5001 -e MLFLOW_DISABLE_AGENT_HINT=1 -e GIT_PYTHON_REFRESH=quiet \
  lab bash -lc 'cd /work/taller1 && $CMD'"
