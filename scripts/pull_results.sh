#!/usr/bin/env bash
# Trae de lab el store MLflow dedicado, la evidencia, el export y los notebooks ejecutados. Detén antes el servidor 5001.
set -euo pipefail
cd "$(dirname "$0")/.."
W=pandora-vpn:Projects/usfq-mlops/workspace/taller1
if scripts/pandora_mlflow.sh status >/dev/null 2>&1; then
  echo "El servidor 5001 sigue activo: ejecute scripts/pandora_mlflow.sh stop antes de copiar la BD" >&2; exit 1
fi
rsync -a --exclude 'server.log' "$W/mlflow/" mlflow/
rsync -a --exclude '.ipynb_checkpoints' "$W/src/notebooks/" src/notebooks/
rsync -a "$W/data/silver/" data/silver/
rsync -a "$W/data/gold/" data/gold/
git status --short data/   # esperado: vacío (silver/gold reconstruidos en Pandora idénticos)
