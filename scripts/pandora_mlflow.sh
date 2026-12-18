#!/usr/bin/env bash
# Servidor MLflow DEDICADO a la entrega dentro del contenedor lab (127.0.0.1:5001), con artefactos proxied
# (URIs mlflow-artifacts:/ portables). Su store es /work/taller1/mlflow/tracking/, que luego se trae al repo.
# No toca el servicio mlflow principal (puerto 5000) ni state/tracking.
# Uso: scripts/pandora_mlflow.sh start | status | stop
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
case "${1:-status}" in
  start)
    ssh pandora-vpn "cd ~/Projects/usfq-mlops && docker compose exec -T -d lab bash -lc 'cd /work/taller1 && mkdir -p mlflow/tracking/artifacts && exec mlflow server --host 127.0.0.1 --port 5001 --workers 1 --backend-store-uri sqlite:////work/taller1/mlflow/tracking/mlflow.db --serve-artifacts --artifacts-destination /work/taller1/mlflow/tracking/artifacts --allowed-hosts 127.0.0.1,127.0.0.1:5001,localhost,localhost:5001 > /work/taller1/mlflow/server.log 2>&1'"
    for _ in $(seq 1 30); do
      sleep 2
      if "$DIR/pandora_mlflow.sh" status >/dev/null 2>&1; then echo "MLflow entrega listo (lab 127.0.0.1:5001)"; exit 0; fi
    done
    echo "no arrancó; revise /work/taller1/mlflow/server.log en lab" >&2; exit 1 ;;
  status)
    ssh pandora-vpn "cd ~/Projects/usfq-mlops && docker compose exec -T lab python -c \"from urllib.request import urlopen; print(urlopen('http://127.0.0.1:5001/health', timeout=4).read().decode())\"" ;;
  stop)
    "$DIR/run_pandora.sh" py scripts/stop_mlflow_5001.py ;;
  *) echo "uso: $0 start|status|stop" >&2; exit 2 ;;
esac
