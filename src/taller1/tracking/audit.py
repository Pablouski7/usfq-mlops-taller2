"""Auditoría de runs contra la rúbrica (nombre, hiperparámetros, semilla, hash, métricas, tiempos, tags,
artefactos de evaluación, modelo con firma e input_example). La usan scripts/verify_tracking.py y el notebook de entrega."""
import mlflow
import pandas as pd
from mlflow import MlflowClient

from taller1.config import EXPERIMENT

MODEL_STAGES = ("sweep", "finalist", "final-test-once")


def audit_runs(experiment=EXPERIMENT) -> pd.DataFrame:
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    rows = []
    for r in client.search_runs([exp.experiment_id], max_results=5000):
        stage = r.data.tags.get("stage")
        if stage not in MODEL_STAGES:
            continue
        p, m, t = r.data.params, r.data.metrics, r.data.tags
        try:
            info = mlflow.models.get_model_info(t["model_uri"])
            sig, ex = info.signature is not None, info.saved_input_example_info is not None
        except Exception:
            sig = ex = False
        rows.append({"run": r.info.run_name, "stage": stage, "nombre": bool(r.info.run_name),
                     "hiperparametros": any(k.startswith("clf__") for k in p), "semilla": "seed" in p,
                     "hash_datos": "sha256_gold_panel" in p,
                     "metricas": "val_average_precision" in m or "test_average_precision" in m,
                     "tiempos": "fit_time_s" in m, "tags": {"stage", "author", "dataset"} <= set(t),
                     "artefactos_eval": len(client.list_artifacts(r.info.run_id, "eval")) > 0,
                     "modelo_con_firma": sig, "input_example": ex})
    return pd.DataFrame(rows)
