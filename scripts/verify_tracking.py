#!/usr/bin/env python3
"""Comprueba un servidor MLflow (restaurado o local) sin reentrenar: >=6 runs con modelo completo, alias resoluble
y paridad de probabilidades entre el registro y el export. Uso:
    PYTHONPATH=src python scripts/verify_tracking.py --tracking-uri http://127.0.0.1:5055 [--export mlflow/export]
"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from taller1.config import ALIAS, EXPORT, REGISTERED_MODEL
from taller1.data.gold import FEATURES_MAIN
from taller1.models.pipelines import to_float
from taller1.serve.contract import positive_probability
from taller1.tracking.audit import audit_runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracking-uri", required=True)
    ap.add_argument("--export", type=Path, default=EXPORT)
    a = ap.parse_args()
    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_registry_uri(a.tracking_uri)
    df = audit_runs()
    print(df.to_string(index=False))
    model_runs = df[df["stage"].isin(["sweep", "finalist"])]
    if len(model_runs) < 6 or not df.drop(columns=["run", "stage"]).all(axis=None):
        raise SystemExit("La auditoría falla: menos de 6 runs con modelo o algún requisito ausente")
    mv = MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    meta = json.loads((a.export / "metadata.json").read_text(encoding="utf-8"))
    if str(meta["model_version"]) != str(mv.version):
        raise SystemExit("El alias no corresponde al artefacto exportado")
    X = to_float(pd.DataFrame(json.loads((a.export / "input_example.json").read_text(encoding="utf-8"))), FEATURES_MAIN)
    expected = mlflow.sklearn.load_model(str(a.export / "mlflow_model")).predict_proba(X)[:, 1]
    remote = positive_probability(mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@{ALIAS}").predict(X))
    np.testing.assert_allclose(remote, expected, rtol=0, atol=1e-12)
    print(f"OK: {len(model_runs)} runs de modelo auditados; {REGISTERED_MODEL}@{ALIAS} -> v{mv.version}; "
          f"paridad registro/export en {len(X)} filas (tol 1e-12)")


if __name__ == "__main__":
    main()
