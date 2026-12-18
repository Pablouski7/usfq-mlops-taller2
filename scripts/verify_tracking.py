#!/usr/bin/env python3
"""Comprueba un servidor MLflow (restaurado o local) sin reentrenar: >=6 runs con modelo completo, alias resoluble
y paridad de probabilidades entre el registro, mlflow_model y model.joblib. Uso:
    PYTHONPATH=src python scripts/verify_tracking.py --tracking-uri http://127.0.0.1:5055 [--export mlflow/export]
"""
import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from taller1.config import ALIAS, EXPERIMENT_HIST, EXPORT_V2, REGISTERED_MODEL
from taller1.models.calibration import apply_platt
from taller1.models.pipelines import to_float
from taller1.serve.contract import positive_probability
from taller1.tracking.audit import audit_runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", ""))
    ap.add_argument("--export", type=Path, default=EXPORT_V2)
    ap.add_argument("--experiment", default=EXPERIMENT_HIST)
    ap.add_argument("--alias", default=ALIAS)
    a = ap.parse_args()
    if not a.tracking_uri:
        ap.error("--tracking-uri o MLFLOW_TRACKING_URI es obligatorio")
    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_registry_uri(a.tracking_uri)
    df = audit_runs(a.experiment)
    print(df.to_string(index=False))
    model_runs = df[df["stage"].isin(["sweep", "finalist"])]
    if len(model_runs) < 6 or not df.drop(columns=["run", "stage"]).all(axis=None):
        raise SystemExit("La auditoría falla: menos de 6 runs con modelo o algún requisito ausente")
    mv = MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, a.alias)
    meta = json.loads((a.export / "metadata.json").read_text(encoding="utf-8"))
    if str(meta["model_version"]) != str(mv.version):
        raise SystemExit("El alias no corresponde al artefacto exportado")
    schema = json.loads((a.export / "schema.json").read_text(encoding="utf-8"))
    feats = schema["input_columns"]
    pyfunc_model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}@{a.alias}")
    in_schema = pyfunc_model.metadata.get_input_schema()
    use_f32 = in_schema is not None and any(str(col.type) == "DataType.float" or str(col.type) == "float" for col in in_schema.inputs)
    X = to_float(
        pd.DataFrame(json.loads((a.export / "input_example.json").read_text(encoding="utf-8"))),
        feats,
        dtype="float32" if use_f32 else "float64",
    )

    expected = mlflow.sklearn.load_model(str(a.export / "mlflow_model")).predict_proba(X)[:, 1]
    remote = positive_probability(pyfunc_model.predict(X))
    jb_pipe = joblib.load(a.export / "model.joblib")
    jb_pred = jb_pipe.predict_proba(X)[:, 1]

    np.testing.assert_allclose(remote, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(jb_pred, expected, rtol=0, atol=1e-12)

    p_cal = apply_platt(jb_pred, float(meta["platt_a"]), float(meta["platt_b"]))
    assert np.isfinite(p_cal).all() and np.all((p_cal >= 0.0) & (p_cal <= 1.0))

    print(
        f"OK: {len(model_runs)} runs de modelo auditados; {REGISTERED_MODEL}@{a.alias} -> v{mv.version}; "
        f"paridad registro/mlflow_model/joblib en {len(X)} filas x {len(feats)} cols (tol 1e-12)"
    )


if __name__ == "__main__":
    main()
