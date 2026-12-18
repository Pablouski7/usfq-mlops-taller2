"""Exporta el modelo del panel (alias `candidate`) a mlflow/export/ con esquema, ejemplo, tabla futuro y metadatos.
Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.serve.export
"""
import json
import platform
import shutil
from datetime import datetime, timezone

import joblib
import matplotlib
import mlflow
import numpy
import pandas
import scipy
import sklearn
from mlflow import MlflowClient

from taller1.config import ALIAS, CALIB_FRAC, EVIDENCE, EXPORT, REGISTERED_MODEL, SEED
from taller1.data.gold import CAT, load_gold
from taller1.tracking import data_hashes, require_tracking_uri
from taller1.train.common import DEFAULT_FEATURES
from taller1.train.final import ADVERTENCIA


def main():
    require_tracking_uri()
    out = EXPORT
    out.mkdir(parents=True, exist_ok=True)
    legacy_pf = out / "panel_features.py"
    if legacy_pf.exists():
        legacy_pf.unlink()

    URI = f"models:/{REGISTERED_MODEL}@{ALIAS}"
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    run = client.get_run(mv.run_id)
    evaluation_run_id = mv.tags.get("evaluation_run_id", mv.run_id)
    evaluation = client.get_run(evaluation_run_id)

    fam = evaluation.data.params.get("model_family", "blend")
    feats_str = evaluation.data.params.get("features")
    input_columns = [c for c in feats_str.split(",") if c] if feats_str else list(DEFAULT_FEATURES[fam])

    platt_a = float(mv.tags.get("platt_a", evaluation.data.params.get("platt_a", 1.0)))
    platt_b = float(mv.tags.get("platt_b", evaluation.data.params.get("platt_b", 0.0)))
    calib_frac = float(mv.tags.get("calib_frac", evaluation.data.params.get("calib_frac", CALIB_FRAC)))

    mdir = out / "mlflow_model"
    if mdir.exists():
        shutil.rmtree(mdir)
    mlflow.artifacts.download_artifacts(artifact_uri=URI, dst_path=str(mdir))
    pipe = mlflow.sklearn.load_model(URI)
    joblib.dump(pipe, out / "model.joblib")

    panel = load_gold()
    trva = panel[panel["particion"].isin(["train", "val"])]
    cols = {}
    for c in input_columns:
        if c in CAT:
            cols[c] = {
                "dtype": "str",
                "nullable": False,
                "dominio_visto_en_fit": sorted(trva[c].unique().tolist()),
                "nota": "categorias nuevas se ignoran (handle_unknown=ignore)",
            }
        else:
            s = trva[c]
            cols[c] = {
                "dtype": "float64",
                "nullable": bool(s.isna().any()),
                "min_fit": float(s.min()),
                "max_fit": float(s.max()),
                "nota": "nulos se imputan con la mediana de fit",
            }
    (out / "schema.json").write_text(
        json.dumps(
            {
                "input_columns": input_columns,
                "n_features": len(input_columns),
                "columns": cols,
                "granularidad": "una fila por canton y semana ISO; todos los features usan solo informacion hasta t-1",
                "output": {
                    "prob_afectacion_vial": "float64 en [0,1]: P(>=1 evento SGR con via afectada o evento MIT en la semana t)",
                    "mlflow_pyfunc": {"dtype": "float64", "shape": [-1, 2], "columns": ["P(0)", "P(1)"]},
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    fut = panel[panel["particion"] == "futuro"].sort_values("canton_id").reset_index(drop=True)
    nxt = fut[input_columns].head(2)
    ex = nxt.astype(object).where(nxt.notna(), None)
    (out / "input_example.json").write_text(
        json.dumps(ex.to_dict(orient="records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    canton_records = []
    for row in fut.to_dict(orient="records"):
        rec = {
            "canton_id": str(row["canton_id"]),
            "canton": str(row["canton"]),
            "provincia": str(row["provincia"]),
            "region": str(row["region"]),
            "semana": str(pandas.Timestamp(row["semana"]).date()),
            "features": {
                c: (str(row[c]) if c in CAT else (None if pandas.isna(row[c]) else float(row[c])))
                for c in input_columns
            },
        }
        canton_records.append(rec)
    (out / "canton_features_futuro.json").write_text(
        json.dumps(canton_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    sel_path = EVIDENCE / "selection.json"
    cv_metrics = {}
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        sel_run_id = sel.get("run_id")
        if sel_run_id:
            sel_run = client.get_run(sel_run_id)
            cv_metrics = {
                k: v
                for k, v in sel_run.data.metrics.items()
                if k.startswith("cv_") or k.startswith("oof_")
            }

    meta = {
        "model_uri": URI,
        "registered_model": REGISTERED_MODEL,
        "model_version": str(mv.version),
        "alias": ALIAS,
        "run_id": mv.run_id,
        "run_name": run.info.run_name,
        "model_family": fam,
        "seed": SEED,
        "evaluation_run_id": evaluation_run_id,
        "evaluated_model_version": mv.tags.get("evaluated_model_version", mv.tags.get("source_model_version", str(mv.version))),
        "input_columns": input_columns,
        "n_features": len(input_columns),
        "platt_a": platt_a,
        "platt_b": platt_b,
        "calib_frac": calib_frac,
        "datasets_sha256": data_hashes(),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": {k: v for k, v in evaluation.data.params.items() if k.startswith("clf__")},
        "fitted_on": evaluation.data.params.get("fitted_on"),
        "cv_metrics": cv_metrics,
        "test_metrics": {k: v for k, v in evaluation.data.metrics.items() if k.startswith("test_") and "region" not in k},
        "advertencia_test": ADVERTENCIA,
        "libraries": {
            "python": platform.python_version(),
            "mlflow": mlflow.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pandas.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "serialization": "skops (MLflow) + joblib",
        "uso": "Estimar P(afectación vial) por cantón para la semana siguiente; ejercicio de MLOps, no herramienta operativa.",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("exportado:", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
