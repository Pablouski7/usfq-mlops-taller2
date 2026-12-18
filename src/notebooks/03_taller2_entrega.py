# %% [markdown]
# # Taller 2 MLOps: entrega integrada (servicio, linaje y gobernanza)
#
# Este notebook verifica de extremo a extremo los entregables del Taller 2 sobre `afectacion-vial-canton-semana`:
# 1. Integridad de `metadata.json`, `manifest.json` y hashes SHA-256 del panel `gold` y de los artefactos de `release/`.
# 2. Verificación en MLflow Registry del modelo `@candidate` y paridad `skops` vs `joblib` (si `MLFLOW_TRACKING_URI` está definido).
# 3. Verificación del manifiesto con `scripts/prepare_release.py --verify-only`.
# 4. Validación del contrato Pydantic (`PanelFeaturesInput`) sobre `release/input_example.json`.
# 5. Pruebas en memoria con `TestClient(app)` (`/health`, `/predict` válido e inválido `422`, `/predict/canton`).
# 6. Comparación de las evidencias `curl` guardadas en local y en el contenedor Docker (`mlflow/evidence/api/`).

# %%
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy.special import expit, logit

from app.main import app
from app.schemas import PanelFeaturesInput
from scripts.prepare_release import verify_release

meta = json.loads((ROOT / "mlflow" / "export_v2" / "metadata.json").read_text(encoding="utf-8"))
manifest = verify_release(ROOT / "release")
print(
    f"Modelo: {manifest['registered_model']} v{manifest['model_version']} ({manifest['alias']}) | "
    f"familia={manifest['model_family']} | n_features={manifest['n_features']}"
)
print("run_id:", manifest["run_id"])
print("model_sha256:", manifest["model_sha256"])

# %% [markdown]
# ## 1. Verificación de hashes SHA-256 (`gold` histórico y `release/`)

# %%
gold_path = ROOT / "data" / "gold" / "panel_hist_2010_2023.csv"
gold_sha = hashlib.sha256(gold_path.read_bytes()).hexdigest()
assert gold_sha == manifest["datasets_sha256"]["gold_panel"], "SHA-256 de gold no coincide"
print("SHA-256 gold_hist verificado:", gold_sha)
print("Platt temporal:", {"a": manifest["platt_a"], "b": manifest["platt_b"], "calib_frac": manifest["calib_frac"]})
print("Dependencias de servicio:", manifest["dependencies"])

# %% [markdown]
# ## 2. Verificación de `@challenger` en MLflow Registry (cuando `MLFLOW_TRACKING_URI` está activo)

# %%
uri = os.environ.get("MLFLOW_TRACKING_URI", "")
if uri.startswith("http"):
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mv = MlflowClient().get_model_version_by_alias(manifest["registered_model"], manifest["alias"])
    assert str(mv.version) == str(manifest["model_version"])
    reg_model = mlflow.sklearn.load_model(f"models:/{manifest['registered_model']}@{manifest['alias']}")
    loc_model = joblib.load(ROOT / "release" / "model.joblib")
    ex_df = pd.DataFrame(json.loads((ROOT / "release" / "input_example.json").read_text(encoding="utf-8")))
    for c in manifest["input_columns"]:
        if c not in ("region", "provincia"):
            ex_df[c] = ex_df[c].astype("float32")
    p_reg = reg_model.predict_proba(ex_df)[:, 1]
    p_loc = loc_model.predict_proba(ex_df)[:, 1]
    np.testing.assert_allclose(p_reg, p_loc, rtol=0, atol=1e-12)
    print(f"MLflow @{manifest['alias']} -> v{mv.version} verificado con paridad <= 1e-12: {p_reg}")
else:
    print("MLFLOW_TRACKING_URI no definido; se omite consulta remota y se verifica solo release/ local.")

# %% [markdown]
# ## 3. Validación de contrato Pydantic (`PanelFeaturesInput`) y `TestClient(app)`

# %%
examples = json.loads((ROOT / "release" / "input_example.json").read_text(encoding="utf-8"))
validated = [PanelFeaturesInput(**row) for row in examples]
print(f"Ejemplos validados con Pydantic v2: {len(validated)} filas x {len(manifest['input_columns'])} columnas")

with TestClient(app) as client:
    health = client.get("/health")
    assert health.status_code == 200
    print("GET /health:", health.json())

    r_ok = client.post("/predict", json=examples[0])
    assert r_ok.status_code == 200
    print("POST /predict (ejemplo 0):", r_ok.json())

    r_bad = client.post("/predict", json={})
    assert r_bad.status_code == 422
    print("POST /predict ({}): status", r_bad.status_code)

    r_canton = client.post("/predict/canton", json={"canton": "Quito"})
    assert r_canton.status_code == 200
    print("POST /predict/canton (Quito):", r_canton.json())

# %% [markdown]
# ## 4. Comparación de evidencias `curl` local vs contenedor Docker

# %%
api_dir = ROOT / "mlflow" / "evidence" / "api"
loc_pred = json.loads((api_dir / "curl_local_predict.json").read_text(encoding="utf-8"))
doc_pred = json.loads((api_dir / "curl_docker_predict.json").read_text(encoding="utf-8"))
loc_can = json.loads((api_dir / "curl_local_canton.json").read_text(encoding="utf-8"))
doc_can = json.loads((api_dir / "curl_docker_canton.json").read_text(encoding="utf-8"))

assert loc_pred == doc_pred, "Diferencia entre /predict local y Docker"
assert loc_can == doc_can, "Diferencia entre /predict/canton local y Docker"
print("Paridad exacta local vs Docker en /predict y /predict/canton:")
print("  /predict:", loc_pred)
print("  /predict/canton:", loc_can)

# %% [markdown]
# ## 5. Resultados M3 (test ciego 2022-2023 y test externo 2025-2026) y referencia v1/M2

# %%
ev_dir = ROOT / "mlflow" / "evidence"
hist_test = json.loads((ev_dir / "hist_test_once.json").read_text(encoding="utf-8"))
ext_test = json.loads((ev_dir / "ext_test_once.json").read_text(encoding="utf-8"))
print("Test ciego 2022-2023 (v2):", {k: round(v, 4) if isinstance(v, float) else v for k, v in hist_test["modelo"].items() if k.startswith("test_") or k == "ap_ic95"})
print("Test externo 2025-2026 SGR-only (v2):", {k: round(v, 4) if isinstance(v, float) else v for k, v in ext_test["modelo"].items() if k.startswith("ext_") or k == "ap_ic95"})
comp26 = ext_test["comparacion_2026_05_a_08_sgr_only"]
print("Comparacion 2026-05..08 SGR-only: v2 AP =", round(comp26["v2_challenger"]["ext26_average_precision"], 4), "vs v1 AP =", round(comp26["v1_candidate"]["ext26_average_precision"], 4))
