# %% [markdown]
# # Taller 1 MLOps: entrega (literal por literal)
#
# Pronóstico semanal de afectación vial registrada por cantón en Ecuador. Este notebook **no entrena ni crea runs**:
# lee la evidencia generada por `taller1.train.*`, `taller1.data.*` y `taller1.serve.*`, y consulta el servidor de
# MLflow por su interfaz de programación (API). Requiere la variable de entorno `MLFLOW_TRACKING_URI` apuntando al store `mlflow/tracking` servido con
# `mlflow server --serve-artifacts` (véase el `README.md`, sección «Ver el tracking»).

# %%
import json
import os
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import joblib
import mlflow
import numpy as np
import pandas as pd
from IPython.display import Image, display
from mlflow import MlflowClient

from taller1.config import ALIAS, EVIDENCE, EXPORT, FIGURES, GOLD_PANEL, REGISTERED_MODEL, SOURCES
from taller1.data.gold import (
    CAT,
    FEATURES_MAIN,
    NUM_LAG,
    NUM_RAIN,
    NUM_SEASON,
    NUM_STATIC,
    load_gold,
)
from taller1.serve.contract import positive_probability

assert os.environ.get("MLFLOW_TRACKING_URI", "").startswith("http"), "Defina MLFLOW_TRACKING_URI (README)"
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.set_registry_uri(os.environ["MLFLOW_TRACKING_URI"])

dq = json.loads((EVIDENCE / "data_quality.json").read_text(encoding="utf-8"))
geo = json.loads((EVIDENCE / "geocoding.json").read_text(encoding="utf-8"))
sel = json.loads((EVIDENCE / "selection.json").read_text(encoding="utf-8"))
test = json.loads((EVIDENCE / "test_once.json").read_text(encoding="utf-8"))
inf = json.loads((EVIDENCE / "inference_example.json").read_text(encoding="utf-8"))
meta = json.loads((EXPORT / "metadata.json").read_text(encoding="utf-8"))
schema = json.loads((EXPORT / "schema.json").read_text(encoding="utf-8"))
comp = pd.read_csv(EVIDENCE / "comparison.csv")

# %% [markdown]
# ## 1. Objetivo y contexto
#
# El problema se formula como **clasificación supervisada binaria** sobre un panel cantón × semana ISO 8601 (lunes a domingo): para cada
# cantón y semana *t*, se estima la probabilidad $P(y_{c,t} = 1)$ de registrar al menos un evento vial en las fuentes
# oficiales —un evento de la Secretaría de Gestión de Riesgos (**SGR**) con categoría de vía consignada o un evento del
# Ministerio de Infraestructura y Transporte (**MIT**)— utilizando únicamente información observada hasta la semana
# *t-1* (`mlflow/evidence/data_quality.json`).
#
# **Utilidad operativa:** ordenar los 220 cantones del universo semanalmente para priorizar la vigilancia y la atención
# preventiva en la semana siguiente; este contrato alimenta el servicio de inferencia posterior.
#
# **Justificación de la métrica principal:** se adopta **AP** (*average precision*, área bajo la curva precisión-recall)
# porque la prevalencia de la clase positiva es baja y varía entre particiones: **0.088** (8.8 %) en `train`, **0.132**
# (13.2 %) en `val` y **0.027** (2.7 %) en `test` (`mlflow/evidence/data_quality.json`). En escenarios desbalanceados,
# la exactitud global oculta los errores sobre la clase positiva y el área bajo la curva ROC (característica operativa del receptor; ROC-AUC) puede permanecer alta aunque la parte alta
# del ordenamiento acumule falsos positivos; AP concentra la evaluación en la precisión a lo largo de la cobertura. Como
# lectura operativa complementaria se reporta **precision@10 semanal**, definida como la fracción media semanal de
# cantones con evento registrado entre los 10 de mayor puntaje predicho.
#
# **Límites del problema y de los datos:**
# - El valor `0` en la variable objetivo significa «sin registro en estas fuentes», no equivale a ausencia real de
#   afectación vial (`mlflow/evidence/data_quality.json`).
# - Las fuentes originales reciben cargas tardías (retroactivas) y el snapshot congelado el 2026-12-05 no reconstruye
#   el estado exacto publicado en cada semana histórica; por ello la evaluación es retrospectiva.
# - El modelo constituye un ejercicio reproducible de MLOps, no una herramienta operativa (`mlflow/export/metadata.json`).

# %%
part_order = ["train", "val", "test"]
part_df = pd.DataFrame.from_dict(dq["gold"]["particiones"], orient="index").loc[part_order]
display(part_df[["semanas", "desde", "hasta", "filas", "positivos", "prevalencia"]].round(3))

# %% [markdown]
# ## 2. Datos y calidad
#
# Las fuentes se organizan en tres capas medallion (`src/taller1/data/`):
# - **Bronze** (`data/bronze/`): snapshot congelado el 2026-12-05 (páginas en formato JSON de SGR con 16 campos no personales,
#   archivo de valores separados por comas (CSV) saneado del MIT sin columnas de texto libre ni usuarios —el JSON crudo con datos personales no se versiona—,
#   lotes JSON de precipitación diaria de Open-Meteo Historical API basada en el reanálisis atmosférico **ERA5** de
#   Copernicus Climate Change Service (C3S), y límites cantonales `geoBoundaries ECU ADM2`, es decir, el segundo
#   nivel administrativo de Ecuador).
# - **Silver** (`data/silver/`): cuatro tablas CSV geocodificadas a cantón y lluvia semanal agregada por centroide. De
#   11810 eventos SGR, 11669 emparejaron por nombre, 134 por nombre y punto en polígono, 5 por punto y 2 quedaron sin
#   emparejar (`OLMEDO`); de 328 eventos MIT en la ventana `2025-01-01` a `2026-08-31`, 13 carecían de coordenadas y 315
#   se asignaron a cantón (`mlflow/evidence/geocoding.json`).
# - **Gold** (`data/gold/panel_canton_semana_20261205.csv`): panel cantón × semana de 19360 filas y 220 cantones con
#   `0` duplicados cantón-semana (`mlflow/evidence/data_quality.json`). Como decisión de reproducibilidad, `load_gold()`
#   en `src/taller1/data/gold.py` lee el CSV con `float_precision="round_trip"` para que los valores coincidan bit a bit
#   con el panel en memoria y no alteren los umbrales de `HistGradientBoostingClassifier`.
#
# **Separación temporal (train / val / test):** cada semana ISO se asigna a una única partición según la fecha de su
# jueves (`src/taller1/data/gold.py`): `train` (`2024-12-30` a `2025-12-22`, 52 semanas), `val` (`2025-12-29` a
# `2026-04-27`, 18 semanas) y `test` (`2026-05-04` a `2026-08-24`, 17 semanas), además de 1 semana `futuro`
# (`2026-08-31`, 220 filas sin objetivo observado para inferencia).
#
# **Prevención de fuga de información:**
# 1. Todas las variables de entrada (`FEATURES_MAIN`) se construyen con `shift(1)` o ventanas móviles desplazadas sobre
#    `t-1..t-w`, sin leer la semana objetivo *t*; `tests/test_gold.py` verifica que perturbar eventos o lluvia en *T* no
#    altera ninguna feature principal hasta *T*. Las variables `rain_t` y `rainmax_t` están excluidas del modelo.
# 2. El universo de 220 cantones (de 224 en la geometría) se determina únicamente con cantones que tuvieron al menos un
#    evento en `train` (`tests/test_gold.py`).
# 3. La validación cruzada (**CV**, *cross-validation*) temporal de 4 folds con ventana creciente (`panel_cv_splits` en
#    `src/taller1/models/cv.py`) restringe cada fold a los cantones elegibles al corte de entrenamiento respectivo.
# 4. La partición `test` no interviene en `common.py`, `sweep.py`, `optimize.py` ni `select.py`; solo se evalúa al final
#    en `src/taller1/train/final.py` (`tests/test_no_test_leak.py`).

# %%
display(pd.DataFrame(SOURCES).T)

silver_rows = []
for key, info in dq["silver"].items():
    miss_str = ", ".join(f"{k}: {v}" for k, v in info["faltantes"].items()) if info["faltantes"] else "0"
    rango = f"{info['rango_fechas'][0]}..{info['rango_fechas'][1]}" if "rango_fechas" in info else "-"
    silver_rows.append({
        "capa": "silver",
        "tabla": key,
        "archivo": info["archivo"],
        "filas": info["filas"],
        "columnas": len(info["columnas"]),
        "faltantes": miss_str,
        "duplicados_exactos": info["duplicados_exactos"],
        "ids_repetidos": info["ids_repetidos"],
        "rango_fechas": rango,
        "sha256": info["sha256"][:12] + "...",
    })

gold_info = dq["gold"]
gold_ncols = len(pd.read_csv(GOLD_PANEL, nrows=0).columns)
train_miss_vals = list(gold_info["particiones"]["train"]["faltantes_features_pct"].values())
silver_rows.append({
    "capa": "gold",
    "tabla": "panel",
    "archivo": gold_info["archivo"],
    "filas": gold_info["filas"],
    "columnas": gold_ncols,
    "faltantes": f"solo lags iniciales en train ({min(train_miss_vals):.2f}%..{max(train_miss_vals):.2f}%)",
    "duplicados_exactos": gold_info["duplicados_canton_semana"],
    "ids_repetidos": gold_info["duplicados_canton_semana"],
    "rango_fechas": f"{gold_info['particiones']['train']['desde']}..{inf['semana']}",
    "sha256": gold_info["sha256"][:12] + "...",
})
display(pd.DataFrame(silver_rows))

train_miss = pd.Series(dq["gold"]["particiones"]["train"]["faltantes_features_pct"], name="% faltante en train")
display(train_miss.to_frame())
print("Faltantes en features de val:", dq["gold"]["particiones"]["val"]["faltantes_features_pct"])
print("Faltantes en features de test:", dq["gold"]["particiones"]["test"]["faltantes_features_pct"])

# %%
feature_groups = pd.DataFrame([
    {"grupo": "Rezagos e historia", "n": len(NUM_LAG), "desfase": "t-1 a t-12 (shift(1))",
     "variables": ", ".join(NUM_LAG)},
    {"grupo": "Estacionalidad calendario", "n": len(NUM_SEASON), "desfase": "jueves de semana ISO t (determinista)",
     "variables": ", ".join(NUM_SEASON)},
    {"grupo": "Lluvia ERA5", "n": len(NUM_RAIN), "desfase": "t-1 a t-4 (shift(1))",
     "variables": ", ".join(NUM_RAIN)},
    {"grupo": "Geografía numérica", "n": len(NUM_STATIC), "desfase": "estática (centroide del cantón)",
     "variables": ", ".join(NUM_STATIC)},
    {"grupo": "Geografía categórica", "n": len(CAT), "desfase": "estática",
     "variables": ", ".join(CAT)},
])
display(feature_groups)
print(f"Total de variables en FEATURES_MAIN: {len(FEATURES_MAIN)}")

# %% [markdown]
# ## 3. Pipeline
#
# La ingeniería de características se materializa en la capa `gold` (`src/taller1/data/gold.py`), mientras que las
# transformaciones aprendibles se encapsulan dentro de un `Pipeline` de scikit-learn (`src/taller1/models/pipelines.py`)
# mediante `ColumnTransformer`:
# - **Variables numéricas (27):** imputación por mediana (`SimpleImputer(strategy="median")`). El escalado estándar
#   (`StandardScaler`) se incluye únicamente para regresión logística (`logreg`), ya que las familias basadas en árboles
#   (`rf` y `hgb`) no requieren escalamiento de entrada.
# - **Variables categóricas (`region`, `provincia`):** codificación one-hot (`OneHotEncoder(handle_unknown="ignore",
#   sparse_output=False)`).
# - **Regla de ajuste:** todas las transformaciones se ajustan únicamente sobre entrenamiento (`train` al evaluar en
#   `val`, cada subconjunto de entrenamiento por fold en CV, y `train+val` únicamente en `final.py` después de cerrar la
#   selección).
# - **Algoritmos y líneas base:** se comparan dos familias supervisadas —`RandomForestClassifier` (`rf`) y
#   `HistGradientBoostingClassifier` (`hgb`)—, con 3 configuraciones de barrido (`sweep`) y 30 ensayos Optuna (`TPESampler`,
#   semilla `42`) por familia con idéntico presupuesto, junto a dos líneas base (`persistencia` y `climatologia`).
#
# A continuación se muestran los diagramas de pipeline correspondientes al mejor run de cada familia según
# `mlflow/evidence/selection.json["mejor_por_familia"]` y sus hiperparámetros en `mlflow/evidence/comparison.csv`.

# %%
from sklearn import set_config
from taller1.models.pipelines import build_pipeline

set_config(display="diagram")
params_by_run = {
    row["run"]: json.loads(row["params"])
    for _, row in comp.iterrows()
    if isinstance(row["params"], str) and row["params"].strip()
}
best_by_fam = {item["family"]: item["run"] for item in sel["mejor_por_familia"]}
params_rf = params_by_run[best_by_fam["rf"]]
params_hgb = params_by_run[best_by_fam["hgb"]]

print(f"Mejor RF ({best_by_fam['rf']}):", params_rf)
display(build_pipeline("rf", FEATURES_MAIN, **params_rf))

print(f"Mejor HGB ({best_by_fam['hgb']}):", params_hgb)
display(build_pipeline("hgb", FEATURES_MAIN, **params_hgb))

# %% [markdown]
# ## 4. MLflow
#
# Cada run de modelo (`sweep`, `finalist` y `final-test-once` en `src/taller1/train/common.py` y `final.py`) registra:
# - **Identificación y tags:** nombre descriptivo del run y etiquetas (`stage`, `author`, `course`, `problem`,
#   `dataset`, `split`, `model_family`, `model_uri`).
# - **Parámetros y trazabilidad:** hiperparámetros del clasificador (`clf__*` y `clf_params_json`), semilla (`seed = 42`),
#   versiones de Python/scikit-learn/MLflow, resúmenes criptográficos SHA-256 de `gold` y de las cuatro tablas `silver`, e inputs de
#   dataset con su digest (`mlflow.log_input`).
# - **Métricas y costos:** métricas en validación (`val_average_precision`, `val_roc_auc`, `val_brier`,
#   `val_precision_at_10`, `val_ap_region_*`), métricas de CV temporal (`cv_ap_mean`, `cv_ap_std`, `cv_roc_auc_mean`,
#   `cv_brier_mean`, `cv_ap_fold1..4`), tiempos (`fit_time_s`, `predict_time_s`, `cv_time_s`) y tamaño serializado
#   (`model_size_mb`).
# - **Artefactos de evaluación:** curvas precisión-recall y calibración (`eval/val_pr_calibracion.png` en selección,
#   `eval/test_pr_calibracion.png` en prueba), detalle regional (`eval/val_detalle.json`) y puntajes por fold
#   (`eval/cv_folds.json`).
# - **Modelo con firma:** pipeline serializado con `skops`, firma de entrada/salida (`[P(0), P(1)]`) y ejemplo de
#   entrada (`input_example`).

# %%
from taller1.tracking.audit import audit_runs

a = audit_runs()
display(a)
assert len(a[a.stage.isin(["sweep", "finalist"])]) >= 6 and a.drop(columns=["run", "stage"]).all(axis=None)

client = MlflowClient()
eval_artifacts = sorted(f.path for f in client.list_artifacts(sel["run_id"], "eval"))
print(f"Artefactos en eval/ para {sel['run']} ({sel['run_id']}):", eval_artifacts)
assert "eval/val_pr_calibracion.png" in eval_artifacts

# %% [markdown]
# ## 5. Selección
#
# La comparación de modelos se realiza mediante la API de MLflow (`mlflow.search_runs` a través de
# `taller1.train.select.comparison_table`) y la inspección en la interfaz de usuario de MLflow, aplicando un criterio
# fijado antes de ejecutar (`src/taller1/config.py` y `mlflow/evidence/selection.json`):
# 1. **Validez:** el `cv_ap_mean` del candidato debe superar el de ambas líneas base (`baseline-climatologia`: `0.260`;
#    `baseline-persistencia`: `0.171`, `mlflow/evidence/comparison.csv`).
# 2. **Mejor por familia:** se selecciona el run con mayor `cv_ap_mean` entre `sweep` y `finalist` dentro de cada
#    familia (`rf` y `hgb`).
# 3. **Desempate entre familias:** gana la familia con mayor `cv_ap_mean`, salvo empate cuando la diferencia absoluta es
#    menor a `1.0 × max(cv_ap_std_rf, cv_ap_std_hgb)`; en caso de empate gana el modelo de menor tamaño (`model_size_mb`)
#    y, como segundo criterio, menor tiempo de ajuste (`fit_time_s`).
#
# **Decisión (`mlflow/evidence/selection.json`):** `finalista-rf-trial013` obtiene `cv_ap_mean = 0.355` (± `0.109`) y
# `finalista-hgb-trial025` obtiene `cv_ap_mean = 0.350` (± `0.109`). La diferencia (`0.005`) es menor al umbral de
# empate (`0.109`), por lo que se declara empate estadístico (`empate = true`) y resulta seleccionado
# **`finalista-hgb-trial025`** al ser más liviano (`0.988` MB frente a `15.045` MB) y más rápido de ajustar (`0.396` s
# frente a `1.997` s).
#
# **Evaluación única en test (`mlflow/evidence/test_once.json`):** el candidato seleccionado se reajustó en `train+val` y
# se evaluó sobre las 17 semanas de `test` (`3740` filas, `101` positivos, prevalencia `0.027`), alcanzando AP **0.232**
# (intervalo de confianza del 95 %, IC 95 %, por bootstrap de semanas: `[0.152, 0.323]`), ROC-AUC **0.862**, Brier **0.024** y `precision@10` **0.200**,
# por encima de `climatologia` (AP `0.139`, IC 95 % `[0.094, 0.202]`, `precision@10` `0.129`) y `persistencia` (AP
# `0.064`, IC 95 % `[0.032, 0.103]`, `precision@10` `0.124`). Por región, el AP en test fue `0.277` en Amazonía, `0.267`
# en Sierra y `0.042` en Costa (Insular no presenta positivos en la partición).
#
# **El periodo de prueba (2026-05..2026-08) ya se evaluó una vez en la iteración 3 (tag v-iteraciones-completas): esta
# evaluación no es ciega. No se ajustó nada después de verla.** (`mlflow/evidence/test_once.json`).

# %%
from taller1.train.select import comparison_table

api_table = comparison_table()
display(api_table.drop(columns=["params"]).round(4))

best_runs = [item["run"] for item in sel["mejor_por_familia"]]
perf_cost = (
    comp[comp["run"].isin(best_runs)]
    .set_index("run")
    .loc[best_runs, ["family", "cv_ap_mean", "cv_ap_std", "val_ap", "model_size_mb", "fit_time_s", "predict_time_s"]]
)
display(perf_cost.round(3))

# %%
display(Image(FIGURES / "cv_comparison.png"))
for ui_img in ("mlflow_ui_runs_list.png", "mlflow_ui_compare_runs.png", "mlflow_ui_registered_model.png"):
    print(ui_img)
    display(Image(FIGURES / ui_img))

# %%
test_summary = pd.DataFrame([
    {
        "modelo": test["candidato"],
        "test_ap": test["modelo"]["test_average_precision"],
        "ic95_lo": test["modelo"]["ap_ic95"][0],
        "ic95_hi": test["modelo"]["ap_ic95"][1],
        "test_roc_auc": test["modelo"]["test_roc_auc"],
        "test_brier": test["modelo"]["test_brier"],
        "test_p_at_10": test["modelo"]["test_precision_at_10"],
    },
    {
        "modelo": "climatologia",
        "test_ap": test["climatologia"]["test_average_precision"],
        "ic95_lo": test["climatologia"]["ap_ic95"][0],
        "ic95_hi": test["climatologia"]["ap_ic95"][1],
        "test_roc_auc": test["climatologia"]["test_roc_auc"],
        "test_brier": test["climatologia"]["test_brier"],
        "test_p_at_10": test["climatologia"]["test_precision_at_10"],
    },
    {
        "modelo": "persistencia",
        "test_ap": test["persistencia"]["test_average_precision"],
        "ic95_lo": test["persistencia"]["ap_ic95"][0],
        "ic95_hi": test["persistencia"]["ap_ic95"][1],
        "test_roc_auc": test["persistencia"]["test_roc_auc"],
        "test_brier": test["persistencia"]["test_brier"],
        "test_p_at_10": test["persistencia"]["test_precision_at_10"],
    },
])
display(test_summary.round(3))
display(pd.Series(test["modelo"]["ap_por_region"], name="test_ap_por_region").to_frame().round(3))
print("ADVERTENCIA:", test["advertencia"])

# %% [markdown]
# ## 6. Recuperación e inferencia
#
# El candidato quedó registrado en el Model Registry de MLflow como `afectacion-vial-canton-semana` versión `1` con el
# alias `candidate` (`mlflow/export/metadata.json`). A continuación se recupera **sin reentrenar** mediante
# `mlflow.sklearn.load_model` y `mlflow.pyfunc.load_model`, se predice la semana `futuro` (`2026-08-31`) para los cinco
# cantones de referencia (`mlflow/evidence/inference_example.json`), se verifica la paridad numérica contra el artefacto
# exportado `mlflow/export/model.joblib`, se muestra el ranking top-10 para la semana siguiente y se inspeccionan los
# archivos exportados junto con `schema.json`.

# %%
from taller1.models.pipelines import to_float

uri = f"models:/{REGISTERED_MODEL}@{ALIAS}"
panel = load_gold()
nxt = panel[panel["particion"] == "futuro"].copy()
want = [c["canton"] for c in inf["cantones"]]
sel_fut = nxt[nxt["canton"].isin(want)].copy()
X_5 = to_float(sel_fut, FEATURES_MAIN)

sk_model = mlflow.sklearn.load_model(uri)
py_model = mlflow.pyfunc.load_model(uri)
jb_model = joblib.load(EXPORT / "model.joblib")

p_sk = sk_model.predict_proba(X_5)[:, 1]
p_py = positive_probability(py_model.predict(X_5))
p_jb = jb_model.predict_proba(X_5)[:, 1]

np.testing.assert_allclose(p_py, p_sk, rtol=0, atol=1e-12)
np.testing.assert_allclose(p_jb, p_sk, rtol=0, atol=1e-12)
print(f"Paridad verificada sin reentrenar (tol 1e-12) para {uri}")

pred_5 = pd.DataFrame({
    "canton": sel_fut["canton"].to_numpy(),
    "provincia": sel_fut["provincia"].to_numpy(),
    "semana": sel_fut["semana"].dt.strftime("%Y-%m-%d").to_numpy(),
    "p_sklearn": p_sk,
    "p_pyfunc": p_py,
    "p_joblib": p_jb,
})
display(pred_5.round(3))

ranking = nxt.assign(p=sk_model.predict_proba(to_float(nxt, FEATURES_MAIN))[:, 1])
top10 = ranking.nlargest(10, "p")[["canton", "provincia", "p"]].reset_index(drop=True)
display(top10.round(3))

# %%
export_files = sorted(p.name for p in EXPORT.iterdir())
print("Contenido de mlflow/export/:", export_files)
print("Metadatos de exportación:", {k: meta[k] for k in ("model_uri", "model_version", "alias", "fitted_on", "serialization")})
print("Granularidad (schema.json):", schema["granularidad"])
print("Contrato de salida (schema.json):", schema["output"])
display(pd.DataFrame.from_dict(schema["columns"], orient="index")[["dtype", "nullable", "min_fit", "max_fit", "nota"]].round(3))

# %% [markdown]
# ## 7. Checklist de la rúbrica
#
# | Criterio | Puntos | Evidencia verificable en el repositorio |
# |---|---|---|
# | Problema y calidad de datos | 10 | Sección 1 y Sección 2 de `src/notebooks/02_entrega.ipynb`; `src/notebooks/01_eda.ipynb`; `src/taller1/data/quality.py`; `mlflow/evidence/data_quality.json`; `mlflow/evidence/geocoding.json` |
# | Preparación y prevención de fuga | 15 | Sección 2 de `src/notebooks/02_entrega.ipynb`; `src/taller1/data/bronze.py`, `silver.py`, `gold.py`; `src/taller1/models/cv.py`; `tests/test_gold.py`, `tests/test_no_test_leak.py` |
# | Pipeline reproducible | 20 | Sección 3 de `src/notebooks/02_entrega.ipynb`; `src/taller1/models/pipelines.py`; `src/taller1/config.py`; `requirements.txt`; `mlflow/export/metadata.json` |
# | Tracking MLflow completo | 25 | Sección 4 de `src/notebooks/02_entrega.ipynb`; `src/taller1/tracking/audit.py`, `train/common.py`; `mlflow/tracking/`; `scripts/verify_tracking.py` |
# | Comparación y selección | 15 | Sección 5 de `src/notebooks/02_entrega.ipynb`; `src/taller1/train/select.py`, `final.py`; `mlflow/evidence/comparison.csv`, `selection.json`, `test_once.json`, `figures/*.png` |
# | Recuperación e inferencia | 10 | Sección 6 de `src/notebooks/02_entrega.ipynb`; `src/taller1/serve/infer.py`, `export.py`, `contract.py`; `mlflow/export/` (`model.joblib`, `mlflow_model/`, `schema.json`, `metadata.json`, `input_example.json`, `panel_features.py`); `mlflow/evidence/inference_example.json` |
# | Documentación y repositorio | 5 | `README.md`; `data/README.md`; `pyproject.toml`; `src/notebooks/01_eda.ipynb` y `02_entrega.ipynb` |
