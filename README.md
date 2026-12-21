# Taller 2 MLOps (USFQ MMIA 6024): servicio reproducible de afectación vial semanal por cantón

**Autor:** Pablo Herrera · **Curso:** Universidad San Francisco de Quito (USFQ), MMIA 6024 *Machine Learning Operations* (MLOps)

## Resumen

- **Qué es:** un servicio de inferencia reproducible que estima, para cada uno de los `221` cantones de Ecuador, la probabilidad calibrada de que la **semana siguiente** se registre al menos un evento con afectación vial en la Secretaría de Gestión de Riesgos (SGR), usando solo información hasta la semana anterior. Versionado con Git + DVC, registrado en MLflow, empaquetado con manifiesto SHA-256 y servido con FastAPI en Docker.
- **De dónde viene:** continúa el proyecto del Taller 1, repositorio [`usfq-mlops-taller1`](https://github.com/Pablouski7/usfq-mlops-taller1), rama [`taller1-camino-b`](https://github.com/Pablouski7/usfq-mlops-taller1/tree/taller1-camino-b) (iteración 3, panel cantón-semana). La rama `main` de ese repositorio tiene la primera formulación entregada (clasificar si un evento ya registrado por el MIT restringe la circulación).
- **Por qué cambió el problema respecto al Taller 1 inicial:** clasificar un evento que ya ocurrió no anticipa nada y tuvo desempeño pobre en test. El panel cantón-semana **pronostica con una semana de anticipación**, cubre todo el territorio (cantones sin eventos incluidos) y su salida sirve para priorizar vigilancia y mantenimiento.
- **Por qué cambió el modelo (`v1` → `v2`):** `v1` (SGR + MIT, `2025-01..2026-04`) tenía un test (`2026-05..08`) ya visto en el Taller 1, y la ventana nueva para validarlo (`2026-09..12`) no existe: la capa pública de la SGR no tiene eventos después del `2026-09-01` y su servidor no respondió. `v2` se entrenó con la base histórica pública SGR `2010–2023` + lluvia ERA5 (`161330` filas, 14 años con sus épocas secas y lluviosas), se eligió con CV anual `2016–2021` y se evaluó **una sola vez** en un test ciego `2022–2023`.
- **Resultado:** test ciego `AP = 0.363` frente a `0.269` de la climatología cantonal y una prevalencia de `0.066` (≈5,5 veces la prevalencia), `ROC-AUC = 0.852`, calibración `O/E = 1.08`. Test externo `2025–2026`: `AP = 0.426` frente a `0.295` de la climatología. `v2` es `@candidate`; `v1` queda como `@previous` para rollback.
- **Probarlo en 3 comandos:** `docker build -t usfq-mlops-taller2-api .` · `docker run --rm -p 8000:8000 usfq-mlops-taller2-api` · `curl -X POST localhost:8000/predict/canton -H 'Content-Type: application/json' -d '{"canton":"Quito"}'` (más ejemplos en *Servicio FastAPI y Docker*).
- **Detalle técnico** (métricas completas, comparación `v1`/`v2`, experimentos M2, estructura del repositorio): [`docs/DETALLE.md`](docs/DETALLE.md).

---

## Mapa a la rúbrica del Taller 2 (100 pts)

| Criterio (Taller 2, 100 pts) | Puntos | Implementación, evidencia y documentación |
|---|---:|---|
| **Versionamiento de datos y código** | 20 | Git (`main`), DVC ([`.dvc/config`](.dvc/config), [`data/bronze.dvc`](data/bronze.dvc), [`data/silver.dvc`](data/silver.dvc), [`data/gold.dvc`](data/gold.dvc), [`mlflow/tracking.dvc`](mlflow/tracking.dvc)), [`scripts/fetch_public_sources.py`](scripts/fetch_public_sources.py), [`data/README.md`](data/README.md) y sección *Versionamiento DVC y recuperación* |
| **Modelo y linaje** | 20 | MLflow Model Registry `afectacion-vial-canton-semana`: **`v2` `@candidate`** (`70a4ccd3ed7b461c8128651649b5bb17`) y **`v1` `@previous`** (`78aee2da...`), [`scripts/prepare_release.py`](scripts/prepare_release.py), [`release/manifest.json`](release/manifest.json), [`scripts/verify_tracking.py`](scripts/verify_tracking.py) |
| **API y contrato** | 25 | [`app/main.py`](app/main.py) y [`app/schemas.py`](app/schemas.py) (`GET /health`, `POST /predict` con 61 columnas SGR-only validadas en Pydantic v2 y `POST /predict/canton` sobre tabla precomputada SHA-256 al `2026-08-31`), sin reentrenar |
| **Docker** | 20 | [`Dockerfile`](Dockerfile) (`python:3.12-slim`), [`requirements-serve.txt`](requirements-serve.txt) (8 paquetes, 0 `mlflow`/`pytest`), [`.dockerignore`](.dockerignore), evidencias `curl` local y contenedor en [`mlflow/evidence/api/`](mlflow/evidence/api/) |
| **Pruebas y gobernanza** | 15 | [`tests/test_api.py`](tests/test_api.py), suite completa `pytest -q`, [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`src/notebooks/03_taller2_entrega.ipynb`](src/notebooks/03_taller2_entrega.ipynb), riesgos, límites y licencias |

---

## Versionamiento DVC y recuperación

Los directorios `data/bronze/`, `data/silver/`, `data/gold/` y `mlflow/tracking/` están excluidos de Git mediante `data/.gitignore` y `mlflow/.gitignore`, y se versionan con **DVC** usando dos remotos configurados en [`.dvc/config`](.dvc/config):

- **`privado` (remoto por defecto):** almacenamiento privado del autor, fuera de internet; su ruta real va en `.dvc/config.local` (no versionado), por lo que el repositorio no expone rutas ni hosts.
- **`local` (respaldo):** directorio hermano `../../../dvc-remote-taller2`.
- Para usar otro almacenamiento (por ejemplo un bucket GCS privado): `dvc remote add -d -f privado gs://<bucket>/dvc-store`.

- **Descriptor y hashes del dataset:**
  - `data/gold/panel_hist_2010_2023.csv`: SHA-256 `249a32dac0a4109f3d4048e3a73c71445421aea5a836b0fb2778931fa1819de3` (`161330` filas × `82` cols, `221` cantones; `data/gold.dvc`).
  - `data/gold/panel_ext_2025_2026_sgr.csv`: SHA-256 `10333c5b031dbbb71de2f87ac42c3036cc69ccaa59290de2d4e0b397e6ce6e96` (`19448` filas × `82` cols, `221` cantones; `data/gold.dvc`).
  - `data/gold/panel_canton_semana_20261205.csv` (`v1`): SHA-256 `d44c721adb8ef57c711a46a250d1a20ca2bab1960002a4558d66cd0d855f2f23` (`19360` filas × `90` cols, `220` cantones; `data/gold.dvc`).
  - `data/silver/*.csv`: `sgr_hist_2010_2023.csv`, `cantones_hist_2010_2023.csv`, `lluvia_semanal_hist_2009_2023.csv` + tablas inmutables `v1` verificadas por `EXPECTED_SILVER_SHA256` (`tests/test_data_layers.py`; `data/silver.dvc`).
  - `data/bronze/`: 56 archivos `v1` verificados contra `data/bronze/SHA256SUMS` + `sgr_hist/Base_Eventos_2010_2023.xlsx` (`0539c7e7...`, Nextcloud SGR) + `open_meteo_hist/lote_*.json` (`45` lotes ERA5 `2009–2023`) + `geoBoundaries-ECU-ADM2.geojson` (`631ca2f0...`; `data/bronze.dvc`).

- **Procedimiento de recuperación paso a paso:**
  ```bash
  # 1. Recuperar datos y snapshot MLflow desde el remoto DVC privado (default = privado)
  dvc pull
  # Alternativa con el remoto local de respaldo:
  # dvc pull -r local
  dvc status   # debe devolver: Data and pipelines are up to date.

  # 2. Verificar fuentes públicas abiertas (geoBoundaries y Open-Meteo ERA5) y SHA256SUMS
  PYTHONPATH=src python scripts/fetch_public_sources.py
  # Opcional si falta geoBoundaries completo:
  # PYTHONPATH=src python scripts/fetch_public_sources.py --fetch-geometry

  # 3. Verificar integridad del release y pruebas de capas
  python scripts/prepare_release.py --verify-only
  pytest tests/test_bronze.py tests/test_data_layers.py tests/test_gold.py -q
  ```

- **Migración futura del remoto DVC a un bucket GCS privado (Taller 3):**
  ```bash
  dvc remote add -f gcs gs://<PROJECT_ID>-artifacts/dvc-store
  dvc remote default gcs
  dvc push
  ```

---

## Modelo, MLflow y manifiesto de release

- **Registro:** `afectacion-vial-canton-semana` **`v2` `@candidate`** (`run_id` `70a4ccd3ed7b461c8128651649b5bb17`, etiquetas `data=sgr_hist_2010_2023`, `label=y_vial_sgr`; promovido desde `@challenger`) y **`v1` `@previous`** (`run_id` `78aee2dab9374a2985facd0627a1451e`, respaldo de rollback).
- **Manifiesto de release ([`release/manifest.json`](release/manifest.json), `v2`):** generado por [`scripts/prepare_release.py`](scripts/prepare_release.py) desde [`mlflow/export_v2/`](mlflow/export_v2/), fija `code_commit` (`f59b1ce8dac3283bd493fa7a84731a33da9eac9d`, commit del export y release `v2`; el entrenamiento y la evaluación ciega se hicieron en `58ef131c2e4398ff29f994f0957f846896997aeb`), hashes `datasets_sha256` (`gold_panel=249a32da...`), `model_sha256` (`3dbd8a9a1ffa63d4eedf5b4f173c8ef77971e0581e6220c29a69307e8369192d`), `canton_features_sha256` (`c543d8731663cace8f6da974144e7a7961d6bc0fb47574e5b8e6a656002ff744`), parámetros de calibración (`platt_a=0.99171672`, `platt_b=-0.11300299`, `calib_frac=0.25`) y las 8 dependencias exactas de [`requirements-serve.txt`](requirements-serve.txt).

### Servidor oficial de MLflow (privado) y auditoría del tracking

El tracking y el Model Registry oficiales viven en el servidor MLflow privado (contenedor Docker de MLflow escuchando en `127.0.0.1:15000`), al que se accede en el propio servidor o por túnel SSH. El store local `mlflow/tracking/` se conserva además como respaldo portátil versionado en DVC (`scripts/migrate_mlflow_store.py`).

**Correspondencia de `run_id` tras la migración:** la migración al servidor privado recrea los runs, por lo que el servidor asigna IDs nuevos. El manifiesto, la API y esta documentación usan el `run_id` original (el que quedó grabado en el artefacto); en el servidor MLflow privado cada run y cada versión registrada llevan la etiqueta `run_id_original_local` que los enlaza:

| Versión | Alias | `run_id` original (manifiesto, API, store DVC) | `run_id` en MLflow privado (exp.) |
|---|---|---|---|
| `v2` | `@candidate` | `70a4ccd3ed7b461c8128651649b5bb17` | `415b6fa2038a47e6907b59d3afb06b64` (exp. `6`, `taller2-historico-2010-2023`) |
| `v1` | `@previous` | `78aee2dab9374a2985facd0627a1451e` | `738183ffeba84113a48b9a17fc9cff9e` (exp. `5`, `taller1-entrega-panel`) |

Capturas del servidor MLflow privado (2026-12-20): [registro con aliases](mlflow/evidence/figures/mlflow_ui_registered_model.png), [versión 2](mlflow/evidence/figures/mlflow_ui_model_v2.png), [runs de `v2`](mlflow/evidence/figures/mlflow_ui_runs_list_v2.png) y [runs de `v1`](mlflow/evidence/figures/mlflow_ui_runs_list.png).

**Acceso del docente a los artefactos:** el servidor MLflow y el remoto DVC están en un servidor privado del autor y no se exponen a internet, porque las fuentes no declaran licencia y el repositorio no redistribuye datos crudos. Lo que el docente puede revisar sin credenciales está en Git: el release completo ([`release/`](release/), con modelo, manifiesto y hashes), los descriptores `.dvc` con los MD5 de cada versión de datos, las evidencias de MLflow (CSV, JSON y capturas) y el script [`scripts/fetch_public_sources.py`](scripts/fetch_public_sources.py) para regenerar los datos desde las URL oficiales y comprobar sus SHA-256. Si se requiere el store de MLflow o el remoto DVC, se comparte bajo solicitud (acceso SSH temporal o una copia en un bucket privado con lectura para la cuenta del docente). El modelo también está desplegado y accesible en el Taller 3.

```bash
# 1. Abrir túnel SSH hacia el servidor MLflow privado (omitir si se ejecuta en el mismo servidor)
ssh -N -L 15000:127.0.0.1:15000 <servidor-mlflow> &
TUNNEL_PID=$!

# 2. Verificar trazabilidad y paridad (1e-12) para @candidate (v2) y @previous (v1)
export MLFLOW_TRACKING_URI=http://127.0.0.1:15000 PYTHONPATH=src
python scripts/verify_tracking.py
python scripts/verify_tracking.py --export mlflow/export --experiment taller1-entrega-panel --alias previous

# 3. Cerrar el túnel SSH al terminar
kill "$TUNNEL_PID"
```

Para regenerar el entrenamiento completo desde `train+val`, export y release contra el servidor MLflow:
```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:15000 PYTHONPATH=src
python -m taller1.train.hist_sweep
python -m taller1.train.hist_optimize --trials 30
python -m taller1.train.hist_select
python -m taller1.train.hist_final
python -m taller1.serve.export_v2
python -m taller1.serve.infer_v2
python scripts/prepare_release.py --export-dir mlflow/export_v2 --release-dir release --gold-panel data/gold/panel_hist_2010_2023.csv
python scripts/prepare_release.py --verify-only
```

---

## Servicio FastAPI y Docker

### Endpoints ([`app/main.py`](app/main.py), [`app/schemas.py`](app/schemas.py))

Al iniciar (`lifespan`), el servicio verifica los SHA-256 de `release/model.joblib` y `release/canton_features_futuro.json` contra `release/manifest.json` (lanzando `RuntimeError` ante cualquier discrepancia) y carga el modelo `joblib` en memoria sin depender de `mlflow` ni `taller1`:

- `GET /health`: estado del servicio, modelo registrado, `model_version` (`"2"`), `model_sha256` y `n_features` (`61`).
- `POST /predict`: valida las `61` columnas SGR-only (`PanelFeaturesInput`, `extra="forbid"`, `allow_inf_nan=False`) y devuelve `afectacion_predicha`, `probability` (calibrada con Platt), `probability_raw`, `calibrated`, `model_version` y `run_id`.
- `POST /predict/canton`: recibe `{"canton": "Quito"}` o `{"canton_id": "..."}` y consulta la tabla precomputada de la última semana disponible de la capa `2025–2026` (`2026-08-31`, `221` cantones, sin cruzar `2024`).

### Ejecución local y con Docker

```bash
# Local con uvicorn
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Construcción y ejecución de la imagen slim (python:3.12-slim)
docker build -t usfq-mlops-taller2-api:latest .
docker run -d --name t2-api -p 8001:8000 usfq-mlops-taller2-api:latest

# Verificación con curl
curl -sS http://127.0.0.1:8001/health
python -c "import json; print(json.dumps(json.loads(open('release/input_example.json').read())[0]))" > /tmp/sample0.json
curl -sS -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" -d @/tmp/sample0.json
curl -sS -X POST http://127.0.0.1:8001/predict/canton -H "Content-Type: application/json" -d '{"canton":"Quito"}'
curl -sS -i -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" -d '{}'

# Limpieza del contenedor
docker rm -f t2-api
```

La imagen `usfq-mlops-taller2-api:latest` construida localmente pesa `468 MB` sin comprimir (`150.1 MB` comprimida, contexto `1.19 MB` gracias a [`.dockerignore`](.dockerignore)) y produce respuestas bit a bit idénticas entre las pruebas locales y Docker (evidencias `v2` guardadas en [`mlflow/evidence/api/`](mlflow/evidence/api/) y [`mlflow/evidence/servidor/`](mlflow/evidence/servidor/)).

---

## Pruebas, gobernanza y notebook de entrega

- **Pruebas automáticas:** `pytest -q` ejecuta toda la suite (sin requerir `PYTHONPATH` gracias a `pythonpath = [".", "src"]` en `pyproject.toml`: integridad `bronze`/`silver`/`gold`, no fuga en `test_gold.py`/`test_cv.py`/`test_no_test_leak.py`, métricas y calibración, selección pareada, auditoría MLflow, paridad `skops`/`joblib` y contrato FastAPI en [`tests/test_api.py`](tests/test_api.py)).
- **Ficha del modelo:** [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) documenta propietario, finalidad, linaje, métricas CV y `test`, doble advertencia de `test` no ciego y prevalencia, sesgos, privacidad, contrato E/S, rollback y estado `candidato`.
- **Notebook de entrega:** [`src/notebooks/03_taller2_entrega.ipynb`](src/notebooks/03_taller2_entrega.ipynb) (generado desde [`src/notebooks/03_taller2_entrega.py`](src/notebooks/03_taller2_entrega.py) con `scripts/build_notebooks.py` y ejecutado) recorre artefactos, `@candidate` en MLflow, validación del manifiesto, Pydantic, `TestClient` y evidencias `curl`.

### Fuentes de datos y condiciones de uso

Este proyecto utiliza datos públicos de la **Secretaría de Gestión de Riesgos (SGR)** —tanto el servicio ArcGIS `EVENT_ADV_HOST` (`https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/Hosted/EVENT_ADV_HOST/FeatureServer/0`) como la base histórica `2010–2023` (`Base_Eventos_2010_2023.xlsx`, enlace público Nextcloud `https://nube.gestionderiesgos.gob.ec/index.php/s/TsitSZMBbzgEZtS/download`)— y del **Ministerio de Infraestructura y Transporte (MIT)** —capa «Eventos Adversos» de la Red Vial Estatal, de acceso público y gratuito en `https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0` (ítem ArcGIS Online `ee838fd5d8fc4e17a8152b3f1c8bd079`)—. Ninguna de estas fuentes declara una licencia explícita en sus metadatos (`licenseInfo`, `accessInformation` y `copyrightText` vacíos en el caso del MIT; sin términos en el Nextcloud de la SGR ni publicación de estas capas en `datosabiertos.gob.ec`), por lo que **este repositorio no redistribuye los datos crudos**. Los archivos se obtienen directamente desde sus URL oficiales mediante [`scripts/fetch_public_sources.py`](scripts/fetch_public_sources.py) y su integridad se verifica contra sus hashes criptográficos **SHA-256** registrados en el repositorio (excluyendo además cualquier campo con datos personales o texto libre de descripción en el procesamiento).

Las otras dos fuentes cuentan con licencia abierta explícita: **Open-Meteo Historical API / ERA5** (`CC BY 4.0`) y **geoBoundaries ECU ADM2** (`CC BY 3.0 IGO`).

---

## Uso de IA

En el desarrollo de este taller se usó **Hermes Agent** como agente principal de asistencia, con modelos de **Anthropic (Claude)** y **Google (Gemini, vía Antigravity)**. Todas las decisiones de diseño, cifras experimentales, pruebas y verificaciones de reproducibilidad fueron revisadas por el autor.

---

