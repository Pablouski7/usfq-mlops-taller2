# Taller 2 MLOps (USFQ MMIA 6024): servicio reproducible de afectación vial semanal por cantón

**Autor:** Pablo Herrera · **Curso:** Universidad San Francisco de Quito (USFQ), MMIA 6024 *Machine Learning Operations* (MLOps)

Este repositorio convierte el pipeline de pronóstico semanal de afectación vial cantonal (continuación de la iteración 3 del Taller 1) en un servicio de inferencia reproducible, versionado con **Git + DVC**, trazado con **MLflow Model Registry**, empaquetado con **manifiesto SHA-256** (`release/manifest.json`), expuesto vía **FastAPI** (`GET /health`, `POST /predict`, `POST /predict/canton`) y ejecutable en contenedor **Docker** slim (`python:3.12-slim`) sin `mlflow` ni datos crudos en runtime.

Sobre el panel cantón × semana ISO (`19360` filas, `220` cantones; [`mlflow/evidence/data_quality.json`](mlflow/evidence/data_quality.json)), se incorporaron características causales `F1+F2+F3` (`64` columnas en `FEATURES_BLEND`, todas con `shift(1)` hasta *t*-1), un clasificador `VotingClassifier` suave (`HGB + LogReg` con *pooling* jerárquico), calibración sigmoide temporal de Platt (`a=1.0494`, `b=0.0891`) y selección pareada por folds en validación cruzada (CV) temporal. Resultó seleccionado `finalista-blend-trial027` (`CV-AP = 0.3820 ± 0.0961`, `CV ROC-AUC = 0.8440`, `CV LogLoss = 0.2093`, `OOF O/E = 0.8235`, `OOF ECE = 0.0185`), superando a `HGB` base (`0.3498 ± 0.1087`) y a ambas líneas base. En la evaluación única en `test` alcanza `AP = 0.2298` (IC 95 % `[0.1533, 0.3154]`), `ROC-AUC = 0.8659` y `precision@10 = 0.2059` ([`mlflow/evidence/test_once.json`](mlflow/evidence/test_once.json)).

> **Advertencia sobre el conjunto de prueba:** El periodo `test` (`2026-05-04`..`2026-08-24`) ya fue evaluado una vez en el Taller 1 iteración 3 (`v-iteraciones-completas`), por lo que **no es una prueba ciega**, y sufre una caída mecánica de prevalencia de `4.90×` respecto a `val` (`0.1323 → 0.0270`). El modelo se seleccionó exclusivamente por CV temporal en `train+val` y se evaluó una única vez en `test`.

---

## Mapa a la rúbrica del Taller 2 (100 pts)

| Criterio (Taller 2, 100 pts) | Puntos | Implementación, evidencia y documentación |
|---|---:|---|
| **Versionamiento de datos y código** | 20 | Git (`main`), DVC ([`.dvc/config`](.dvc/config), [`data/bronze.dvc`](data/bronze.dvc), [`data/silver.dvc`](data/silver.dvc), [`data/gold.dvc`](data/gold.dvc), [`mlflow/tracking.dvc`](mlflow/tracking.dvc)), [`scripts/fetch_public_sources.py`](scripts/fetch_public_sources.py), [`data/README.md`](data/README.md) y sección *Versionamiento DVC y recuperación* |
| **Modelo y linaje** | 20 | MLflow Model Registry `afectacion-vial-canton-semana` `v1` `@candidate` (`run_id` `78aee2dab9374a2985facd0627a1451e`), [`scripts/prepare_release.py`](scripts/prepare_release.py), [`release/manifest.json`](release/manifest.json), [`scripts/verify_tracking.py`](scripts/verify_tracking.py) |
| **API y contrato** | 25 | [`app/main.py`](app/main.py) y [`app/schemas.py`](app/schemas.py) (`GET /health`, `POST /predict` con 64 columnas validadas en Pydantic v2 y `POST /predict/canton` sobre tabla precomputada SHA-256), sin reentrenar |
| **Docker** | 20 | [`Dockerfile`](Dockerfile) (`python:3.12-slim`), [`requirements-serve.txt`](requirements-serve.txt) (8 paquetes, 0 `mlflow`/`pytest`), [`.dockerignore`](.dockerignore), evidencias `curl` local y contenedor en [`mlflow/evidence/api/`](mlflow/evidence/api/) |
| **Pruebas y gobernanza** | 15 | [`tests/test_api.py`](tests/test_api.py), suite completa `pytest -q`, [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`src/notebooks/03_taller2_entrega.ipynb`](src/notebooks/03_taller2_entrega.ipynb), riesgos, límites y licencias |

---

## Resultados de validación (CV) y evaluación en `test`

Comparación generada por API (`mlflow.search_runs`) sobre `train` y `val` sin acceso a `test` ([`mlflow/evidence/comparison.csv`](mlflow/evidence/comparison.csv), [`mlflow/evidence/comparison.md`](mlflow/evidence/comparison.md)):

| Run | Etapa | Familia | CV-AP ± std | CV AUC | CV LogLoss | OOF O/E | OOF ECE | Val AP | Tamaño (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`finalista-blend-trial027`** *(seleccionado)* | finalist | blend | **0.3820 ± 0.0961** | **0.8440** | **0.2093** | **0.8235** | **0.0185** | **0.4883** | 3.3305 |
| `blend65-hgb-f123-lr` | sweep | blend | 0.3790 ± 0.1011 | 0.8437 | 0.2087 | 0.8335 | 0.0175 | 0.4863 | 3.3370 |
| `blend50-hgb-f123-lr` | sweep | blend | 0.3785 ± 0.1010 | 0.8443 | 0.2089 | 0.8165 | 0.0196 | 0.4876 | 3.3370 |
| `finalista-hgb-trial020` | finalist | hgb | 0.3704 ± 0.0952 | 0.8353 | 0.2120 | 0.8613 | 0.0152 | 0.4728 | 1.9569 |
| `hgb-f123-reg` | sweep | hgb | 0.3692 ± 0.1039 | 0.8381 | 0.2122 | 0.8684 | 0.0145 | 0.4734 | 1.2562 |
| `finalista-logreg-trial000` | finalist | logreg | 0.3611 ± 0.1050 | 0.8368 | 0.2150 | 0.7616 | 0.0255 | 0.4785 | 0.2020 |
| `logreg-pool-C0.05` | sweep | logreg | 0.3598 ± 0.1073 | 0.8372 | 0.2150 | 0.7637 | 0.0256 | 0.4798 | 0.2020 |
| `finalista-rf-trial013` | finalist | rf | 0.3546 ± 0.1088 | 0.8288 | 0.2152 | 0.8431 | 0.0177 | 0.4575 | 14.8814 |
| `hgb-base-trial025` *(ref. Taller 1)* | sweep | hgb | 0.3498 ± 0.1087 | 0.8291 | 0.2177 | 0.7698 | 0.0246 | 0.4572 | 0.9831 |
| `baseline-climatologia` | baseline | climatologia | 0.2597 ± 0.1317 | — | — | — | — | 0.4191 | 0.0000 |
| `baseline-persistencia` | baseline | persistencia | 0.1705 ± 0.0810 | — | — | — | — | 0.2513 | 0.0000 |

- **Selección pareada por folds ([`src/taller1/train/select.py`](src/taller1/train/select.py), [`mlflow/evidence/selection.json`](mlflow/evidence/selection.json)):** entre `finalista-blend-trial027` (`0.3820`) y `finalista-hgb-trial020` (`0.3704`), la diferencia pareada por fold es `delta_ap_mean = 0.0116` con desviación estándar pareada `delta_ap_std_pareada = 0.0051` (`umbral_empate = 0.0051`). Como `0.0116 > 0.0051`, gana claramente el blend sin empate (`"empate": false`).

### Evaluación única en `test` (`2026-05-04`..`2026-08-24`)

| Modelo / línea base | Test AP | Test AP IC 95 % | Test ROC-AUC | Test LogLoss | Test Brier | Test O/E | Test ECE | Test p@10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`finalista-blend-trial027` (Platt temporal)** | **0.2298** | **[0.1533, 0.3154]** | **0.8659** | **0.1009** | **0.0238** | **0.5827** | **0.0193** | **0.2059** |
| Climatología (cantón × mes suavizada) | 0.1390 | [0.0942, 0.2016] | 0.8387 | 0.1257 | 0.0324 | 0.3946 | 0.0418 | 0.1294 |
| Persistencia (`y_lag1`) | 0.0635 | [0.0321, 0.1028] | 0.5964 | 0.9420 | 0.0455 | 0.8938 | 0.0032 | 0.1235 |

Desglose por región en `test`: Amazonía `0.2739`, Sierra `0.2462`, Costa `0.0416`, Insular `NaN` (0 positivos en prueba).

### Desglose estacional, análisis de mejoras M2 y test ciego

> **Nota metodológica honesta:** Las hipótesis de mejora estacional evaluadas a continuación se motivaron al observar la caída de calibración en época seca del `test` viejo (`2026-05`..`2026-08`). Para evitar fuga o sobreajuste al conjunto ya visto, **toda decisión (features, calibración, mantener `v1` frente a variantes `v2`) se tomó exclusivamente con la CV temporal de `train+val` y la regla pareada por folds**; la verificación real e independiente corresponde al test ciego (`2026-09`..`2026-12`).

#### Desglose por estación y región de `v1` ([`mlflow/evidence/season_breakdown.md`](mlflow/evidence/season_breakdown.md), [`mlflow/evidence/figures/season_breakdown.png`](mlflow/evidence/figures/season_breakdown.png))

Definición de estación (`gold.py`): `lluviosa` si el mes ISO ∈ `{1, 2, 3, 4, 5}` (`lluviosa == 1.0`), `seca` en caso contrario.

| Conjunto / segmento | Filas | Positivos | Prevalencia | AP | ROC-AUC | O/E | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| CV OOF — `lluviosa` | 5600 | 735 | 0.1312 | 0.4681 | 0.8117 | 0.8657 | 0.0265 |
| CV OOF — `seca` | 6454 | 222 | 0.0344 | 0.2461 | 0.8397 | 0.7092 | 0.0153 |
| CV OOF — `amazonia` / `sierra` / `costa` | 2156 / 4970 / 4816 | 208 / 564 / 185 | 0.0965 / 0.1135 / 0.0384 | 0.2720 / 0.4942 / 0.3335 | 0.7660 / 0.8287 / 0.8894 | 0.9829 / 0.8069 / 0.7391 | 0.0137 / 0.0310 / 0.0156 |
| Test viejo — `lluviosa` (mayo 2026) | 880 | 32 | 0.0364 | 0.3075 | 0.8814 | 0.4387 | 0.0466 |
| Test viejo — `seca` (jun–ago 2026) | 2860 | 69 | 0.0241 | 0.2133 | 0.8765 | 0.6874 | 0.0114 |

#### Evaluación en CV de variantes estacionales frente a `v1` ([`mlflow/evidence/m2_experiments.csv`](mlflow/evidence/m2_experiments.csv), [`mlflow/evidence/m2_decision.json`](mlflow/evidence/m2_decision.json))

| Variante evaluada (CV temporal 4 folds, `train+val`) | #Feat | CV-AP ± std | Δ AP pareado ± std | Folds ganados | Supera regla pareada | OOF O/E | OOF ECE | AP seca (CV) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`v1` (`finalista-blend-trial027`, se mantiene)** | **64** | **0.3820 ± 0.0961** | — | — | — | **0.8235** | **0.0185** | **0.2461** |
| `(i)` Platt estacional conjunto (`calib_frac=0.50`, `C=1.0`) | 64 | 0.3812 ± 0.0968 | `-0.0008 ± 0.0016` | 2/4 | No | 0.6429 | 0.0498 | 0.1731 |
| `(i)` Platt estacional expansivo (`50→100%`, `C=0.5`) | 64 | 0.3807 ± 0.0973 | `-0.0013 ± 0.0025` | 2/4 | No | 0.6717 | 0.0395 | 0.2218 |
| `(ii)` Limpiar `nov_*` sin incendios (`nov_clean_*`) | 64 | 0.3795 ± 0.0981 | `-0.0025 ± 0.0020` | 1/4 | No | 0.8256 | 0.0187 | 0.2411 |
| `(iii)` LogReg + interacción `estación × región` | 67 | 0.3831 ± 0.0962 | `+0.0011 ± 0.0012` | 3/4 | No (`0.0011 < 0.0012`) | 0.8201 | 0.0188 | 0.2516 |
| `(iii)` LogReg + `estación × región` + `lluvia × región` | 73 | 0.3823 ± 0.0963 | `+0.0002 ± 0.0038` | 3/4 | No | 0.8227 | 0.0185 | 0.2524 |
| `(iv)` Pesos estacionales (`w_seca=1.5`) + Platt estacional | 64 | 0.3754 ± 0.1028 | `-0.0066 ± 0.0078` | 1/4 | No | 0.6464 | 0.0489 | 0.1756 |

- **Verificación de etiqueta:** se comprobó que `0` de los `3159` eventos viales SGR (`categoriadelavia` no nula) corresponden a `Incendio Forestal`; la etiqueta `y_afectacion` no incluye incendios.
- **Decisión (`v1` se mantiene):** ninguna variante superó a `v1` bajo la regla pareada (`delta_ap_mean >= 1.0 × delta_ap_std_pareada`), por lo que no se activó búsqueda Optuna adicional ni se creó `v2`; `v1` permanece congelado como `afectacion-vial-canton-semana` `v1` `@candidate` ([`mlflow/evidence/m2_decision.json`](mlflow/evidence/m2_decision.json)).

#### Estado del test ciego (`2026-09`..`2026-12`)

- **Estado:** **BLOQUEADO (fuente SGR caída).** El script [`scripts/fetch_blind_window.py`](scripts/fetch_blind_window.py) descargó el MIT (`95` filas saneadas `>= 2026-08-31`) y Open-Meteo ERA5 (`45/45` lotes hasta `2026-12-17`, versionados parcialmente en `data/bronze_blind.dvc`), pero el servicio de la SGR (`sgrportal.gestionderiesgos.gob.ec`) falló por *timeout* TCP en **14 intentos consecutivos con backoff durante 3 horas** (`2026-12-18 01:53:45` a `04:53:45` ECT; [`mlflow/evidence/blind_fetch_log.json`](mlflow/evidence/blind_fetch_log.json)).
- Conforme al protocolo, **no** se sustituyó la etiqueta por solo MIT; cuando SGR restablezca servicio, la evaluación única protegida por `blind_test.lock` se ejecuta con:
  ```bash
  python scripts/fetch_blind_window.py
  python scripts/eval_blind_window.py
  ```

---

## Versionamiento DVC y recuperación

Los directorios `data/bronze/`, `data/silver/`, `data/gold/` y `mlflow/tracking/` están excluidos de Git mediante `data/.gitignore` y `mlflow/.gitignore`, y se versionan con **DVC** apuntando al remoto local provisional configurado en [`.dvc/config`](.dvc/config) (`../../../dvc-remote-taller2`).

- **Descriptor y hashes del dataset:**
  - `data/gold/panel_canton_semana_20261205.csv`: SHA-256 `d44c721adb8ef57c711a46a250d1a20ca2bab1960002a4558d66cd0d855f2f23` (`19360` filas × `90` cols, `220` cantones; `data/gold.dvc`).
  - `data/silver/*.csv`: hashes inmutables verificados por `EXPECTED_SILVER_SHA256` (`tests/test_data_layers.py`; `data/silver.dvc`).
  - `data/bronze/`: 56 archivos verificados contra `data/bronze/SHA256SUMS` más `geoBoundaries-ECU-ADM2.geojson` (`631ca2f0...`; `data/bronze.dvc`).

- **Procedimiento de recuperación paso a paso:**
  ```bash
  # 1. Recuperar datos y store MLflow desde el remoto DVC
  dvc pull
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

- **Registro:** `afectacion-vial-canton-semana` versión `1` con alias `candidate` (`run_id` `78aee2dab9374a2985facd0627a1451e`).
- **Manifiesto de release ([`release/manifest.json`](release/manifest.json)):** generado por [`scripts/prepare_release.py`](scripts/prepare_release.py), fija `code_commit` (`496bd3fc186a62e8c10f636435e1f0ec9af0cbd0`, commit previo al empaquetado de `release/`), hashes `datasets_sha256`, `model_sha256` (`48c4e404964ac9769888d2172ef49a783d05b879a84fbbbbbc6bcafad47289bf`), `canton_features_sha256` (`4d42994cdb0f4072c96912e8a589a6dda1f290c13666db7e2132476b3383b7ef`), parámetros de calibración (`platt_a`, `platt_b`, `calib_frac`) y las 8 dependencias exactas de [`requirements-serve.txt`](requirements-serve.txt).

### Levantar y detener el servidor local de MLflow (auditoría del tracking)

```bash
# 1. Levantar servidor MLflow en 127.0.0.1:5055
mlflow server --host 127.0.0.1 --port 5055 --workers 1 \
  --backend-store-uri "sqlite:///$PWD/mlflow/tracking/mlflow.db" \
  --serve-artifacts --artifacts-destination "$PWD/mlflow/tracking/artifacts" &
MLFLOW_PID=$!

# 2. Esperar /health y verificar trazabilidad + paridad (1e-12)
until curl -sf http://127.0.0.1:5055/health >/dev/null; do sleep 1; done
PYTHONPATH=src python scripts/verify_tracking.py --tracking-uri http://127.0.0.1:5055

# 3. Apagar el servidor al terminar
kill "$MLFLOW_PID"
```

Para regenerar el entrenamiento completo desde `train+val`, export y release:
```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5055 PYTHONPATH=src
python -m taller1.train.sweep
python -m taller1.train.optimize --trials 30
python -m taller1.train.select
python -m taller1.train.final
python -m taller1.serve.export
python -m taller1.serve.infer
python scripts/prepare_release.py
python scripts/prepare_release.py --verify-only
```

---

## Servicio FastAPI y Docker

### Endpoints ([`app/main.py`](app/main.py), [`app/schemas.py`](app/schemas.py))

Al iniciar (`lifespan`), el servicio verifica los SHA-256 de `release/model.joblib` y `release/canton_features_futuro.json` contra `release/manifest.json` (lanzando `RuntimeError` ante cualquier discrepancia) y carga el modelo `joblib` en memoria sin depender de `mlflow` ni `taller1`:

- `GET /health`: estado del servicio, modelo registrado, `model_version`, `model_sha256` y `n_features` (`64`).
- `POST /predict`: valida las `64` columnas (`PanelFeaturesInput`, `extra="forbid"`, `allow_inf_nan=False`) y devuelve `afectacion_predicha`, `probability` (calibrada con Platt), `probability_raw`, `calibrated`, `model_version` y `run_id`.
- `POST /predict/canton`: recibe `{"canton": "Quito"}` o `{"canton_id": "..."}` y consulta la tabla precomputada de la semana `2026-08-31` (`220` cantones).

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

La imagen `usfq-mlops-taller2-api:latest` pesa `151 MB` comprimida (`658 MB` en disco), se construye con un contexto de `835.72 kB` gracias a [`.dockerignore`](.dockerignore) y produce respuestas bit a bit idénticas al servicio local (evidencias guardadas en [`mlflow/evidence/api/`](mlflow/evidence/api/)).

---

## Pruebas, gobernanza y notebook de entrega

- **Pruebas automáticas:** `pytest -q` ejecuta toda la suite (sin requerir `PYTHONPATH` gracias a `pythonpath = [".", "src"]` en `pyproject.toml`: integridad `bronze`/`silver`/`gold`, no fuga en `test_gold.py`/`test_cv.py`/`test_no_test_leak.py`, métricas y calibración, selección pareada, auditoría MLflow, paridad `skops`/`joblib` y contrato FastAPI en [`tests/test_api.py`](tests/test_api.py)).
- **Ficha del modelo:** [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) documenta propietario, finalidad, linaje, métricas CV y `test`, doble advertencia de `test` no ciego y prevalencia, sesgos, privacidad, contrato E/S, rollback y estado `candidato`.
- **Notebook de entrega:** [`src/notebooks/03_taller2_entrega.ipynb`](src/notebooks/03_taller2_entrega.ipynb) (generado desde [`src/notebooks/03_taller2_entrega.py`](src/notebooks/03_taller2_entrega.py) con `scripts/build_notebooks.py` y ejecutado) recorre artefactos, `@candidate` en MLflow, validación del manifiesto, Pydantic, `TestClient` y evidencias `curl`.

### Fuentes de datos y condiciones de uso

Este proyecto utiliza datos públicos de la **Secretaría de Gestión de Riesgos (SGR)** —servicio ArcGIS `EVENT_ADV_HOST`, de acceso público y gratuito en `https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/Hosted/EVENT_ADV_HOST/FeatureServer/0`— y del **Ministerio de Infraestructura y Transporte (MIT)** —capa «Eventos Adversos» de la Red Vial Estatal, de acceso público y gratuito en `https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0` (ítem ArcGIS Online `ee838fd5d8fc4e17a8152b3f1c8bd079`)—. Ninguna de estas dos fuentes declara una licencia explícita en sus metadatos (`licenseInfo`, `accessInformation` y `copyrightText` vacíos en el caso del MIT; sin publicación de estas capas en `datosabiertos.gob.ec`), por lo que **este repositorio no redistribuye los datos crudos**. Los archivos se obtienen directamente desde sus URL oficiales mediante el script de descarga incluido en el proyecto y su integridad se verifica contra sus hashes criptográficos **SHA-256** registrados en el manifiesto del repositorio (excluyendo además cualquier campo con datos personales en el procesamiento).

Las otras dos fuentes cuentan con licencia abierta explícita: **Open-Meteo Historical API / ERA5** (`CC BY 4.0`) y **geoBoundaries ECU ADM2** (`CC BY 3.0 IGO`).

---

## Uso de IA

En el desarrollo de este taller se usó **Hermes Agent** como agente principal de asistencia, con modelos de **Anthropic (Claude)** y **Google (Gemini, vía Antigravity)**. Todas las decisiones de diseño, cifras experimentales, pruebas y verificaciones de reproducibilidad fueron revisadas por el estudiante.

---

## Estructura del repositorio

```text
usfq-mlops-taller2/
├── README.md                     # documentación principal, rúbrica Taller 2, licencias y uso de IA
├── Dockerfile                    # imagen slim python:3.12-slim para FastAPI
├── .dockerignore                 # excluye datos, tracking MLflow, src/ y tests/ del build
├── requirements.txt              # dependencias completas de entrenamiento/evaluación
├── requirements-dev.txt          # dependencias de desarrollo y pruebas
├── requirements-serve.txt        # 8 dependencias mínimas de inferencia (sin mlflow ni pytest)
├── .dvc/                         # configuración DVC (remoto local provisional)
├── app/
│   ├── __init__.py
│   ├── schemas.py                # esquemas Pydantic v2 estrictos (64 features + canton)
│   └── main.py                   # API FastAPI (/health, /predict, /predict/canton) + SHA-256
├── docs/
│   └── MODEL_CARD.md             # ficha completa del modelo (riesgos, límites, rollback)
├── release/
│   ├── manifest.json             # manifiesto firmado por SHA-256, commit, métricas y deps
│   ├── model.joblib              # artefacto serializado del blend seleccionado (286 KB)
│   ├── metadata.json             # metadatos exportados desde MLflow
│   ├── schema.json               # esquema de las 64 columnas y dominios observados
│   ├── input_example.json        # 2 filas de ejemplo de futuro (2026-08-31)
│   └── canton_features_futuro.json  # features precomputadas de 220 cantones para /predict/canton
├── data/                         # README.md + archivos *.dvc (datos versionados en DVC)
├── mlflow/
│   ├── tracking.dvc              # store MLflow versionado en DVC
│   ├── evidence/                 # data_quality.json, comparison.{csv,md}, selection.json,
│   │                             # test_once.json, inference_example.json, api/ y figures/
│   └── export/                   # descarga MLflow + joblib + schema + tabla futuro
├── scripts/                      # fetch_public_sources.py, prepare_release.py, verify_tracking.py, build_notebooks.py
├── src/
│   ├── taller1/                  # paquete modular (data/features.py, gold.py, models/, train/, serve/)
│   └── notebooks/                # 01_eda.*, 02_entrega.*, 03_taller2_entrega.*
└── tests/                        # pruebas automáticas (datos, fuga, selección, tracking, contrato, API)
```
