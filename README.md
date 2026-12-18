# Taller 1 MLOps (USFQ MMIA 6024): afectación vial semanal por cantón con MLflow

**Autor:** Pablo Herrera · **Curso:** Universidad San Francisco de Quito (USFQ), MMIA 6024 *Machine Learning Operations* (MLOps)

Este repositorio implementa un flujo reproducible de clasificación supervisada para estimar, para cada cantón de Ecuador y semana de la Organización Internacional de Normalización (ISO) *t*, la probabilidad de que se registre al menos un evento vial en la Secretaría de Gestión de Riesgos (SGR) o en el Ministerio de Infraestructura y Transporte (MIT) utilizando únicamente información observada hasta *t*-1. Los datos se organizan en capas medallion (`data/bronze/`, `data/silver/`, `data/gold/`) combinando eventos SGR y MIT, precipitación histórica del reanálisis atmosférico ERA5 (*Copernicus Climate Change Service*, C3S) vía Open-Meteo y límites cantonales geoBoundaries (`19360` filas y `220` cantones; `mlflow/evidence/data_quality.json`). Se comparan dos familias de modelos, *Random Forest* (RF) y *HistGradientBoosting* (HGB), frente a dos líneas base (persistencia y climatología) mediante validación cruzada (CV) temporal de 4 folds medida por *average precision* (AP, área bajo la curva precisión-recall) y registrada en un servidor MLflow dedicado (`mlflow/tracking/`). Bajo el criterio de selección fijado antes de ejecutar, resulta ganador `finalista-hgb-trial025` (HGB), que alcanza en el periodo de prueba un AP de `0.2325` con intervalo de confianza del 95 % (IC 95 %) `[0.1517, 0.3227]` y `precision@10` semanal de `0.2000`, frente a climatología (`0.1390`, IC 95 % `[0.0942, 0.2016]`), persistencia (`0.0635`, IC 95 % `[0.0321, 0.1028]`) y prevalencia de prueba `0.0270` (`mlflow/evidence/test_once.json`). **Advertencia:** El periodo de prueba (2026-05..2026-08) ya se evaluó una vez en la iteración 3 (tag `v-iteraciones-completas`): esta evaluación no es ciega. No se ajustó nada después de verla (`mlflow/evidence/test_once.json`).

## Resultados en una tabla

Comparación generada mediante la interfaz de programación de aplicaciones (API) de MLflow (`mlflow.search_runs`) sobre `train` y `val`, sin acceso al conjunto de prueba (`mlflow/evidence/comparison.csv` y `mlflow/evidence/comparison.md`):

| Run | Etapa | Familia | CV-AP ± std | Val AP | Val ROC-AUC | Val Brier | Val p@10 | Tamaño (MB) | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline-climatologia` | baseline | climatologia | 0.2597 ± 0.1317 | 0.4191 | 0.7892 | 0.1028 | 0.6000 | 0.0000 | 0.0000 |
| `baseline-persistencia` | baseline | persistencia | 0.1705 ± 0.0810 | 0.2513 | 0.6624 | 0.1523 | 0.3722 | 0.0000 | 0.0000 |
| `finalista-rf-trial013` | finalist | rf | 0.3546 ± 0.1088 | 0.4571 | 0.8040 | 0.0928 | 0.6222 | 15.0451 | 1.9974 |
| **`finalista-hgb-trial025`** *(seleccionado)* | finalist | hgb | **0.3498 ± 0.1087** | **0.4597** | **0.8025** | **0.0924** | **0.6222** | **0.9883** | **0.3957** |
| `rf-n200-d6-leaf10` | sweep | rf | 0.3503 ± 0.1051 | 0.4550 | 0.7982 | 0.0932 | 0.6111 | 6.2075 | 0.9353 |
| `rf-n300-d8-leaf5` | sweep | rf | 0.3475 ± 0.1116 | 0.4604 | 0.8041 | 0.0924 | 0.6278 | 12.6217 | 1.6114 |
| `rf-n300-d10-balanced` | sweep | rf | 0.3450 ± 0.1116 | 0.4499 | 0.8062 | 0.1457 | 0.5889 | 17.9988 | 2.4056 |
| `hgb-lr0.05-d3-i200-balanced` | sweep | hgb | 0.3398 ± 0.1158 | 0.4539 | 0.8038 | 0.2009 | 0.6000 | 1.3869 | 0.5495 |
| `hgb-lr0.05-d3-i200` | sweep | hgb | 0.3300 ± 0.1189 | 0.4444 | 0.7960 | 0.0937 | 0.6000 | 1.4041 | 0.5232 |
| `hgb-lr0.1-d5-i150-l2` | sweep | hgb | 0.3150 ± 0.1089 | 0.4183 | 0.7998 | 0.0958 | 0.5611 | 0.8978 | 0.3951 |

*Nota sobre siglas de métricas:* std es la desviación estándar muestral entre folds; ROC-AUC corresponde al área bajo la curva característica operativa del receptor (*Receiver Operating Characteristic - Area Under the Curve*); Brier es el puntaje de Brier; p@10 es `precision@10` semanal.

### Evaluación única en prueba del candidato seleccionado

El candidato `finalista-hgb-trial025` (`run_id` de selección `c18dc8779f704b64b34b04ec8f8706f0` en `mlflow/evidence/selection.json`) fue reajustado en `train+val`, evaluado una vez en `test` (`3740` filas, `17` semanas, `101` positivos, prevalencia `0.0270`) y registrado como `afectacion-vial-canton-semana` versión `1` con alias `candidate` (`run_id` `41ce5e2301ed4410bac0cd374bcfa254` en `mlflow/evidence/test_once.json` y `mlflow/export/metadata.json`):

| Modelo / línea base | Test AP | Test AP IC 95 % | Test ROC-AUC | Test Brier | Test precision@10 |
|---|---:|---|---:|---:|---:|
| **`finalista-hgb-trial025` (`afectacion-vial-canton-semana@candidate`)** | **0.2325** | **[0.1517, 0.3227]** | **0.8623** | **0.0237** | **0.2000** |
| Climatología (cantón × mes suavizada) | 0.1390 | [0.0942, 0.2016] | 0.8387 | 0.0324 | 0.1294 |
| Persistencia (`y_lag1`) | 0.0635 | [0.0321, 0.1028] | 0.5964 | 0.0455 | 0.1235 |

Desglose de AP del modelo en prueba por región (`mlflow/evidence/test_once.json`): Amazonía `0.2771`, Sierra `0.2666`, Costa `0.0417`, Insular `NaN` (sin positivos en el periodo de prueba). Evidencia gráfica en [`mlflow/evidence/figures/cv_comparison.png`](mlflow/evidence/figures/cv_comparison.png) y capturas de la interfaz de usuario (UI) de MLflow en [`mlflow/evidence/figures/mlflow_ui_runs_list.png`](mlflow/evidence/figures/mlflow_ui_runs_list.png), [`mlflow/evidence/figures/mlflow_ui_compare_runs.png`](mlflow/evidence/figures/mlflow_ui_compare_runs.png) y [`mlflow/evidence/figures/mlflow_ui_registered_model.png`](mlflow/evidence/figures/mlflow_ui_registered_model.png).

**El periodo de prueba (2026-05..2026-08) ya se evaluó una vez en la iteración 3 (tag v-iteraciones-completas): esta evaluación no es ciega. No se ajustó nada después de verla.** (`mlflow/evidence/test_once.json`).

## Mapa a la rúbrica

| Criterio (Taller 1, 100 pts) | Puntos | Notebook de entrega | Código, evidencia y documentación |
|---|---:|---|---|
| Problema y calidad de datos | 10 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §1, §2 y [`src/notebooks/01_eda.ipynb`](src/notebooks/01_eda.ipynb) | [`data/README.md`](data/README.md), [`mlflow/evidence/data_quality.json`](mlflow/evidence/data_quality.json), [`mlflow/evidence/geocoding.json`](mlflow/evidence/geocoding.json), [`data/bronze/SHA256SUMS`](data/bronze/SHA256SUMS), `src/taller1/data/quality.py`, README §Datos y §Decisiones y justificación |
| Preparación y prevención de fuga | 15 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §2 y [`src/notebooks/01_eda.ipynb`](src/notebooks/01_eda.ipynb) §7–§8 | `src/taller1/data/gold.py`, `src/taller1/models/cv.py`, `tests/test_gold.py`, `tests/test_cv.py`, `tests/test_no_test_leak.py`, README §Problema, métrica y prevención de fuga y §Decisiones y justificación |
| Pipeline reproducible | 20 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §3 | `src/taller1/models/pipelines.py`, `src/taller1/models/baselines.py`, `src/taller1/train/sweep.py`, `src/taller1/train/optimize.py`, `requirements.txt`, README §Pipeline y modelos y §Decisiones y justificación |
| Tracking MLflow completo | 25 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §4 | [`mlflow/tracking/`](mlflow/tracking/), `src/taller1/tracking/__init__.py`, `src/taller1/tracking/audit.py`, `src/taller1/train/common.py`, `scripts/verify_tracking.py`, `tests/test_audit.py`, capturas en `mlflow/evidence/figures/mlflow_ui_*.png`, README §Ver el tracking y §Decisiones y justificación |
| Comparación y selección | 15 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §5 | `src/taller1/train/select.py`, `src/taller1/train/final.py`, [`mlflow/evidence/comparison.csv`](mlflow/evidence/comparison.csv), [`mlflow/evidence/selection.json`](mlflow/evidence/selection.json), [`mlflow/evidence/test_once.json`](mlflow/evidence/test_once.json), [`mlflow/evidence/figures/cv_comparison.png`](mlflow/evidence/figures/cv_comparison.png), `tests/test_select.py`, README §Criterio de selección y §Decisiones y justificación |
| Recuperación e inferencia | 10 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §6 | `src/taller1/serve/contract.py`, `src/taller1/serve/infer.py`, `src/taller1/serve/export.py`, [`mlflow/evidence/inference_example.json`](mlflow/evidence/inference_example.json), [`mlflow/export/`](mlflow/export/) (`model.joblib`, `mlflow_model/`, `schema.json`, `metadata.json`, `input_example.json`, `panel_features.py`), `tests/test_contract.py`, README §Decisiones y justificación |
| Documentación y repositorio | 5 | [`src/notebooks/02_entrega.ipynb`](src/notebooks/02_entrega.ipynb) §7 | [`README.md`](README.md), [`data/README.md`](data/README.md), [`pyproject.toml`](pyproject.toml), [`requirements.txt`](requirements.txt), [`requirements-dev.txt`](requirements-dev.txt), `tests/` (23 pruebas en 12 módulos) |

## Datos (medallion)

Los datos se estructuran en tres capas deterministas con fecha de corte `2026-12-05`. El detalle completo de columnas, licencias, calidad y comandos de reconstrucción se encuentra en [`data/README.md`](data/README.md).

- **`data/bronze/` (fuentes congeladas):**
  - SGR `EVENT_ADV_HOST`: 6 páginas en formato *JavaScript Object Notation* (JSON) con `11810` eventos (`2025-01-01` a `2026-09-01`) y 2 archivos de metadatos (`mlflow/evidence/data_quality.json`), restringido a 16 campos no personales. Licencia no declarada; uso conforme a la Ley Orgánica de Transparencia y Acceso a la Información Pública (LOTAIP 2023, arts. 4 y 7) según interpretación del autor.
  - MIT Eventos Adversos de la Red Vial Estatal: archivo de valores separados por comas (CSV) saneado (`487` filas totales; `mlflow/evidence/geocoding.json`) sin datos personales ni campos posteriores al evento (`FORBIDDEN_COLUMNS` en `src/taller1/config.py`). El JSON crudo contiene datos personales y no se versiona. Licencia no declarada (`licenseInfo` vacío; LOTAIP 2023).
  - Open-Meteo Historical API (reanálisis ERA5, Copernicus C3S): 45 lotes JSON de precipitación diaria en el centroide de cada cantón (`CC BY 4.0`).
  - geoBoundaries Ecuador divisiones administrativas de segundo nivel (ADM2; fuente Instituto Nacional de Estadística y Censos [INEC] / Oficina de Coordinación de Asuntos Humanitarios para América Latina y el Caribe [OCHA ROLAC]): `224` cantones (`CC BY 3.0 IGO`). La geometría simplificada está versionada; la geometría completa (~49 MB, excluida en `.gitignore`) se descarga y verifica por función criptográfica de resumen *Secure Hash Algorithm 256-bit* (SHA-256) mediante `python -m taller1.data.bronze fetch-geometry`.
  - Integridad verificable: `data/bronze/SHA256SUMS` valida los 56 archivos versionados (`tests/test_bronze.py`).
- **`data/silver/` (tablas normalizadas y geocodificadas):** 4 archivos CSV (`sgr_eventos_viales_20261205.csv` con `11810` filas, `mit_canton_20261205.csv` con `328` filas en la ventana `2025-01-01`..`2026-08-31` y `315` asignadas a cantón, `cantones_ecu_20261205.csv` con `224` filas y `lluvia_semanal_canton_20261205.csv` con `20384` filas; `mlflow/evidence/data_quality.json` y `mlflow/evidence/geocoding.json`). Su reconstrucción desde `bronze` reproduce byte a byte los resúmenes SHA-256 fijados en `EXPECTED_SILVER_SHA256` (`src/taller1/config.py`, `tests/test_data_layers.py`).
- **`data/gold/` (panel analítico):** `panel_canton_semana_20261205.csv` (`19360` filas, `220` cantones, `0` duplicados cantón-semana, SHA-256 `fc17a7b5e10bb65d5f75e2bd3fd1cd7be9636489b11c5e38dbab9b927224a5a4`; `mlflow/evidence/data_quality.json`). La lectura en `src/taller1/data/gold.py` (`load_gold`) usa `float_precision="round_trip"` para preservar bit a bit los valores flotantes del panel en memoria y garantizar la reproducibilidad exacta de `HistGradientBoostingClassifier`.

## Problema, métrica y prevención de fuga

**Formulación del problema.** Clasificación binaria supervisada sobre un panel cantón × semana ISO (`src/taller1/data/gold.py`). El objetivo `y_afectacion` toma el valor `1` si en la semana ISO *t* se registra al menos un evento SGR con `categoriadelavia` no nula o al menos un evento MIT en el cantón, y `0` cuando no existe registro en esas fuentes (`mlflow/evidence/data_quality.json`). La salida del modelo es una probabilidad en `[0, 1]` que permite ordenar los `220` cantones para la semana siguiente *t*.

**Particiones temporales.** Cada semana ISO se asigna a un único mes según su jueves (`partition_of` en `src/taller1/data/gold.py`), evitando solapes entre particiones (`mlflow/evidence/data_quality.json`):

| Partición | Semanas | Rango de lunes ISO | Filas | Positivos | Prevalencia |
|---|---:|---|---:|---:|---:|
| `train` | 52 | `2024-12-30` a `2025-12-22` | 11440 | 1003 | 0.0877 |
| `val` | 18 | `2025-12-29` a `2026-04-27` | 3960 | 524 | 0.1323 |
| `test` | 17 | `2026-05-04` a `2026-08-24` | 3740 | 101 | 0.0270 |
| `futuro` | 1 | `2026-08-31` | 220 | sin etiqueta | no aplica |

**Métrica principal y secundarias.** Con prevalencias entre `0.0270` y `0.1323` (`mlflow/evidence/data_quality.json`), la exactitud global oculta el desempeño sobre la clase positiva y ROC-AUC es poco sensible a falsos positivos cuando la clase mayoritaria supera el 86 %. Por ello se adopta `average_precision` (AP) como métrica principal, complementada con ROC-AUC, puntaje de Brier, AP por región y `precision@10` semanal (fracción de los 10 cantones de mayor probabilidad cada semana que efectivamente presentan registro).

**Prevención de fuga de información.**
1. Todas las características temporales de `FEATURES_MAIN` (29 columnas: 16 rezagos/ventanas del historial, 4 de lluvia rezagada, 5 de calendario derivadas del jueves ISO y 4 geográficas estáticas) se construyen con `shift(1)` sobre series por cantón (`src/taller1/data/gold.py`). La prueba `tests/test_gold.py` perturba la semana *t* y comprueba que ninguna característica de *t* varía.
2. Las variables contemporáneas `rain_t` y `rainmax_t` quedan excluidas de `FEATURES_MAIN`.
3. El universo de `220` cantones se define exclusivamente con cantones que registraron al menos un evento en `train` (`tests/test_gold.py`).
4. En la CV temporal de 4 folds de ventana creciente sobre `train+val` (`panel_cv_splits` en `src/taller1/models/cv.py`), cada fold restringe entrenamiento y validación a los cantones con al menos un evento observado hasta su propio corte temporal (`tests/test_cv.py`).
5. Imputación y codificación residen dentro de `sklearn.pipeline.Pipeline`, ajustándose exclusivamente sobre los datos de entrenamiento en cada fold o ajuste.
6. La partición `test` no se importa ni se referencia en `common.py`, `sweep.py`, `optimize.py` ni `select.py`; solo `src/taller1/train/final.py` accede a `test` una única vez (`tests/test_no_test_leak.py`).

## Pipeline y modelos

El módulo `src/taller1/models/pipelines.py` define un `sklearn.pipeline.Pipeline` compuesto por un `ColumnTransformer` (`prep`) y un clasificador (`clf`), usando únicamente clases estándar de `scikit-learn` para garantizar deserialización portable con `skops` y `joblib`:

- **Variables numéricas (27 columnas en `FEATURES_MAIN`):** imputación por mediana mediante `SimpleImputer(strategy="median")` ajustado solo en entrenamiento. Los faltantes aparecen únicamente en las primeras 4 semanas de `train` por inicio de los rezagos (`1.92 %` a `7.69 %`; `0 %` en `val` y `test`, `mlflow/evidence/data_quality.json`). El escalado (`StandardScaler`) se incorpora únicamente cuando `family == "logreg"`, pues los modelos basados en árboles son invariantes a transformaciones monótonas.
- **Variables categóricas (2 columnas: `region` y `provincia`):** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Líneas base (`src/taller1/models/baselines.py`):** persistencia (`y_lag1`, rellenando nulos iniciales con `0`) y climatología (tasa histórica por cantón × mes suavizada hacia la tasa del cantón y la tasa global, ajustada solo en entrenamiento).
- **Dos familias comparadas en barrido y optimización (`src/taller1/train/sweep.py` y `src/taller1/train/optimize.py`):**
  - *Random Forest* (`rf`): 3 configuraciones de barrido (`rf-n300-d8-leaf5`, `rf-n300-d10-balanced`, `rf-n200-d6-leaf10`) y 30 ensayos Optuna con *Tree-structured Parzen Estimator* (TPE, `TPESampler(seed=42)`, tope de `900 s`), optimizando CV-AP medio en `train+val` hasta producir `finalista-rf-trial013`.
  - *HistGradientBoosting* (`hgb`): 3 configuraciones de barrido (`hgb-lr0.05-d3-i200`, `hgb-lr0.05-d3-i200-balanced`, `hgb-lr0.1-d5-i150-l2`) y 30 ensayos Optuna con el mismo presupuesto y muestreador (`TPESampler(seed=42)`, tope de `900 s`), produciendo `finalista-hgb-trial025` (`l2_regularization=3.3402`, `learning_rate=0.0366`, `max_depth=3`, `max_iter=125`, `min_samples_leaf=16`; `mlflow/evidence/selection.json`).
- **Contrato de modelo e inferencia (`src/taller1/serve/contract.py`):** cada modelo se registra con `pyfunc_predict_fn="predict_proba"`, firma inferida (`signature`), ejemplo de entrada (`input_example`) y serialización `skops` con la lista exacta de tipos confiables guardada en el parámetro `skops_trusted_types`. Tanto `mlflow.pyfunc.load_model` como `mlflow.sklearn.load_model` devuelven probabilidades `[P(0), P(1)]` verificadas en paridad hasta tolerancia `1e-12` (`scripts/verify_tracking.py`, `src/taller1/serve/infer.py`, `tests/test_contract.py`).

## Criterio de selección

El criterio de selección quedó fijado en `src/taller1/config.py` y `src/taller1/train/select.py` antes de ejecutar los experimentos:

1. **Métrica principal:** media de AP en CV temporal de 4 folds de ventana creciente sobre `train+val` (`cv_ap_mean`), con desviación estándar muestral entre folds (`cv_ap_std`).
2. **Condición de validez:** un candidato es válido solo si su `cv_ap_mean` supera el de ambas líneas base (`0.2597` para climatología y `0.1705` para persistencia; `mlflow/evidence/comparison.csv` y `mlflow/evidence/selection.json`).
3. **Mejor por familia:** dentro de cada familia (`rf`, `hgb`), se toma el run con mayor `cv_ap_mean` entre las etapas `sweep` y `finalist`: `finalista-rf-trial013` (`0.3546 ± 0.1088`) y `finalista-hgb-trial025` (`0.3498 ± 0.1087`; `mlflow/evidence/selection.json`).
4. **Comparación entre familias y desempate:** gana la familia con mayor `cv_ap_mean` salvo empate cuando la diferencia absoluta es menor que `TIE_STD_K` (`1.0`) × `max(std_a, std_b)`. La diferencia entre RF y HGB es `0.0048`, menor que el umbral de empate `0.1088` (`"empate": true` en `mlflow/evidence/selection.json`). En caso de empate gana la familia de menor costo: primero menor tamaño serializado (`model_size_mb`: `0.9883 MB` de HGB frente a `15.0451 MB` de RF) y luego menor tiempo de ajuste (`fit_time_s`: `0.3957 s` frente a `1.9974 s`).
5. **Evaluación final y registro:** el modelo seleccionado (`finalista-hgb-trial025`) se reajusta en `train+val`, se evalúa una vez en `test` con IC 95 % por *bootstrap* de semanas frente a ambas líneas base y se registra en el Model Registry como `afectacion-vial-canton-semana` v1 con alias `candidate` (`src/taller1/train/final.py`).

## Decisiones y justificación

### Datos

| Decisión | Alternativa descartada | Justificación |
|---|---|---|
| Organizar los datos en capas medallion (`bronze` congelado con `SHA256SUMS`, `silver` geocodificado y `gold` analítico) | Leer directamente las APIs externas en entrenamiento o mantener CSV planos sin linaje | Garantiza reproducibilidad exacta: los 56 archivos de `bronze` y las 4 tablas `silver` (`11810` filas SGR, `328` MIT, `224` cantones, `20384` lluvia) conservan hashes SHA-256 verificados (`mlflow/evidence/data_quality.json`, `data/bronze/SHA256SUMS`). |
| Versionar solo 16 campos no personales de SGR y el CSV saneado de MIT, excluyendo el JSON crudo del MIT | Versionar las respuestas crudas completas de ArcGIS | Protege datos personales y evita fuga de campos posteriores al evento sin perder cobertura analítica: se conservan `11810` eventos SGR y `487` eventos MIT totales (`315` asignados en la ventana de estudio; `mlflow/evidence/geocoding.json`). |
| Descargar y verificar por SHA-256 la geometría completa geoBoundaries ADM2 para `silver`, versionando solo la simplificada | Geocodificar con la geometría simplificada o versionar 49 MB en Git | Mantiene el repositorio liviano y preserva la geocodificación exacta de `224` cantones: `11669` emparejamientos SGR por nombre, `134` por nombre+punto, `5` por punto y `0` coordenadas MIT fuera de polígonos (`mlflow/evidence/geocoding.json`). |
| Leer `data/gold/panel_canton_semana_20261205.csv` con `float_precision="round_trip"` en `src/taller1/data/gold.py` | Usar el analizador flotante por defecto de `pandas.read_csv` | Necesaria para reproducir exactamente los umbrales de discretización de `HistGradientBoostingClassifier` sobre las `19360` filas de `gold` (`mlflow/evidence/data_quality.json`) y replicar sin desviaciones los resultados de `finalista-hgb-trial025` (`val_ap` `0.4597`, `cv_ap_mean` `0.3498` en `mlflow/evidence/comparison.csv`; `test_average_precision` `0.2325` en `mlflow/evidence/test_once.json`). |
| Restringir el panel a los cantones con al menos un evento SGR o MIT en `train` | Incluir los 224 cantones de la geometría o filtrar usando toda la serie | Excluye 4 cantones sin actividad observada en entrenamiento sin consultar `val` ni `test`, resultando en `220` cantones y `19360` filas con `0` duplicados cantón-semana (`mlflow/evidence/data_quality.json`). |

### Partición y fuga

| Decisión | Alternativa descartada | Justificación |
|---|---|---|
| Partición temporal estricta por el jueves de la semana ISO (`train`, `val`, `test`) | Partición aleatoria estratificada | Refleja el escenario temporal real y expone el cambio de régimen entre periodos: la prevalencia pasa de `0.0877` en `train` (`52` semanas) y `0.1323` en `val` (`18` semanas) a `0.0270` en `test` (`17` semanas; `mlflow/evidence/data_quality.json`). |
| Desplazar todas las variables de historial y lluvia con `shift(1)` y excluir `rain_t` y `rainmax_t` de `FEATURES_MAIN` | Incluir precipitación contemporánea de la semana *t* (*nowcast*) | Asegura un pronóstico genuino con datos hasta *t*-1; la imputación cubre únicamente los nulos iniciales de `train` (`1.92 %` en rezago 1 hasta `7.69 %` en `y_lag4`, frente a `0 %` en `val` y `test`; `mlflow/evidence/data_quality.json`). |
| CV temporal de 4 folds de ventana creciente sobre `train+val` con cantones elegibles al corte (`panel_cv_splits`) | Validar solo contra un corte fijo `val` o usar CV aleatoria | Evita sobreajustar a las `18` semanas de `val` (donde la prevalencia `0.1323` supera el promedio de `train` `0.0877`; `mlflow/evidence/data_quality.json`) y mide la dispersión entre periodos (`cv_ap_std` de `0.1087` en HGB y `0.1088` en RF; `mlflow/evidence/comparison.csv`). |
| Aislar `test` exclusivamente en `src/taller1/train/final.py` con guardia contra repetición sin `--force` | Evaluar todos los candidatos del barrido en `test` | Evita selección sobre las `3740` filas y `101` positivos de `test` (`mlflow/evidence/test_once.json`) y permite verificar la ausencia de fuga en `tests/test_no_test_leak.py`. |

### Pipeline

| Decisión | Alternativa descartada | Justificación |
|---|---|---|
| Encapsular imputación por mediana y `OneHotEncoder(handle_unknown="ignore")` en `sklearn.pipeline.Pipeline` + `ColumnTransformer` sin escalado para árboles | Preprocesar antes de dividir o estandarizar variables numéricas para RF y HGB | Impide fuga de estadísticas entre folds, trata categorías no vistas y resuelve los faltantes de `train` (`1.92 %` a `7.69 %` en `mlflow/evidence/data_quality.json`) sin pasos innecesarios para modelos de árboles (`29` columnas de entrada en `mlflow/export/schema.json`). |
| Comparar dos familias de árboles (`rf` y `hgb`) con el mismo presupuesto de Optuna (`30` ensayos por familia, semilla `42`) | Optimizar solo la mejor familia del barrido o añadir modelos lineales adicionales | Permite una comparación equitativa entre familias: en barrido el mejor RF fue `0.3503` y el mejor HGB `0.3398`; tras 30 ensayos cada uno, ambos convergieron a `0.3546` (RF) y `0.3498` (HGB; `mlflow/evidence/comparison.csv`). |
| Usar únicamente clases estándar de `scikit-learn` en el pipeline exportado | Incluir transformadores propios de Python dentro del estimador | Simplifica la serialización en `skops` y `joblib` y evita dependencias de rutas de módulos al cargar `afectacion-vial-canton-semana@candidate`, conservando paridad exacta en la inferencia de ejemplo (`mlflow/export/metadata.json`, `mlflow/evidence/inference_example.json`). |

### Métrica y selección

| Decisión | Alternativa descartada | Justificación |
|---|---|---|
| Adoptar AP (`average_precision`) como métrica principal y `precision@10` semanal como métrica operativa secundaria | Seleccionar por exactitud o por ROC-AUC | La prevalencia positiva es baja (`0.0877` en `train`, `0.1323` en `val`, `0.0270` en `test`; `mlflow/evidence/data_quality.json`). En `test`, climatología logra ROC-AUC `0.8387` frente a `0.8623` del modelo, mientras que AP (`0.2325` frente a `0.1390`) y `precision@10` (`0.2000` frente a `0.1294`) distinguen con claridad la calidad del ordenamiento (`mlflow/evidence/test_once.json`). |
| Exigir superar en CV-AP a ambas líneas base (persistencia y climatología) antes de admitir un candidato | Comparar modelos solo entre sí | Garantiza ganancia real sobre reglas simples: la mejor línea base (climatología) alcanza CV-AP `0.2597` (`mlflow/evidence/selection.json`), superada por los finalistas RF (`0.3546`) y HGB (`0.3498`; `mlflow/evidence/comparison.csv`). |
| Desempatar por costo (`model_size_mb` y luego `fit_time_s`) cuando la diferencia de CV-AP es menor que `1.0` × `max(std)` | Elegir siempre la mayor media puntual de CV-AP sin considerar varianza ni costo | En `mlflow/evidence/selection.json` se verifica `"empate": true`: la diferencia entre `finalista-rf-trial013` (`0.3546`) y `finalista-hgb-trial025` (`0.3498`) es `0.0048`, inferior al umbral `0.1088`. Gana HGB por menor tamaño (`0.9883 MB` frente a `15.0451 MB`) y menor tiempo de ajuste (`0.3957 s` frente a `1.9974 s`). |
| Automatizar la comparación por API con `mlflow.search_runs` (`src/taller1/train/select.py`) | Registrar métricas en tablas editadas manualmente | Produce de forma reproducible `mlflow/evidence/comparison.csv`, `mlflow/evidence/selection.json` y `mlflow/evidence/figures/cv_comparison.png` directamente desde los 10 runs comparados en MLflow. |

### Tracking y recuperación

| Decisión | Alternativa descartada | Justificación |
|---|---|---|
| Ejecutar un servidor MLflow dedicado con `--serve-artifacts` (URIs `mlflow-artifacts:/`) y versionar `mlflow/tracking/` en el repositorio | Depender del servidor remoto Pandora o guardar rutas absolutas de archivos locales | Permite auditar los runs, consultar el Model Registry y abrir la UI en local sin conexión a Pandora. El repositorio registra 10 runs comparados (`comparison.csv`), el run de prueba `41ce5e2301ed4410bac0cd374bcfa254` y el modelo `afectacion-vial-canton-semana` versión `1` con alias `candidate` (`mlflow/export/metadata.json`). |
| Definir un contrato explícito de probabilidades `[P(0), P(1)]` (`pyfunc_predict_fn="predict_proba"`) y exportar `mlflow_model/`, `model.joblib`, `schema.json`, `metadata.json` e `input_example.json` | Exportar únicamente un archivo `pickle` sin esquema ni metadatos | Habilita integración directa con un servicio FastAPI posterior sin reentrenar y permite inferir la semana futura `2026-08-31` con paridad entre `mlflow.sklearn`, `mlflow.pyfunc` y `joblib` (ejemplo: Pastaza `0.2164`, Quijos `0.2056`, Cuenca `0.1258`, Quito `0.0950`; `mlflow/evidence/inference_example.json`, `mlflow/export/schema.json`). |

## Ver el tracking (sin Pandora)

El store de MLflow generado en Pandora está incluido en `mlflow/tracking/` con identificadores uniformes de recursos (URI) portables (`mlflow-artifacts:/`). Para inspeccionarlo en local (UI en `http://127.0.0.1:5055` y auditoría por API), ejecute los comandos siguientes desde la raíz del repositorio:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/mlflow server --host 127.0.0.1 --port 5055 --workers 1 \
  --backend-store-uri "sqlite:///$PWD/mlflow/tracking/mlflow.db" \
  --serve-artifacts --artifacts-destination "$PWD/mlflow/tracking/artifacts"
PYTHONPATH=src .venv/bin/python scripts/verify_tracking.py --tracking-uri http://127.0.0.1:5055
```

(Recomendado: abrir una COPIA de `mlflow/tracking` para no modificar la versión entregada. Ejecute `verify_tracking.py` en una segunda terminal mientras el servidor escucha en el puerto `5055`.)

`scripts/verify_tracking.py` comprueba sin reentrenar que existen al menos 6 runs de modelo completos (nombre, hiperparámetros, semilla, hash de datos, métricas, tiempos, tags, artefactos de evaluación, firma y ejemplo de entrada), que el alias `afectacion-vial-canton-semana@candidate` resuelve a la versión `1` registrada en `mlflow/export/metadata.json` y que las probabilidades del modelo en el registro coinciden con el artefacto exportado (`mlflow/export/mlflow_model`) dentro de una tolerancia de `1e-12`. Con el servidor activo también se puede ejecutar o inspeccionar `src/notebooks/02_entrega.ipynb` definiendo `MLFLOW_TRACKING_URI=http://127.0.0.1:5055`.

## Reproducir desde cero

Las versiones exactas de bibliotecas fijadas para reproducir el entorno (`Python 3.12.16`, `mlflow 3.18.0`, `scikit-learn 1.7.2`, `pandas 2.3.3`, `numpy 2.4.4`, `scipy 1.18.1`, `matplotlib 3.10.8`, `joblib 1.6.0`, `skops 0.16.0`, `optuna 5.1.0`; `requirements.txt` y `mlflow/export/metadata.json`) deben estar instaladas en el entorno virtual activo antes de ejecutar los comandos. Para ejecutar las pruebas (`pytest`) se instala además `requirements-dev.txt`.

### Local

```bash
export PYTHONPATH=src
python -m taller1.data.bronze verify && python -m taller1.data.bronze fetch-geometry
python -m taller1.data.silver && python -m taller1.data.gold && python -m taller1.data.quality
mkdir -p mlflow/local/artifacts
mlflow server --host 127.0.0.1 --port 5001 --workers 1 --backend-store-uri "sqlite:///$PWD/mlflow/local/mlflow.db" \
  --serve-artifacts --artifacts-destination "$PWD/mlflow/local/artifacts" &
until curl -sf http://127.0.0.1:5001/health >/dev/null; do sleep 1; done   # espera a que el servidor responda
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
python -m taller1.train.sweep && python -m taller1.train.optimize && python -m taller1.train.select
python -m taller1.train.final && python -m taller1.serve.infer && python -m taller1.serve.export
pytest -q
```

### En Pandora (lo que se ejecutó)

El store versionado en `mlflow/tracking/`, la evidencia de `mlflow/evidence/`, los artefactos de `mlflow/export/` y los notebooks ejecutados se generaron en el contenedor `lab` del servidor Pandora (con las versiones fijadas en `requirements.txt`), usando un servidor MLflow dedicado en `127.0.0.1:5001` con `--serve-artifacts` (independiente del servicio MLflow principal del puerto `5000`), y luego se copiaron al repositorio mediante `scripts/pull_results.sh`:

```bash
scripts/sync_pandora.sh
scripts/run_pandora.sh taller1.data.bronze verify
scripts/run_pandora.sh taller1.data.bronze fetch-geometry   # no descarga si sync_pandora.sh ya copió la geometría
scripts/run_pandora.sh taller1.data.silver
scripts/run_pandora.sh taller1.data.gold
scripts/run_pandora.sh taller1.data.quality
scripts/run_pandora.sh pytest
scripts/pandora_mlflow.sh start
scripts/run_pandora.sh taller1.train.sweep
scripts/run_pandora.sh taller1.train.optimize
scripts/run_pandora.sh taller1.train.select
scripts/run_pandora.sh taller1.train.final
scripts/run_pandora.sh taller1.serve.infer
scripts/run_pandora.sh taller1.serve.export
python3 scripts/build_notebooks.py && scripts/sync_pandora.sh
scripts/run_pandora.sh nb src/notebooks/01_eda.ipynb src/notebooks/02_entrega.ipynb
scripts/pandora_mlflow.sh stop
scripts/pull_results.sh
```

## Estructura del repo

```text
usfq-mlops-taller1/
├── README.md                     # resumen, resultados, mapa a la rúbrica, decisiones y reproducción
├── pyproject.toml                # definición del paquete taller1 (src layout) y configuración de pytest
├── requirements.txt              # dependencias fijadas (versiones del contenedor lab)
├── requirements-dev.txt          # dependencias de desarrollo y pruebas
├── data/
│   ├── README.md                 # documentación medallion, fuentes, licencias y hashes SHA-256
│   ├── bronze/                   # fuentes congeladas (2026-12-05) y manifiesto SHA256SUMS (56 archivos)
│   ├── silver/                   # 4 CSV normalizados y geocodificados (hashes verificados)
│   └── gold/                     # panel_canton_semana_20261205.csv (19360 filas x 47 columnas)
├── src/
│   ├── taller1/
│   │   ├── config.py             # constantes, fuentes, hashes esperados y reglas de selección
│   │   ├── utils.py              # SHA-256, tablas markdown y semilla global
│   │   ├── data/                 # geo.py, bronze.py, silver.py, gold.py, quality.py
│   │   ├── models/               # pipelines.py, baselines.py, metrics.py, cv.py
│   │   ├── tracking/             # utilidades MLflow y audit.py
│   │   ├── train/                # common.py, sweep.py, optimize.py, select.py, final.py
│   │   └── serve/                # contract.py, infer.py, export.py
│   └── notebooks/
│       ├── 01_eda.py, 01_eda.ipynb          # análisis exploratorio de datos (EDA) del panel
│       ├── 02_entrega.py, 02_entrega.ipynb  # notebook de entrega estructurado según la rúbrica
│       └── figures/                         # figuras generadas por el EDA
├── mlflow/
│   ├── tracking/                 # base SQLite mlflow.db y artifacts/ portables (mlflow-artifacts:/)
│   ├── evidence/                 # data_quality.json, geocoding.json, comparison.{csv,md}, selection.json,
│   │                             # test_once.json, inference_example.json y figures/*.png
│   └── export/                   # model.joblib, mlflow_model/, schema.json, metadata.json,
│                                 # input_example.json, panel_features.py
├── scripts/                      # build_notebooks.py, sync_pandora.sh, pandora_mlflow.sh, run_pandora.sh,
│                                 # stop_mlflow_5001.py, pull_results.sh, verify_tracking.py, capture_ui.py
└── tests/                        # 23 pruebas unitarias e integración (integridad, fuga, CV, selección, contrato)
```

## Limitaciones y uso responsable

- **Alcance académico:** este proyecto es un ejercicio de MLOps orientado a reproducibilidad, trazabilidad, registro y exportación de modelos; no constituye una herramienta operativa de alerta temprana ni debe emplearse para decisiones reales de gestión vial (`mlflow/export/metadata.json`).
- **Evaluación en prueba no ciega:** El periodo de prueba (2026-05..2026-08) ya se evaluó una vez en la iteración 3 (tag `v-iteraciones-completas`): esta evaluación no es ciega. No se ajustó nada después de verla (`mlflow/evidence/test_once.json`).
- **Significado del objetivo y subregistro:** la etiqueta `0` indica ausencia de registro en las fuentes SGR y MIT, no ausencia de afectación física en las vías (`mlflow/evidence/data_quality.json`).
- **Cargas tardías y cambio de régimen:** los snapshots congelados reflejan el estado acumulado al `2026-12-05` y no reconstruyen qué eventos ya estaban publicados en cada fecha histórica. La prevalencia del periodo de prueba (`0.0270`) desciende respecto a entrenamiento (`0.0877`) y validación (`0.1323`; `mlflow/evidence/data_quality.json`), lo que impide interpretar estas métricas como rendimiento en operación en vivo.
- **Incertidumbre y brecha regional:** los IC 95 % en prueba del modelo (`[0.1517, 0.3227]`) y de climatología (`[0.0942, 0.2016]`) se solapan parcialmente (`mlflow/evidence/test_once.json`). Por región, el desempeño en prueba se concentra en Amazonía (`0.2771`) y Sierra (`0.2666`), mientras que en Costa es `0.0417` y en Insular no existen positivos en prueba (`NaN`; `mlflow/evidence/test_once.json`).
- **Licencias, privacidad y seguridad:** las fuentes SGR y MIT no declaran una licencia abierta explícita; únicamente se versionan campos no personales y se excluye el JSON crudo del MIT. Los artefactos serializados (`model.joblib` y `mlflow_model/model.skops`) deben cargarse únicamente desde copias confiables de este repositorio.

## Historial (iteraciones previas en el tag `v-iteraciones-completas`)

El repositorio evolucionó en tres iteraciones antes de la reorganización final en capas medallion y paquete `src/taller1/`. El estado completo de esas tres iteraciones permanece preservado en el tag de Git `v-iteraciones-completas` (inspeccionable con `git show v-iteraciones-completas:README.md` o `git checkout v-iteraciones-completas`):

- **Iteración 1 y 2:** clasificación binaria a nivel de evento individual sobre el conjunto saneado del MIT (predicción de circulación restringida frente a circulación normal), incorporando en la iteración 2 un barrido ampliado de algoritmos, ablaciones de características y búsqueda Optuna con CV temporal.
- **Iteración 3 (origen de la entrega actual):** reformulación al panel cantón × semana con fuentes SGR, MIT y Open-Meteo ERA5. Las variantes exploratorias *nowcast* (que incluían lluvia contemporánea de la semana *t*) y sin lluvia se conservan únicamente como referencia histórica en `v-iteraciones-completas`; la rama de entrega mantiene exclusivamente el esquema de pronóstico sin fuga (`FEATURES_MAIN`).
