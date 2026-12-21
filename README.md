# Taller 2 MLOps (USFQ MMIA 6024): servicio reproducible de afectación vial semanal por cantón

**Autor:** Pablo Herrera · **Curso:** Universidad San Francisco de Quito (USFQ), MMIA 6024 *Machine Learning Operations* (MLOps)

Este repositorio convierte el pipeline de pronóstico semanal de afectación vial cantonal (continuación de la iteración 3 del Taller 1) en un servicio de inferencia reproducible, versionado con **Git + DVC**, trazado con **MLflow Model Registry**, empaquetado con **manifiesto SHA-256** (`release/manifest.json`), expuesto vía **FastAPI** (`GET /health`, `POST /predict`, `POST /predict/canton`) y ejecutable en contenedor **Docker** slim (`python:3.12-slim`) sin `mlflow` ni datos crudos en runtime.

Sobre el panel histórico público SGR `2010–2023` con reanálisis ERA5 `2009–2023` (`161330` filas, `221` cantones oficiales, `61` features causales sin MIT; [`mlflow/evidence/m3_sgr_hist_report.json`](mlflow/evidence/m3_sgr_hist_report.json)), el modelo **`v2` (`finalista-blend-trial007`, alias `@candidate`)** alcanza **`CV-AP = 0.3675 ± 0.0488`** (6 folds anuales `2016–2021`), **`Test ciego 2022–2023 AP = 0.3627`** (IC 95 % `[0.3284, 0.3965]`, `ROC-AUC = 0.8520`, `O/E = 1.0812`, `ECE = 0.0055`) y **`Test externo 2025–2026 SGR-only AP = 0.4263`** (`ROC-AUC = 0.8626`, `O/E = 0.9388`, `ECE = 0.0061`) sin cruzar el hueco de `2024`.

> **Estado del registro y rollback:** `afectacion-vial-canton-semana` tiene **`v2` como `@candidate`** (`run_id` `70a4ccd3ed7b461c8128651649b5bb17`, empaquetado en [`release/`](release/) y servido por la API con `61` features y `/predict/canton` al `2026-08-31`; registrado inicialmente como `@challenger` en M3 y promovido a `@candidate` tras la revisión). La versión inicial **`v1`** (`run_id` `78aee2dab9374a2985facd0627a1451e`) permanece como **`@previous`** para rollback documentado.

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

## Modelo principal (`v2` `@candidate`): historia SGR `2010–2023`, test ciego `2022–2023` y test externo `2025–2026`

Para disponer de un test ciego multianual nunca visto y entrenar sobre múltiples épocas secas y húmedas (~10 ciclos anuales), `v2` utiliza la base histórica pública SGR `2010–2023` (`Base_Eventos_2010_2023.xlsx`, Nextcloud SGR, `66046` filas crudas → `63594` únicos tras eliminar `2452` duplicados exactos, `0` IDs repetidos; [`mlflow/evidence/m3_sgr_hist_report.json`](mlflow/evidence/m3_sgr_hist_report.json)) junto con lluvia ERA5 `2009–2023` (`45/45` lotes). El join espacial sobre los `221` cantones oficiales (excluyendo las 3 Zonas No Delimitadas de `geoBoundaries`, que pasan al fallback por código cantonal declarado) asigna `99.76 %` (`63443`) por punto en polígono, `0.24 %` (`151`) por `cod_canton_declarado` y `0 %` (`0`) perdidos.

### Resultados de CV anual (`2016–2021`), test ciego (`2022–2023`) y test externo (`2025–2026`)

| Modelo / evaluación | Periodo y datos | #Cantones / #Feat | Etiqueta | CV-AP ± std | Test AP (IC 95 %) | Test ROC-AUC | Test Brier | Test O/E | Test ECE | Test p@10 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`v2` `@candidate`** *(test ciego `2022–2023`)* | Train `2010–2019`; Val `2020–2021`; Test `2022–2023` | 221 / 61 | SGR-only (`y_vial_sgr`) | **0.3675 ± 0.0488** (6 folds anuales) | **0.3627** `[0.3284, 0.3965]` | **0.8520** | **0.0511** | **1.0812** | **0.0055** | **0.3663** |
| **`v2` `@candidate`** *(test externo `2025–2026`)* | Entrenado `2010–2021`; Test `2024-12-30..2026-08-24` | 221 / 61 | SGR-only (`y_vial_sgr`) | — | **0.4263** `[0.3724, 0.4786]` | **0.8626** | **0.0577** | **0.9388** | **0.0061** | **0.3908** |
| `v1` `@previous` *(test propio no ciego)* | Train+Val `2025-01..2026-04`; Test `2026-05..08` | 220 / 64 | SGR + MIT (`y_afectacion`) | 0.3820 ± 0.0961 (4 folds) | 0.2298 `[0.1533, 0.3154]` | 0.8659 | 0.0238 | 0.5827 | 0.0193 | 0.2059 |

> **Por qué `v1` y `v2` en su propio test no son comparables directamente:** (1) `v1` incluye eventos del MIT (ausentes antes de 2025), (2) `v1` evalúa en 17 semanas de época seca no ciegas (`prev = 0.0270`) mientras `v2` evalúa en 104 semanas ciegas de 2 años completos (`prev = 0.0664`), y (3) la definición histórica de SGR usa `(m_vias_afectadas > 0) | cat_via_orden | via_alterna_informada` (en `2010–2023` `CATEGORIA DE VIA` venía en `0` en >5 700 eventos con metros > 0; en `2025–2026` `categoriadelavia.notna()` concuerda al 100 % con la fórmula histórica).

#### Comparación honesta en la ventana común (`2026-05-04`..`2026-08-24`, SGR-only, `220` cantones, `93` positivos)

Evaluando **`v2` `@candidate`** y **`v1` `@previous` sin reentrenar** sobre exactamente las mismas `3740` filas y la misma etiqueta SGR-only (`prev = 0.0249`; [`mlflow/evidence/ext_test_once.json`](mlflow/evidence/ext_test_once.json)):

| Modelo (`2026-05-04..2026-08-24`, SGR-only) | AP (IC 95 %) | ROC-AUC | Brier | LogLoss | O/E | ECE | precision@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v2` `@candidate`** *(entrenado 2010–2021)* | **0.2359** `[0.1457, 0.3474]` | 0.8709 | 0.0232 | 0.0981 | 0.4894 | 0.0259 | **0.1941** |
| **`v1` `@previous`** *(entrenado 2025-01..2026-04)* | 0.2313 `[0.1502, 0.3231]` | **0.8754** | **0.0222** | **0.0954** | **0.5366** | **0.0215** | 0.1824 |

En esa ventana seca específica ambos modelos quedan prácticamente empatados en AP (`0.236` frente a `0.231`); **la ganancia real de `v2` está en su calibración global (`O/E = 1.08` y `0.94`, `ECE = 0.0055` y `0.0061`), la robustez multianual sobre ~10 ciclos climáticos y haber superado un test ciego real (`2022–2023`) y un cambio de fuente (`2025–2026`)**.

#### Desglose del test ciego `2022–2023` y test externo `2025–2026` de `v2` ([`mlflow/evidence/hist_test_once.json`](mlflow/evidence/hist_test_once.json), [`mlflow/evidence/ext_test_once.json`](mlflow/evidence/ext_test_once.json))

- **Selección en CV anual `2016–2021` ([`mlflow/evidence/hist_selection.json`](mlflow/evidence/hist_selection.json), [`mlflow/evidence/hist_comparison.md`](mlflow/evidence/hist_comparison.md)):** `finalista-blend-trial007` (`CV-AP = 0.3675 ± 0.0488`, `CV ROC-AUC = 0.8729`, `OOF O/E = 0.9298`, `OOF ECE = 0.0072`) superó a `baseline-climatologia` cantón × semana del año (`0.2790`) y `baseline-persistencia` (`0.1378`), desempatando por menor `model_size_mb` (`4.27 MB` vs `31.37 MB` de `finalista-rf-trial000`). Se sirve el mismo modelo entrenado en `2010–2021` (`platt_a = 0.9917`, `platt_b = -0.1130`) sin reentrenar en `2023` para evitar el salto de registro de 2023 y preservar paridad 1:1 con las métricas evaluadas.
- **Test ciego `2022–2023` por año y estación:** `2022` (`prev=0.0561`) `AP=0.3950`, `O/E=0.9725`, `ECE=0.0036`; `2023` (`prev=0.0766`) `AP=0.3398`, `O/E=1.1777`, `ECE=0.0125`; `lluviosa` (`prev=0.1097`) `AP=0.4072`, `O/E=1.1111`; `seca` (`prev=0.0370`) `AP=0.2642`, `O/E=1.0258` (`seca × sierra` `AP=0.3288`, `seca × amazonia` `AP=0.1913`, `seca × costa` `AP=0.1521`). Frente a líneas base en `2022–2023`: Climatología `AP=0.2694`, Persistencia `AP=0.1320`.
- **Test externo `2025–2026` SGR-only por año y estación (`87` semanas):** `2025` (`prev=0.0818`) `AP=0.4316`, `O/E=0.9696`; `2026` (`prev=0.0772`) `AP=0.4197`, `O/E=0.8941`; `lluviosa` `AP=0.4613`, `O/E=1.0320`; `seca` `AP=0.2470`, `O/E=0.6320`. Frente a líneas base: Climatología `AP=0.2948`, Persistencia `AP=0.2031`.
- **Limitaciones clave:** (1) **Hueco de `2024`:** no existe en ninguna fuente SGR ni MIT; el panel `2025–2026` parte con historia propia desde `2024-12-30` (`test_externo_no_cruza_hueco_2024`); (2) **Cambios de registro:** saltos en `2012` (`1575 → 3653` eventos únicos; `2394` duplicados concentrados en 2012) y `2023` (`5430 → 9064`), además del pico extremo de incendios en `2026-07..08`; (3) **Cantones posteriores a 2010:** `Quinsaloma` (2007) y `La Concordia` (2007, homologado a `2302` desde 2010) ya figuran en la serie, las 3 Zonas No Delimitadas se reasignan vía `cod_canton_declarado`, y `Sevilla Don Bosco` (2024) cae dentro de `Morona` (`1401`).

---

## Histórico: versión inicial `v1` (`@previous`, respaldo de rollback) y experimentos M2

La primera entrega (`v1`, `finalista-blend-trial027`, actualmente marcada como **`@previous`** para rollback) se entrenó sobre `2025-01..2026-04` (`19360` filas, `220` cantones, `64` features SGR+MIT). Comparación de CV generada por API (`mlflow.search_runs`) sobre `train` y `val` sin acceso a `test` ([`mlflow/evidence/comparison.csv`](mlflow/evidence/comparison.csv), [`mlflow/evidence/comparison.md`](mlflow/evidence/comparison.md)):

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

> **Nota metodológica honesta:** Las hipótesis de mejora estacional evaluadas a continuación se motivaron al observar la caída de calibración en época seca del `test` viejo (`2026-05`..`2026-08`). Para evitar fuga o sobreajuste al conjunto ya visto, **toda decisión (features, calibración, mantener `v1` frente a variantes `v2`) se tomó exclusivamente con la CV temporal de `train+val` y la regla pareada por folds**; la ventana ciega prevista (`2026-09`..`2026-12`) no llegó a estar disponible (ver abajo), por lo que la verificación independiente se hizo después con el test ciego multianual `2022–2023` de `v2`.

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
- **Decisión de la fase M2 (`v1` se mantuvo):** ninguna variante superó a `v1` bajo la regla pareada (`delta_ap_mean >= 1.0 × delta_ap_std_pareada`), por lo que en esa fase no se activó búsqueda Optuna adicional y `v1` siguió como `@candidate` ([`mlflow/evidence/m2_decision.json`](mlflow/evidence/m2_decision.json)). Después, en la fase M3, `v1` fue reemplazado por `v2` (entrenado con la serie histórica SGR `2010–2023` y validado en un test ciego real) y quedó como `@previous`.

#### Estado de la ventana septiembre–diciembre 2026 (`EVENT_ADV_HOST`)

- **Estado:** **NO DISPONIBLE (capa sin registros posteriores a `2026-09-01` + servidor SGR caído).** En la descarga verificada el `2026-12-05` (`11810` eventos), la capa `EVENT_ADV_HOST` solo contenía eventos entre `2025-01-01` y `2026-09-01` (con un único evento en septiembre de 2026), por lo que ya no existía una serie poblada de septiembre a diciembre de 2026; además, desde el `2026-12-18` el servidor `sgrportal.gestionderiesgos.gob.ec` falló por *timeout* TCP en **14 intentos consecutivos durante 3 horas** (`01:53:45` a `04:53:45` ECT; [`mlflow/evidence/blind_fetch_log.json`](mlflow/evidence/blind_fetch_log.json)), tras haber descargado MIT (`95` filas saneadas) y Open-Meteo ERA5 (`45/45` lotes hasta `2026-12-17`).
- Conforme al protocolo, **no** se sustituyó la etiqueta por solo MIT; la evaluación ciega multianual real se realizó con la base histórica SGR `2010–2023` (`v2`).

---

## Versionamiento DVC y recuperación

Los directorios `data/bronze/`, `data/silver/`, `data/gold/` y `mlflow/tracking/` están excluidos de Git mediante `data/.gitignore` y `mlflow/.gitignore`, y se versionan con **DVC** usando dos remotos configurados en [`.dvc/config`](.dvc/config):

- **`pandora` (remoto oficial por defecto):** `/home/pablouski7/Projects/usfq-mlops/state/dvc-remote-taller2` en Pandora (`ssh pandora-vpn`).
- **`local` (respaldo local en Leviatán):** `../../../dvc-remote-taller2`.

- **Descriptor y hashes del dataset:**
  - `data/gold/panel_hist_2010_2023.csv`: SHA-256 `249a32dac0a4109f3d4048e3a73c71445421aea5a836b0fb2778931fa1819de3` (`161330` filas × `82` cols, `221` cantones; `data/gold.dvc`).
  - `data/gold/panel_ext_2025_2026_sgr.csv`: SHA-256 `10333c5b031dbbb71de2f87ac42c3036cc69ccaa59290de2d4e0b397e6ce6e96` (`19448` filas × `82` cols, `221` cantones; `data/gold.dvc`).
  - `data/gold/panel_canton_semana_20261205.csv` (`v1`): SHA-256 `d44c721adb8ef57c711a46a250d1a20ca2bab1960002a4558d66cd0d855f2f23` (`19360` filas × `90` cols, `220` cantones; `data/gold.dvc`).
  - `data/silver/*.csv`: `sgr_hist_2010_2023.csv`, `cantones_hist_2010_2023.csv`, `lluvia_semanal_hist_2009_2023.csv` + tablas inmutables `v1` verificadas por `EXPECTED_SILVER_SHA256` (`tests/test_data_layers.py`; `data/silver.dvc`).
  - `data/bronze/`: 56 archivos `v1` verificados contra `data/bronze/SHA256SUMS` + `sgr_hist/Base_Eventos_2010_2023.xlsx` (`0539c7e7...`, Nextcloud SGR) + `open_meteo_hist/lote_*.json` (`45` lotes ERA5 `2009–2023`) + `geoBoundaries-ECU-ADM2.geojson` (`631ca2f0...`; `data/bronze.dvc`).

- **Procedimiento de recuperación paso a paso:**
  ```bash
  # 1. Recuperar datos y snapshot MLflow desde el remoto DVC oficial en Pandora (default = pandora)
  dvc pull
  # Alternativa en Leviatán usando el remoto local de respaldo:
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

### Servidor oficial de MLflow en Pandora y auditoría del tracking

El tracking y el Model Registry oficiales viven en el servidor MLflow de **Pandora** (`~/Projects/usfq-mlops/state/tracking`, servido por el contenedor `usfq-mlops-mlflow-1` en `127.0.0.1:15000`), al que se accede directamente desde Pandora o por túnel SSH desde Leviatán. El store local `mlflow/tracking/` se conserva además como respaldo portátil versionado en DVC (`scripts/migrate_mlflow_to_pandora.py`).

**Correspondencia de `run_id` tras la migración:** la migración a Pandora recrea los runs, por lo que el servidor asigna IDs nuevos. El manifiesto, la API y esta documentación usan el `run_id` original (el que quedó grabado en el artefacto); en el servidor de Pandora cada run y cada versión registrada llevan la etiqueta `run_id_original_local` que los enlaza:

| Versión | Alias | `run_id` original (manifiesto, API, store DVC) | `run_id` en MLflow Pandora (exp.) |
|---|---|---|---|
| `v2` | `@candidate` | `70a4ccd3ed7b461c8128651649b5bb17` | `415b6fa2038a47e6907b59d3afb06b64` (exp. `6`, `taller2-historico-2010-2023`) |
| `v1` | `@previous` | `78aee2dab9374a2985facd0627a1451e` | `738183ffeba84113a48b9a17fc9cff9e` (exp. `5`, `taller1-entrega-panel`) |

Capturas del servidor de Pandora (2026-12-20): [registro con aliases](mlflow/evidence/figures/mlflow_ui_registered_model.png), [versión 2](mlflow/evidence/figures/mlflow_ui_model_v2.png), [runs de `v2`](mlflow/evidence/figures/mlflow_ui_runs_list_v2.png) y [runs de `v1`](mlflow/evidence/figures/mlflow_ui_runs_list.png).

**Acceso del docente a los artefactos:** el servidor MLflow y el remoto DVC están en un host privado (Pandora, por VPN) y no se exponen a internet, porque las fuentes no declaran licencia y el repositorio no redistribuye datos crudos. Lo que el docente puede revisar sin credenciales está en Git: el release completo ([`release/`](release/), con modelo, manifiesto y hashes), los descriptores `.dvc` con los MD5 de cada versión de datos, las evidencias de MLflow (CSV, JSON y capturas) y el script [`scripts/fetch_public_sources.py`](scripts/fetch_public_sources.py) para regenerar los datos desde las URL oficiales y comprobar sus SHA-256. Si se requiere el store de MLflow o el remoto DVC, se comparte bajo solicitud (acceso SSH temporal o una copia en un bucket privado con lectura para la cuenta del docente). El modelo también está desplegado y accesible en el Taller 3.

```bash
# 1. Desde Leviatán: abrir túnel SSH hacia MLflow en Pandora (omitir si ya estás en Pandora)
ssh -N -L 15000:127.0.0.1:15000 pandora-vpn &
TUNNEL_PID=$!

# 2. Verificar trazabilidad y paridad (1e-12) para @candidate (v2) y @previous (v1)
export MLFLOW_TRACKING_URI=http://127.0.0.1:15000 PYTHONPATH=src
python scripts/verify_tracking.py
python scripts/verify_tracking.py --export mlflow/export --experiment taller1-entrega-panel --alias previous

# 3. Cerrar el túnel SSH al terminar
kill "$TUNNEL_PID"
```

Para regenerar el entrenamiento completo desde `train+val`, export y release en Pandora:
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

La imagen `usfq-mlops-taller2-api:latest` construida en Pandora pesa `468 MB` sin comprimir (`150.1 MB` comprimida, contexto `1.19 MB` gracias a [`.dockerignore`](.dockerignore)) y produce respuestas bit a bit idénticas entre las pruebas locales y Docker en Pandora (evidencias `v2` guardadas en [`mlflow/evidence/api/`](mlflow/evidence/api/) y [`mlflow/evidence/pandora/`](mlflow/evidence/pandora/)).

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
├── .dvc/                         # configuración DVC (remotos pandora por defecto y local)
├── app/
│   ├── __init__.py
│   ├── schemas.py                # esquemas Pydantic v2 estrictos (61 features SGR-only + canton)
│   └── main.py                   # API FastAPI (/health, /predict, /predict/canton) + SHA-256
├── docs/
│   └── MODEL_CARD.md             # ficha completa del modelo (riesgos, límites, rollback)
├── release/
│   ├── manifest.json             # manifiesto firmado por SHA-256, commit, métricas y deps
│   ├── model.joblib              # artefacto serializado del blend v2 seleccionado (329 KB)
│   ├── metadata.json             # metadatos exportados desde MLflow
│   ├── schema.json               # esquema de las 61 columnas y dominios observados
│   ├── input_example.json        # 2 filas de ejemplo de futuro (2026-08-31)
│   └── canton_features_futuro.json  # features precomputadas de 221 cantones para /predict/canton
├── data/                         # README.md + archivos *.dvc (datos versionados en DVC)
├── mlflow/
│   ├── tracking.dvc              # store MLflow versionado en DVC (respaldo de Pandora)
│   ├── evidence/                 # data_quality, hist_*, ext_*, api/, pandora/ y figures/
│   ├── export/                   # export v1 (@previous)
│   └── export_v2/                # export v2 (@candidate) + joblib + schema + tabla futuro
├── scripts/                      # fetch_public_sources.py, prepare_release.py, verify_tracking.py, migrate_mlflow_to_pandora.py, build_notebooks.py
├── src/
│   ├── taller1/                  # paquete modular (data/features.py, gold.py, models/, train/, serve/)
│   └── notebooks/                # 01_eda.*, 02_entrega.*, 03_taller2_entrega.*
└── tests/                        # pruebas automáticas (datos, fuga, selección, tracking, contrato, API)
```