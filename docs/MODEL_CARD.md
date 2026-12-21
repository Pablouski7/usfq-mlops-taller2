# Ficha del modelo (`afectacion-vial-canton-semana`)

- **Propietario y responsable de aprobación:** Pablo Herrera (USFQ MMIA 6024 — *Machine Learning Operations*).
- **Finalidad y usos excluidos:**
  - **Finalidad:** estimar semanalmente la probabilidad calibrada $P(y_{c,t} = 1)$ de que un cantón de Ecuador registre al menos un evento con afectación vial en la Secretaría de Gestión de Riesgos (SGR) durante la semana ISO *t* (etiqueta `y_vial_sgr` en `v2`; `v1` usaba además eventos del Ministerio de Infraestructura y Transporte, MIT), usando únicamente información observada hasta *t*-1, con el objetivo de priorizar los cantones de mayor riesgo para vigilancia preventiva.
  - **Usos excluidos:** ejercicio académico de MLOps; no es una herramienta operativa de alerta temprana, no sustituye criterios técnicos de ingeniería ni debe usarse para despacho automático de recursos, decisiones de emergencia o cierres viales reales.

- **Versión Registry, run, commit, hash del dataset y del modelo:**
  - **Modelo registrado en MLflow (`afectacion-vial-canton-semana`):**
    - **`v2` `@candidate`** (modelo activo empaquetado en `release/`; registrado inicialmente como `@challenger` en M3 y promovido a `@candidate`): `run_id` `70a4ccd3ed7b461c8128651649b5bb17` (`final-hist-finalista-blend-trial007`, tags `data=sgr_hist_2010_2023`, `label=y_vial_sgr`; en el servidor MLflow de Pandora, tras la migración, corresponde al run `415b6fa2038a47e6907b59d3afb06b64` con la etiqueta `run_id_original_local`).
    - **`v1` `@previous`** (respaldo documentado de rollback): `run_id` `78aee2dab9374a2985facd0627a1451e` (`finalista-blend-trial027`, `64` features SGR+MIT sobre `2025-01..2026-04`).
  - **Run de selección en CV anual (`finalist` `v2`):** `1a15991cf427456b83be1f2e61181c24` (`finalista-blend-trial007`, familia `blend`: `VotingClassifier` suave `0.4739 HGB + 0.5261 LogReg` + calibración temporal de Platt `a=0.99171672`, `b=-0.11300299`, `calib_frac=0.25`, ajustado en `train+val` `2010–2021`).
  - **Commit de código en el manifiesto (`release/manifest.json` para `v2`):** `f59b1ce8dac3283bd493fa7a84731a33da9eac9d` (export y release); el entrenamiento y la evaluación ciega de `v2` corresponden al commit `58ef131c2e4398ff29f994f0957f846896997aeb`.
  - **Hashes SHA-256 verificados (`v2`):**
    - `gold` histórico (`data/gold/panel_hist_2010_2023.csv`): `249a32dac0a4109f3d4048e3a73c71445421aea5a836b0fb2778931fa1819de3`
    - `gold` externo (`data/gold/panel_ext_2025_2026_sgr.csv`): `10333c5b031dbbb71de2f87ac42c3036cc69ccaa59290de2d4e0b397e6ce6e96`
    - `silver` histórico: `sgr=f78eba6d...`, `cantones=dc24ff68...`, `lluvia=74b95ec8...` (`EXPECTED_SILVER_SHA256` de `v1` también intacto)
    - `release/model.joblib` (`v2`): `3dbd8a9a1ffa63d4eedf5b4f173c8ef77971e0581e6220c29a69307e8369192d`
    - `release/canton_features_futuro.json` (`v2`, `2026-08-31`, `221` cantones): `c543d8731663cace8f6da974144e7a7961d6bc0fb47574e5b8e6a656002ff744`

- **Datos: origen, permisos, retención, población y limitaciones:**
  - **Origen:**
    - **`v1` (`2025–2026`):** snapshot `2026-12-05` con SGR (`EVENT_ADV_HOST`, `11810` eventos `2025-01-01..2026-09-01`), MIT (`487` saneados, `315` geocodificados), Open-Meteo ERA5 y geoBoundaries ADM2.
    - **`v2` (`2010–2023`, Fase M3):** Excel público SGR Nextcloud (`Base_Eventos_2010_2023.xlsx`, `66046` filas crudas → `63594` únicas tras eliminar `2452` duplicados exactos, `0` IDs repetidos, `99.76 %` por join espacial + `0.24 %` por `cod_canton_declarado`, `0 %` perdido) y Open-Meteo ERA5 `2009–2023` (`45/45` lotes).
  - **Permisos y licencias:** Open-Meteo (`CC BY 4.0`) y geoBoundaries (`CC BY 3.0 IGO`) tienen licencia abierta. Ni el servicio `EVENT_ADV_HOST` de la SGR, ni el archivo Nextcloud `Base_Eventos_2010_2023.xlsx` de la SGR, ni la capa del MIT declaran licencia explícita en sus metadatos (uso público bajo LOTAIP 2023, que no constituye una licencia); el repositorio **no redistribuye datos crudos en Git** y versiona `data/` y `mlflow/tracking/` mediante DVC.
  - **Privacidad y retención:** se excluyó el JSON crudo del MIT (`FORBIDDEN_COLUMNS`) y en la base histórica SGR se eliminan la descripción de texto libre y campos locales antes de generar `silver`; `release/canton_features_futuro.json` contiene únicamente features agregadas cantonales de `2026-08-31`.
  - **Población:** en `v2`, `221` cantones oficiales × `730` semanas ISO (`161330` filas: `train 2010–2019 = 115141`, `val 2020–2021 = 23205`, `test ciego 2022–2023 = 22984`) más panel externo `2025–2026` (`19448` filas: `87` semanas de test externo + `221` filas `futuro` al `2026-08-31`).
  - **Limitaciones:** (1) `y=0` indica ausencia de registro en SGR/MIT, no ausencia física de afectación vial; (2) **hueco de `2024`**: ninguna fuente cubre 2024, por lo que `2025–2026` parte con historia propia desde `2024-12-30` sin cruzar 2024; (3) **cambios de registro**: saltos de cobertura en `2012` (`1575 → 3653` únicos) y `2023` (`5430 → 9064`), además de incendios forestales en `2026-07..08`; (4) **diferencia de definición**: en `2010–2023` `y_vial_sgr` usa `(m_vias_afectadas > 0) | cat_via_orden | via_alterna_informada` (porque `CATEGORIA DE VIA` venía en `0` en >5 700 registros con metros > 0) y no incluye MIT (inexistente antes de 2025), mientras en `2025–2026` `categoriadelavia.notna()` concuerda al 100 % con esa fórmula; (5) **cantones posteriores a 2010**: `La Concordia` está homologado a `2302` desde 2010, las 3 Zonas No Delimitadas pasan por `cod_canton_declarado`, y `Sevilla Don Bosco` (creado en 2024) cae dentro de `Morona`.

- **Histórico `v1` (`@previous`): métricas de validación CV (`train+val`, 4 folds temporales) y test reservado.** Esta sección documenta la primera versión, hoy reemplazada por `v2` (ver *Evaluación Fase M3* más abajo).
  `v1` se seleccionó **exclusivamente** por CV temporal de 4 folds sobre `train+val` usando el criterio de diferencia pareada por fold (`delta_ap_mean=0.0116 > umbral_empate=0.0051`, sin empate):

  | Modelo (CV temporal 4 folds) | #Feat | CV-AP ± std | CV ROC-AUC | CV LogLoss | CV Brier | OOF O/E | OOF slope | OOF ECE |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `baseline-climatologia` | — | 0.2597 ± 0.1317 | — | — | — | — | — | — |
  | `baseline-persistencia` | — | 0.1705 ± 0.0810 | — | — | — | — | — | — |
  | `hgb-base-trial025` (referencia base) | 29 | 0.3498 ± 0.1087 | 0.8291 | 0.2177 | 0.0606 | 0.7698 | 0.9835 | 0.0246 |
  | `finalista-rf-trial013` | 29 | 0.3546 ± 0.1088 | 0.8288 | 0.2152 | 0.0598 | 0.8431 | 0.9800 | 0.0177 |
  | `finalista-logreg-trial000` | 28 | 0.3611 ± 0.1050 | 0.8368 | 0.2150 | 0.0605 | 0.7616 | 0.8827 | 0.0255 |
  | `finalista-hgb-trial020` | 59 | 0.3704 ± 0.0952 | 0.8353 | 0.2120 | 0.0591 | 0.8613 | 0.9715 | 0.0152 |
  | **`finalista-blend-trial027` (seleccionado)** | **64** | **0.3820 ± 0.0961** | **0.8440** | **0.2093** | **0.0589** | **0.8235** | **0.9145** | **0.0185** |

  **Evaluación única en `test` (`2026-05-04`..`2026-08-24`, `3740` filas, `101` positivos, `17` semanas):**
  > **ADVERTENCIA DOBLE SOBRE `test`:**
  > 1. **Prueba no ciega:** el periodo `2026-05..2026-08` ya fue evaluado en el Taller 1 iteración 3 (`v-iteraciones-completas`); aunque no se ajustaron hiperparámetros ni features mirando `test`, esta evaluación no es ciega.
  > 2. **Caída mecánica de prevalencia `4.90×`:** la prevalencia cae de `0.1323` en `val` (pico húmedo) a `0.0270` en `test` (época seca e incendios). Como *Average Precision* depende directamente de la tasa base, el AP bruto desciende aunque la capacidad de ordenamiento (**ROC-AUC = `0.8659`**, superior a `0.8440` en CV y `0.8255` en `val`) se mantiene alta.

  | Modelo / línea base (`test`) | Test AP | Test AP IC 95 % | Test ROC-AUC | Test LogLoss | Test Brier | Test O/E | Test slope | Test ECE | Test p@10 |
  |---|---:|---|---:|---:|---:|---:|---:|---:|---:|
  | **`finalista-blend-trial027` (calibrado)** | **0.2298** | **[0.1533, 0.3154]** | **0.8659** | **0.1009** | **0.0238** | **0.5827** | **1.1766** | **0.0193** | **0.2059** |
  | Climatología | 0.1390 | [0.0942, 0.2016] | 0.8387 | 0.1257 | 0.0324 | 0.3946 | 0.7416 | 0.0418 | 0.1294 |
  | Persistencia | 0.0635 | [0.0321, 0.1028] | 0.5964 | 0.9420 | 0.0455 | 0.8938 | -41.4547 | 0.0032 | 0.1235 |

  AP por región en `test`: Amazonía `0.2739`, Sierra `0.2462`, Costa `0.0416` (solo 11 positivos en época seca), Insular `NaN` (0 positivos en `test`).

  **Desglose por estación (`lluviosa` si mes ISO ∈ `{1..5}`, `seca` en caso contrario) en `v1` (`mlflow/evidence/season_breakdown.json`):**
  - En CV OOF (`train+val`): `lluviosa` (`n=5600`, `prev=0.1312`) obtiene `AP=0.4681`, `ROC-AUC=0.8117`, `O/E=0.8657`, `ECE=0.0265`; `seca` (`n=6454`, `prev=0.0344`) obtiene `AP=0.2461`, `ROC-AUC=0.8397`, `O/E=0.7092`, `ECE=0.0153`.
  - En `test` viejo: `lluviosa` (`n=880`, mayo 2026) obtiene `AP=0.3075`, `O/E=0.4387`, `ECE=0.0466`; `seca` (`n=2860`, jun–ago 2026) obtiene `AP=0.2133`, `O/E=0.6874`, `ECE=0.0114`.

  **Experimentos estacionales M2 y estado del test ciego (`mlflow/evidence/m2_experiments.csv`, `mlflow/evidence/m2_decision.json`, `mlflow/evidence/blind_fetch_log.json`):**
  - *Nota metodológica honesta:* las variantes estacionales (Platt por estación, exclusión de incendios en `nov_*`, interacciones estación/lluvia × región en `LogReg` y pesos estacionales) se motivaron al observar la descalibración en época seca del `test` viejo, pero se evaluaron **exclusivamente** en CV temporal de `train+val` con la regla pareada.
  - Ninguna variante superó a `v1` bajo el criterio pareado (`07_iii_lr_estacion_x_region` obtuvo `delta=+0.0011 ± 0.0012`, por debajo de `1.0 × std_diff`), y se verificó que `0/3159` eventos viales SGR en `silver` son incendios forestales. Por tanto, en la fase M2 `v1` se mantuvo como `@candidate`; en la fase M3 fue reemplazado por `v2` y pasó a `@previous`.
  - El intento de evaluación en ventana ciega septiembre–diciembre 2026 quedó **NO DISPONIBLE**: por un lado, la descarga de `EVENT_ADV_HOST` del `2026-12-05` ya mostraba que la capa solo contenía eventos entre `2025-01-01` y `2026-09-01` (con un único evento en septiembre); por otro, desde el `2026-12-18` `sgrportal.gestionderiesgos.gob.ec` falló por *timeout* TCP en 14 reintentos durante 3 h (`01:53–04:53 ECT`). No se sustituyó la etiqueta por solo MIT.

- **Evaluación Fase M3 (`v2` `@candidate`, SGR `2010–2023` + test externo `2025–2026` SGR-only):**
  - **CV temporal anual (`2016..2021`, 6 folds sobre `2010–2021`):** `finalista-blend-trial007` obtuvo `CV-AP = 0.3675 ± 0.0488`, `CV ROC-AUC = 0.8729`, `CV LogLoss = 0.1729`, `CV Brier = 0.0486`, `OOF O/E = 0.9298`, `OOF slope = 0.9548`, `OOF ECE = 0.0072` (frente a `climatologia` `0.2790` y `persistencia` `0.1378`; desempate por menor `model_size_mb` frente a `finalista-rf-trial000` `4.27 MB` vs `31.37 MB`).
  - **Test ciego real (`2022–2023`, `hist_test.lock`, `22984` filas, `1525` positivos, `prev=0.0664`):** `AP = 0.3627` (IC 95 % `[0.3284, 0.3965]`), `ROC-AUC = 0.8520`, `Brier = 0.0511`, `LogLoss = 0.1846`, `O/E = 1.0812`, `slope = 0.9682`, `ECE = 0.0055`, `precision@10 = 0.3663` (frente a Climatología `AP = 0.2694`, Persistencia `AP = 0.1320`). Desglose por año: `2022` `AP=0.3950`, `O/E=0.9725`; `2023` `AP=0.3398`, `O/E=1.1777`. Desglose por estación: `lluviosa` `AP=0.4072`, `O/E=1.1111`; `seca` `AP=0.2642`, `O/E=1.0258`.
  - **Test externo (`2025–2026` SGR-only, `ext_test.lock`, `19227` filas, `1537` positivos, `prev=0.0799`):** `AP = 0.4263` (IC 95 % `[0.3724, 0.4786]`), `ROC-AUC = 0.8626`, `Brier = 0.0577`, `LogLoss = 0.2026`, `O/E = 0.9388`, `slope = 1.0135`, `ECE = 0.0061`, `precision@10 = 0.3908` (`2025`: `AP=0.4316`, `O/E=0.9696`; `2026`: `AP=0.4197`, `O/E=0.8941`).
  - **Comparación directa `v2` vs `v1` (mismo periodo `2026-05-04..2026-08-24` y misma etiqueta SGR-only, sin reentrenar `v1`, `3740` filas, `93` positivos):** `v2 @candidate` logra `AP = 0.2359` (`p@10 = 0.1941`, `AUC = 0.8709`) frente a `v1 @previous` `AP = 0.2313` (`p@10 = 0.1824`, `AUC = 0.8754`). *Nota:* en esa ventana seca concreta ambos modelos empatan prácticamente en AP (`0.236` vs `0.231`); la ventaja real de `v2` radica en la calibración global (`O/E = 1.08` y `0.94`), la robustez multianual y el test ciego real (`2022–2023`, `AP = 0.3627`).

- **Riesgos de sesgo, privacidad y errores de decisión:**
  - **Sesgo de registro y geocodificación:** 396 registros SGR presentan discrepancia entre nombre reportado y polígono, y 2 registros (`OLMEDO`) quedan sin emparejar; 13 eventos MIT carecen de coordenadas. Los cantones rurales con menor reporte en SGR/MIT pueden aparecer artificialmente con riesgo bajo.
  - **Brecha regional y estacionalidad:** la Costa presenta baja densidad de eventos en mayo–agosto (`0.75 %`), y los incendios forestales en época seca distorsionaban el conteo bruto no vial; las features `F1` (`morf_nov_sum4`, `inc_sum4`) y `F3` (estacionalidad regional de 1 armónico) mitigan parcialmente este sesgo, En `v1` el `O/E = 0.5827` en `test` mostraba sobreestimación tras entrenar con un bloque húmedo (`val`). En `v2` la calibración global es buena (`O/E = 1.0812` en el test ciego y `0.9388` en el externo), pero en época seca del test externo persiste sobreestimación (`O/E = 0.6320`), así que en esos meses las probabilidades deben leerse como ranking.
  - **Privacidad:** el servicio de inferencia solo acepta features numéricas agregadas y categorías de provincia/región o el identificador cantonal sobre la tabla precomputada `canton_features_futuro.json`; nunca ingesta el crudo MIT.
  - **Errores de decisión:** los falsos negativos pueden omitir vigilancia en cantones con eventos no reportados a tiempo; los falsos positivos desperdician inspección preventiva. Por ello la salida debe usarse como ranking indicativo (`p@10`) y no como umbral binario automático.

- **Contrato de entrada y salida (`app/main.py`, `app/schemas.py`):**
  - `GET /health`: devuelve `status`, `registered_model`, `model_version` (`"2"`), `model_sha256` y `n_features` (`61`).
  - `POST /predict`: valida estrictamente las `61` columnas SGR-only (`PanelFeaturesInput`, `extra="forbid"`, `allow_inf_nan=False`, cotas físicas en tasas `[0, 1]`, trigonométricas `[-1, 1]`, coordenadas de Ecuador y conteos `>= 0`) y devuelve `afectacion_predicha`, `probability` (calibrada con Platt), `probability_raw`, `calibrated`, `model_version` y `run_id`.
  - `POST /predict/canton`: recibe exactamente uno de `canton` o `canton_id`, consulta `release/canton_features_futuro.json` (`221` cantones, verificado por SHA-256 al arrancar; HTTP `404` si no existe) y devuelve la predicción más metadatos del cantón y semana (`2026-08-31`).

- **Dependencias y entorno:**
  - **Servicio (`requirements-serve.txt`, imagen `python:3.12-slim`):** `fastapi==0.168.3`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `scikit-learn==1.7.2`, `numpy==2.4.4`, `pandas==2.3.3`, `scipy==1.18.1`, `joblib==1.6.0` (sin `mlflow`, `pytest`, `optuna` ni `taller1` en el contenedor).
  - **Entrenamiento (`requirements.txt` / `requirements-dev.txt`):** Python `3.12.14`, `mlflow==3.18.0`, `optuna==5.1.0`, `dvc==3.67.1`, `dvc-gs==3.1.0`, `pytest==9.2.0`.

- **Criterios de aceptación, rollback y revisión:**
  - **Aceptación técnica:** `verify_tracking.py` en verde (`tol 1e-12`), `prepare_release.py --verify-only` en verde, `pytest -q` 100 % en verde y coincidencia exacta de probabilidades entre `uvicorn` local y el contenedor `usfq-mlops-taller2-api:latest`.
  - **Rollback:** revertir al commit previo en Git (`git checkout <sha>`), recuperar artefactos de datos/tracking (`dvc checkout`) y reasignar el alias `@candidate` en MLflow o reconstruir el release desde la versión anterior del Model Registry.
  - **Revisión:** reentrenamiento y recalibración periódica cuando se incorporen datos reales posteriores a `2026-08-31` para obtener una evaluación verdaderamente ciega.

- **Estado:** **`v2` promovido a `candidate`** (`alias: candidate`) tras superar la evaluación ciega multianual (`2022–2023`, `AP = 0.3627`, `O/E = 1.0812`, `ECE = 0.0055`) y el test externo `2025–2026` (`AP = 0.4263`, `O/E = 0.9388`). **`v1` permanece como `previous`** (`alias: previous`) como respaldo de rollback documentado. Alcance exclusivamente académico del proyecto.

No afirmar cumplimiento legal solo por tener esta ficha. Revisar requisitos institucionales y aplicables al caso.