# Ficha del modelo (`afectacion-vial-canton-semana`)

- **Propietario y responsable de aprobación:** Pablo Herrera (USFQ MMIA 6024 — *Machine Learning Operations*).
- **Finalidad y usos excluidos:**
  - **Finalidad:** estimar semanalmente la probabilidad calibrada $P(y_{c,t} = 1)$ de que un cantón de Ecuador registre al menos un evento vial en la Secretaría de Gestión de Riesgos (SGR) o en el Ministerio de Infraestructura y Transporte (MIT) durante la semana ISO *t*, usando únicamente información observada hasta *t*-1, con el objetivo de priorizar los cantones de mayor riesgo para vigilancia preventiva.
  - **Usos excluidos:** ejercicio académico de MLOps; no es una herramienta operativa de alerta temprana, no sustituye criterios técnicos de ingeniería ni debe usarse para despacho automático de recursos, decisiones de emergencia o cierres viales reales.

- **Versión Registry, run, commit, hash del dataset y del modelo:**
  - **Modelo registrado en MLflow:** `afectacion-vial-canton-semana`, versión `1`, alias `candidate`.
  - **Run de evaluación única (`final-test-once`):** `78aee2dab9374a2985facd0627a1451e` (`final-finalista-blend-trial027`).
  - **Run de selección en CV (`finalist`):** `4ec6a82bbd6044d4aae4e9d386ded2f1` (`finalista-blend-trial027`, familia `blend`: `VotingClassifier` suave `0.4833 HGB + 0.5167 LogReg` + calibración temporal de Platt `a=1.04936425`, `b=0.08907567`, `calib_frac=0.25`).
  - **Commit de código en el manifiesto (`release/manifest.json`):** `496bd3fc186a62e8c10f636435e1f0ec9af0cbd0`.
  - **Hashes SHA-256 verificados:**
    - `gold` (`data/gold/panel_canton_semana_20261205.csv`): `d44c721adb8ef57c711a46a250d1a20ca2bab1960002a4558d66cd0d855f2f23`
    - `silver` (`EXPECTED_SILVER_SHA256` intacto): `sgr=669cb1f6...`, `cantones=2b7d5ea4...`, `mit=35e9f9d1...`, `lluvia=fbb41537...`
    - `release/model.joblib`: `48c4e404964ac9769888d2172ef49a783d05b879a84fbbbbbc6bcafad47289bf`
    - `release/canton_features_futuro.json`: `4d42994cdb0f4072c96912e8a589a6dda1f290c13666db7e2132476b3383b7ef`

- **Datos: origen, permisos, retención, población y limitaciones:**
  - **Origen:** snapshot congelado al `2026-12-05` con cuatro fuentes: SGR (`EVENT_ADV_HOST`, `11810` eventos), MIT (Eventos Adversos de la Red Vial Estatal, `487` eventos saneados, `315` en ventana y geocodificados), Open-Meteo Historical API / ERA5 (`20384` registros semanales) y geoBoundaries ECU ADM2 (`224` cantones).
  - **Permisos y licencias:** Open-Meteo (`CC BY 4.0`) y geoBoundaries (`CC BY 3.0 IGO`) tienen licencia abierta. SGR y MIT no declaran licencia explícita en sus metadatos; el repositorio **no redistribuye datos crudos en Git** y versiona `data/` y `mlflow/tracking/` mediante DVC en un remoto privado.
  - **Privacidad y retención:** se excluyó el JSON crudo del MIT (que contiene nombres de personas, cuentas de usuario y observaciones de texto libre) mediante `FORBIDDEN_COLUMNS` (`src/taller1/config.py`). Solo se conservan columnas técnicas y agregados semanales por cantón (`release/canton_features_futuro.json` contiene únicamente features agregadas cantonales de `2026-08-31`).
  - **Población:** `220` cantones activos en `train` × `88` semanas ISO (`19360` filas totales: `train=11440`, `val=3960`, `test=3740`, `futuro=220`).
  - **Limitaciones:** (1) `y=0` indica ausencia de registro en SGR/MIT, no ausencia física de afectación vial (subregistro); (2) los snapshots retrospectivos no modelan retrasos de publicación (*as-of*); (3) la fuente del MIT es mutable en su origen; (4) los datos ERA5 tienen rezago de ~5 días en operación real; (5) en `2026-07..08` hubo un pico extremo de incendios forestales (`99.4 %` de los eventos SGR) con caída casi total de eventos viales SGR registrados.

- **Métricas de validación CV (`train+val`, 4 folds temporales) y test reservado:**
  El candidato se seleccionó **exclusivamente** por CV temporal de 4 folds sobre `train+val` usando el criterio de diferencia pareada por fold (`delta_ap_mean=0.0116 > umbral_empate=0.0051`, sin empate):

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
  - Ninguna variante superó a `v1` bajo el criterio pareado (`07_iii_lr_estacion_x_region` obtuvo `delta=+0.0011 ± 0.0012`, por debajo de `1.0 × std_diff`), y se verificó que `0/3159` eventos viales SGR en `silver` son incendios forestales. Por tanto, `v1` permanece congelado como `@candidate`.
  - El intento de evaluación en ventana ciega (`2026-09`..`2026-12`) quedó **BLOQUEADO** tras 14 reintentos fallidos por *timeout* TCP contra `sgrportal.gestionderiesgos.gob.ec` durante 3 h (`2026-12-18 01:53–04:53 ECT`), habiéndose descargado MIT (`95` filas saneadas) y Open-Meteo (`45` lotes hasta `2026-12-17`). No se sustituyó la etiqueta por solo MIT; cuando SGR responda, la evaluación única se ejecuta mediante `scripts/fetch_blind_window.py` y `scripts/eval_blind_window.py` (con `blind_test.lock`).

- **Riesgos de sesgo, privacidad y errores de decisión:**
  - **Sesgo de registro y geocodificación:** 396 registros SGR presentan discrepancia entre nombre reportado y polígono, y 2 registros (`OLMEDO`) quedan sin emparejar; 13 eventos MIT carecen de coordenadas. Los cantones rurales con menor reporte en SGR/MIT pueden aparecer artificialmente con riesgo bajo.
  - **Brecha regional y estacionalidad:** la Costa presenta baja densidad de eventos en mayo–agosto (`0.75 %`), y los incendios forestales en época seca distorsionaban el conteo bruto no vial; las features `F1` (`morf_nov_sum4`, `inc_sum4`) y `F3` (estacionalidad regional de 1 armónico) mitigan parcialmente este sesgo, pero el `O/E = 0.5827` en `test` muestra sobreestimación residual tras entrenar incluyendo un bloque húmedo (`val`).
  - **Privacidad:** el servicio de inferencia solo acepta features numéricas agregadas y categorías de provincia/región o el identificador cantonal sobre la tabla precomputada `canton_features_futuro.json`; nunca ingesta el crudo MIT.
  - **Errores de decisión:** los falsos negativos pueden omitir vigilancia en cantones con eventos no reportados a tiempo; los falsos positivos desperdician inspección preventiva. Por ello la salida debe usarse como ranking indicativo (`p@10`) y no como umbral binario automático.

- **Contrato de entrada y salida (`app/main.py`, `app/schemas.py`):**
  - `GET /health`: devuelve `status`, `registered_model`, `model_version`, `model_sha256` y `n_features` (`64`).
  - `POST /predict`: valida estrictamente las `64` columnas (`PanelFeaturesInput`, `extra="forbid"`, `allow_inf_nan=False`, cotas físicas en tasas `[0, 1]`, trigonométricas `[-1, 1]`, coordenadas de Ecuador y conteos `>= 0`) y devuelve `afectacion_predicha`, `probability` (calibrada con Platt), `probability_raw`, `calibrated`, `model_version` y `run_id`.
  - `POST /predict/canton`: recibe exactamente uno de `canton` o `canton_id`, consulta `release/canton_features_futuro.json` (verificado por SHA-256 al arrancar; HTTP `404` si no existe) y devuelve la predicción más metadatos del cantón y semana (`2026-08-31`).

- **Dependencias y entorno:**
  - **Servicio (`requirements-serve.txt`, imagen `python:3.12-slim`):** `fastapi==0.168.3`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `scikit-learn==1.7.2`, `numpy==2.4.4`, `pandas==2.3.3`, `scipy==1.18.1`, `joblib==1.6.0` (sin `mlflow`, `pytest`, `optuna` ni `taller1` en el contenedor).
  - **Entrenamiento (`requirements.txt` / `requirements-dev.txt`):** Python `3.12.14`, `mlflow==3.18.0`, `optuna==5.1.0`, `dvc==3.67.1`, `dvc-gs==3.1.0`, `pytest==9.2.0`.

- **Criterios de aceptación, rollback y revisión:**
  - **Aceptación técnica:** `verify_tracking.py` en verde (`tol 1e-12`), `prepare_release.py --verify-only` en verde, `pytest -q` 100 % en verde y coincidencia exacta de probabilidades entre `uvicorn` local y el contenedor `usfq-mlops-taller2-api:latest`.
  - **Rollback:** revertir al commit previo en Git (`git checkout <sha>`), recuperar artefactos de datos/tracking (`dvc checkout`) y reasignar el alias `@candidate` en MLflow o reconstruir el release desde la versión anterior del Model Registry.
  - **Revisión:** reentrenamiento y recalibración periódica cuando se incorporen datos reales posteriores a `2026-08-31` para obtener una evaluación verdaderamente ciega.

- **Estado:** **candidato** (`alias: candidate`). Se justifica mantenerlo como candidato y no promoverlo a producción sin evaluación ciega adicional debido a: (1) carácter no ciego del periodo `test` (`2026-05..2026-08`), (2) `O/E = 0.5827` en época seca extrema pese a la mejora frente a `HGB` base, y (3) alcance exclusivamente académico del proyecto.

No afirmar cumplimiento legal solo por tener esta ficha. Revisar requisitos institucionales y aplicables al caso.
