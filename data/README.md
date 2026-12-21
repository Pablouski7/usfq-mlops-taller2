# Datos del proyecto (arquitectura medallion)

Este directorio organiza los datos del panel cantón-semana de afectación vial en Ecuador en tres capas (*bronze*, *silver* y *gold*), congeladas a la fecha de captura `2026-12-05`. Las carpetas `data/bronze/`, `data/silver/` y `data/gold/` **no se versionan en Git**: se gestionan con **DVC** (`data/bronze.dvc`, `data/silver.dvc`, `data/gold.dvc`) contra el remoto privado configurado en `.dvc/config` (`../../../dvc-remote-taller2`, migrable a `gs://<BUCKET>/dvc-store`). Todas las cifras de calidad, geocodificación y resúmenes criptográficos (*Secure Hash Algorithm 256-bit*, SHA-256) proceden de `mlflow/evidence/data_quality.json`, `mlflow/evidence/geocoding.json`, `src/taller1/config.py` y `data/bronze/SHA256SUMS`.

### Recuperación reproducible con DVC y script de fuentes públicas

```bash
# Recuperar datos y store MLflow desde el remoto DVC
dvc pull

# Verificar fuentes públicas abiertas (geoBoundaries y Open-Meteo ERA5) y SHA256SUMS de bronze
PYTHONPATH=src python scripts/fetch_public_sources.py
```

Para descargar adicionalmente la geometría completa `geoBoundaries-ECU-ADM2.geojson` (si faltase en local) desde su URL oficial y validar su SHA-256: `PYTHONPATH=src python scripts/fetch_public_sources.py --fetch-geometry`. Las fuentes SGR y MIT carecen de licencia explícita declarada y el JSON crudo del MIT contiene datos personales, por lo que no se redistribuyen en Git.

## 1. Capa bronze (`data/bronze/`)

La capa `bronze` conserva copias congeladas de las cuatro fuentes externas: Secretaría de Gestión de Riesgos (SGR), Ministerio de Infraestructura y Transporte (MIT), Open-Meteo y geoBoundaries. El manifiesto `data/bronze/SHA256SUMS` registra exactamente 56 archivos versionados (1 de MIT, 8 de SGR, 45 lotes de precipitación y 2 de geometría).

| Archivo(s) en `data/bronze/` | Fuente y enlace | Licencia | Contenido | Privacidad y versionado |
|---|---|---|---|---|
| `sgr/p0.json` … `p10000.json` (6 páginas) y `sgr/*_metadata_20261205.json` (2 archivos) | SGR, servicio `EVENT_ADV_HOST`: [FeatureServer/0](https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/Hosted/EVENT_ADV_HOST/FeatureServer/0) | No declarada; uso conforme a la Ley Orgánica de Transparencia y Acceso a la Información Pública (LOTAIP 2023, arts. 4 y 7) según interpretación del autor (no constituye una licencia) | 11810 registros de eventos adversos entre `2025-01-01` y `2026-09-01` (`data_quality.json`) y metadatos del servicio y la capa en formato *JavaScript Object Notation* (JSON) | Versionado con únicamente 16 campos no personales (sin nombres ni usuarios); ver lista `KEEP` en `src/taller1/data/silver.py` |
| `mit/mit_eventos_adversos_20261205.csv` | MIT, Eventos Adversos de la Red Vial Estatal: [FeatureServer/0](https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0) | No declarada (`licenseInfo` vacío); uso conforme a la LOTAIP 2023 | 487 registros saneados en formato de valores separados por comas (CSV) tras eliminar duplicados exactos y normalizar fechas a zona horaria `America/Guayaquil` (`geocoding.json`) | Solo se versiona el CSV saneado. El JSON crudo contiene datos personales y campos posteriores al evento y no forma parte del repositorio |
| `open_meteo/lote_0000.json` … `lote_0220.json` (45 lotes) | Interfaz de programación de aplicaciones (API) histórica de Open-Meteo, reanálisis atmosférico ERA5 (*Copernicus Climate Change Service*, C3S): [archive](https://archive-api.open-meteo.com/v1/archive) | CC BY 4.0 | Precipitación diaria (`precipitation_sum`) en el centroide de cada uno de los 224 cantones entre `2024-12-02` y `2026-08-30`, agrupada en lotes de 5 cantones | Versionado completo; no contiene datos personales |
| `geoboundaries/geoBoundaries-ECU-ADM2_simplified.geojson` y `geoboundaries/api_metadata.json` | geoBoundaries Ecuador divisiones administrativas de segundo nivel (ADM2), con fuente del Instituto Nacional de Estadística y Censos (INEC) y la Oficina de Coordinación de Asuntos Humanitarios para América Latina y el Caribe (OCHA ROLAC) | CC BY 3.0 IGO | Geometría simplificada de 224 cantones (3,0 MB) y metadatos de la versión 2019 (`ECU-ADM2-8360857`) | Versionado completo; se emplea para mapas del análisis exploratorio |
| `geoboundaries/geoBoundaries-ECU-ADM2.geojson` (no versionado) | geoBoundaries Ecuador ADM2 (geometría completa): [descarga estática](https://www.geoboundaries.org/data/snapshots/1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/gbOpen/ECU/ADM2/geoBoundaries-ECU-ADM2.geojson) | CC BY 3.0 IGO | Geometría completa de 224 cantones (~49 MB), necesaria para la geocodificación exacta de punto en polígono en `silver` | Excluido de Git en `.gitignore` por tamaño; se descarga y verifica por SHA-256 mediante `python -m taller1.data.bronze fetch-geometry` |

### Saneado y privacidad en la ingesta del MIT

El módulo `src/taller1/data/bronze.py` (`sanitize-mit`) transforma el JSON crudo del MIT en `data/bronze/mit/mit_eventos_adversos_20261205.csv`, conservando únicamente 10 columnas técnicas (`objectid`, `fecha_evento`, `zonal`, `provincia`, `tipo_de_evento`, `distancia_afectacion_m`, `lon`, `lat`, `tramo` y el indicador binario `restringida`). La lista `FORBIDDEN_COLUMNS` en `src/taller1/config.py` impide que permanezcan nombres de personas, cuentas de usuario, identificadores globales, textos libres con observaciones o campos de respuesta posterior al evento. La prueba `tests/test_bronze.py` verifica tanto la integridad de los 56 archivos de `SHA256SUMS` como la ausencia de columnas prohibidas en el saneado.

## 2. Capa silver (`data/silver/`)

La capa `silver` normaliza, geocodifica a cantón y agrega la precipitación por semana de la Organización Internacional de Normalización (ISO). Reconstruye exactamente (byte a byte) las cuatro tablas de la referencia histórica `v-iteraciones-completas` (`EXPECTED_SILVER_SHA256` en `src/taller1/config.py` y `tests/test_data_layers.py`).

### Comandos de verificación y construcción

```bash
export PYTHONPATH=src
python -m taller1.data.bronze verify
python -m taller1.data.bronze fetch-geometry
python -m taller1.data.silver
```

Si ya se dispone de una copia local de `geoBoundaries-ECU-ADM2.geojson`, se puede evitar la descarga externa pasando `--from-dir <directorio>` a `fetch-geometry`.

### Tablas generadas (`mlflow/evidence/data_quality.json` y `mlflow/evidence/geocoding.json`)

| Archivo en `data/silver/` | Filas | Columnas | Rango de fechas | Faltantes por columna | Duplicados exactos (sin identificador) | Identificadores repetidos |
|---|---:|---:|---|---|---:|---:|
| `sgr_eventos_viales_20261205.csv` | 11810 | 17 | `2025-01-01` a `2026-09-01` | `categoriadelavia`: 8651; `viaalterna`: 11810; `estadoactualdelaviaodelinf`: 3846 | 46 | 0 |
| `mit_canton_20261205.csv` | 328 | 4 | `2025-01-03` a `2026-08-29` | 0 | 81 | 0 |
| `cantones_ecu_20261205.csv` | 224 | 6 | estática | 0 | 0 | 0 |
| `lluvia_semanal_canton_20261205.csv` | 20384 | 4 | `2024-12-02` a `2026-08-24` (semanas completas de 7 días) | 0 | 0 | no aplica |

Resumen de geocodificación (`mlflow/evidence/geocoding.json`):

- **SGR (11810 filas):** 11669 emparejadas por nombre normalizado (incluidos alias para `EL EMPALME` y `FRANCISCO DE ORELLANA`), 134 resueltas por nombre y punto en polígono (homónimos), 5 emparejadas únicamente por punto (`SEVILLA DON BOSCO`) y 2 sin emparejamiento (`OLMEDO`). En 396 registros el nombre reportado discrepa del polígono de las coordenadas. Hay eventos SGR en 220 de los 224 cantones de la geometría.
- **MIT (487 filas totales en `bronze`):** 328 caen en la ventana `2025-01-01` a `2026-08-31`; 13 se excluyen por carecer de coordenadas, 0 caen fuera de los polígonos y 315 quedan asignadas a un cantón.
- **Lluvia semanal:** se agregan suma (`lluvia_suma`) y máximo diario (`lluvia_max_dia`) en milímetros por cantón y lunes de semana ISO únicamente para semanas con los 7 días completos (`src/taller1/data/silver.py`).

## 3. Capa gold (`data/gold/`)

La capa `gold` materializa el panel cantón × semana `data/gold/panel_canton_semana_20261205.csv` y el reporte de calidad `mlflow/evidence/data_quality.json`.

### Comandos de construcción y auditoría de calidad

```bash
export PYTHONPATH=src
python -m taller1.data.gold
python -m taller1.data.quality
```

### Esquema, particiones y prevención de fuga (`mlflow/evidence/data_quality.json`)

- **Dimensiones:** 19360 filas × 90 columnas, 220 cantones y 0 duplicados en la clave `(canton_id, semana)`.
- **Universo:** los 220 cantones con al menos un evento SGR o MIT observado durante el periodo de entrenamiento (`train`), definido sin consultar validación ni prueba (`src/taller1/data/gold.py`, `tests/test_gold.py`).
- **Variable objetivo (`y_afectacion`):** vale `1` si en la semana ISO *t* existe al menos un evento SGR con `categoriadelavia` informada o al menos un evento MIT en el cantón; vale `0` cuando no hay registro en estas fuentes (no equivale a ausencia de afectación física).
- **Particiones temporales** (asignadas por el jueves de la semana ISO para asociar cada semana a un único mes):

| Partición | Semanas | Rango de lunes ISO | Filas | Positivos | Prevalencia | Faltantes en características |
|---|---:|---|---:|---:|---:|---|
| `train` | 52 | `2024-12-30` a `2025-12-22` | 11440 | 1003 | 0.0877 | 1.92 % en rezagos de 1 semana y ventanas móviles; 3.85 %, 5.77 % y 7.69 % en `y_lag2`, `y_lag3` y `y_lag4` (inicio de serie) |
| `val` | 18 | `2025-12-29` a `2026-04-27` | 3960 | 524 | 0.1323 | 0 % |
| `test` | 17 | `2026-05-04` a `2026-08-24` | 3740 | 101 | 0.0270 | 0 % |
| `futuro` | 1 | `2026-08-31` | 220 | sin etiqueta | no aplica | 0 % (empleada solo en inferencia de ejemplo, `inference_example.json`) |

- **Características del modelo (`FEATURES_MAIN` 29 cols, `FEATURES_F123` 59 cols, `FEATURES_LR_STABLE` 28 cols y `FEATURES_BLEND` 64 cols en `src/taller1/data/gold.py` y `release/schema.json`):**
  - `FEATURES_MAIN` (29 columnas base, todas con `shift(1)`): 16 rezagos/ventanas (`y_lag1..4`, `y_sum4/12`, `vial_sum4/12`, `mit_lag1`, `mit_sum4/12`, `nov_lag1`, `nov_sum4/12`, `tasa_hist`, `hist_sem`), 5 de calendario (`mes_sin/cos`, `sem_sin/cos`, `lluviosa`), 4 de lluvia (`rain_lag1`, `rainmax_lag1`, `rain_acc2`, `rain_acc4`) y 4 geográficas estáticas (`lon_c`, `lat_c`, `region`, `provincia`).
  - Bloque **F1** (`F1_COMPACT` + auxiliares para `LogReg`): pooling jerárquico `tasa_hist_hier`, `logit_tasa_hier`, `prov_rate_hist`; separación física de eventos SGR en `morf_nov_sum4` (morfoclimático no vial) vs `inc_sum4` (incendios forestales); severidad `restr_sum4`; recencia y tasas normalizadas `y_ewm4`, `y_ewm12`, `vial_ewm4`, `y_rate4`, `y_rate12`, `log_weeks_since_y`.
  - Bloque **F2** (`F2_COMPACT`, 9 columnas): vecindad provincial leave-one-out (`prov_y_lag1_loo`, `prov_y_rate4_loo`, `prov_rain_lag1_loo` usando conteo fijo de cantones por provincia para mantener valores finitos en `futuro`), tasas recientes regional/nacional (`reg_y_rate4`, `nat_y_rate4`) y k-NN geográfico haversine de 5 vecinos (`knn5_y_lag1`, `knn5_y_rate4`, `knn5_tasa_hier`, `knn5_rain_lag1`).
  - Bloque **F3** (`F3_COMPACT`, 14 columnas): lluvia completa desde diciembre 2024 sin truncamiento (`rain_lag1_fix`, `rainmax_lag1_fix`, `rain_acc2_fix`, `rain_acc4_fix`, `rain_anom_ratio`, `rain_acc4_ratio`, `rain_log1p_lag1`, `rain_log1p_acc4`) y estacionalidad de 1.er armónico de Fourier por región (`amazonia_f_sin1/cos1`, `sierra_f_sin1/cos1`, `costa_f_sin1/cos1`).
  - Las columnas `rain_t` y `rainmax_t` existen en el CSV solo para trazabilidad de variantes descriptivas, pero están excluidas de todos los conjuntos de entrenamiento (`FEATURES_MAIN`, `FEATURES_F123`, `FEATURES_LR_STABLE`, `FEATURES_BLEND`).
- **Lectura reproducible en coma flotante:** `load_gold()` en `src/taller1/data/gold.py` carga el CSV con `float_precision="round_trip"`. El analizador por defecto de pandas puede diferir en el último bit decimal respecto al DataFrame en memoria y modificar los umbrales de discretización de `HistGradientBoostingClassifier`.

## 4. Hashes SHA-256 esperados

Todos los resúmenes criptográficos siguientes provienen de `src/taller1/config.py`, `data/bronze/SHA256SUMS`, `mlflow/evidence/data_quality.json` y `mlflow/export/metadata.json`.

| Capa | Archivo | SHA-256 esperado |
|---|---|---|
| `bronze` | `mit/mit_eventos_adversos_20261205.csv` | `a5739cdb39f44dad2de9035e45b9af8a4120bfcef489331e3514c990680b7984` |
| `bronze` | `geoboundaries/geoBoundaries-ECU-ADM2_simplified.geojson` | `66fbf8e27c0b7f322aa11045b7228ba62825fcdda13f04728b76563354cdbcce` |
| `bronze` | `geoboundaries/api_metadata.json` | `7f3b67c9b25cd83713c5a1150008e8a28f25b175687e951fd3c25d3c215f5de5` |
| `bronze` | `geoboundaries/geoBoundaries-ECU-ADM2.geojson` *(descargable, no versionado)* | `631ca2f0209eafa3c2ada7c5d2b337172b77da45a489e09a284306aabff32291` |
| `bronze` | Resto de los 56 archivos versionados (`sgr/*.json`, `open_meteo/*.json`) | Ver listado completo en `data/bronze/SHA256SUMS` |
| `silver` | `sgr_eventos_viales_20261205.csv` | `669cb1f63a6cda6e435d5986bf3055421f01ecc320ed8a9fad8f0f12210d4703` |
| `silver` | `cantones_ecu_20261205.csv` | `2b7d5ea4392a704dbe229c9cfdfeab9c8fc2bf476001369725eeadd81beef27f` |
| `silver` | `mit_canton_20261205.csv` | `35e9f9d1627cbef416a7fca0926b59457c303b722d259afabf7b9d3ffbd05bf2` |
| `silver` | `lluvia_semanal_canton_20261205.csv` | `fbb4153719efe3fd5a9c997b04d6daead292edb63d63136dc3ef9f4703f4772a` |
| `gold` | `panel_canton_semana_20261205.csv` | `d44c721adb8ef57c711a46a250d1a20ca2bab1960002a4558d66cd0d855f2f23` |

Para verificar la integridad de todas las capas en local:

```bash
export PYTHONPATH=src
python -m taller1.data.bronze verify
pytest tests/test_bronze.py tests/test_data_layers.py tests/test_gold.py -q
```

## 5. Serie histórica SGR 2010–2023 y panel externo SGR-only (`feat/historico-2010-2023`)

Para la Fase M3 (`v2`, hoy `@candidate`; registrado primero como `@challenger`) se incorporan, versionados igualmente en `data/bronze.dvc`, `data/silver.dvc` y `data/gold.dvc`:

| Capa | Archivo | SHA-256 / descripción |
|---|---|---|
| `bronze` | `sgr_hist/Base_Eventos_2010_2023.xlsx` | `0539c7e7e0b1c1101e9da6e52971f21157f733e93a2da3fce406a67004b7a414` (Nextcloud SGR, acceso público sin licencia explícita; descargable con `scripts/fetch_public_sources.py --fetch-sgr-hist`) |
| `bronze` | `open_meteo_hist/lote_0000.json` … `lote_0220.json` | 45 lotes diarios ERA5 `2009-12-07..2023-12-31` para 221 cantones (`CC BY 4.0`) |
| `silver` | `sgr_hist_2010_2023.csv` | `f78eba6def19da622c744b30db232c043b8955dc13a62a0f310ebecba656d580` (`63594` eventos únicos, sin texto libre) |
| `silver` | `cantones_hist_2010_2023.csv` | `dc24ff6836d03a97e956a8a12ff3ad1a2e902bfd87e5d618062ef11db66ee617` (`221` cantones oficiales) |
| `silver` | `lluvia_semanal_hist_2009_2023.csv` | `74b95ec8195aa087e5fc693ee75287d8a87dd87fce3b5cb3ac08ca5c8aed9665` |
| `gold` | `panel_hist_2010_2023.csv` | `249a32dac0a4109f3d4048e3a73c71445421aea5a836b0fb2778931fa1819de3` (`161330` filas × `82` cols, `61` features) |
| `gold` | `panel_ext_2025_2026_sgr.csv` | `10333c5b031dbbb71de2f87ac42c3036cc69ccaa59290de2d4e0b397e6ce6e96` (`19448` filas × `82` cols, sin cruzar 2024) |
