"""Constantes del Taller 1 (entrega: panel cantón-semana). Única fuente de verdad."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BRONZE, SILVER, GOLD = DATA / "bronze", DATA / "silver", DATA / "gold"
MLFLOW_DIR = ROOT / "mlflow"
EVIDENCE = MLFLOW_DIR / "evidence"
FIGURES = EVIDENCE / "figures"
EXPORT = MLFLOW_DIR / "export"
NOTEBOOKS = ROOT / "src" / "notebooks"

STAMP = "20261205"
# --- bronze (fuentes congeladas)
BRONZE_MIT = BRONZE / "mit" / f"mit_eventos_adversos_{STAMP}.csv"
BRONZE_MIT_SHA256 = "a5739cdb39f44dad2de9035e45b9af8a4120bfcef489331e3514c990680b7984"
BRONZE_SGR_DIR = BRONZE / "sgr"
BRONZE_RAIN_DIR = BRONZE / "open_meteo"
BRONZE_GEO_DIR = BRONZE / "geoboundaries"
GEO_FULL = BRONZE_GEO_DIR / "geoBoundaries-ECU-ADM2.geojson"            # 49 MB: se descarga, no se versiona
GEO_SIMPL = BRONZE_GEO_DIR / "geoBoundaries-ECU-ADM2_simplified.geojson"
GEO_FULL_URL = ("https://www.geoboundaries.org/data/snapshots/"
                "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/gbOpen/ECU/ADM2/"
                "geoBoundaries-ECU-ADM2.geojson")
GEO_FULL_SHA256 = "631ca2f0209eafa3c2ada7c5d2b337172b77da45a489e09a284306aabff32291"
# --- silver (geocodificado; idéntico a la versión v-iteraciones-completas)
SILVER_SGR = SILVER / f"sgr_eventos_viales_{STAMP}.csv"
SILVER_CANTONES = SILVER / f"cantones_ecu_{STAMP}.csv"
SILVER_MIT = SILVER / f"mit_canton_{STAMP}.csv"
SILVER_RAIN = SILVER / f"lluvia_semanal_canton_{STAMP}.csv"
EXPECTED_SILVER_SHA256 = {
    SILVER_SGR.name: "669cb1f63a6cda6e435d5986bf3055421f01ecc320ed8a9fad8f0f12210d4703",
    SILVER_CANTONES.name: "2b7d5ea4392a704dbe229c9cfdfeab9c8fc2bf476001369725eeadd81beef27f",
    SILVER_MIT.name: "35e9f9d1627cbef416a7fca0926b59457c303b722d259afabf7b9d3ffbd05bf2",
    SILVER_RAIN.name: "fbb4153719efe3fd5a9c997b04d6daead292edb63d63136dc3ef9f4703f4772a",
}
# --- gold
GOLD_PANEL = GOLD / f"panel_canton_semana_{STAMP}.csv"

# --- histórico SGR 2010-2023 + ERA5 2009-2023 (rama feat/historico-2010-2023)
BRONZE_SGR_HIST_DIR = BRONZE / "sgr_hist"
SGR_HIST_FILENAME = "Base_Eventos_2010_2023.xlsx"
SGR_HIST_XLSX = BRONZE_SGR_HIST_DIR / SGR_HIST_FILENAME
SGR_HIST_URL = "https://nube.gestionderiesgos.gob.ec/index.php/s/TsitSZMBbzgEZtS/download"
SGR_HIST_SHA256 = "0539c7e7e0b1c1101e9da6e52971f21157f733e93a2da3fce406a67004b7a414"
SGR_HIST_LOCAL_FALLBACK = (
    Path.home() / "Documents" / "Job" / "USFQ" / "DataHub" / "Keyword" / "data" / "raw" / "sgr" / SGR_HIST_FILENAME
)
BRONZE_RAIN_HIST_DIR = BRONZE / "open_meteo_hist"
SILVER_SGR_HIST = SILVER / "sgr_hist_2010_2023.csv"
SILVER_CANTONES_HIST = SILVER / "cantones_hist_2010_2023.csv"
SILVER_RAIN_HIST = SILVER / "lluvia_semanal_hist_2009_2023.csv"
GOLD_PANEL_HIST = GOLD / "panel_hist_2010_2023.csv"
GOLD_PANEL_EXT = GOLD / "panel_ext_2025_2026_sgr.csv"
EXPORT_V2 = MLFLOW_DIR / "export_v2"
EXPERIMENT_HIST = "taller2-historico-2010-2023"
ALIAS_CHALLENGER = "challenger"  # alias temporal de M3 previo a promoción a candidate
ZND_NAMES = {"EL PIEDRERO", "LAS GOLONDRINAS", "MANGA DEL CURA"}

SOURCES = {
    "sgr": {"nombre": "SGR EVENT_ADV_HOST (Secretaría de Gestión de Riesgos)",
            "url": "https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/Hosted/EVENT_ADV_HOST/FeatureServer/0",
            "licencia": "no declarada; uso conforme a la LOTAIP 2023 (arts. 4 y 7) según interpretación del autor, no es una licencia",
            "versionado": "16 campos no personales (sin nombres ni usuarios)"},
    "sgr_hist": {"nombre": "SGR Eventos Peligrosos 2010-2023 (Base_Eventos_2010_2023.xlsx, Nextcloud SGR)",
                 "url": SGR_HIST_URL,
                 "licencia": "no declarada (acceso público y gratuito en URL oficial; LOTAIP 2023, no es una licencia)",
                 "versionado": "Excel crudo en DVC (sin campos personales en silver; SHA-256 verificado)"},
    "mit": {"nombre": "MIT Eventos Adversos de la Red Vial Estatal",
            "url": "https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0",
            "licencia": "no declarada (licenseInfo vacío); LOTAIP 2023",
            "versionado": "CSV saneado; el JSON crudo tiene datos personales y NO se versiona"},
    "open_meteo": {"nombre": "Open-Meteo Historical API (reanálisis ERA5, Copernicus C3S)",
                   "url": "https://archive-api.open-meteo.com/v1/archive", "licencia": "CC BY 4.0",
                   "versionado": "respuestas JSON por lote (precipitación diaria en el centroide del cantón)"},
    "geoboundaries": {"nombre": "geoBoundaries ECU ADM2 (fuente INEC / OCHA ROLAC)", "url": GEO_FULL_URL,
                      "licencia": "CC BY 3.0 IGO",
                      "versionado": "geometría simplificada; la completa se descarga y se verifica por SHA-256"},
}

SEED = 42
AUTHOR = "Pablo Herrera"
COURSE = "USFQ MMIA 6024 MLOps"
EXPERIMENT = "taller1-entrega-panel"
REGISTERED_MODEL = "afectacion-vial-canton-semana"
ALIAS = "candidate"
ALIAS_PREVIOUS = "previous"
PRIMARY_METRIC = "average_precision"
FAMILIES = ("rf", "hgb", "logreg", "blend")
CV_SPLITS = 4
OPTUNA_TRIALS = 30          # mismo presupuesto por familia
OPTUNA_TIMEOUT_S = 900      # tope por familia
TIE_STD_K = 1.0             # empate si |dif CV-AP| < 1 x std diferencia pareada
TOP_K = 10                  # precision@10 semanal
CALIB_FRAC = 0.25           # fraccion temporal final de train(+val) para Platt

COSTA_PROV = {"MANABÍ", "ESMERALDAS", "EL ORO", "SANTA ELENA", "GUAYAS", "LOS RÍOS", "SANTO DOMINGO DE LOS TSÁCHILAS"}
AMAZONIA_PROV = {"MORONA SANTIAGO", "PASTAZA", "ZAMORA CHINCHIPE", "NAPO", "SUCUMBÍOS", "ORELLANA"}

# --- privacidad del MIT (saneado de bronze)
MIT_DATE_COL, MIT_TARGET = "fecha_evento", "restringida"
FORBIDDEN_COLUMNS = [
    "situaci_n_del_evento", "situaci_n_del_evento_other", "circulaci_n",
    "observaciones", "recurso_humano_desplegado_para", "los_recursos_humanos_asignados",
    "equipos_de_maquinaria_pesada_ut", "la_maquinaria_pesada_empleada_d",
    "en_caso_de_requerirse_indique_l", "nombre_de_la_persona_que_realiz",
    "Creator", "Editor", "Creator_1", "Editor_1", "globalid",
    "CreationDate", "CreationDate_1", "EditDate", "EditDate_1",
]
