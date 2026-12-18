"""Reporte de calidad (rúbrica: fuente, licencia, esquema, faltantes, duplicados, distribución del objetivo, hash).
Uso: python -m taller1.data.quality   -> mlflow/evidence/data_quality.json
"""
import json

from taller1.config import EVIDENCE, GOLD_PANEL, SILVER_CANTONES, SILVER_MIT, SILVER_RAIN, SILVER_SGR, SOURCES
from taller1.data.gold import FEATURES_BLEND, TARGET, load_gold, load_silver
from taller1.utils import sha256_file

DEFINICION = ("1 si en la semana ISO t hay >=1 evento SGR con categoría de vía o >=1 evento MIT en el cantón; "
              "0 = sin registro en estas fuentes (no equivale a 'sin afectación')")


def _perfil(df, path, id_col=None):
    sin_id = df.drop(columns=[id_col]) if id_col else df
    return {"archivo": path.name, "sha256": sha256_file(path), "filas": int(len(df)), "columnas": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "faltantes": {c: int(n) for c, n in df.isna().sum().items() if n},
            "duplicados_exactos": int(sin_id.duplicated().sum()),
            "ids_repetidos": int(df[id_col].duplicated().sum()) if id_col else None}


def quality_report() -> dict:
    sgr, mit, rain, cant = load_silver()
    panel = load_gold()
    obs = panel[panel["particion"].isin(["train", "val", "test"])]
    parts = {}
    for k, d in obs.groupby("particion"):
        parts[k] = {"semanas": int(d["semana"].nunique()), "desde": str(d["semana"].min().date()),
                    "hasta": str(d["semana"].max().date()), "filas": int(len(d)), "positivos": int(d[TARGET].sum()),
                    "prevalencia": round(float(d[TARGET].mean()), 4),
                    "faltantes_features_pct": {c: round(float(v) * 100, 2)
                                               for c, v in d[FEATURES_BLEND].isna().mean().items() if v}}
    geo = EVIDENCE / "geocoding.json"
    return {
        "fuentes": SOURCES,
        "silver": {
            "sgr": {**_perfil(sgr, SILVER_SGR, "objectid"), "rango_fechas": [sgr["fecha"].min(), sgr["fecha"].max()]},
            "mit": {**_perfil(mit, SILVER_MIT, "objectid"),
                    "rango_fechas": [mit["fecha_evento"].min(), mit["fecha_evento"].max()]},
            "cantones": _perfil(cant, SILVER_CANTONES, "canton_id"),
            "lluvia": _perfil(rain, SILVER_RAIN),
        },
        "gold": {"archivo": GOLD_PANEL.name, "sha256": sha256_file(GOLD_PANEL), "filas": int(len(panel)),
                 "cantones": int(panel["canton_id"].nunique()), "objetivo": TARGET, "definicion_objetivo": DEFINICION,
                 "n_features_blend": len(FEATURES_BLEND),
                 "faltantes_futuro_blend": {c: int(v) for c, v in panel[panel["particion"] == "futuro"][FEATURES_BLEND].isna().sum().items() if v},
                 "duplicados_canton_semana": int(panel.duplicated(["canton_id", "semana"]).sum()),
                 "particiones": parts},
        "geocodificacion": json.loads(geo.read_text(encoding="utf-8")) if geo.exists() else None,
    }


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    rep = quality_report()
    out = EVIDENCE / "data_quality.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(rep["gold"]["particiones"], indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
