"""Capa silver histórica: SGR 2010-2023, cantones oficiales (221) y lluvia ERA5 2009-2023.

Reutiliza las reglas de depuración y clasificación de `Keyword/backend/src/pipeline/ingest/sgr.py`.
No expone campos personales ni texto libre de descripción en el CSV silver.
Uso:
    PYTHONPATH=src python -m taller1.data.silver_hist [--fetch-rain]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from taller1.config import (
    BRONZE_RAIN_HIST_DIR,
    EVIDENCE,
    GEO_FULL,
    SGR_HIST_XLSX,
    SILVER,
    SILVER_CANTONES_HIST,
    SILVER_RAIN_HIST,
    SILVER_SGR,
    SILVER_SGR_HIST,
    ZND_NAMES,
)
from taller1.data.geo import Cantones, norm_name, region_of
from taller1.data.silver import RAIN_BATCH, RAIN_URL
from taller1.utils import sha256_file

HOJA = "Base20102023"
RAIN_HIST_START = "2009-12-07"  # 4 semanas previas a 2010-W01 (lunes 2010-01-04)
RAIN_HIST_END = "2023-12-31"
_CIERRE_ESTADOS = ("cerrada", "parcialmente habilitada")
_ORDEN_VIA = re.compile(r"(?:primer|segundo|tercer)\s+orden", re.I)

PROV_CANON = {
    "BOLIVAR": "BOLÍVAR",
    "CANAR": "CAÑAR",
    "GALAPAGOS": "GALÁPAGOS",
    "LOS RIOS": "LOS RÍOS",
    "MANABI": "MANABÍ",
    "SANTO DOMINGO DE LOS TSACHILAS": "SANTO DOMINGO DE LOS TSÁCHILAS",
    "SUCUMBIOS": "SUCUMBÍOS",
}


def _norm_col(col: str) -> str:
    s = unicodedata.normalize("NFKD", str(col)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip().upper()


def _canon_prov(s: str) -> str:
    u = norm_name(s)
    return PROV_CANON.get(u, u)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def read_sgr_hist_excel(path: Path = SGR_HIST_XLSX) -> tuple[pd.DataFrame, dict]:
    """Lee Base_Eventos_2010_2023.xlsx, filtra 2010-2023, depura duplicados y excluye texto libre."""
    raw = pd.read_excel(path, sheet_name=HOJA)
    raw.columns = [_norm_col(c) for c in raw.columns]
    n_raw = len(raw)

    fecha = pd.to_datetime(raw["FECHA DEL EVENTO"], errors="coerce")
    in_window = fecha.notna() & (fecha >= "2010-01-01") & (fecha <= "2023-12-31")
    raw = raw.loc[in_window].copy()
    fecha = fecha.loc[in_window]

    out = pd.DataFrame(index=raw.index)
    out["id_evento"] = "SGR-" + (raw.index + 1).astype(str)
    out["fecha"] = fecha.dt.strftime("%Y-%m-%d")
    out["anio"] = fecha.dt.year.astype(int)
    out["provincia_decl"] = raw["PROVINCIA"].fillna("").map(_canon_prov)
    out["canton_decl"] = raw["CANTON"].fillna("").astype(str).str.strip()
    out["cod_canton_declarado"] = raw["CODIFICACION CANTONAL"].astype("Int64").astype(str).str.zfill(4)
    out["cod_parroquia"] = raw["CODIFICACION PARROQUIAL"].astype("Int64").astype(str).str.zfill(6)
    out["evento"] = raw["EVENTO"].astype(str).str.upper().str.strip()
    out["lat"] = pd.to_numeric(raw["LATITUD"], errors="coerce")
    out["lon"] = pd.to_numeric(raw["LONGITUD"], errors="coerce")
    desc = raw["DESCRIPCION GENERAL DEL EVENTO"].fillna("").astype(str)
    out["_desc"] = desc

    metros = _num(raw["METROS LINEALES DE VIAS AFECTADAS"])
    out["m_vias_afectadas"] = metros.astype(float)
    cat_via = raw["CATEGORIA DE VIA"].fillna("").astype(str).str.strip()
    out["cat_via_orden"] = cat_via.str.contains(_ORDEN_VIA)
    out["via_alterna_informada"] = raw["VIA ALTERNA"].notna()
    estado = raw["ESTADO ACTUAL DE LA VIA O DEL INF"].fillna("").astype(str).str.strip().str.lower()
    out["afecta_via"] = (metros > 0) | out["cat_via_orden"] | out["via_alterna_informada"]
    out["cierre_vial"] = out["afecta_via"] & estado.isin(_CIERRE_ESTADOS)
    out["y_vial_sgr"] = out["afecta_via"] | (out["m_vias_afectadas"] > 0) | out["cierre_vial"]
    out["puentes_afectados"] = _num(raw["PUENTES AFECTADOS"]).astype(int)

    clave = ["fecha", "cod_parroquia", "evento", "lat", "lon", "_desc"]
    dup_mask = out.duplicated(subset=clave, keep="first")
    n_dup = int(dup_mask.sum())
    dedup = out.loc[~dup_mask].drop(columns=["_desc"]).sort_values(["fecha", "id_evento"]).reset_index(drop=True)
    meta = {
        "n_raw": int(n_raw),
        "n_en_ventana_2010_2023": int(len(out)),
        "duplicados_eliminados": n_dup,
        "n_dedup": int(len(dedup)),
        "ids_repetidos": int(dedup["id_evento"].duplicated().sum()),
    }
    return dedup, meta


def _official_cantons(geo: Cantones) -> list[int]:
    return [i for i, nm in enumerate(geo.names) if norm_name(nm) not in ZND_NAMES]


def assign_cantons_hist(df: pd.DataFrame, geo: Cantones) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Asigna cantón actual (221 oficiales): join espacial lat/lon -> fallback cod_canton_declarado."""
    official_idx = set(_official_cantons(geo))
    lon = df["lon"].to_numpy(float)
    lat = df["lat"].to_numpy(float)
    valid_coord = np.isfinite(lon) & np.isfinite(lat) & (lon >= -92.0) & (lon <= -75.0) & (lat >= -5.5) & (lat <= 2.0)

    raw_pip = np.full(len(df), -1, dtype=int)
    if valid_coord.any():
        raw_pip[valid_coord] = geo.locate(lon[valid_coord], lat[valid_coord])
    # Excluir polígonos de Zonas No Delimitadas para que caigan al fallback por cod_canton_declarado
    pip = np.where(np.isin(raw_pip, list(official_idx)), raw_pip, -1)

    tmp_cid = pd.Series([geo.ids[i] if i >= 0 else "" for i in pip], index=df.index)
    matched = df[pip >= 0]
    code_to_idx = (
        pd.Series(pip[pip >= 0], index=matched.index)
        .groupby(matched["cod_canton_declarado"])
        .agg(lambda s: int(s.value_counts().index[0]))
        .to_dict()
    )

    final_idx = pip.copy()
    method = np.where(pip >= 0, "espacial", "perdido").astype(object)
    need_fb = final_idx < 0
    for pos in np.flatnonzero(need_fb):
        code = df.iloc[pos]["cod_canton_declarado"]
        if code in code_to_idx:
            final_idx[pos] = code_to_idx[code]
            method[pos] = "cod_canton_declarado"

    out = df.copy()
    out["canton_id"] = [geo.ids[i] if i >= 0 else "" for i in final_idx]
    out["asignacion_via"] = method

    # Tabla de los 221 cantones oficiales
    by_name = collections.defaultdict(list)
    for i in sorted(official_idx):
        by_name[norm_name(geo.names[i])].append(i)
    ids_dup = {n for n, v in by_name.items() if len(v) > 1}

    assigned = out[final_idx >= 0].copy()
    assigned["_idx"] = final_idx[final_idx >= 0]
    prov_vote = (
        assigned[assigned["provincia_decl"] != ""]
        .groupby("_idx")["provincia_decl"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    rows = []
    for i in sorted(official_idx):
        lon_c, lat_c = geo.centroid(i)
        prov = prov_vote.get(i, "")
        label = geo.names[i] + (f" ({prov})" if norm_name(geo.names[i]) in ids_dup and prov else "")
        rows.append({
            "canton_id": geo.ids[i],
            "canton": label,
            "provincia": prov,
            "region": region_of(prov) if prov else "",
            "lon_c": round(lon_c, 5),
            "lat_c": round(lat_c, 5),
        })
    cant_tab = pd.DataFrame(rows).sort_values("canton_id").reset_index(drop=True)

    counts = dict(collections.Counter(method))
    n = len(out)
    geo_rep = {
        "n_eventos": n,
        "asignado_espacial": int(counts.get("espacial", 0)),
        "asignado_cod_canton_declarado": int(counts.get("cod_canton_declarado", 0)),
        "perdidos": int(counts.get("perdido", 0)),
        "pct_espacial": round(100.0 * counts.get("espacial", 0) / n, 4),
        "pct_cod_canton_declarado": round(100.0 * counts.get("cod_canton_declarado", 0) / n, 4),
        "pct_perdido": round(100.0 * counts.get("perdido", 0) / n, 4),
        "cantones_oficiales": len(cant_tab),
        "cantones_con_eventos": int(out.loc[out["canton_id"] != "", "canton_id"].nunique()),
        "znd_excluidas": sorted(ZND_NAMES),
        "eventos_en_znd_reasignados": int(((raw_pip >= 0) & ~np.isin(raw_pip, list(official_idx))).sum()),
    }
    assert geo_rep["asignado_espacial"] + geo_rep["asignado_cod_canton_declarado"] + geo_rep["perdidos"] == n
    return out, cant_tab, geo_rep


def _fetch_rain_hist_batch(lats: list[float], lons: list[float]) -> list | dict:
    q = urllib.parse.urlencode({
        "latitude": ",".join(map(str, lats)),
        "longitude": ",".join(map(str, lons)),
        "start_date": RAIN_HIST_START,
        "end_date": RAIN_HIST_END,
        "daily": "precipitation_sum",
        "timezone": "America/Guayaquil",
    })
    for attempt in range(7):
        try:
            with urllib.request.urlopen(f"{RAIN_URL}?{q}", timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            retry_after = e.headers.get("Retry-After") if e.headers else None
            wait = (int(retry_after) + 5) if (retry_after and retry_after.isdigit()) else 65 * (attempt + 1)
            print(f"HTTP {e.code} en Open-Meteo; esperando {wait}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt == 6:
                raise
            wait = 20 * (attempt + 1)
            print(f"Error red ({e}); reintentando en {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Open-Meteo Archive API no disponible")


def build_rain_hist(cache: Path = BRONZE_RAIN_HIST_DIR, allow_fetch: bool = False) -> pd.DataFrame:
    """Descarga/agrega lluvia diaria ERA5 2009-2023 en lotes de 5 cantones a semanas ISO completas."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(SILVER_CANTONES_HIST, keep_default_na=False)
    daily = []
    for b in range(0, len(tab), RAIN_BATCH):
        sub = tab.iloc[b : b + RAIN_BATCH]
        f = cache / f"lote_{b:04d}.json"
        if not f.exists():
            if not allow_fetch:
                raise SystemExit(f"Falta {f}; ejecute con --fetch-rain")
            res = _fetch_rain_hist_batch(sub["lat_c"].tolist(), sub["lon_c"].tolist())
            f.write_text(json.dumps(res), encoding="utf-8")
            print(f"Open-Meteo hist {f.name} OK ({b + len(sub)}/{len(tab)})", flush=True)
            time.sleep(4)
        res = json.loads(f.read_text(encoding="utf-8"))
        res = res if isinstance(res, list) else [res]
        for cid, r in zip(sub["canton_id"], res):
            d = pd.DataFrame({"fecha": r["daily"]["time"], "mm": r["daily"]["precipitation_sum"]})
            d["canton_id"] = cid
            daily.append(d)
    d = pd.concat(daily, ignore_index=True)
    d["fecha"] = pd.to_datetime(d["fecha"])
    d["semana"] = (d["fecha"] - pd.to_timedelta(d["fecha"].dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    w = d.groupby(["canton_id", "semana"]).agg(
        lluvia_suma=("mm", "sum"), lluvia_max_dia=("mm", "max"), n_dias=("mm", "count")
    ).reset_index()
    w = w[w["n_dias"] == 7].drop(columns="n_dias").round(2)
    w.to_csv(SILVER_RAIN_HIST, index=False, encoding="utf-8")
    return w


def build_m31_report(sgr_hist: pd.DataFrame, dedup_meta: dict, geo_rep: dict) -> dict:
    """Genera informe M3.1 sin inspeccionar etiquetas de 2022-2023 (bloqueadas hasta hist_test.lock)."""
    # Conteos globales de eventos por año (sin etiqueta)
    eventos_por_anio = {int(k): int(v) for k, v in sgr_hist["anio"].value_counts().sort_index().items()}

    # Desglose de condiciones y prevalencia SOLO en 2010-2021 (nunca 2022-2023 antes del lock)
    tv = sgr_hist[sgr_hist["anio"] <= 2021].copy()
    m_pos = tv["m_vias_afectadas"] > 0
    c_ord = tv["cat_via_orden"]
    v_alt = tv["via_alterna_informada"]
    cierre = tv["cierre_vial"]
    y_ev = tv["y_vial_sgr"]
    aporte_condiciones_2010_2021 = {
        "n_eventos_2010_2021": int(len(tv)),
        "total_y_vial_sgr": int(y_ev.sum()),
        "m_vias_afectadas_gt_0": int(m_pos.sum()),
        "cat_via_orden": int(c_ord.sum()),
        "via_alterna_informada": int(v_alt.sum()),
        "cierre_vial": int(cierre.sum()),
        "aporte_exclusivo_cat_sobre_metros": int((c_ord & ~m_pos).sum()),
        "aporte_exclusivo_via_alterna_sobre_metros_y_cat": int((v_alt & ~m_pos & ~c_ord).sum()),
        "aporte_exclusivo_cierre_sobre_afecta_via": int((cierre & ~tv["afecta_via"]).sum()),
    }

    # Prevalencia semanal en cantones oficiales por año y estación (2010-2021 únicamente)
    cant_ids = sorted(sgr_hist.loc[sgr_hist["canton_id"] != "", "canton_id"].unique())
    weeks_tv = pd.date_range("2010-01-04", "2021-12-27", freq="7D")
    tv["semana"] = (pd.to_datetime(tv["fecha"]) - pd.to_timedelta(pd.to_datetime(tv["fecha"]).dt.dayofweek, unit="D")).dt.normalize()
    wk_pos = tv.groupby(["canton_id", "semana"])["y_vial_sgr"].max().reset_index()
    grid = pd.MultiIndex.from_product([cant_ids, weeks_tv], names=["canton_id", "semana"]).to_frame(index=False)
    grid = grid.merge(wk_pos, on=["canton_id", "semana"], how="left")
    grid["y_vial_sgr"] = grid["y_vial_sgr"].astype("boolean").fillna(False).astype(int)
    thu = grid["semana"] + pd.Timedelta(days=3)
    grid["anio"] = thu.dt.year
    grid["estacion"] = np.where(thu.dt.month.isin((1, 2, 3, 4, 5)), "lluviosa", "seca")
    prev_anio_est = []
    for (yr, est), grp in grid.groupby(["anio", "estacion"]):
        prev_anio_est.append({
            "anio": int(yr),
            "estacion": est,
            "filas": int(len(grp)),
            "positivos": int(grp["y_vial_sgr"].sum()),
            "prevalencia": round(float(grp["y_vial_sgr"].mean()), 4),
        })

    # Verificación en capa 2025-2026 (equivalencia SGR-only sin mirar métricas de test)
    s25 = pd.read_csv(SILVER_SGR, keep_default_na=False, na_values=[""])
    m25 = pd.to_numeric(s25["metroslinealesdeviasafectadas"], errors="coerce").fillna(0) > 0
    c25_notna = s25["categoriadelavia"].notna()
    c25_ord = s25["categoriadelavia"].fillna("").astype(str).str.contains(_ORDEN_VIA)
    v25 = s25["viaalterna"].notna()
    est25 = s25["estadoactualdelaviaodelinf"].fillna("").astype(str).str.strip().str.lower().isin(_CIERRE_ESTADOS)
    afecta25 = m25 | c25_ord | v25
    equiv_2025_2026 = {
        "n_eventos_2025_2026": int(len(s25)),
        "categoriadelavia_notna": int(c25_notna.sum()),
        "formula_historica_afecta_via": int(afecta25.sum()),
        "concordancia_exacta": bool((c25_notna == afecta25).all()),
        "cierre_sin_cat": int((est25 & ~c25_notna).sum()),
        "viaalterna_informada": int(v25.sum()),
    }

    report = {
        "fuente_cruda": {
            "archivo": SGR_HIST_XLSX.name,
            "sha256": sha256_file(SGR_HIST_XLSX),
            "licencia": "no declarada (acceso público en Nextcloud SGR; LOTAIP 2023)",
            **dedup_meta,
        },
        "geocodificacion": geo_rep,
        "eventos_por_anio_2010_2023": eventos_por_anio,
        "criterio_y_vial_sgr": (
            "y_vial_sgr = >=1 evento SGR en (canton_id, semana ISO) con afecta_via | (m_vias_afectadas > 0) | cierre_vial, "
            "donde afecta_via = (m_vias_afectadas > 0) | cat_via_orden | via_alterna_informada y cierre_vial = afecta_via & estado in {cerrada, parcialmente habilitada}."
        ),
        "aporte_condiciones_2010_2021": aporte_condiciones_2010_2021,
        "prevalencia_2010_2021_por_anio_estacion": prev_anio_est,
        "nota_ceguera_2022_2023": "La prevalencia y desglose de y_vial_sgr en 2022-2023 se omiten aquí para preservar la ceguera del test hasta hist_test.lock.",
        "equivalencia_2025_2026_sgr_only": equiv_2025_2026,
        "cantones_post_2010": {
            "Quinsaloma (1213)": "Creado 2007-11-20; presente en geoBoundaries 2019 y SGR desde 2010.",
            "La Concordia (2302)": "Creado 2007-11-26 como 0808 (Esmeraldas), transferido a Santo Domingo (2302) en 2012-2013; Base_Eventos_2010_2023 ya homologa todos sus registros a 2302 (0 filas en 0808).",
            "Zonas No Delimitadas (El Piedrero, Las Golondrinas, Manga del Cura)": "Resueltas 2015-2017 hacia La Troncal (0304), Cotacachi (1003) y El Carmen (1304); excluidas como polígonos propios y reasignadas vía cod_canton_declarado.",
            "Sevilla Don Bosco (1413)": "Creado en 2024 (después de 2010-2023) por escisión de Morona (1401); sus coordenadas históricas y de 2025-2026 caen dentro de Morona en geoBoundaries 2019.",
        },
        "sha256_silver_hist": {
            SILVER_SGR_HIST.name: sha256_file(SILVER_SGR_HIST),
            SILVER_CANTONES_HIST.name: sha256_file(SILVER_CANTONES_HIST),
        },
    }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch-rain", action="store_true", help="descarga lluvia ERA5 2009-2023 desde Open-Meteo")
    ap.add_argument("--skip-rain", action="store_true", help="omite construir lluvia semanal (solo SGR y cantones)")
    ap.add_argument("--rain-only", action="store_true", help="solo descarga/agrega lluvia semanal (requiere cantones)")
    args = ap.parse_args()

    if args.rain_only:
        build_rain_hist(allow_fetch=args.fetch_rain)
        print(f"Lluvia hist OK: {SILVER_RAIN_HIST} (sha256={sha256_file(SILVER_RAIN_HIST)})")
        return

    if not GEO_FULL.exists():
        raise SystemExit("Falta geoBoundaries completo; ejecute scripts/fetch_public_sources.py --fetch-geometry")
    if not SGR_HIST_XLSX.exists():
        raise SystemExit("Falta SGR histórico; ejecute scripts/fetch_public_sources.py --fetch-sgr-hist")

    SILVER.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    geo = Cantones(GEO_FULL)
    sgr_df, dedup_meta = read_sgr_hist_excel(SGR_HIST_XLSX)
    sgr_assigned, cant_tab, geo_rep = assign_cantons_hist(sgr_df, geo)

    sgr_assigned.to_csv(SILVER_SGR_HIST, index=False, encoding="utf-8")
    cant_tab.to_csv(SILVER_CANTONES_HIST, index=False, encoding="utf-8")

    rep = build_m31_report(sgr_assigned, dedup_meta, geo_rep)
    (EVIDENCE / "m3_sgr_hist_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Silver SGR hist OK:", dedup_meta)
    print("Geocodificación hist OK:", geo_rep)
    print("Equivalencia 2025-2026:", rep["equivalencia_2025_2026_sgr_only"])

    if not args.skip_rain:
        build_rain_hist(allow_fetch=args.fetch_rain)
        print(f"Lluvia hist OK: {SILVER_RAIN_HIST} (sha256={sha256_file(SILVER_RAIN_HIST)})")


if __name__ == "__main__":
    main()
