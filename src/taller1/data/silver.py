"""Capa silver: eventos SGR y MIT geocodificados a cantón, tabla de cantones y lluvia semanal.

Reproduce byte a byte los CSV de la versión `v-iteraciones-completas` (EXPECTED_SILVER_SHA256 en config).
Uso: python -m taller1.data.silver [--allow-hash-change] [--fetch-rain]
"""
import argparse
import collections
import glob
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from taller1.config import (BRONZE_MIT, BRONZE_RAIN_DIR, BRONZE_SGR_DIR, EVIDENCE, EXPECTED_SILVER_SHA256, GEO_FULL,
                            SILVER, SILVER_CANTONES, SILVER_MIT, SILVER_RAIN, SILVER_SGR)
from taller1.data.geo import ALIASES, Cantones, norm_name, region_of
from taller1.utils import sha256_file

KEEP = ["objectid", "provincia", "canton", "latitud", "longitud", "evento", "causa", "categoriadelevento",
        "fechadelevento", "niveldelevento", "categoriadelavia", "estadoactualdelaviaodelinf",
        "metroslinealesdeviasafectadas", "puentesafectados", "fechadecierredelevento", "viaalterna"]
RAIN_START, RAIN_END = "2024-12-02", "2026-08-30"   # lunes previo a 2025-W01 .. domingo de 2026-W35
RAIN_URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_BATCH = 5


def load_sgr(sgr_dir=BRONZE_SGR_DIR):
    rows = []
    for f in sorted(glob.glob(str(Path(sgr_dir) / "p*.json"))):
        rows += [x["attributes"] for x in json.loads(Path(f).read_text(encoding="utf-8"))["features"]]
    df = pd.DataFrame(rows)
    assert set(df.columns) == set(KEEP), set(df.columns) ^ set(KEEP)   # ningún campo personal/inesperado
    df["fecha"] = pd.to_datetime(df["fechadelevento"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    return df.drop(columns=["fechadelevento"]).sort_values(["fecha", "objectid"]).reset_index(drop=True)


def build_sgr_mit_cantones():
    if not GEO_FULL.exists():
        raise SystemExit("Falta la geometría: python -m taller1.data.bronze fetch-geometry")
    cant = Cantones(GEO_FULL)
    sgr = load_sgr()

    # --- emparejamiento de nombres SGR -> geometría (+ punto en polígono como control/relleno)
    gname = [norm_name(n) for n in cant.names]
    by_name = collections.defaultdict(list)
    for i, n in enumerate(gname):
        by_name[n].append(i)
    pip = cant.locate(sgr["longitud"].to_numpy(float), sgr["latitud"].to_numpy(float))
    final, method = [], []
    for k, (nm, p) in enumerate(zip(sgr["canton"], pip)):
        key = ALIASES.get(norm_name(nm), norm_name(nm))
        cands = by_name.get(key, [])
        if len(cands) == 1:
            final.append(cands[0]); method.append("nombre")
        elif len(cands) > 1:                       # homónimos (BOLIVAR, OLMEDO): decide el punto
            final.append(p if p in cands else -1); method.append("nombre+punto" if p in cands else "sin_match")
        elif p >= 0:
            final.append(p); method.append("punto")
        else:
            final.append(-1); method.append("sin_match")
    sgr["canton_idx"], sgr["match"] = final, method
    unmatched = sgr[sgr["canton_idx"] < 0]
    disagree = sgr[(sgr["match"] == "nombre") & (pip >= 0) & (pip != sgr["canton_idx"])]
    sgr["canton_id"] = [cant.ids[i] if i >= 0 else "" for i in sgr["canton_idx"]]

    # --- provincia derivada por cantón (voto mayoritario de eventos SGR emparejados)
    prov_vote = sgr[sgr["canton_idx"] >= 0].groupby("canton_idx")["provincia"].agg(lambda s: s.value_counts().index[0]).to_dict()

    # --- MIT -> cantón por punto en polígono (2025-01-01..2026-08-31)
    mit = pd.read_csv(BRONZE_MIT)
    mit_all = len(mit)
    mit = mit[(mit["fecha_evento"] >= "2025-01-01") & (mit["fecha_evento"] <= "2026-08-31")].copy()
    n_sin_coord = int(mit[["lon", "lat"]].isna().any(axis=1).sum())
    mit["canton_idx"] = cant.locate(mit["lon"].to_numpy(float), mit["lat"].to_numpy(float))
    mit_fuera = int(((mit["canton_idx"] < 0) & mit[["lon", "lat"]].notna().all(axis=1)).sum())
    for i, p in mit[mit["canton_idx"] >= 0].groupby("canton_idx")["provincia"].agg(lambda s: s.value_counts().index[0]).items():
        prov_vote.setdefault(i, p)
    mit["canton_id"] = [cant.ids[i] if i >= 0 else "" for i in mit["canton_idx"]]

    # --- tabla de cantones
    ids_dup = [n for n, v in by_name.items() if len(v) > 1]
    rows = []
    for i in range(len(cant)):
        lon, lat = cant.centroid(i)
        prov = prov_vote.get(i, "")
        label = cant.names[i] + (f" ({prov})" if norm_name(cant.names[i]) in ids_dup and prov else "")
        rows.append({"canton_id": cant.ids[i], "canton": label, "provincia": prov,
                     "region": region_of(prov) if prov else "", "lon_c": round(lon, 5), "lat_c": round(lat, 5)})
    tab = pd.DataFrame(rows)

    SILVER.mkdir(parents=True, exist_ok=True)
    out = sgr.drop(columns=["canton_idx", "match"])
    out.to_csv(SILVER_SGR, index=False, encoding="utf-8")
    tab.to_csv(SILVER_CANTONES, index=False, encoding="utf-8")
    mit.drop(columns=["canton_idx"])[["objectid", "fecha_evento", "restringida", "canton_id"]].to_csv(
        SILVER_MIT, index=False, encoding="utf-8")

    rep = {
        "sgr_filas": len(sgr), "sgr_match_metodo": dict(collections.Counter(sgr["match"])),
        "sgr_sin_match": int(len(unmatched)),
        "sgr_nombres_sin_match": sorted(unmatched["canton"].unique().tolist()),
        "sgr_nombre_vs_punto_discrepantes": int(len(disagree)),
        "sgr_nombres_alias_usados": sorted({c for c in sgr["canton"].unique() if ALIASES.get(norm_name(c))
                                            and ALIASES[norm_name(c)] != norm_name(c)}),
        "sgr_nombres_emparejados_por_punto": sorted(sgr[sgr["match"] == "punto"]["canton"].unique().tolist()),
        "cantones_geometria": len(cant), "cantones_con_evento_sgr": int(sgr[sgr["canton_idx"] >= 0]["canton_idx"].nunique()),
        "mit_filas_total": mit_all, "mit_en_ventana_2025_01_a_2026_08": int(len(mit)),
        "mit_sin_coordenadas_excluidos": n_sin_coord, "mit_con_coord_fuera_de_poligonos": mit_fuera,
        "mit_asignados": int((mit["canton_id"] != "").sum()),
        "sha256": {p.name: sha256_file(p) for p in (SILVER_SGR, SILVER_CANTONES, SILVER_MIT)},
        "sha256_geometria_completa": sha256_file(GEO_FULL),
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "geocoding.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def fetch_rain_batch(lats, lons):
    q = urllib.parse.urlencode({"latitude": ",".join(map(str, lats)), "longitude": ",".join(map(str, lons)),
                                "start_date": RAIN_START, "end_date": RAIN_END, "daily": "precipitation_sum",
                                "timezone": "America/Guayaquil"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{RAIN_URL}?{q}", timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            wait = 70 * (attempt + 1)
            print(f"HTTP {e.code}; espero {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("API no disponible")


def build_rain(cache=BRONZE_RAIN_DIR, allow_fetch=False):
    cache = Path(cache)
    tab = pd.read_csv(SILVER_CANTONES)
    daily = []
    for b in range(0, len(tab), RAIN_BATCH):
        sub = tab.iloc[b:b + RAIN_BATCH]
        f = cache / f"lote_{b:04d}.json"
        if not f.exists():
            if not allow_fetch:
                raise SystemExit(f"Falta {f}; use --fetch-rain")
            res = fetch_rain_batch(sub["lat_c"].tolist(), sub["lon_c"].tolist())
            f.write_text(json.dumps(res), encoding="utf-8")
            time.sleep(8)
        res = json.loads(f.read_text(encoding="utf-8"))
        res = res if isinstance(res, list) else [res]
        for cid, r in zip(sub["canton_id"], res):
            d = pd.DataFrame({"fecha": r["daily"]["time"], "mm": r["daily"]["precipitation_sum"]})
            d["canton_id"] = cid
            daily.append(d)
    d = pd.concat(daily)
    d["fecha"] = pd.to_datetime(d["fecha"])
    d["semana"] = (d["fecha"] - pd.to_timedelta(d["fecha"].dt.dayofweek, unit="D")).dt.strftime("%Y-%m-%d")
    w = d.groupby(["canton_id", "semana"]).agg(lluvia_suma=("mm", "sum"), lluvia_max_dia=("mm", "max"),
                                               n_dias=("mm", "count")).reset_index()
    w = w[w["n_dias"] == 7].drop(columns="n_dias").round(2)       # solo semanas completas
    w.to_csv(SILVER_RAIN, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-hash-change", action="store_true")
    ap.add_argument("--fetch-rain", action="store_true")
    a = ap.parse_args()
    build_sgr_mit_cantones()
    build_rain(allow_fetch=a.fetch_rain)
    got = {n: sha256_file(SILVER / n) for n in EXPECTED_SILVER_SHA256}
    bad = {n for n, h in got.items() if h != EXPECTED_SILVER_SHA256[n]}
    for n, h in got.items():
        print(f"{'DIF' if n in bad else 'OK '} {h}  {n}")
    if bad and not a.allow_hash_change:
        raise SystemExit("silver distinto de la versión v-iteraciones-completas")
    print("silver OK")


if __name__ == "__main__":
    main()
