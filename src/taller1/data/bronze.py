"""Capa bronze: copias congeladas de las fuentes (snapshot 2026-12-05) y su verificación por SHA-256.

Uso:
    python -m taller1.data.bronze verify
    python -m taller1.data.bronze write-sums                 # solo al cambiar bronze a propósito
    python -m taller1.data.bronze fetch-geometry [--from-dir DIR]
    python -m taller1.data.bronze sanitize-mit --raw <JSON privado>   # regenera mit/*.csv (requiere el crudo)
"""
import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from taller1.config import (BRONZE, BRONZE_MIT, BRONZE_MIT_SHA256, FORBIDDEN_COLUMNS, GEO_FULL, GEO_FULL_SHA256,
                            GEO_FULL_URL, MIT_DATE_COL, MIT_TARGET, SGR_HIST_LOCAL_FALLBACK, SGR_HIST_SHA256,
                            SGR_HIST_URL, SGR_HIST_XLSX)
from taller1.utils import sha256_file

SUMS = BRONZE / "SHA256SUMS"
VERSIONED_GLOBS = ("mit/*.csv", "sgr/*.json", "open_meteo/*.json",
                   "geoboundaries/*_simplified.geojson", "geoboundaries/api_metadata.json")
TZ = "America/Guayaquil"          # la capa MIT guarda epoch UTC; la fecha operativa es local
NORMAL = "CIRCULACIÓN NORMAL"


def _versioned():
    return sorted({p for g in VERSIONED_GLOBS for p in BRONZE.glob(g)})


def write_sums() -> int:
    lines = [f"{sha256_file(p)}  {p.relative_to(BRONZE).as_posix()}" for p in _versioned()]
    SUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def verify_bronze() -> dict:
    out = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        p = BRONZE / rel
        out[rel] = p.exists() and sha256_file(p) == h
    return out


def fetch_geometry(from_dir=None) -> Path:
    if GEO_FULL.exists() and sha256_file(GEO_FULL) == GEO_FULL_SHA256:
        return GEO_FULL
    GEO_FULL.parent.mkdir(parents=True, exist_ok=True)
    tmp = GEO_FULL.with_name(GEO_FULL.name + ".part")
    if from_dir:
        shutil.copy(Path(from_dir) / GEO_FULL.name, tmp)
    else:
        urllib.request.urlretrieve(GEO_FULL_URL, tmp)
    got = sha256_file(tmp)
    if got != GEO_FULL_SHA256:
        tmp.unlink()
        raise SystemExit(f"SHA-256 inesperado de la geometría: {got}")
    tmp.replace(GEO_FULL)
    return GEO_FULL


def fetch_sgr_hist(from_dir=None, timeout: int = 120) -> tuple[Path, str]:
    """Descarga el Excel histórico SGR 2010-2023 desde Nextcloud (fallback a copia local) y verifica SHA-256."""
    if SGR_HIST_XLSX.exists() and sha256_file(SGR_HIST_XLSX) == SGR_HIST_SHA256:
        return SGR_HIST_XLSX, "cache"
    SGR_HIST_XLSX.parent.mkdir(parents=True, exist_ok=True)
    tmp = SGR_HIST_XLSX.with_name(SGR_HIST_XLSX.name + ".part")
    source_used = "local_fallback"
    local_src = (Path(from_dir) / SGR_HIST_XLSX.name) if from_dir else SGR_HIST_LOCAL_FALLBACK

    if from_dir is None:
        try:
            req = urllib.request.Request(SGR_HIST_URL, headers={"User-Agent": "usfq-mlops-taller2/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 20)
            if sha256_file(tmp) == SGR_HIST_SHA256:
                tmp.replace(SGR_HIST_XLSX)
                return SGR_HIST_XLSX, "nextcloud"
            tmp.unlink(missing_ok=True)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"Aviso Nextcloud ({exc}); usando fallback local {local_src}", flush=True)

    if not local_src.exists():
        raise SystemExit(f"No se pudo descargar desde Nextcloud ni existe copia local: {local_src}")
    shutil.copy2(local_src, tmp)
    got = sha256_file(tmp)
    if got != SGR_HIST_SHA256:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 inesperado de {SGR_HIST_XLSX.name}: {got}")
    tmp.replace(SGR_HIST_XLSX)
    return SGR_HIST_XLSX, source_used


def build_mit_frame(raw: dict) -> pd.DataFrame:
    """JSON ArcGIS del MIT -> columnas no personales y sin fuga (+ objetivo `restringida`)."""
    rows = []
    for f in raw["features"]:
        a, g = f["attributes"], f.get("geometry") or {}
        rows.append({"objectid": a["OBJECTID"], MIT_DATE_COL: a["fecha_en_que_ocurri_el_evento"], "zonal": a["zonal"],
                     "provincia": a["provincia"], "tipo_de_evento": a["tipo_de_evento"],
                     "distancia_afectacion_m": a["distancia_afectaci_n_m"], "lon": g.get("x"), "lat": g.get("y"),
                     "tramo": a["nombre_del_tramo_o_sector"], "circulacion": a["circulaci_n"]})
    df = pd.DataFrame(rows)
    ts = pd.to_datetime(df[MIT_DATE_COL], unit="ms", utc=True).dt.tz_convert(TZ)
    df[MIT_DATE_COL] = ts.dt.strftime("%Y-%m-%d")
    df["tipo_de_evento"] = df["tipo_de_evento"].replace({"other": "OTRO"}).fillna("OTRO")
    df["zonal"] = df["zonal"].astype(str)
    df[MIT_TARGET] = (df["circulacion"] != NORMAL).astype(int)
    return df.drop(columns=["circulacion"])


def sanitize_mit(raw_json, out=BRONZE_MIT) -> str:
    df = build_mit_frame(json.loads(Path(raw_json).read_text(encoding="utf-8")))
    cols = [c for c in df.columns if c != "objectid"]
    df = df.drop_duplicates(cols).sort_values([MIT_DATE_COL, "objectid"]).reset_index(drop=True)
    assert not set(df.columns) & set(FORBIDDEN_COLUMNS)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return sha256_file(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify")
    sub.add_parser("write-sums")
    fg = sub.add_parser("fetch-geometry")
    fg.add_argument("--from-dir")
    sm = sub.add_parser("sanitize-mit")
    sm.add_argument("--raw", required=True)
    a = ap.parse_args()
    if a.cmd == "verify":
        res = verify_bronze()
        bad = [k for k, v in res.items() if not v]
        print(f"bronze: {len(res) - len(bad)}/{len(res)} archivos con SHA-256 correcto")
        if bad:
            raise SystemExit(f"distintos o ausentes: {bad}")
    elif a.cmd == "write-sums":
        print(f"SHA256SUMS: {write_sums()} archivos")
    elif a.cmd == "fetch-geometry":
        print(f"geometría OK: {fetch_geometry(a.from_dir)}")
    else:
        sha = sanitize_mit(a.raw)
        print(f"sha256={sha} ({'coincide' if sha == BRONZE_MIT_SHA256 else 'DISTINTO de'} la versión versionada)")


if __name__ == "__main__":
    main()
