#!/usr/bin/env python3
"""Verificación y descarga reproducible de fuentes públicas abiertas (geoBoundaries y Open-Meteo ERA5).

Nota sobre licencias y privacidad:
- geoBoundaries ECU ADM2 (CC BY 3.0 IGO): descargable directamente desde su URL oficial y verificada por SHA-256.
- Open-Meteo Historical API / ERA5 (CC BY 4.0): lotes JSON diarios por centroide cantonal verificados contra SHA256SUMS.
- SGR (EVENT_ADV_HOST) y MIT (Eventos Adversos): sin licencia explícita declarada en metadatos (y el JSON crudo del MIT
  contiene datos personales). Este repositorio NO redistribuye los crudos en Git; se recuperan desde el remoto
  privado de DVC (`dvc pull`) y se validan contra `data/bronze/SHA256SUMS`.

Uso:
    PYTHONPATH=src python scripts/fetch_public_sources.py [--fetch-geometry] [--from-dir DIR]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from taller1.config import (GEO_FULL_SHA256, GEO_FULL_URL, SGR_HIST_SHA256, SGR_HIST_XLSX, SOURCES)  # noqa: E402
from taller1.data.bronze import fetch_geometry, fetch_sgr_hist, verify_bronze  # noqa: E402
from taller1.utils import sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-geometry", action="store_true", help="descarga geoBoundaries-ECU-ADM2.geojson completo")
    ap.add_argument("--fetch-sgr-hist", action="store_true", help="descarga Base_Eventos_2010_2023.xlsx (Nextcloud o fallback local)")
    ap.add_argument("--from-dir", type=Path, default=None, help="copia local opcional de geoBoundaries/SGR histórico")
    args = ap.parse_args()

    print("=== Fuentes declaradas ===")
    for key, info in SOURCES.items():
        print(f"- {key}: {info['nombre']} | licencia={info['licencia']}")

    if args.fetch_geometry:
        geo_path = fetch_geometry(from_dir=args.from_dir)
        print(f"geoBoundaries completo OK: {geo_path} (sha256={sha256_file(geo_path)})")
    else:
        from taller1.config import GEO_FULL
        if GEO_FULL.exists():
            got = sha256_file(GEO_FULL)
            if got != GEO_FULL_SHA256:
                raise SystemExit(f"SHA-256 inválido en {GEO_FULL}: {got}")
            print(f"geoBoundaries completo verificado: {GEO_FULL.name} ({got})")
        else:
            print(f"geoBoundaries completo ausente; descargue con --fetch-geometry desde {GEO_FULL_URL}")

    if args.fetch_sgr_hist:
        sgr_path, via = fetch_sgr_hist(from_dir=args.from_dir)
        print(f"SGR histórico OK ({via}): {sgr_path} (sha256={sha256_file(sgr_path)})")
    elif SGR_HIST_XLSX.exists():
        got = sha256_file(SGR_HIST_XLSX)
        if got != SGR_HIST_SHA256:
            raise SystemExit(f"SHA-256 inválido en {SGR_HIST_XLSX}: {got}")
        print(f"SGR histórico verificado: {SGR_HIST_XLSX.name} ({got})")
    else:
        print("SGR histórico ausente; descargue con --fetch-sgr-hist")

    res = verify_bronze()
    ok = sum(1 for v in res.values() if v)
    bad = [k for k, v in res.items() if not v]
    print(f"SHA256SUMS bronze: {ok}/{len(res)} archivos verificados")
    if bad:
        raise SystemExit(
            f"Faltan o difieren {len(bad)} archivos en data/bronze/ (recupere con `dvc pull data/bronze.dvc`): {bad[:5]}"
        )


if __name__ == "__main__":
    main()
