#!/usr/bin/env python3
"""Descarga la ventana ciega (>= 2026-08-31) a `data/bronze_blind/` sin sobrescribir `data/bronze/`.

- MIT (`services6.arcgis.com`): descarga y sanea en memoria (`build_mit_frame`) sin guardar JSON crudo en disco.
- Open-Meteo ERA5 (`archive-api.open-meteo.com`): precipitación diaria hasta la última fecha disponible.
- SGR (`sgrportal.gestionderiesgos.gob.ec`): reintenta con backoff hasta `--max-wait-seconds` (default 10800 s = 3 h).
  Registra cada intento con fecha/hora exacta en `mlflow/evidence/blind_fetch_log.json`.

Uso:
    python scripts/fetch_blind_window.py [--max-wait-seconds 10800] [--interval-seconds 900]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd  # noqa: E402

from taller1.config import EVIDENCE, FORBIDDEN_COLUMNS, SILVER_CANTONES  # noqa: E402
from taller1.data.bronze import build_mit_frame  # noqa: E402
from taller1.data.silver import KEEP, RAIN_BATCH, RAIN_URL  # noqa: E402

BLIND_BRONZE = _ROOT / "data" / "bronze_blind"
LOG_PATH = EVIDENCE / "blind_fetch_log.json"
SGR_QUERY_URL = (
    "https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/Hosted/EVENT_ADV_HOST/FeatureServer/0/query"
)
MIT_QUERY_URL = (
    "https://services6.arcgis.com/7VeuPjsMUY1CwfEq/arcgis/rest/services/Eventos_Adversos/FeatureServer/0/query"
)
BLIND_START = "2026-08-31"
TZ_ECU = timezone(timedelta(hours=-5))


def _now_dict() -> dict:
    utc = datetime.now(timezone.utc)
    return {
        "utc": utc.isoformat(timespec="seconds"),
        "ect": utc.astimezone(TZ_ECU).isoformat(timespec="seconds"),
    }


def _save_log(log_data: dict) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _get_json(url: str, params: dict, timeout: int = 30) -> dict:
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "usfq-mlops-taller2/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_mit_blind() -> dict:
    out_csv = BLIND_BRONZE / "mit" / "mit_blind_sanitized.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    features = []
    offset = 0
    page_size = 1000
    while True:
        data = _get_json(
            MIT_QUERY_URL,
            {
                "where": f"fecha_en_que_ocurri_el_evento >= TIMESTAMP '{BLIND_START} 00:00:00'",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "json",
            },
            timeout=30,
        )
        if "error" in data:
            raise RuntimeError(f"Error MIT ArcGIS: {data['error']}")
        batch = data.get("features", [])
        features.extend(batch)
        if not data.get("exceededTransferLimit") and len(batch) < page_size:
            break
        offset += len(batch)

    df = build_mit_frame({"features": features}) if features else pd.DataFrame(
        columns=["objectid", "fecha_evento", "zonal", "provincia", "tipo_de_evento",
                 "distancia_afectacion_m", "lon", "lat", "tramo", "restringida"]
    )
    assert not (set(df.columns) & set(FORBIDDEN_COLUMNS))
    df.to_csv(out_csv, index=False, encoding="utf-8")
    return {"filas_descargadas": len(df), "archivo": str(out_csv.relative_to(_ROOT))}


def fetch_open_meteo_blind(end_date: str) -> dict:
    cant = pd.read_csv(SILVER_CANTONES, keep_default_na=False)
    rain_dir = BLIND_BRONZE / "open_meteo"
    rain_dir.mkdir(parents=True, exist_ok=True)
    n_files = 0
    for b in range(0, len(cant), RAIN_BATCH):
        f = rain_dir / f"lote_{b:04d}.json"
        if f.exists():
            n_files += 1
            continue
        sub = cant.iloc[b : b + RAIN_BATCH]
        params = {
            "latitude": ",".join(map(str, sub["lat_c"].tolist())),
            "longitude": ",".join(map(str, sub["lon_c"].tolist())),
            "start_date": BLIND_START,
            "end_date": end_date,
            "daily": "precipitation_sum",
            "timezone": "America/Guayaquil",
        }
        qs = urllib.parse.urlencode(params)
        for attempt in range(6):
            try:
                with urllib.request.urlopen(f"{RAIN_URL}?{qs}", timeout=90) as r:
                    res = json.loads(r.read().decode("utf-8"))
                f.write_text(json.dumps(res), encoding="utf-8")
                n_files += 1
                time.sleep(4)
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(65 * (attempt + 1))
                else:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt == 5:
                    raise
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"Open-Meteo falló tras 6 intentos en {f.name}")
    return {"lotes": n_files, "start_date": BLIND_START, "end_date": end_date}


def try_fetch_sgr_blind() -> dict:
    sgr_dir = BLIND_BRONZE / "sgr"
    sgr_dir.mkdir(parents=True, exist_ok=True)
    fields = ",".join(KEEP)
    offset = 0
    page_size = 2000
    total = 0
    page = 0
    while True:
        data = _get_json(
            SGR_QUERY_URL,
            {
                "where": f"fechadelevento >= TIMESTAMP '{BLIND_START} 00:00:00'",
                "outFields": fields,
                "returnGeometry": "false",
                "orderByFields": "objectid ASC",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "json",
            },
            timeout=25,
        )
        if "error" in data:
            raise RuntimeError(f"Error SGR ArcGIS: {data['error']}")
        batch = data.get("features", [])
        out_f = sgr_dir / f"p{page}.json"
        out_f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        total += len(batch)
        page += 1
        if not data.get("exceededTransferLimit") and len(batch) < page_size:
            break
        offset += len(batch)
    return {"filas": total, "paginas": page}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-wait-seconds", type=int, default=10800)
    ap.add_argument("--interval-seconds", type=int, default=900)
    args = ap.parse_args()

    end_date = (datetime.now(TZ_ECU).date() - timedelta(days=1)).isoformat()
    log_data = {
        "inicio": _now_dict(),
        "blind_start": BLIND_START,
        "end_date": end_date,
        "max_wait_seconds": args.max_wait_seconds,
        "status": "EN_PROGRESO",
        "mit": None,
        "open_meteo": None,
        "sgr_intentos": [],
    }
    _save_log(log_data)

    print("Descargando MIT ventana ciega (>= 2026-08-31)...", flush=True)
    log_data["mit"] = fetch_mit_blind()
    _save_log(log_data)
    print("MIT OK:", log_data["mit"], flush=True)

    print(f"Descargando Open-Meteo ERA5 ({BLIND_START}..{end_date})...", flush=True)
    log_data["open_meteo"] = fetch_open_meteo_blind(end_date)
    _save_log(log_data)
    print("Open-Meteo OK:", log_data["open_meteo"], flush=True)

    start_mono = time.monotonic()
    backoff_schedule = [300, 600, args.interval_seconds]  # 5m, 10m, luego cada interval_seconds (15m)
    attempt_idx = 0
    while True:
        attempt_idx += 1
        ts = _now_dict()
        try:
            res = try_fetch_sgr_blind()
            log_data["sgr_intentos"].append({"intento": attempt_idx, **ts, "ok": True, "resultado": res})
            log_data["status"] = "COMPLETO"
            log_data["fin"] = _now_dict()
            _save_log(log_data)
            print(f"[intento {attempt_idx} @ {ts['ect']}] SGR OK: {res}", flush=True)
            return
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            log_data["sgr_intentos"].append({"intento": attempt_idx, **ts, "ok": False, "error": err_msg})
            _save_log(log_data)
            print(f"[intento {attempt_idx} @ {ts['ect']}] SGR fallo: {err_msg}", flush=True)

        elapsed = time.monotonic() - start_mono
        remaining = args.max_wait_seconds - elapsed
        if remaining <= 0:
            log_data["status"] = "BLOQUEADO"
            log_data["fin"] = _now_dict()
            _save_log(log_data)
            print("SGR sigue caída tras agotar el tiempo máximo de reintentos. BLOQUEADO.", flush=True)
            raise SystemExit(2)

        wait_s = min(backoff_schedule[min(attempt_idx - 1, len(backoff_schedule) - 1)], remaining)
        print(f"Esperando {int(wait_s)}s antes del siguiente reintento a SGR...", flush=True)
        time.sleep(wait_s)


if __name__ == "__main__":
    main()
