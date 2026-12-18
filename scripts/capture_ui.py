#!/usr/bin/env python3
"""Capturas de la UI de MLflow servida en local desde mlflow/tracking (ver README). Requiere playwright + chromium.
Uso: python scripts/capture_ui.py [http://127.0.0.1:5055]
"""
import csv
import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "mlflow" / "evidence" / "figures"
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5055"
req = urllib.request.Request(f"{BASE}/api/2.0/mlflow/experiments/get-by-name?experiment_name=taller1-entrega-panel")
EXP = json.loads(urllib.request.urlopen(req).read())["experiment"]["experiment_id"]
rows = list(csv.DictReader(open(ROOT / "mlflow" / "evidence" / "comparison.csv", encoding="utf-8")))
ids = [r["run_id"] for r in rows if r["stage"] in ("sweep", "finalist")]
FIG.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/sbin/chromium", args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1700, "height": 950})
    pg.goto(f"{BASE}/#/experiments/{EXP}/runs"); pg.wait_for_timeout(6000)
    pg.screenshot(path=str(FIG / "mlflow_ui_runs_list.png"))
    q = json.dumps(ids).replace(" ", "")
    pg.goto(f'{BASE}/#/compare-runs?runs={q}&experiments=["{EXP}"]'); pg.wait_for_timeout(6000)
    pg.screenshot(path=str(FIG / "mlflow_ui_compare_runs.png"), full_page=True)
    pg.goto(f"{BASE}/#/models/afectacion-vial-canton-semana"); pg.wait_for_timeout(5000)
    pg.screenshot(path=str(FIG / "mlflow_ui_registered_model.png"))
    b.close()
print("capturas en", FIG)
