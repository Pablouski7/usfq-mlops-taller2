"""Evaluación única con lock del test ciego (2022-2023) y test externo (2025-2026 SGR-only), y registro v2 @challenger.

Requisitos antes de correr:
1. `mlflow/evidence/hist_selection.json` generado por `hist_select.py`.
2. Código congelado y commiteado antes de correr el test ciego.
3. No existe `mlflow/evidence/hist_test.lock` ni `mlflow/evidence/ext_test.lock`.
Uso:
    MLFLOW_TRACKING_URI=http://127.0.0.1:5055 PYTHONPATH=.:src python -m taller1.train.hist_final
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

from scripts.season_breakdown import _group_metrics  # noqa: E402
from taller1.config import (  # noqa: E402
    ALIAS,
    ALIAS_CHALLENGER,
    CALIB_FRAC,
    EVIDENCE,
    EXPERIMENT_HIST,
    GOLD_PANEL_EXT,
    REGISTERED_MODEL,
    SEED,
    TOP_K,
)
from taller1.data.gold import load_gold  # noqa: E402
from taller1.data.gold_hist import TARGET_HIST, load_gold_ext, load_gold_hist  # noqa: E402
from taller1.models.baselines import Climatology, persistence_score  # noqa: E402
from taller1.models.calibration import apply_platt, fit_temporal_platt  # noqa: E402
from taller1.models.metrics import ap_by_region, boot_ci, metrics, precision_at_k_weekly  # noqa: E402
from taller1.models.pipelines import build_pipeline, to_float  # noqa: E402
from taller1.serve.contract import probability_model_options  # noqa: E402
from taller1.tracking import hist_data_hashes, log_datasets, log_eval_artifacts, require_tracking_uri  # noqa: E402
from taller1.train.hist_select import HIST_DEFAULT_FEATURES, _hist_tags  # noqa: E402
from taller1.utils import seed_everything, sha256_file  # noqa: E402

HIST_LOCK = EVIDENCE / "hist_test.lock"
EXT_LOCK = EVIDENCE / "ext_test.lock"


def _eval_block(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, prefix: str = "test_") -> dict:
    d = df.copy()
    d["estacion"] = np.where(d["lluviosa"] == 1.0, "lluviosa", "seca")
    d["anio"] = (pd.to_datetime(d["semana"]) + pd.Timedelta(days=3)).dt.year
    return {
        **metrics(y, p, prefix),
        f"{prefix}precision_at_{TOP_K}": precision_at_k_weekly(d, p, TOP_K, target=TARGET_HIST),
        "ap_ic95": list(boot_ci(d, p, target=TARGET_HIST)),
        "ap_por_region": ap_by_region(d, p, target=TARGET_HIST),
        "por_estacion": _group_metrics(d, p, "estacion", target=TARGET_HIST),
        "por_region": _group_metrics(d, p, "region", target=TARGET_HIST),
        "por_estacion_region": _group_metrics(d, p, ["estacion", "region"], target=TARGET_HIST),
        "por_anio": _group_metrics(d, p, "anio", target=TARGET_HIST),
    }


def _eval_v1_on_2026_test_sgr_only(client: MlflowClient, ext_te: pd.DataFrame, p_v2_ext: np.ndarray) -> dict:
    """Evalúa v1 (@candidate, sin reentrenar) vs v2 sobre 2026-05..2026-08 con la etiqueta SGR-only."""
    panel_v1 = load_gold()
    te_v1 = panel_v1[panel_v1["particion"] == "test"].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    mv_v1 = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS)
    eval_v1 = client.get_run(mv_v1.tags.get("evaluation_run_id", mv_v1.run_id))
    feats_v1 = [c for c in eval_v1.data.params["features"].split(",") if c]
    a1 = float(mv_v1.tags.get("platt_a", eval_v1.data.params["platt_a"]))
    b1 = float(mv_v1.tags.get("platt_b", eval_v1.data.params["platt_b"]))
    pipe_v1 = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@{ALIAS}")
    p_v1 = apply_platt(pipe_v1.predict_proba(to_float(te_v1, feats_v1))[:, 1], a1, b1)

    te_v1 = te_v1.copy()
    te_v1[TARGET_HIST] = (te_v1["n_vial"] > 0).astype(float)

    # Alinear v2 exactamente a las mismas (canton_id, semana) de test v1 (220 cantones x 17 semanas)
    v2_df = ext_te[["canton_id", "semana", "region", "lluviosa", TARGET_HIST]].copy()
    v2_df["p_v2"] = p_v2_ext
    aligned = te_v1[["canton_id", "semana", "region", "lluviosa", TARGET_HIST]].merge(
        v2_df[["canton_id", "semana", "p_v2", TARGET_HIST]],
        on=["canton_id", "semana"],
        suffixes=("_v1", "_v2"),
    )
    assert len(aligned) == len(te_v1)
    assert (aligned[f"{TARGET_HIST}_v1"] == aligned[f"{TARGET_HIST}_v2"]).all()

    y_sgr = aligned[f"{TARGET_HIST}_v1"].to_numpy().astype(int)
    p_v2_sub = aligned["p_v2"].to_numpy(float)
    return {
        "periodo": "2026-05-04..2026-08-24",
        "cantones_comunes": int(te_v1["canton_id"].nunique()),
        "filas": int(len(te_v1)),
        "positivos_sgr_only": int(y_sgr.sum()),
        "prevalencia_sgr_only": float(np.mean(y_sgr)),
        "v1_candidate": _eval_block(te_v1, y_sgr, p_v1, prefix="ext26_"),
        "v2_challenger": _eval_block(te_v1, y_sgr, p_v2_sub, prefix="ext26_"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="forzar re-evaluación ignorando locks")
    force = ap.parse_args().force

    seed_everything(SEED)
    require_tracking_uri(EXPERIMENT_HIST)
    if (HIST_LOCK.exists() or EXT_LOCK.exists()) and not force:
        raise SystemExit(f"Ya existe lock ({HIST_LOCK} / {EXT_LOCK}); evaluación prohibida por segunda vez.")

    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT_HIST)
    prev = client.search_runs([exp.experiment_id], "tags.stage = 'final-test-once'")
    if prev and not force:
        raise SystemExit(f"Ya existe final-test-once en MLflow ({prev[0].info.run_id}); use --force para repetir.")

    sel = json.loads((EVIDENCE / "hist_selection.json").read_text(encoding="utf-8"))
    fam, params, name = sel["family"], sel["params"], sel["run"]
    feats = list(sel.get("features") or HIST_DEFAULT_FEATURES[fam])

    panel = load_gold_hist()
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    te = panel[panel["particion"] == "test"].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    y_tv = trva[TARGET_HIST].to_numpy().astype(int)
    y_te = te[TARGET_HIST].to_numpy().astype(int)

    def make():
        return build_pipeline(fam, feats, **params)

    Xtv = to_float(trva, feats, dtype="float32")
    Xte = to_float(te, feats, dtype="float32")
    platt_a, platt_b = fit_temporal_platt(make, Xtv, y_tv, calib_frac=CALIB_FRAC)

    pipe = make()
    t0 = time.perf_counter()
    pipe.fit(Xtv, y_tv)
    fit_s = time.perf_counter() - t0

    p_raw = pipe.predict_proba(Xte)[:, 1]
    p_cal = apply_platt(p_raw, platt_a, platt_b)

    p_per = persistence_score(te)
    clim = Climatology(target=TARGET_HIST, freq_col="iso_week").fit(trva)
    p_clim = clim.score(te)

    # Prevalencia 2022-2023 post-lock por año y estación
    te_prev = te.copy()
    thu_te = pd.to_datetime(te_prev["semana"]) + pd.Timedelta(days=3)
    te_prev["anio"] = thu_te.dt.year
    te_prev["estacion"] = np.where(te_prev["lluviosa"] == 1.0, "lluviosa", "seca")
    prev_22_23 = [
        {
            "anio": int(yr),
            "estacion": est,
            "filas": int(len(g)),
            "positivos": int(g[TARGET_HIST].sum()),
            "prevalencia": round(float(g[TARGET_HIST].mean()), 4),
        }
        for (yr, est), g in te_prev.groupby(["anio", "estacion"])
    ]

    hist_res = {
        "modelo_nombre": name,
        "seleccion_run_id": sel["run_id"],
        "family": fam,
        "params": params,
        "features": feats,
        "n_features": len(feats),
        "fitted_on": "train+val (2010-2021)",
        "platt_a": platt_a,
        "platt_b": platt_b,
        "calib_frac": CALIB_FRAC,
        "n_test": int(len(te)),
        "pos_test": int(y_te.sum()),
        "semanas_test": int(te["semana"].nunique()),
        "prevalencia_por_particion": {
            k: float(v)
            for k, v in panel.groupby("particion")[TARGET_HIST].mean().items()
        },
        "prevalencia_2022_2023_por_anio_estacion": prev_22_23,
        "modelo": _eval_block(te, y_te, p_cal, prefix="test_"),
        "modelo_sin_calibrar": _eval_block(te, y_te, p_raw, prefix="test_"),
        "persistencia": _eval_block(te, y_te, p_per, prefix="test_"),
        "climatologia": _eval_block(te, y_te, p_clim, prefix="test_"),
    }

    # --- Test externo 2025-2026 (SGR-only, una sola vez)
    ext_panel = load_gold_ext()
    ext_te = ext_panel[ext_panel["particion"] == "external_test"].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    y_ext = ext_te[TARGET_HIST].to_numpy().astype(int)
    X_ext = to_float(ext_te, feats, dtype="float32")
    p_ext_raw = pipe.predict_proba(X_ext)[:, 1]
    p_ext_cal = apply_platt(p_ext_raw, platt_a, platt_b)
    p_ext_per = persistence_score(ext_te)
    p_ext_clim = clim.score(ext_te)

    v2_vs_v1_2026 = _eval_v1_on_2026_test_sgr_only(client, ext_te, p_ext_cal)

    ext_res = {
        "modelo_nombre": name,
        "fitted_on": "train+val (2010-2021)",
        "sha256_gold_ext": sha256_file(GOLD_PANEL_EXT),
        "n_ext": int(len(ext_te)),
        "pos_ext": int(y_ext.sum()),
        "semanas_ext": int(ext_te["semana"].nunique()),
        "desde": str(ext_te["semana"].min().date()),
        "hasta": str(ext_te["semana"].max().date()),
        "modelo": _eval_block(ext_te, y_ext, p_ext_cal, prefix="ext_"),
        "modelo_sin_calibrar": _eval_block(ext_te, y_ext, p_ext_raw, prefix="ext_"),
        "persistencia": _eval_block(ext_te, y_ext, p_ext_per, prefix="ext_"),
        "climatologia": _eval_block(ext_te, y_ext, p_ext_clim, prefix="ext_"),
        "comparacion_2026_05_a_08_sgr_only": v2_vs_v1_2026,
    }

    features_json = json.dumps(feats)
    with mlflow.start_run(run_name=f"final-hist-{name}") as run:
        mlflow.set_tags(
            _hist_tags(
                "final-test-once",
                {
                    "model_family": fam,
                    "source_run_id": sel["run_id"],
                    "evaluacion": "test ciego 2022-2023 + test externo 2025-2026 (lock)",
                    "features_json": features_json,
                },
            )
        )
        mlflow.log_params({
            "seed": SEED,
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "model_family": fam,
            "fitted_on": "train+val (2010-2021)",
            "n_fit": len(trva),
            "n_test": len(te),
            "pos_test": int(y_te.sum()),
            "n_ext": len(ext_te),
            "pos_ext": int(y_ext.sum()),
            "features": ",".join(feats),
            "features_json": features_json,
            "n_features": len(feats),
            "calib_frac": CALIB_FRAC,
            "platt_a": round(platt_a, 8),
            "platt_b": round(platt_b, 8),
            **{f"clf__{k}": str(v) for k, v in params.items()},
            **{f"sha256_{k}": v for k, v in hist_data_hashes().items()},
            "sha256_gold_ext": sha256_file(GOLD_PANEL_EXT),
        })
        log_datasets({"train+val": trva, "test": te, "external_test": ext_te}, features=feats, target=TARGET_HIST)

        flat = {"fit_time_s": fit_s, "platt_a": platt_a, "platt_b": platt_b}
        for prefix, section in (
            ("", hist_res["modelo"]),
            ("raw_", hist_res["modelo_sin_calibrar"]),
            ("persistencia_", hist_res["persistencia"]),
            ("climatologia_", hist_res["climatologia"]),
            ("", ext_res["modelo"]),
        ):
            flat.update({f"{prefix}{k}": v for k, v in section.items() if isinstance(v, float)})
            ic_key = "test_ap_ic95" if any(k.startswith("test_") for k in section) else "ext_ap_ic95"
            flat[f"{prefix}{ic_key}_lo"], flat[f"{prefix}{ic_key}_hi"] = section["ap_ic95"]
        mlflow.log_metrics({k: float(v) for k, v in flat.items() if np.isfinite(v)})

        log_eval_artifacts(te, y_te, p_cal, "test", target=TARGET_HIST)
        log_eval_artifacts(ext_te, y_ext, p_ext_cal, "external_test", target=TARGET_HIST)

        opts = probability_model_options(pipe, Xtv.head(20))
        mlflow.log_param("skops_trusted_types", ",".join(opts["skops_trusted_types"]))
        info = mlflow.sklearn.log_model(pipe, name="model", **opts)
        mlflow.set_tag("model_uri", info.model_uri)

        mv = mlflow.register_model(info.model_uri, REGISTERED_MODEL)
        client.set_registered_model_alias(REGISTERED_MODEL, ALIAS_CHALLENGER, mv.version)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "data", "sgr_hist_2010_2023")
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "label", TARGET_HIST)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "candidato", name)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "evaluation_run_id", run.info.run_id)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "fitted_on", "train+val (2010-2021)")
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "platt_a", repr(platt_a))
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "platt_b", repr(platt_b))
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "calib_frac", repr(CALIB_FRAC))
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "features_json", features_json)

        hist_res["run_id"] = ext_res["run_id"] = run.info.run_id
        hist_res["model_version"] = ext_res["model_version"] = str(mv.version)
        mlflow.log_text(json.dumps(hist_res, indent=2, ensure_ascii=False, default=str), "hist_test_once.json")
        mlflow.log_text(json.dumps(ext_res, indent=2, ensure_ascii=False, default=str), "ext_test_once.json")

    (EVIDENCE / "hist_test_once.json").write_text(
        json.dumps(hist_res, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (EVIDENCE / "ext_test_once.json").write_text(
        json.dumps(ext_res, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    HIST_LOCK.write_text(json.dumps({"locked_at_utc": now_utc, "run_id": hist_res["run_id"], "model_version": mv.version}), encoding="utf-8")
    EXT_LOCK.write_text(json.dumps({"locked_at_utc": now_utc, "run_id": ext_res["run_id"], "model_version": mv.version}), encoding="utf-8")

    print(f"registrado {REGISTERED_MODEL} v{mv.version} alias {ALIAS_CHALLENGER} (run {run.info.run_id})")
    print(f"TEST CIEGO 2022-2023: AP={hist_res['modelo']['test_average_precision']:.4f} "
          f"IC95={hist_res['modelo']['ap_ic95']} AUC={hist_res['modelo']['test_roc_auc']:.4f} "
          f"O/E={hist_res['modelo']['test_oe']:.4f} ECE={hist_res['modelo']['test_ece']:.4f} "
          f"p@10={hist_res['modelo']['test_precision_at_10']:.4f}")
    print(f"TEST EXTERNO 2025-2026: AP={ext_res['modelo']['ext_average_precision']:.4f} "
          f"IC95={ext_res['modelo']['ap_ic95']} AUC={ext_res['modelo']['ext_roc_auc']:.4f} "
          f"O/E={ext_res['modelo']['ext_oe']:.4f} ECE={ext_res['modelo']['ext_ece']:.4f} "
          f"p@10={ext_res['modelo']['ext_precision_at_10']:.4f}")
    print(f"2026-05..08 SGR-only: v2 AP={v2_vs_v1_2026['v2_challenger']['ext26_average_precision']:.4f} "
          f"vs v1 AP={v2_vs_v1_2026['v1_candidate']['ext26_average_precision']:.4f}")


if __name__ == "__main__":
    main()
