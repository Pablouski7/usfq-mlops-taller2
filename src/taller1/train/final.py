"""Candidato final: reajuste en train+val, calibración Platt temporal, evaluación ÚNICA en test
(con líneas base e IC por bootstrap de semanas), registro `afectacion-vial-canton-semana` con alias `candidate`.
Se niega a repetir sin --force.
ADVERTENCIA: el periodo de prueba (2026-05..2026-08) ya se evaluó en el Taller 1 iteración 3; no es una evaluación ciega.
Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.train.final
"""
import argparse
import json
import platform
import time

import mlflow
import numpy as np
import sklearn
from mlflow import MlflowClient

from taller1.config import ALIAS, CALIB_FRAC, EVIDENCE, EXPERIMENT, REGISTERED_MODEL, SEED, TOP_K
from taller1.data.gold import TARGET, load_gold
from taller1.models.baselines import Climatology, persistence_score
from taller1.models.calibration import apply_platt, fit_temporal_platt
from taller1.models.metrics import ap_by_region, boot_ci, metrics, precision_at_k_weekly
from taller1.models.pipelines import build_pipeline, to_float
from taller1.serve.contract import probability_model_options
from taller1.tracking import data_hashes, log_datasets, log_eval_artifacts, require_tracking_uri, tags
from taller1.train.common import DEFAULT_FEATURES

ADVERTENCIA = (
    "El periodo de prueba (2026-05..2026-08) ya se evaluó una vez en el Taller 1 iteración 3 "
    "(tag v-iteraciones-completas): esta evaluación no es ciega y sufre caída mecánica de prevalencia 4.90x "
    "(0.1323 en val -> 0.0270 en test). El modelo se eligió exclusivamente por CV temporal sobre train+val."
)


def _section(y, p, df):
    return {
        **metrics(y, p, "test_"),
        f"test_precision_at_{TOP_K}": precision_at_k_weekly(df, p, TOP_K),
        "ap_ic95": boot_ci(df, p),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="repetir la evaluación en test")
    force = ap.parse_args().force
    require_tracking_uri()
    sel = json.loads((EVIDENCE / "selection.json").read_text(encoding="utf-8"))
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    prev = client.search_runs([exp.experiment_id], "tags.stage = 'final-test-once'")
    if prev and not force:
        raise SystemExit(f"Ya existe evaluación en test ({prev[0].info.run_id}); use --force para repetir.")

    fam, params, name = sel["family"], sel["params"], sel["run"]
    feats = list(sel.get("features") or DEFAULT_FEATURES[fam])

    panel = load_gold()
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    te = panel[panel["particion"] == "test"].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    y_tv = trva[TARGET].to_numpy().astype(int)
    y_te = te[TARGET].to_numpy().astype(int)

    def make():
        return build_pipeline(fam, feats, **params)

    Xtv, Xte = to_float(trva, feats), to_float(te, feats)
    platt_a, platt_b = fit_temporal_platt(make, Xtv, y_tv, calib_frac=CALIB_FRAC)

    pipe = make()
    t = time.perf_counter()
    pipe.fit(Xtv, y_tv)
    fit_s = time.perf_counter() - t

    p_raw = pipe.predict_proba(Xte)[:, 1]
    p_cal = apply_platt(p_raw, platt_a, platt_b)

    p_per, p_clim = persistence_score(te), Climatology().fit(trva).score(te)
    res = {
        "candidato": name,
        "seleccion_run_id": sel["run_id"],
        "family": fam,
        "params": params,
        "features": feats,
        "n_features": len(feats),
        "platt_a": platt_a,
        "platt_b": platt_b,
        "calib_frac": CALIB_FRAC,
        "modelo": {**_section(y_te, p_cal, te), "ap_por_region": ap_by_region(te, p_cal)},
        "modelo_sin_calibrar": {**_section(y_te, p_raw, te), "ap_por_region": ap_by_region(te, p_raw)},
        "persistencia": _section(y_te, p_per, te),
        "climatologia": _section(y_te, p_clim, te),
        "n_test": int(len(te)),
        "pos_test": int(y_te.sum()),
        "semanas_test": int(te["semana"].nunique()),
        "prevalencia_por_particion": {
            k: float(v)
            for k, v in panel[panel["particion"].isin(["train", "val", "test"])]
            .groupby("particion")[TARGET]
            .mean()
            .items()
        },
        "advertencia": ADVERTENCIA,
    }
    features_json = json.dumps(feats)
    with mlflow.start_run(run_name=f"final-{name}") as run:
        mlflow.set_tags(
            tags(
                "final-test-once",
                {
                    "model_family": fam,
                    "source_run_id": sel["run_id"],
                    "evaluacion": "no ciega (test visto en Taller 1 iteracion 3)",
                    "features_json": features_json,
                },
            )
        )
        mlflow.log_params({
            "seed": SEED,
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "model_family": fam,
            "fitted_on": "train+val",
            "n_fit": len(trva),
            "n_test": len(te),
            "pos_test": int(y_te.sum()),
            "features": ",".join(feats),
            "features_json": features_json,
            "n_features": len(feats),
            "calib_frac": CALIB_FRAC,
            "platt_a": round(platt_a, 8),
            "platt_b": round(platt_b, 8),
            **{f"clf__{k}": str(v) for k, v in params.items()},
            **{f"sha256_{k}": v for k, v in data_hashes().items()},
        })
        log_datasets({"train+val": trva, "test": te}, features=feats)
        flat = {"fit_time_s": fit_s, "platt_a": platt_a, "platt_b": platt_b}
        for prefix, section in (
            ("", res["modelo"]),
            ("raw_", res["modelo_sin_calibrar"]),
            ("persistencia_", res["persistencia"]),
            ("climatologia_", res["climatologia"]),
        ):
            flat.update({f"{prefix}{k}": v for k, v in section.items() if isinstance(v, float)})
            flat[f"{prefix}test_ap_ic95_lo"], flat[f"{prefix}test_ap_ic95_hi"] = section["ap_ic95"]
        flat.update({f"test_ap_region_{r}": v for r, v in res["modelo"]["ap_por_region"].items() if np.isfinite(v)})
        mlflow.log_metrics({k: float(v) for k, v in flat.items() if np.isfinite(v)})
        log_eval_artifacts(te, y_te, p_cal, "test")
        opts = probability_model_options(pipe, Xtv)
        mlflow.log_param("skops_trusted_types", ",".join(opts["skops_trusted_types"]))
        info = mlflow.sklearn.log_model(pipe, name="model", **opts)
        mlflow.set_tag("model_uri", info.model_uri)
        mv = mlflow.register_model(info.model_uri, REGISTERED_MODEL)
        client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, mv.version)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "candidato", name)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "evaluation_run_id", run.info.run_id)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "platt_a", repr(platt_a))
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "platt_b", repr(platt_b))
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "calib_frac", repr(CALIB_FRAC))
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "features_json", features_json)
        res["run_id"], res["model_version"] = run.info.run_id, mv.version
        mlflow.log_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), "test_once.json")

    (EVIDENCE / "test_once.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(f"registrado {REGISTERED_MODEL} v{mv.version} alias {ALIAS} (run {run.info.run_id})")


if __name__ == "__main__":
    main()
