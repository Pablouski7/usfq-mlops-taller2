"""Candidato final: reajuste en train+val, evaluación ÚNICA en test (con líneas base e IC por bootstrap de semanas),
registro `afectacion-vial-canton-semana` con alias `candidate`. Se niega a repetir sin --force.
ADVERTENCIA: el periodo de prueba ya se evaluó en la iteración 3 (tag v-iteraciones-completas); no es una evaluación ciega.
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

from taller1.config import ALIAS, EVIDENCE, EXPERIMENT, REGISTERED_MODEL, SEED, TOP_K
from taller1.data.gold import FEATURES_MAIN, TARGET, load_gold
from taller1.models.baselines import Climatology, persistence_score
from taller1.models.metrics import ap_by_region, boot_ci, metrics, precision_at_k_weekly
from taller1.models.pipelines import build_pipeline, to_float
from taller1.serve.contract import probability_model_options
from taller1.tracking import data_hashes, log_datasets, log_eval_artifacts, require_tracking_uri, tags

ADVERTENCIA = ("El periodo de prueba (2026-05..2026-08) ya se evaluó una vez en la iteración 3 "
               "(tag v-iteraciones-completas): esta evaluación no es ciega. No se ajustó nada después de verla.")


def _section(y, p, df):
    return {**metrics(y, p, "test_"), f"test_precision_at_{TOP_K}": precision_at_k_weekly(df, p, TOP_K),
            "ap_ic95": boot_ci(df, p)}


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
    panel = load_gold()
    trva = panel[panel["particion"].isin(["train", "val"])].copy()
    te = panel[panel["particion"] == "test"].copy()          # única vez que se usa
    y_te = te[TARGET].to_numpy().astype(int)
    pipe = build_pipeline(fam, FEATURES_MAIN, **params)
    Xtv, Xte = to_float(trva, FEATURES_MAIN), to_float(te, FEATURES_MAIN)
    t = time.perf_counter()
    pipe.fit(Xtv, trva[TARGET].astype(int))
    fit_s = time.perf_counter() - t
    p = pipe.predict_proba(Xte)[:, 1]
    p_per, p_clim = persistence_score(te), Climatology().fit(trva).score(te)
    res = {"candidato": name, "seleccion_run_id": sel["run_id"], "family": fam, "params": params,
           "modelo": {**_section(y_te, p, te), "ap_por_region": ap_by_region(te, p)},
           "persistencia": _section(y_te, p_per, te), "climatologia": _section(y_te, p_clim, te),
           "n_test": int(len(te)), "pos_test": int(y_te.sum()), "semanas_test": int(te["semana"].nunique()),
           "prevalencia_por_particion": {k: float(v) for k, v in panel[panel["particion"].isin(["train", "val", "test"])]
                                         .groupby("particion")[TARGET].mean().items()},
           "advertencia": ADVERTENCIA}
    with mlflow.start_run(run_name=f"final-{name}") as run:
        mlflow.set_tags(tags("final-test-once", {"model_family": fam, "source_run_id": sel["run_id"],
                                                  "evaluacion": "no ciega (test visto en iteración 3)"}))
        mlflow.log_params({"seed": SEED, "python": platform.python_version(), "sklearn": sklearn.__version__,
                           "model_family": fam, "fitted_on": "train+val", "n_fit": len(trva), "n_test": len(te),
                           "pos_test": int(y_te.sum()), "features": ",".join(FEATURES_MAIN),
                           **{f"clf__{k}": str(v) for k, v in params.items()},
                           **{f"sha256_{k}": v for k, v in data_hashes().items()}})
        log_datasets({"train+val": trva, "test": te})
        flat = {"fit_time_s": fit_s}
        for prefix, section in (("", res["modelo"]), ("persistencia_", res["persistencia"]),
                                ("climatologia_", res["climatologia"])):
            flat.update({f"{prefix}{k}": v for k, v in section.items() if isinstance(v, float)})
            flat[f"{prefix}test_ap_ic95_lo"], flat[f"{prefix}test_ap_ic95_hi"] = section["ap_ic95"]
        flat.update({f"test_ap_region_{r}": v for r, v in res["modelo"]["ap_por_region"].items() if np.isfinite(v)})
        mlflow.log_metrics(flat)
        log_eval_artifacts(te, y_te, p, "test")
        opts = probability_model_options(pipe, Xtv)
        mlflow.log_param("skops_trusted_types", ",".join(opts["skops_trusted_types"]))
        info = mlflow.sklearn.log_model(pipe, name="model", **opts)
        mlflow.set_tag("model_uri", info.model_uri)
        mv = mlflow.register_model(info.model_uri, REGISTERED_MODEL)
        client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, mv.version)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "candidato", name)
        client.set_model_version_tag(REGISTERED_MODEL, mv.version, "evaluation_run_id", run.info.run_id)
        res["run_id"], res["model_version"] = run.info.run_id, mv.version
        mlflow.log_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), "test_once.json")
    (EVIDENCE / "test_once.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(f"registrado {REGISTERED_MODEL} v{mv.version} alias {ALIAS} (run {run.info.run_id})")


if __name__ == "__main__":
    main()
