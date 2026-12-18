"""Piezas compartidas por sweep.py y optimize.py: datos de selección y un run de modelo con todo lo que pide la rúbrica."""
import json
import platform
import time

import mlflow
import numpy as np
import sklearn
import skops.io as sio

from taller1.config import CV_SPLITS, SEED, TOP_K
from taller1.data.gold import FEATURES_MAIN, TARGET, load_gold
from taller1.models.cv import panel_cv, panel_cv_splits
from taller1.models.metrics import ap_by_region, metrics, precision_at_k_weekly
from taller1.models.pipelines import COMPLEXITY, build_pipeline, to_float
from taller1.serve.contract import probability_model_options
from taller1.tracking import data_hashes, log_datasets, log_eval_artifacts, tags


def selection_data():
    """train, val, train+val ordenado por semana y folds de CV. La partición de prueba no se usa aquí."""
    panel = load_gold()
    tr = panel[panel["particion"] == "train"].copy()
    va = panel[panel["particion"] == "val"].copy()
    trva = panel[panel["particion"].isin(["train", "val"])].sort_values(["semana", "canton_id"]).reset_index(drop=True)
    return tr, va, trva, panel_cv_splits(trva, CV_SPLITS)


def common_params(tr, va) -> dict:
    return {"seed": SEED, "python": platform.python_version(), "sklearn": sklearn.__version__,
            "mlflow": mlflow.__version__, "n_train": len(tr), "n_val": len(va),
            "pos_train": int(tr[TARGET].sum()), "pos_val": int(va[TARGET].sum()),
            "n_cantones": int(tr["canton_id"].nunique()), "cv_splits": CV_SPLITS,
            **{f"sha256_{k}": v for k, v in data_hashes().items()}}


def log_model_run(name, family, params, stage, tr, va, trva, splits, extra_tags=None, cv=None):
    """Run completo: nombre, hiperparámetros, semilla, hashes, métricas val+CV, tiempos, tags, artefactos,
    modelo (skops) con firma e input_example. Devuelve (run_id, métricas)."""
    feats = FEATURES_MAIN

    def make():
        return build_pipeline(family, feats, **params)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(tags(stage, {"model_family": family, **(extra_tags or {})}))
        mlflow.log_params({**common_params(tr, va), "model_family": family, "complexity_rank": COMPLEXITY[family],
                           "features": ",".join(feats), "n_features": len(feats),
                           "clf_params_json": json.dumps(params, sort_keys=True),
                           **{f"clf__{k}": str(v) for k, v in params.items()}})
        log_datasets({"train": tr, "validation": va})
        pipe = make()
        Xtr, Xva = to_float(tr, feats), to_float(va, feats)
        t = time.perf_counter()
        pipe.fit(Xtr, tr[TARGET].astype(int))
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        p = pipe.predict_proba(Xva)[:, 1]
        pred_s = time.perf_counter() - t
        y_va = va[TARGET].to_numpy().astype(int)
        m = metrics(y_va, p, "val_")
        m[f"val_precision_at_{TOP_K}"] = precision_at_k_weekly(va, p, TOP_K)
        m.update({f"val_ap_region_{r}": v for r, v in ap_by_region(va, p).items()})
        cv = cv or panel_cv(make, trva, feats, splits)
        m.update({"cv_ap_mean": cv["ap_mean"], "cv_ap_std": cv["ap_std"], "cv_roc_auc_mean": cv["auc_mean"],
                  "cv_brier_mean": cv["brier_mean"], "cv_time_s": cv["time_s"], "fit_time_s": fit_s,
                  "predict_time_s": pred_s, **{f"cv_ap_fold{i + 1}": v for i, v in enumerate(cv["ap_folds"])}})
        m["model_size_mb"] = len(sio.dumps(pipe)) / 1e6
        mlflow.log_metrics({k: float(v) for k, v in m.items() if np.isfinite(v)})
        opts = probability_model_options(pipe, Xva)
        mlflow.log_param("skops_trusted_types", ",".join(opts["skops_trusted_types"]))
        log_eval_artifacts(va, y_va, p, "val")
        mlflow.log_dict({"ap_folds": [float(v) for v in cv["ap_folds"]]}, "eval/cv_folds.json")
        info = mlflow.sklearn.log_model(pipe, name="model", **opts)
        mlflow.set_tag("model_uri", info.model_uri)
        print(f"{name:34s} val_AP={m['val_average_precision']:.4f} cv_AP={cv['ap_mean']:.4f}"
              f"+-{cv['ap_std']:.4f} fit={fit_s:.2f}s size={m['model_size_mb']:.1f}MB")
        return run.info.run_id, m
