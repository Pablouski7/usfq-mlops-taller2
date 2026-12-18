"""Barrido: 2 líneas base + 6 modelos (3 Random Forest, 3 HistGradientBoosting) en MLflow. Solo train/val.
Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.train.sweep
"""
import mlflow
import numpy as np

from taller1.config import SEED, TOP_K
from taller1.data.gold import TARGET
from taller1.models.baselines import Climatology, persistence_score
from taller1.models.cv import baseline_cv
from taller1.models.metrics import ap_by_region, metrics, precision_at_k_weekly
from taller1.tracking import log_eval_artifacts, require_tracking_uri, tags
from taller1.train.common import common_params, log_model_run, selection_data
from taller1.utils import seed_everything

SPECS = [
    ("rf-n300-d8-leaf5", "rf", {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5}),
    ("rf-n300-d10-balanced", "rf", {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 3,
                                    "class_weight": "balanced_subsample"}),
    ("rf-n200-d6-leaf10", "rf", {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 10}),
    ("hgb-lr0.05-d3-i200", "hgb", {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200}),
    ("hgb-lr0.05-d3-i200-balanced", "hgb", {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200,
                                            "class_weight": "balanced"}),
    ("hgb-lr0.1-d5-i150-l2", "hgb", {"learning_rate": 0.1, "max_depth": 5, "max_iter": 150, "l2_regularization": 1.0}),
]


def log_baselines(tr, va, trva, splits):
    bcv = baseline_cv(trva, splits)
    y_va = va[TARGET].to_numpy().astype(int)
    clim = Climatology().fit(tr)
    for name, p in (("persistencia", persistence_score(va)), ("climatologia", clim.score(va))):
        with mlflow.start_run(run_name=f"baseline-{name}"):
            mlflow.set_tags(tags("baseline", {"model_family": name}))
            mlflow.log_params({**common_params(tr, va), "model_family": name, "complexity_rank": 0})
            m = metrics(y_va, p, "val_")
            m[f"val_precision_at_{TOP_K}"] = precision_at_k_weekly(va, p, TOP_K)
            m.update({f"val_ap_region_{r}": v for r, v in ap_by_region(va, p).items()})
            m.update({"cv_ap_mean": bcv[name]["ap_mean"], "cv_ap_std": bcv[name]["ap_std"],
                      "fit_time_s": 0.0, "model_size_mb": 0.0})
            mlflow.log_metrics({k: float(v) for k, v in m.items() if np.isfinite(v)})
            log_eval_artifacts(va, y_va, p, "val")
            print(f"baseline-{name:14s} val_AP={m['val_average_precision']:.4f} cv_AP={m['cv_ap_mean']:.4f}")


def main():
    seed_everything(SEED)
    require_tracking_uri()
    tr, va, trva, splits = selection_data()
    log_baselines(tr, va, trva, splits)
    for name, fam, params in SPECS:
        log_model_run(name, fam, params, "sweep", tr, va, trva, splits)


if __name__ == "__main__":
    main()
