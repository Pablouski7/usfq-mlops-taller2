"""Barrido: 2 líneas base + modelos por familia (RF, HGB, LogReg, Blend) en MLflow. Solo train/val.
Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.train.sweep
"""
import mlflow
import numpy as np

from taller1.config import SEED, TOP_K
from taller1.data.gold import (
    FEATURES_BLEND,
    FEATURES_F123,
    FEATURES_LR_STABLE,
    FEATURES_MAIN,
    TARGET,
)
from taller1.models.baselines import Climatology, persistence_score
from taller1.models.cv import baseline_cv
from taller1.models.metrics import ap_by_region, metrics, precision_at_k_weekly
from taller1.tracking import log_eval_artifacts, require_tracking_uri, tags
from taller1.train.common import common_params, log_model_run, selection_data
from taller1.utils import seed_everything

HGB_REG_PARAMS = {
    "learning_rate": 0.03,
    "max_depth": 3,
    "max_iter": 150,
    "min_samples_leaf": 20,
    "l2_regularization": 5.0,
}

HGB_TRIAL025_PARAMS = {
    "l2_regularization": 3.340178794037991,
    "learning_rate": 0.03663974235886527,
    "max_depth": 3,
    "max_iter": 125,
    "min_samples_leaf": 16,
}

SPECS = [
    ("rf-n300-d8-leaf5", "rf", {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5}, FEATURES_MAIN),
    ("rf-n200-d6-leaf10", "rf", {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 10}, FEATURES_MAIN),
    ("hgb-base-trial025", "hgb", HGB_TRIAL025_PARAMS, FEATURES_MAIN),
    ("hgb-f123-reg", "hgb", HGB_REG_PARAMS, FEATURES_F123),
    ("logreg-pool-C0.05", "logreg", {"C": 0.05}, FEATURES_LR_STABLE),
    ("logreg-pool-C0.2", "logreg", {"C": 0.2}, FEATURES_LR_STABLE),
    (
        "blend65-hgb-f123-lr",
        "blend",
        {
            "w": 0.65,
            "logreg_C": 0.05,
            **{f"hgb_{k}": v for k, v in HGB_REG_PARAMS.items()},
        },
        FEATURES_BLEND,
    ),
    (
        "blend50-hgb-f123-lr",
        "blend",
        {
            "w": 0.50,
            "logreg_C": 0.05,
            **{f"hgb_{k}": v for k, v in HGB_REG_PARAMS.items()},
        },
        FEATURES_BLEND,
    ),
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
            m.update({
                "cv_ap_mean": bcv[name]["ap_mean"],
                "cv_ap_std": bcv[name]["ap_std"],
                "fit_time_s": 0.0,
                "model_size_mb": 0.0,
                **{f"cv_ap_fold{i + 1}": v for i, v in enumerate(bcv[name]["ap_folds"])},
            })
            mlflow.log_metrics({k: float(v) for k, v in m.items() if np.isfinite(v)})
            log_eval_artifacts(va, y_va, p, "val")
            print(f"baseline-{name:14s} val_AP={m['val_average_precision']:.4f} cv_AP={m['cv_ap_mean']:.4f}")


def main():
    seed_everything(SEED)
    require_tracking_uri()
    tr, va, trva, splits = selection_data()
    log_baselines(tr, va, trva, splits)
    for name, fam, params, feats in SPECS:
        log_model_run(name, fam, params, "sweep", tr, va, trva, splits, features=feats)


if __name__ == "__main__":
    main()
