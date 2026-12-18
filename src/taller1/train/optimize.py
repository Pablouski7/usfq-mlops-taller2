"""Optuna (TPE, semilla 42) con el MISMO presupuesto por familia; objetivo = CV-AP medio en train+val.
Por familia: run padre + trials anidados (solo métricas) + run 'finalista' con el mejor trial (modelo completo).
Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.train.optimize [--trials 30]
"""
import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402

from taller1.config import FAMILIES, OPTUNA_TIMEOUT_S, OPTUNA_TRIALS, SEED  # noqa: E402
from taller1.models.cv import panel_cv  # noqa: E402
from taller1.models.pipelines import build_pipeline  # noqa: E402
from taller1.tracking import require_tracking_uri, tags  # noqa: E402
from taller1.train.common import DEFAULT_FEATURES, log_model_run, selection_data  # noqa: E402
from taller1.utils import seed_everything  # noqa: E402


def suggest(trial, fam):
    if fam == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced_subsample", None]),
        }
    if fam == "hgb":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "max_iter": trial.suggest_int("max_iter", 50, 300, step=25),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        }
    if fam == "logreg":
        return {
            "C": trial.suggest_float("C", 0.01, 2.0, log=True),
        }
    if fam == "blend":
        return {
            "w": trial.suggest_float("w", 0.4, 0.8),
            "logreg_C": trial.suggest_float("logreg_C", 0.02, 0.2, log=True),
            "hgb_learning_rate": trial.suggest_float("hgb_learning_rate", 0.01, 0.15, log=True),
            "hgb_max_depth": trial.suggest_int("hgb_max_depth", 2, 5),
            "hgb_max_iter": trial.suggest_int("hgb_max_iter", 75, 250, step=25),
            "hgb_min_samples_leaf": trial.suggest_int("hgb_min_samples_leaf", 10, 60),
            "hgb_l2_regularization": trial.suggest_float("hgb_l2_regularization", 0.1, 10.0, log=True),
        }
    raise ValueError(fam)


def run_family(fam, n_trials, tr, va, trva, splits):
    feats = DEFAULT_FEATURES[fam]

    def objective(trial):
        params = suggest(trial, fam)
        res = panel_cv(lambda: build_pipeline(fam, feats, **params), trva, feats, splits)
        trial.set_user_attr("params", params)
        trial.set_user_attr("cv", {k: (list(map(float, v)) if k == "ap_folds" else float(v)) for k, v in res.items()})
        return res["ap_mean"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"entrega-{fam}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=OPTUNA_TIMEOUT_S)
    elapsed = time.perf_counter() - t0
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    with mlflow.start_run(run_name=f"optuna-{fam}") as parent:
        mlflow.set_tags(tags("optuna-study", {"model_family": fam, "sampler": "TPESampler(seed=42)"}))
        mlflow.log_params({
            "n_trials": len(done),
            "seed": SEED,
            "best_trial": best.number,
            "model_family": fam,
            "n_features": len(feats),
            "timeout_s": OPTUNA_TIMEOUT_S,
        })
        mlflow.log_metrics({
            "best_cv_ap_mean": best.value,
            "best_cv_ap_std": best.user_attrs["cv"]["ap_std"],
            "elapsed_s": elapsed,
        })
        for t in done:
            cv = t.user_attrs["cv"]
            with mlflow.start_run(run_name=f"trial-{t.number:03d}-{fam}", nested=True):
                mlflow.set_tags(tags("optuna-trial", {"model_family": fam, "trial_number": str(t.number)}))
                mlflow.log_params({f"clf__{k}": str(v) for k, v in t.user_attrs["params"].items()})
                mlflow.log_metrics({
                    "cv_ap_mean": cv["ap_mean"],
                    "cv_ap_std": cv["ap_std"],
                    "cv_roc_auc_mean": cv["auc_mean"],
                    "cv_brier_mean": cv["brier_mean"],
                    "cv_logloss_mean": cv["logloss_mean"],
                    "cv_time_s": cv["time_s"],
                })
        vals = [t.value for t in done]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(vals, "o-", ms=3, label="CV-AP por trial")
        ax.plot(np.maximum.accumulate(vals), "r-", label="mejor hasta ahora")
        ax.set_xlabel("trial")
        ax.set_ylabel("AP medio (CV temporal)")
        ax.set_title(f"Optuna {fam}")
        ax.legend()
        fig.tight_layout()
        mlflow.log_figure(fig, f"optuna_{fam}_historial.png")
        plt.close(fig)
        parent_id = parent.info.run_id
    print(f"optuna-{fam}: {len(done)} trials en {elapsed:.0f}s; mejor #{best.number} CV-AP={best.value:.4f}")
    log_model_run(
        f"finalista-{fam}-trial{best.number:03d}",
        fam,
        best.user_attrs["params"],
        "finalist",
        tr,
        va,
        trva,
        splits,
        extra_tags={"optuna_parent_run_id": parent_id, "optuna_trial": str(best.number)},
        features=feats,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=OPTUNA_TRIALS)
    n = ap.parse_args().trials
    seed_everything(SEED)
    require_tracking_uri()
    tr, va, trva, splits = selection_data()
    for fam in FAMILIES:
        run_family(fam, n, tr, va, trva, splits)


if __name__ == "__main__":
    main()
