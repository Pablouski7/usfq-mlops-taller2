"""Pipelines de clasificación del panel cantón-semana."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from taller1.config import SEED
from taller1.data.gold import CAT, FEATURES_F123, FEATURES_LR_STABLE, FEATURES_MAIN

DEFAULT_BLEND_HGB = {
    "learning_rate": 0.03,
    "max_depth": 3,
    "max_iter": 150,
    "min_samples_leaf": 20,
    "l2_regularization": 5.0,
}


def _single_pipeline(family, features, **params):
    num = [c for c in features if c not in CAT]
    cat = [c for c in features if c in CAT]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if family == "logreg":
        num_steps.append(("sc", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num)]
    if cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    ct = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("prep", ct), ("clf", make_clf(family, **params))])


def build_pipeline(family, features=FEATURES_MAIN, **params):
    if family == "blend":
        p = dict(params)
        w = float(p.pop("w", 0.65))
        logreg_c = float(p.pop("logreg_C", 0.05))
        hgb_params = dict(DEFAULT_BLEND_HGB)
        for k, v in p.items():
            if k.startswith("hgb_"):
                hgb_params[k[4:]] = v
        feat_set = set(features)
        hgb_feats = [c for c in FEATURES_F123 if c in feat_set] or list(features)
        lr_feats = [c for c in FEATURES_LR_STABLE if c in feat_set] or list(features)
        pipe_hgb = _single_pipeline("hgb", hgb_feats, **hgb_params)
        pipe_lr = _single_pipeline("logreg", lr_feats, C=logreg_c)
        return VotingClassifier(
            estimators=[("hgb", pipe_hgb), ("lr", pipe_lr)],
            voting="soft",
            weights=[w, 1.0 - w],
        )
    return _single_pipeline(family, features, **params)


def make_clf(family, **p):
    if family == "logreg":
        return LogisticRegression(max_iter=3000, random_state=SEED, **p)
    if family == "hgb":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if family == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=2, **p)
    raise ValueError(family)


COMPLEXITY = {"logreg": 1, "hgb": 2, "rf": 3, "blend": 4}


def to_float(df, features, dtype="float64"):
    X = df[features].copy()
    for c in X.columns:
        if c not in CAT:
            X[c] = X[c].astype(dtype)
    return X
