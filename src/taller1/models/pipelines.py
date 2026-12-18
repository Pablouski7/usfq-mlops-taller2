"""Pipelines de clasificación del panel cantón-semana."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from taller1.config import SEED
from taller1.data.gold import CAT, FEATURES_MAIN


def build_pipeline(family, features=FEATURES_MAIN, **params):
    num = [c for c in features if c not in CAT]
    cat = [c for c in features if c in CAT]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if family == "logreg":
        num_steps.append(("sc", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], remainder="drop")
    return Pipeline([("prep", ct), ("clf", make_clf(family, **params))])


def make_clf(family, **p):
    if family == "logreg":
        return LogisticRegression(max_iter=3000, random_state=SEED, **p)
    if family == "hgb":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if family == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=2, **p)
    raise ValueError(family)


COMPLEXITY = {"logreg": 1, "hgb": 2, "rf": 3}


def to_float(df, features):
    X = df[features].copy()
    for c in X.columns:
        if c not in CAT:
            X[c] = X[c].astype("float64")
    return X
