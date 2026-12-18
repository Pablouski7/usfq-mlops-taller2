import joblib
import numpy as np
import pandas as pd


def test_pyfunc_del_panel_devuelve_las_mismas_probabilidades(tmp_path):
    import mlflow
    from sklearn.linear_model import LogisticRegression

    from taller1.serve.contract import probability_model_options, positive_probability

    X = pd.DataFrame({"x": [0., 1., 2., 3.]})
    pipe = LogisticRegression().fit(X, [0, 0, 1, 1])
    model_path = tmp_path / "model"
    mlflow.sklearn.save_model(pipe, model_path, **probability_model_options(pipe, X))
    generic = mlflow.pyfunc.load_model(model_path).predict(X)
    assert generic.shape == (4, 2)
    assert np.allclose(generic, pipe.predict_proba(X))
    assert np.allclose(positive_probability(generic), pipe.predict_proba(X)[:, 1])


def test_blend_voting_heterogeneo_paridad_skops_y_joblib(tmp_path):
    import mlflow
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from taller1.serve.contract import probability_model_options, positive_probability

    rng = np.random.default_rng(42)
    n = 40
    X = pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.normal(size=n),
        "c": rng.uniform(size=n),
        "region": rng.choice(["sierra", "costa"], size=n),
    })
    y = ((X["a"] + 0.5 * X["c"] + (X["region"] == "sierra")) > 0.5).astype(int)

    ct_hgb = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), ["a", "b", "c"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"]),
    ], remainder="drop")
    ct_lr = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["a", "c"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"]),
    ], remainder="drop")
    pipe = VotingClassifier(
        estimators=[
            ("hgb", Pipeline([("prep", ct_hgb), ("clf", HistGradientBoostingClassifier(max_iter=15, random_state=42))])),
            ("lr", Pipeline([("prep", ct_lr), ("clf", LogisticRegression(C=0.5, random_state=42))])),
        ],
        voting="soft",
        weights=[0.65, 0.35],
    ).fit(X, y)

    model_path = tmp_path / "blend_model"
    mlflow.sklearn.save_model(pipe, model_path, **probability_model_options(pipe, X))
    jb_path = tmp_path / "blend.joblib"
    joblib.dump(pipe, jb_path)

    p_ref = pipe.predict_proba(X)[:, 1]
    p_skops = mlflow.sklearn.load_model(model_path).predict_proba(X)[:, 1]
    p_pyfunc = positive_probability(mlflow.pyfunc.load_model(model_path).predict(X))
    p_joblib = joblib.load(jb_path).predict_proba(X)[:, 1]

    np.testing.assert_allclose(p_skops, p_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_pyfunc, p_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_joblib, p_ref, rtol=0, atol=1e-12)
