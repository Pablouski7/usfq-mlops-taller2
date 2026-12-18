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
