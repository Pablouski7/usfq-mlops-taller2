import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression

from taller1.serve.contract import probability_model_options
from taller1.tracking.audit import audit_runs


def test_audit_marca_todo_lo_que_pide_la_rubrica(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/m.db")
    exp = mlflow.create_experiment("t", artifact_location=(tmp_path / "art").as_uri())
    X = pd.DataFrame({"x": [0., 1., 2., 3.]})
    pipe = LogisticRegression().fit(X, [0, 0, 1, 1])
    with mlflow.start_run(experiment_id=exp, run_name="r1"):
        mlflow.set_tags({"stage": "sweep", "author": "a", "dataset": "d"})
        mlflow.log_params({"clf__C": "1.0", "seed": 42, "sha256_gold_panel": "x" * 64})
        mlflow.log_metrics({"val_average_precision": 0.5, "fit_time_s": 0.1})
        mlflow.log_dict({"a": 1}, "eval/val_detalle.json")
        info = mlflow.sklearn.log_model(pipe, name="model", **probability_model_options(pipe, X))
        mlflow.set_tag("model_uri", info.model_uri)
    df = audit_runs("t")
    assert len(df) == 1
    assert df.drop(columns=["run", "stage"]).iloc[0].all(), df.T
