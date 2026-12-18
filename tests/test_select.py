import pandas as pd
import pytest

from taller1.train.select import choose


def _df(rows):
    cols = ["run", "stage", "family", "cv_ap_mean", "cv_ap_std", "model_size_mb", "fit_time_s", "run_id"]
    return pd.DataFrame(rows, columns=cols)


BASE = [("baseline-persistencia", "baseline", "persistencia", .17, .08, 0, 0, "b1"),
        ("baseline-climatologia", "baseline", "climatologia", .26, .13, 0, 0, "b2")]


def test_gana_mayor_cv_ap_si_la_diferencia_supera_una_std():
    df = _df(BASE + [("rf-a", "sweep", "rf", .50, .05, 9.0, 2.0, "r1"), ("hgb-a", "finalist", "hgb", .35, .05, .5, .5, "h1")])
    top, dec = choose(df)
    assert top["run_id"] == "r1" and not dec["empate"]


def test_empate_elige_menor_costo():
    df = _df(BASE + [("rf-a", "sweep", "rf", .35, .11, 9.0, 2.0, "r1"), ("hgb-a", "finalist", "hgb", .34, .12, .5, .5, "h1")])
    top, dec = choose(df)
    assert top["run_id"] == "h1" and dec["empate"]


def test_ningun_modelo_supera_lineas_base():
    df = _df(BASE + [("rf-a", "sweep", "rf", .20, .05, 9.0, 2.0, "r1")])
    with pytest.raises(SystemExit):
        choose(df)
