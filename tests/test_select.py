import pandas as pd
import pytest

from taller1.train.select import choose


def _df(rows, with_folds=False):
    cols = ["run", "stage", "family", "cv_ap_mean", "cv_ap_std", "model_size_mb", "fit_time_s", "run_id"]
    if with_folds:
        cols += ["cv_ap_fold1", "cv_ap_fold2", "cv_ap_fold3", "cv_ap_fold4"]
    return pd.DataFrame(rows, columns=cols)


BASE = [
    ("baseline-persistencia", "baseline", "persistencia", .17, .08, 0, 0, "b1"),
    ("baseline-climatologia", "baseline", "climatologia", .26, .13, 0, 0, "b2"),
]
BASE_FOLDS = [
    ("baseline-persistencia", "baseline", "persistencia", .17, .08, 0, 0, "b1", .18, .08, .16, .26),
    ("baseline-climatologia", "baseline", "climatologia", .26, .13, 0, 0, "b2", .28, .12, .22, .42),
]


def test_gana_mayor_cv_ap_si_la_diferencia_supera_una_std():
    df = _df(BASE + [("rf-a", "sweep", "rf", .50, .05, 9.0, 2.0, "r1"), ("hgb-a", "finalist", "hgb", .35, .05, .5, .5, "h1")])
    top, dec = choose(df)
    assert top["run_id"] == "r1" and not dec["empate"]
    assert dec["criterio_empate"] == "max_std_fallback"


def test_empate_elige_menor_costo():
    df = _df(BASE + [("rf-a", "sweep", "rf", .35, .11, 9.0, 2.0, "r1"), ("hgb-a", "finalist", "hgb", .34, .12, .5, .5, "h1")])
    top, dec = choose(df)
    assert top["run_id"] == "h1" and dec["empate"]


def test_ganador_claro_con_diferencia_pareada_aunque_cv_ap_std_sea_alta():
    # Ambos modelos tienen alta variacion estacional entre folds (std ~ 0.10), pero blend gana consistentemente
    f_blend = (.3965, .2885, .3168, .5143)
    f_hgb = (.3851, .2837, .2968, .5059)
    df = _df(
        BASE_FOLDS
        + [
            ("blend65", "sweep", "blend", sum(f_blend) / 4, .101, .24, 1.5, "b65", *f_blend),
            ("hgb-f123", "sweep", "hgb", sum(f_hgb) / 4, .099, .20, 0.8, "h123", *f_hgb),
        ],
        with_folds=True,
    )
    top, dec = choose(df)
    assert top["run_id"] == "b65"
    assert not dec["empate"]
    assert dec["criterio_empate"] == "diferencia_pareada_folds"
    assert dec["delta_ap_mean"] > dec["umbral_empate"]


def test_empate_real_pareado_desempata_por_tamano():
    # Diferencias entre folds oscilan en signo -> std_diff grande respecto a delta_ap_mean
    f_a = (.40, .28, .32, .50)
    f_b = (.37, .31, .30, .51)
    df = _df(
        BASE_FOLDS
        + [
            ("blend-pesado", "sweep", "blend", sum(f_a) / 4, .10, 1.2, 2.0, "ba", *f_a),
            ("logreg-liviano", "sweep", "logreg", sum(f_b) / 4, .10, .01, .1, "lr", *f_b),
        ],
        with_folds=True,
    )
    top, dec = choose(df)
    assert top["run_id"] == "lr"
    assert dec["empate"]
    assert dec["criterio_empate"] == "diferencia_pareada_folds"


def test_ningun_modelo_supera_lineas_base():
    df = _df(BASE + [("rf-a", "sweep", "rf", .20, .05, 9.0, 2.0, "r1")])
    with pytest.raises(SystemExit):
        choose(df)
