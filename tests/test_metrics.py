import numpy as np
import pandas as pd

from taller1.data.gold import TARGET
from taller1.models.metrics import boot_ci, precision_at_k_weekly


def _df():
    return pd.DataFrame({"semana": pd.to_datetime(["2026-01-05"] * 4 + ["2026-01-12"] * 4),
                         TARGET: [1, 0, 0, 1, 0, 0, 1, 0], "region": ["sierra"] * 8})


def test_precision_at_k_semanal_promedia_por_semana():
    p = np.array([.9, .8, .1, .2, .9, .1, .2, .3])
    # semana 1: top-2 = (y=1, y=0) -> 0.5 ; semana 2: top-2 = filas .9 (y=0) y .3 (y=0) -> 0.0
    assert precision_at_k_weekly(_df(), p, k=2) == 0.25


def test_boot_ci_ordena_limites_y_da_uno_con_prediccion_perfecta():
    df = _df()
    lo, hi = boot_ci(df, df[TARGET].to_numpy(float), reps=50)
    assert lo <= hi and hi == 1.0
