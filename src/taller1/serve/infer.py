"""Carga el modelo por alias (sin reentrenar) y predice la semana SIGUIENTE (primera sin objetivo) de varios cantones.
Uso: MLFLOW_TRACKING_URI=http://... python -m taller1.serve.infer [--alias candidate] [--cantones Quito,Guayaquil]
"""
import argparse
import json

import mlflow
import numpy as np
import pandas as pd

from taller1.config import ALIAS, EVIDENCE, REGISTERED_MODEL
from taller1.data.gold import FEATURES_MAIN, load_gold
from taller1.models.pipelines import to_float
from taller1.serve.contract import positive_probability
from taller1.tracking import require_tracking_uri

DEFAULT_CANTONES = ["Quito", "Guayaquil", "Cuenca", "Loja", "Esmeraldas"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alias", default=ALIAS)
    ap.add_argument("--cantones", default=",".join(DEFAULT_CANTONES))
    a = ap.parse_args()
    require_tracking_uri()
    uri = f"models:/{REGISTERED_MODEL}@{a.alias}"
    panel = load_gold()
    nxt = panel[panel["particion"] == "futuro"]
    want = {c.strip() for c in a.cantones.split(",") if c.strip()}
    sel = nxt[nxt["canton"].isin(want)]
    missing = want - set(sel["canton"])
    if not want or missing:
        ap.error(f"cantones no encontrados: {', '.join(sorted(missing)) or '(ninguno)'}")
    X = to_float(sel, FEATURES_MAIN)
    p = mlflow.sklearn.load_model(uri).predict_proba(X)[:, 1]
    p_py = positive_probability(mlflow.pyfunc.load_model(uri).predict(X))
    np.testing.assert_allclose(p_py, p)
    out = [{"canton": r.canton, "provincia": r.provincia, "semana_inicio": str(r.semana.date()),
            "prob_afectacion_vial": float(pp), "afectacion_semana_previa": None if pd.isna(r.y_lag1) else int(r.y_lag1),
            "tasa_hist": round(float(r.tasa_hist), 3)} for r, pp in zip(sel.itertuples(), p)]
    ranking = nxt.assign(p=mlflow.sklearn.load_model(uri).predict_proba(to_float(nxt, FEATURES_MAIN))[:, 1])
    top = ranking.nlargest(10, "p")[["canton", "provincia", "p"]].round(4).to_dict(orient="records")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "inference_example.json").write_text(json.dumps(
        {"model_uri": uri, "semana": str(nxt["semana"].iloc[0].date()), "cantones": out, "top10_semana_siguiente": top},
        indent=2, ensure_ascii=False), encoding="utf-8")
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
