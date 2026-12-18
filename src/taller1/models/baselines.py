"""Líneas base (persistencia y climatología) del panel cantón-semana."""
import numpy as np

from taller1.data.gold import TARGET


def persistence_score(df):
    return df["y_lag1"].fillna(0).to_numpy(float)


class Climatology:
    """Tasa del cantón x mes (solo datos de fit), suavizada hacia la tasa del cantón; fallback global."""

    def __init__(self, a=2.0):
        self.a = a

    def fit(self, df):
        d = df[df[TARGET].notna()]
        self.glob_ = float(d[TARGET].mean())
        c = d.groupby("canton_id")[TARGET].agg(["sum", "count"])
        self.canton_ = ((c["sum"] + self.a * self.glob_) / (c["count"] + self.a)).to_dict()
        cm = d.groupby(["canton_id", "mes"])[TARGET].agg(["sum", "count"])
        self.cm_ = {k: (r["sum"], r["count"]) for k, r in cm.iterrows()}
        return self

    def score(self, df):
        out = []
        for cid, mes in zip(df["canton_id"], df["mes"]):
            base = self.canton_.get(cid, self.glob_)
            s, n = self.cm_.get((cid, mes), (0.0, 0))
            out.append((s + self.a * base) / (n + self.a))
        return np.asarray(out, float)
