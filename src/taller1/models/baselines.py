"""Líneas base (persistencia y climatología) del panel cantón-semana."""
import numpy as np
import pandas as pd

from taller1.data.gold import TARGET


def persistence_score(df):
    return df["y_lag1"].fillna(0).to_numpy(float)


def _freq_values(df: pd.DataFrame, freq_col: str) -> pd.Series:
    if freq_col == "iso_week" and "iso_week" not in df.columns:
        thu = pd.to_datetime(df["semana"]) + pd.Timedelta(days=3)
        return thu.dt.isocalendar().week.astype(int)
    return df[freq_col]


class Climatology:
    """Tasa del cantón x mes (o semana del año) suavizada hacia la tasa del cantón; fallback global."""

    def __init__(self, a=2.0, target: str = TARGET, freq_col: str = "mes"):
        self.a = a
        self.target = target
        self.freq_col = freq_col

    def fit(self, df):
        d = df[df[self.target].notna()].copy()
        d["_freq"] = _freq_values(d, self.freq_col)
        self.glob_ = float(d[self.target].mean())
        c = d.groupby("canton_id")[self.target].agg(["sum", "count"])
        self.canton_ = ((c["sum"] + self.a * self.glob_) / (c["count"] + self.a)).to_dict()
        cm = d.groupby(["canton_id", "_freq"])[self.target].agg(["sum", "count"])
        self.cm_ = {k: (r["sum"], r["count"]) for k, r in cm.iterrows()}
        return self

    def score(self, df):
        out = []
        freqs = _freq_values(df, self.freq_col)
        for cid, fv in zip(df["canton_id"], freqs):
            base = self.canton_.get(cid, self.glob_)
            s, n = self.cm_.get((cid, fv), (0.0, 0))
            out.append((s + self.a * base) / (n + self.a))
        return np.asarray(out, float)
