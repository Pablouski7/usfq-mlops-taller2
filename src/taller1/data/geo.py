"""Geometria de cantones (geoBoundaries ADM2 Ecuador) sin geopandas/shapely.

Punto-en-poligono por ray casting en numpy (con prefiltro por caja envolvente) y centroide por
area (formula del poligono, plano lon/lat: suficiente para elegir un punto de lluvia por canton).
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np


def norm_name(s) -> str:
    """MAYUSCULAS, sin tildes, sin parentesis ni puntuacion: base para emparejar nombres."""
    if s is None:
        return ""
    s = re.sub(r"\(.*?\)", " ", str(s))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9 ]+", " ", s).upper()
    return re.sub(r"\s+", " ", s).strip()


# alias SGR -> nombre geoBoundaries (normalizados); lo no listado empareja por nombre exacto
ALIASES = {
    "EL EMPALME": "EMPALME",
    "FRANCISCO DE ORELLANA": "ORELLANA",
    "ALFREDO BAQUERIZO MORENO": "ALFREDO BAQUERIZO MORENO",
    "GNRAL ANTONIO ELIZALDE": "GNRAL ANTONIO ELIZALDE",
    "SALITRE": "SALITRE",
}


class Cantones:
    """Lista de poligonos (anillos exteriores + huecos) con id, nombre y bbox."""

    def __init__(self, geojson_path):
        gj = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
        self.ids, self.names, self.polys, self.bbox = [], [], [], []
        for f in gj["features"]:
            g = f["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            rings = [[np.asarray(r, dtype=float)[:, :2] for r in p] for p in polys]
            allpts = np.vstack([r for p in rings for r in p[:1]])
            self.ids.append(f["properties"]["shapeID"])
            self.names.append(f["properties"]["shapeName"])
            self.polys.append(rings)
            self.bbox.append((allpts[:, 0].min(), allpts[:, 1].min(), allpts[:, 0].max(), allpts[:, 1].max()))
        self.bbox = np.asarray(self.bbox)

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def _in_ring(x, y, ring):
        """Ray casting vectorizado para un anillo: x,y arrays de puntos."""
        x1, y1 = ring[:-1, 0], ring[:-1, 1]
        x2, y2 = ring[1:, 0], ring[1:, 1]
        inside = np.zeros(len(x), dtype=bool)
        for i in range(len(x)):
            cond = (y1 > y[i]) != (y2 > y[i])
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = (x2 - x1) * (y[i] - y1) / (y2 - y1) + x1
            inside[i] = (cond & (x[i] < xint)).sum() % 2 == 1
        return inside

    def contains(self, k, x, y):
        """Mascara de puntos (x, y) dentro del canton k (caja envolvente primero)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        x0, y0, x1, y1 = self.bbox[k]
        res = np.zeros(len(x), dtype=bool)
        cand = np.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))[0]
        if len(cand) == 0:
            return res
        for poly in self.polys[k]:
            ins = self._in_ring(x[cand], y[cand], poly[0])
            for hole in poly[1:]:
                ins &= ~self._in_ring(x[cand], y[cand], hole)
            res[cand] |= ins
        return res

    def locate(self, lon, lat):
        """Indice del canton que contiene cada punto (-1 si ninguno). Si hay solape, el primero."""
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        out = np.full(len(lon), -1, dtype=int)
        ok = np.isfinite(lon) & np.isfinite(lat)
        for k in range(len(self)):
            todo = np.where(ok & (out < 0))[0]
            if len(todo) == 0:
                break
            hit = self.contains(k, lon[todo], lat[todo])
            out[todo[hit]] = k
        return out

    def centroid(self, k):
        """Centroide por area del poligono mayor... ponderado por todas las partes (plano)."""
        ax = ay = a_tot = 0.0
        for poly in self.polys[k]:
            for j, r in enumerate(poly):
                x, y = r[:, 0], r[:, 1]
                cr = x[:-1] * y[1:] - x[1:] * y[:-1]
                a = cr.sum() / 2.0
                if a == 0:
                    continue
                cx = ((x[:-1] + x[1:]) * cr).sum() / (6 * a)
                cy = ((y[:-1] + y[1:]) * cr).sum() / (6 * a)
                sgn = 1.0 if j == 0 else -1.0       # los huecos restan
                w = abs(a) * sgn
                ax, ay, a_tot = ax + cx * w, ay + cy * w, a_tot + w
        return ax / a_tot, ay / a_tot


from taller1.config import AMAZONIA_PROV, COSTA_PROV


def region_of(prov):
    if prov == "GALÁPAGOS":
        return "insular"
    return "costa" if prov in COSTA_PROV else "amazonia" if prov in AMAZONIA_PROV else "sierra"
