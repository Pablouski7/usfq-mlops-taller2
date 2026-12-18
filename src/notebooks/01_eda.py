# %% [markdown]
# # Análisis exploratorio de datos (EDA): panel cantón × semana de afectación vial
#
# Taller 1 de MLOps, Universidad San Francisco de Quito (USFQ), Maestría en Inteligencia Artificial (MMIA 6024).
#
# **Problema:** para cada cantón y semana *t* (semana ISO 8601: lunes a domingo), ¿se registrará al menos un evento
# vial (evento de la Secretaría de Gestión de Riesgos, SGR, con categoría de vía, o evento del Ministerio de
# Infraestructura y Transporte, MIT)? Se pronostica con información hasta *t-1*. Datos en capas medallion: `data/bronze` (fuentes congeladas
# el 2026-12-05), `data/silver` (geocodificado a cantón) y `data/gold` (panel con variables predictoras, en adelante *features*). La integridad de
# cada archivo se verifica con su resumen criptográfico SHA-256.
#
# **Regla del EDA:** las relaciones feature-objetivo se miran **solo en train (2025)**; val y test aparecen únicamente
# en descripciones (tamaño, prevalencia). Ninguna decisión de modelado se toma mirando test.

# %%
import json
import os
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

from taller1.config import (EVIDENCE, GEO_SIMPL, GOLD_PANEL, NOTEBOOKS, SILVER_CANTONES, SILVER_MIT, SILVER_RAIN,
                            SILVER_SGR, SOURCES)
from taller1.data.bronze import verify_bronze
from taller1.data.geo import Cantones
from taller1.data.gold import FEATURES_MAIN, TARGET, load_gold, load_silver
from taller1.utils import sha256_file

try:
    from IPython.display import display
except ImportError:          # ejecución como script en un venv sin IPython
    display = print

FIG = NOTEBOOKS / "figures"
FIG.mkdir(exist_ok=True)
PCOL = {"train": "#4c78a8", "val": "#f58518", "test": "#54a24b"}
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .25})


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"eda_{name}.png", dpi=130)
    plt.show()


P = load_gold()
sgr, mit, rain, cant = load_silver()
obs = P[P["particion"].isin(["train", "val", "test"])]
tr = P[P["particion"] == "train"]
print(P.shape, P["canton_id"].nunique(), "cantones")

# %% [markdown]
# ## 1. Fuentes, licencias e integridad (hashes)

# %%
display(pd.DataFrame(SOURCES).T)
ok = verify_bronze()
print(f"bronze: {sum(ok.values())}/{len(ok)} archivos con SHA-256 correcto")
files = [SILVER_SGR, SILVER_MIT, SILVER_CANTONES, SILVER_RAIN, GOLD_PANEL]
display(pd.DataFrame({"capa": ["silver"] * 4 + ["gold"], "archivo": [f.name for f in files],
                      "sha256": [sha256_file(f) for f in files]}))

# %% [markdown]
# ## 2. Capa silver: esquema, faltantes y duplicados

# %%
def perfil(df, nombre, id_col=None):
    r = pd.DataFrame({"dtype": df.dtypes.astype(str), "faltantes": df.isna().sum(),
                      "% faltante": (df.isna().mean() * 100).round(1), "distintos": df.nunique()})
    base = df.drop(columns=[id_col]) if id_col else df
    extra = f" | ids repetidos: {int(df[id_col].duplicated().sum())}" if id_col else ""
    print(f"{nombre}: {df.shape[0]} filas x {df.shape[1]} columnas | duplicados exactos: {int(base.duplicated().sum())}{extra}")
    display(r)


perfil(sgr, "SGR eventos", "objectid")
perfil(mit, "MIT por cantón", "objectid")
perfil(cant, "Cantones", "canton_id")
perfil(rain, "Lluvia semanal")
geo = json.loads((EVIDENCE / "geocoding.json").read_text(encoding="utf-8"))
display(pd.Series(geo["sgr_match_metodo"], name="eventos SGR por método de geocodificación"))
print("MIT asignados a cantón:", geo["mit_asignados"], "de", geo["mit_en_ventana_2025_01_a_2026_08"])

# %%
s = sgr.assign(mes=pd.to_datetime(sgr["fecha"]).dt.to_period("M"), con_via=sgr["categoriadelavia"].notna())
m = s.groupby("mes")["con_via"].agg(total="size", con_via="sum")
ax = m.plot.bar(figsize=(11, 3.5), width=.85)
ax.set_title("Eventos SGR por mes: total vs con categoría de vía (solo estos últimos cuentan para el objetivo)")
savefig("sgr_mensual")

# %% [markdown]
# ## 3. Capa gold: universo, particiones y objetivo

# %%
tab = (obs.groupby("particion").agg(semanas=("semana", "nunique"), filas=(TARGET, "size"),
                                    positivos=(TARGET, "sum"), prevalencia=(TARGET, "mean"))
       .loc[["train", "val", "test"]])
display(tab.round(4))
w = obs.groupby("semana").agg(prev=(TARGET, "mean"), part=("particion", "first"))
fig, ax = plt.subplots(figsize=(11, 3.5))
for k, g in w.groupby("part"):
    ax.plot(g.index, g["prev"], "o-", ms=3, color=PCOL[k], label=k)
ax.set_ylabel("fracción de cantones con registro")
ax.set_title("Prevalencia semanal del objetivo")
ax.legend()
savefig("prevalencia_semanal")

# %% [markdown]
# ## 4. Geografía (solo train)

# %%
display(tr.groupby("region")[TARGET].agg(filas="size", tasa="mean").round(3))
rate = tr.groupby("canton_id")[TARGET].mean()
C = Cantones(GEO_SIMPL)
patches, vals = [], []
for cid, polys in zip(C.ids, C.polys):
    for poly in polys:
        patches.append(Polygon(poly[0], closed=True))
        vals.append(rate.get(cid, np.nan))
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("lightgray")
pc = PatchCollection(patches, cmap=cmap, edgecolor="white", linewidth=.2)
pc.set_array(np.ma.masked_invalid(np.asarray(vals, float)))
fig, ax = plt.subplots(figsize=(7, 7))
ax.add_collection(pc)
ax.set_xlim(-81.2, -75)
ax.set_ylim(-5.1, 1.5)
ax.set_aspect("equal")
fig.colorbar(pc, ax=ax, label="tasa semanal en train")
ax.set_title("Tasa de afectación registrada por cantón (train 2025; Galápagos fuera del encuadre)")
print("cantones con color:", int(np.isfinite(np.asarray(vals, float)).sum()), "polígonos de", len(C), "cantones")
savefig("mapa_tasa_train")

# %% [markdown]
# ## 5. Persistencia e historia (solo train)

# %%
t = tr.dropna(subset=["y_lag1"])
cond = t.groupby("y_lag1")[TARGET].agg(filas="size", tasa="mean")
cond.index = ["semana previa sin registro", "semana previa con registro"]
display(cond.round(3))
dec = pd.qcut(tr["tasa_hist"].rank(method="first"), 10, labels=False)
ax = tr.groupby(dec)[TARGET].mean().plot.bar(figsize=(7, 3))
print("tasa en t por decil de tasa_hist:", tr.groupby(dec)[TARGET].mean().round(3).tolist())
ax.set_xlabel("decil de tasa histórica (acumulada hasta t-1)")
ax.set_ylabel("tasa en t")
savefig("tasa_hist_deciles")

# %% [markdown]
# ## 6. Lluvia y estacionalidad (solo train)

# %%
q = pd.qcut(tr["rain_acc4"], 5, duplicates="drop")
display(tr.groupby(q, observed=True)[TARGET].agg(filas="size", tasa="mean").round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
tr.groupby(q, observed=True)[TARGET].mean().plot.bar(ax=ax[0])
ax[0].set_title("Tasa por quintil de lluvia acumulada (4 semanas previas)")
tr.groupby("mes")[TARGET].mean().plot.bar(ax=ax[1])
ax[1].set_title("Tasa por mes (train 2025)")
savefig("lluvia_estacionalidad")

# %% [markdown]
# ## 7. Faltantes de las features (por partición) y cómo se tratan

# %%
miss = obs.groupby("particion")[FEATURES_MAIN].apply(lambda d: d.isna().mean() * 100).T[["train", "val", "test"]]
display(miss[miss.sum(axis=1) > 0].round(2))
print("Se imputan con la mediana de entrenamiento dentro del Pipeline (SimpleImputer), ajustado solo con train.")

# %% [markdown]
# ## 8. Comprobaciones de fuga

# %%
a = P.sort_values(["canton_id", "semana"])
same = (a.groupby("canton_id")[TARGET].shift(1).fillna(-1) == a["y_lag1"].fillna(-1)).mean()
print(f"y_lag1 == y(t-1) en {same:.1%} de las filas")
print("features con información de la semana t:", [f for f in FEATURES_MAIN if f in ("rain_t", "rainmax_t", TARGET)])
print("universo (cantones con >=1 evento en train):", P["canton_id"].nunique())

# %% [markdown]
# ## 9. Conclusiones para el modelado
#
# - **Prevalencia baja y estacional.** La fracción de cantón-semanas con registro es 0,088 en train, 0,132 en val y
#   0,027 en test (sección 3). La serie semanal muestra el mismo ciclo en 2025 y 2026: máximos en febrero-marzo
#   (época lluviosa) y mínimos entre mayo y agosto. El test cae en la época seca y, además, los registros más recientes
#   pueden estar incompletos por cargas tardías en las fuentes. Con estas prevalencias, la exactitud no informa; se usa
#   average precision (AP, área bajo la curva precisión-recall) como métrica principal y precision@10 semanal como
#   lectura operativa.
# - **Persistencia fuerte.** En train, la tasa en *t* es 0,401 si la semana previa tuvo registro y 0,057 si no lo tuvo
#   (sección 5). La persistencia es, por tanto, una línea base obligatoria, y los rezagos `y_lag*` son features centrales.
# - **Historia del cantón.** La tasa en *t* crece con el decil de `tasa_hist` (acumulada hasta *t-1*), de 0,002 en el
#   primer decil a 0,303 en el décimo (sección 5). Esto justifica la climatología cantón × mes como segunda línea base.
# - **Lluvia.** La tasa sube de forma monótona con la lluvia acumulada de las 4 semanas previas: de 0,006 en el quintil
#   más seco a 0,180 en el más húmedo (sección 6). Las features de lluvia usan solo semanas anteriores a *t*.
# - **Geografía.** La sierra (0,127) y la amazonía (0,097) superan a la costa (0,044) en train (sección 4); región y
#   provincia entran como variables categóricas codificadas con one-hot.
# - **Faltantes y fuga.** Los faltantes (1,9 % a 7,7 %) aparecen solo en las primeras semanas de train, por los rezagos
#   que todavía no existen; se imputan con la mediana ajustada en train dentro del pipeline (sección 7). Ninguna feature
#   usa información de la semana *t* y `y_lag1` coincide con el objetivo de *t-1* en el 100 % de las filas (sección 8).
