"""Esquemas Pydantic v2 estrictos para los 64 atributos del modelo seleccionado."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PanelFeaturesInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    y_lag1: float | None = Field(ge=0.0, le=1.0)
    y_lag2: float | None = Field(ge=0.0, le=1.0)
    y_lag3: float | None = Field(ge=0.0, le=1.0)
    y_lag4: float | None = Field(ge=0.0, le=1.0)
    y_sum4: float | None = Field(ge=0.0)
    y_sum12: float | None = Field(ge=0.0)
    vial_sum4: float | None = Field(ge=0.0)
    vial_sum12: float | None = Field(ge=0.0)
    mit_lag1: float | None = Field(ge=0.0)
    mit_sum4: float | None = Field(ge=0.0)
    mit_sum12: float | None = Field(ge=0.0)
    nov_lag1: float | None = Field(ge=0.0)
    nov_sum4: float | None = Field(ge=0.0)
    nov_sum12: float | None = Field(ge=0.0)
    tasa_hist: float = Field(ge=0.0, le=1.0)
    hist_sem: float = Field(ge=0.0)
    mes_sin: float = Field(ge=-1.0, le=1.0)
    mes_cos: float = Field(ge=-1.0, le=1.0)
    sem_sin: float = Field(ge=-1.0, le=1.0)
    sem_cos: float = Field(ge=-1.0, le=1.0)
    lluviosa: float = Field(ge=0.0, le=1.0)
    rain_lag1: float | None = Field(ge=0.0)
    rainmax_lag1: float | None = Field(ge=0.0)
    rain_acc2: float | None = Field(ge=0.0)
    rain_acc4: float | None = Field(ge=0.0)
    lon_c: float = Field(ge=-92.0, le=-75.0)
    lat_c: float = Field(ge=-5.5, le=2.0)
    region: Literal["amazonia", "costa", "sierra", "insular"]
    provincia: str = Field(min_length=1)

    tasa_hist_hier: float = Field(ge=0.0, le=1.0)
    prov_rate_hist: float = Field(ge=0.0, le=1.0)
    morf_nov_sum4: float | None = Field(ge=0.0)
    inc_sum4: float | None = Field(ge=0.0)
    restr_sum4: float | None = Field(ge=0.0)
    y_ewm4: float | None = Field(ge=0.0, le=1.0)
    log_weeks_since_y: float = Field(ge=0.0)

    prov_y_lag1_loo: float | None = Field(ge=0.0, le=1.0)
    prov_y_rate4_loo: float | None = Field(ge=0.0, le=1.0)
    prov_rain_lag1_loo: float | None = Field(ge=0.0)
    reg_y_rate4: float | None = Field(ge=0.0, le=1.0)
    nat_y_rate4: float | None = Field(ge=0.0, le=1.0)
    knn5_y_lag1: float = Field(ge=0.0, le=1.0)
    knn5_y_rate4: float = Field(ge=0.0, le=1.0)
    knn5_tasa_hier: float = Field(ge=0.0, le=1.0)
    knn5_rain_lag1: float = Field(ge=0.0)

    rain_lag1_fix: float = Field(ge=0.0)
    rainmax_lag1_fix: float = Field(ge=0.0)
    rain_acc2_fix: float = Field(ge=0.0)
    rain_acc4_fix: float = Field(ge=0.0)
    rain_anom_ratio: float = Field(ge=0.0)
    rain_acc4_ratio: float = Field(ge=0.0)
    rain_log1p_lag1: float = Field(ge=0.0)
    rain_log1p_acc4: float = Field(ge=0.0)
    amazonia_f_sin1: float = Field(ge=-1.0, le=1.0)
    amazonia_f_cos1: float = Field(ge=-1.0, le=1.0)
    sierra_f_sin1: float = Field(ge=-1.0, le=1.0)
    sierra_f_cos1: float = Field(ge=-1.0, le=1.0)
    costa_f_sin1: float = Field(ge=-1.0, le=1.0)
    costa_f_cos1: float = Field(ge=-1.0, le=1.0)

    y_ewm12: float | None = Field(ge=0.0, le=1.0)
    y_rate4: float | None = Field(ge=0.0, le=1.0)
    y_rate12: float | None = Field(ge=0.0, le=1.0)
    vial_ewm4: float | None = Field(ge=0.0)
    logit_tasa_hier: float

    @field_validator("provincia")
    @classmethod
    def _non_empty_provincia(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("provincia no puede estar vacía")
        return s


class CantonPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    canton_id: str | None = None
    canton: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> "CantonPredictRequest":
        has_id = bool(self.canton_id and self.canton_id.strip())
        has_name = bool(self.canton and self.canton.strip())
        if has_id == has_name:
            raise ValueError("Debe especificar exactamente uno de 'canton_id' o 'canton'")
        return self


class PredictionResponse(BaseModel):
    afectacion_predicha: int
    probability: float
    probability_raw: float
    calibrated: bool
    model_version: str
    run_id: str


class CantonPredictionResponse(PredictionResponse):
    canton_id: str
    canton: str
    provincia: str
    region: str
    semana: str
