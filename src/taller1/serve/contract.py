"""Contrato MLflow para el panel binario: columnas [P(0), P(1)]."""
import numpy as np
import skops.io as sio
from mlflow.models import infer_signature


def probability_model_options(pipe, X):
    if list(pipe.classes_) != [0, 1]:
        raise ValueError("El contrato del panel requiere clases [0, 1]")
    example = X.head(3)
    return {
        "signature": infer_signature(example, pipe.predict_proba(example)),
        "input_example": example,
        "pyfunc_predict_fn": "predict_proba",
        "serialization_format": "skops",
        "skops_trusted_types": sio.get_untrusted_types(data=sio.dumps(pipe)),
    }


def positive_probability(predictions):
    p = np.asarray(predictions)
    if p.ndim != 2 or p.shape[1] != 2 or p.dtype.kind != "f":
        raise ValueError("Se esperaba una matriz N x 2 de probabilidades [P(0), P(1)]")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Probabilidades inválidas en la salida de MLflow")
    return p[:, 1]
