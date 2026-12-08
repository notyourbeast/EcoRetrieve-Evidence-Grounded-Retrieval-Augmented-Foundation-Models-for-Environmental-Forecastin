import numpy as np


def metrics(method, prediction, truth, reference, mask=None):
    if mask is None:
        mask = np.ones_like(truth, dtype=bool)
    error = (prediction - truth)[mask]
    reference_error = np.abs(reference - truth)[mask]
    mae = float(np.abs(error).mean()) if error.size else np.nan
    reference_mae = float(reference_error.mean()) if error.size else np.nan
    return {
        "method": method,
        "origins": int(mask.any(axis=1).sum()),
        "hours": int(error.size),
        "mae": mae,
        "rmse": float(np.sqrt(np.square(error).mean())) if error.size else np.nan,
        "relative_mae_improvement_pct": 100 * (1 - mae / reference_mae)
        if reference_mae > 0 else np.nan,
    }
