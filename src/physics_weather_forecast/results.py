from typing import Literal
from dataclasses import dataclass

import numpy as np
import sklearn as sk


@dataclass(frozen=True)
class Result:
    model: str
    num_params: int | None
    model_type: Literal["shared_station", "per_station"]
    history_hours: int
    forecast_hours: int
    input_features: str | None
    output_feature: str
    train_rmse: float | None
    val_rmse: float
    test_rmse: float
    y_test_true: np.ndarray | None
    y_test_pred: np.ndarray | None


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    rmse = sk.metrics.root_mean_squared_error(y_true, y_pred)
    mae = sk.metrics.mean_absolute_error(y_true, y_pred)
    r2 = sk.metrics.r2_score(y_true, y_pred)

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }
