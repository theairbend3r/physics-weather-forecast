from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Result:
    model: str
    model_type: Literal["shared_station", "per_station"]
    input_features: str | None
    output_feature: str
    train_rmse: float | None
    val_rmse: float
    test_rmse: float
