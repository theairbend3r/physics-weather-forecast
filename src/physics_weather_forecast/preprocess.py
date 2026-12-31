import numpy as np


class Scaler:
    def __init__(self, feature_idx: list[int]):
        self.feature_idx = feature_idx
        self.mean_ = None
        self.std_ = None

    def fit(self, arr: np.ndarray):
        n_features = arr.shape[-1]

        self.mean_ = np.zeros(n_features, dtype=np.float32)
        self.std_ = np.ones(n_features, dtype=np.float32)

        sub = arr[:, :, self.feature_idx]
        self.mean_[self.feature_idx] = sub.mean(axis=(0, 1))

        std = sub.std(axis=(0, 1))
        self.std_[self.feature_idx] = np.where(std > 0, std, 1.0)

        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return ((arr - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, arr: np.ndarray) -> np.ndarray:
        return self.fit(arr).transform(arr)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return arr * self.std_ + self.mean_

    def inverse_transform_1d(self, arr: np.ndarray, feature_idx: int) -> np.ndarray:
        self._check_fitted()
        return arr * self.std_[feature_idx] + self.mean_[feature_idx]

    def _check_fitted(self):
        if self.mean_ is None:
            raise RuntimeError(
                "Scaler not fitted. Call fit() on the training array first."
            )


def scale_feature(train_arr, val_arr, test_arr, idx_to_feature, skip_features):
    feature_idx_to_scale = [
        i for i, f in idx_to_feature.items() if f not in skip_features
    ]

    scaler = Scaler(feature_idx_to_scale)

    train_arr_scaled = scaler.fit_transform(arr=train_arr)
    val_arr_scaled = scaler.transform(arr=val_arr)
    test_arr_scaled = scaler.transform(arr=test_arr)

    return train_arr_scaled, val_arr_scaled, test_arr_scaled, scaler
