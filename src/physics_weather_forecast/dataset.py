from dataclasses import dataclass

import numpy as np
import polars as pl

import torch
import torch_geometric

import physics_weather_forecast as pwf


@dataclass(frozen=True)
class WeatherData:
    weather_df: pl.DataFrame
    stations_df: pl.DataFrame
    features: list[str]
    feature_to_idx: dict[str, int]
    idx_to_feature: dict[int, str]
    station_to_idx: dict[int, int]
    idx_to_station: dict[int, int]
    edges: list[tuple[int, int]]
    edge_dist_km: list[float]  # corresponds to edges
    edge_attr: np.ndarray  # scaled version of edge_dist_km for gnns


def load_weather_data(
    weather_data_path: str,
    stations_data_path: str,
    max_km: float,
) -> WeatherData:

    # == weather data ====
    weather_df = (
        pl.read_parquet(weather_data_path)
        .with_columns(
            precip_log1p=pl.col("precip_mm_h").log1p(),
            hour_sin=(2 * np.pi * pl.col("datetime").dt.hour() / 24).sin(),
            hour_cos=(2 * np.pi * pl.col("datetime").dt.hour() / 24).cos(),
            day_sin=(2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25).sin(),
            day_cos=(2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25).cos(),
        )
        .sort("station_id", "datetime")
    )

    features = [
        "temp_c",
        "dewpoint_c",
        "wind_u_ms",
        "wind_v_ms",
        "radiation_wm2",
        "precip_log1p",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos",
        "station_x",
        "station_y",
        "station_altitude",
    ]

    idx_to_feature = dict(enumerate(features))
    feature_to_idx = {sid: i for i, sid in idx_to_feature.items()}

    # == station data ========
    # keep only the stations that are in the weather data
    stations_df = (
        pl.read_csv(stations_data_path)
        .filter(
            pl.col("station_id").is_in(
                weather_df["station_id"].unique().sort().to_list()
            )
        )
        .rename({"alt": "altitude"})
        .sort("station_id")
    )

    x_km, y_km = pwf.graph.latlon_to_xy(
        lat=stations_df["lat"].to_numpy(),
        lon=stations_df["lon"].to_numpy(),
    )

    stations_df = stations_df.with_columns(x_km=pl.Series(x_km), y_km=pl.Series(y_km))

    idx_to_station = dict(enumerate(sorted(stations_df["station_id"].to_list())))
    station_to_idx = {sid: i for i, sid in idx_to_station.items()}

    assert (
        stations_df["station_id"].to_list()
        == weather_df["station_id"].unique().sort().to_list()
    ), "station mismatch between weather data and metadata"

    # combine station coords (centered) and altitude with weather df
    weather_df = weather_df.join(
        stations_df.select(
            "station_id",
            (pl.col("x_km") - pl.col("x_km").mean()).alias("station_x"),
            (pl.col("y_km") - pl.col("y_km").mean()).alias("station_y"),
            "altitude",
        ).rename({"altitude": "station_altitude"}),
        on="station_id",
        how="left",
    ).sort("station_id", "datetime")

    # == edges ==========
    edges = pwf.graph.create_edges(
        xy=stations_df.select("x_km", "y_km").to_numpy(),
        method="delaunay",
        max_km=max_km,
    )

    edge_dist_km, edge_attr = pwf.graph.calc_edge_attr(
        stations_df, edges, idx_to_station
    )

    assert edge_attr.shape == (len(edges), 1)

    return WeatherData(
        weather_df=weather_df,
        stations_df=stations_df,
        features=features,
        feature_to_idx=feature_to_idx,
        idx_to_feature=idx_to_feature,
        station_to_idx=station_to_idx,
        idx_to_station=idx_to_station,
        edges=edges,
        edge_dist_km=edge_dist_km.tolist(),
        edge_attr=edge_attr,
    )


def _split_into_trainvaltest(df, splits) -> dict[str, pl.DataFrame]:
    splits = {
        name: df.filter(pl.col("datetime").is_between(*bounds, closed="left"))
        for name, bounds in splits.items()
    }

    return splits


def _create_arr_from_df(df, station_ids: list[int], features: list[str]):
    arr = []
    for s in station_ids:
        d = df.filter(pl.col("station_id") == s).sort("datetime").select(features)
        arr.append(d.to_numpy())

    arr = np.stack(arr).astype(np.float32)

    return arr


def prepare_split_arr(df, splits, station_to_idx, feature_to_idx):
    df_splits = _split_into_trainvaltest(df=df, splits=splits)

    train_arr = _create_arr_from_df(
        df=df_splits["train"],
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    val_arr = _create_arr_from_df(
        df=df_splits["val"],
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    test_arr = _create_arr_from_df(
        df=df_splits["test"],
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )

    return train_arr, val_arr, test_arr


class WindowDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        arr,
        history_len,
        forecast_len,
        input_feature_idx,
        output_feature_idx,
        all_stations_per_batch: bool,
    ):
        x = torch.from_numpy(np.ascontiguousarray(arr)).float()

        self.history_len = history_len
        self.forecast_len = forecast_len
        self.all_stations_per_batch = all_stations_per_batch

        self.x_in = x[:, :, input_feature_idx]
        # because we're predicting 1 timestamp at a time
        self.x_out = x[:, :, output_feature_idx].squeeze(-1)

        self.n_windows = self.x_in.shape[1] - history_len - forecast_len + 1
        self.n_stations = self.x_in.shape[0]

        if self.all_stations_per_batch:
            self.n = self.n_windows
        else:
            self.n = self.n_stations * self.n_windows

    def __len__(self):
        return self.n

    def __getitems__(self, indices):
        h, f = self.history_len, self.forecast_len
        idx = torch.tensor(indices)
        arange = torch.arange(h)

        if self.all_stations_per_batch:
            t = idx
            time_idx = t.view(-1, 1) + arange  # (B, h)
            x = self.x_in[:, time_idx].permute(1, 0, 2, 3)  # (B, S, h, F)
            y = self.x_out[:, t + h + f - 1].T  # (B, S)
        else:
            s, t = idx // self.n_windows, idx % self.n_windows
            time_idx = t.view(-1, 1) + arange  # (B, h)
            x = self.x_in[s.view(-1, 1), time_idx]  # (B, h, F)
            y = self.x_out[s, t + h + f - 1]  # (B,)

        return list(zip(x.unbind(0), y.unbind(0)))

    def __getitem__(self, index):
        h, f = self.history_len, self.forecast_len
        if self.all_stations_per_batch:
            t = index
            x = self.x_in[:, t : t + h]
            y = self.x_out[:, t + h + f - 1]
        else:
            s, t = divmod(index, self.n_windows)
            x = self.x_in[s, t : t + h]
            y = self.x_out[s, t + h + f - 1]

        return x, y


def make_loader_from_arr(
    arr,
    history_hours,
    forecast_hours,
    input_feature_idx,
    output_feature_idx,
    all_stations_per_batch,
    batch_size,
    shuffle,
    drop_last,
    seed,
):
    ds = WindowDataset(
        arr=arr,
        history_len=history_hours,
        forecast_len=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        all_stations_per_batch=all_stations_per_batch,
    )

    return torch.utils.data.DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        drop_last=drop_last,
        num_workers=0,
    )


def arr_from_dataset(dataset):
    x_arr, y_arr = [], []
    for i in range(len(dataset)):
        x, y = dataset[i]
        x_arr.append(x)
        y_arr.append(y)

    x_arr = torch.stack(x_arr)
    y_arr = torch.stack(y_arr)

    # (station, hours, history, features)
    x_arr = np.moveaxis(x_arr.numpy(), 0, 1)

    # (station, hours)
    y_arr = np.moveaxis(y_arr.numpy(), 0, 1)

    return x_arr, y_arr


# vectorised version of above
# def arr_from_dataset(dataset):
#     h, f = dataset.history_len, dataset.forecast_len
#     t = torch.arange(len(dataset))
#     arange = torch.arange(h)
#
#     time_idx = t.view(-1, 1) + arange  # (n, h)
#     x = dataset.x_in[:, time_idx].permute(1, 0, 2, 3)  # (n, S, h, F)
#     y = dataset.x_out[:, t + h + f - 1].T  # (n, S)

#     # (station, hours, history, features) / (station, hours)
#     x = np.moveaxis(x.numpy(), 0, 1)
#     y = np.moveaxis(y.numpy(), 0, 1)
#
#     return x, y


class GraphDataset(torch_geometric.data.Dataset):
    def __init__(
        self,
        arr,
        edge_index,
        edge_attr,
        history_len,
        forecast_len,
        input_feature_idx,
        output_feature_idx,
    ):
        super().__init__(root=None)

        x = torch.from_numpy(np.ascontiguousarray(arr)).float()

        self.edge_index = torch.tensor(edge_index, dtype=torch.long).contiguous()

        if edge_attr is not None:
            self.edge_attr = torch.tensor(edge_attr).contiguous()
            assert self.edge_attr.shape == (self.edge_index.shape[1], 1)
        else:
            self.edge_attr = None

        self.history_len = history_len
        self.forecast_len = forecast_len

        self.x_in = x[:, :, input_feature_idx]
        # because we're predicting 1 timestamp at a time
        self.x_out = x[:, :, output_feature_idx].squeeze(-1)

        self.n = self.x_in.shape[1] - history_len - forecast_len + 1

    def len(self):
        return self.n

    def get(self, index):
        h, f = self.history_len, self.forecast_len
        t = index
        x = self.x_in[:, t : t + h]
        y = self.x_out[:, t + h + f - 1]

        return torch_geometric.data.Data(
            x=x,
            y=y,
            edge_index=self.edge_index,
            edge_attr=self.edge_attr,
        )


def make_graph_loader_from_arr(
    arr,
    edge_index,
    edge_attr,
    history_hours,
    forecast_hours,
    input_feature_idx,
    output_feature_idx,
    batch_size,
    shuffle,
    drop_last,
    seed,
):
    ds = GraphDataset(
        arr=arr,
        edge_index=edge_index,
        edge_attr=edge_attr,
        history_len=history_hours,
        forecast_len=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
    )

    return torch_geometric.loader.DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        drop_last=drop_last,
        num_workers=0,
        # pin_memory=True,
        # persistent_workers=True,
    )
