import datetime
from dataclasses import dataclass

import torch
import numpy as np
import polars as pl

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

    return WeatherData(
        weather_df=weather_df,
        stations_df=stations_df,
        features=features,
        feature_to_idx=feature_to_idx,
        idx_to_feature=idx_to_feature,
        station_to_idx=station_to_idx,
        idx_to_station=idx_to_station,
        edges=edges,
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
