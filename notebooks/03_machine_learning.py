import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Machine Learning
    """)


@app.cell
def _():
    import marimo as mo
    import datetime
    import functools

    import scipy as sp
    import numpy as np
    import polars as pl

    import seaborn as sns
    import matplotlib.pyplot as plt

    import torch
    import ignite
    import torch_geometric

    from ignite.engine import (
        Events,
        create_supervised_evaluator,
        create_supervised_trainer,
    )

    import physics_weather_forecast as pwf

    SEED = 99
    return datetime, mo, pwf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load data

    Station and Weather data (with feature engineering)
    """)


@app.cell
def _(datetime):
    HISTORY_HOURS = 6
    FORECAST_HOURS = 3
    BATCH_SIZE = 256
    SPLITS = {
        "train": (
            datetime.datetime(2001, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2022, 1, 1, tzinfo=datetime.timezone.utc),
        ),
        "val": (
            datetime.datetime(2022, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc),
        ),
        "test": (
            datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        ),
    }

    # edge_index = torch.tensor(edges, dtype=torch.long).T.contiguous()
    # edge_index
    return (SPLITS,)


@app.cell
def _(pwf):
    data = pwf.dataset.load_weather_data(
        weather_data_path="./data/processed/weather_data_processed.parquet",
        stations_data_path="./data/meta/stations_meta.csv",
        max_km=100,
    )
    return (data,)


@app.cell(expand_output=True)
def _(data, pwf):
    pwf.viz.plot_stations_as_graph(
        stations_df=data.stations_df,
        edge_connections=[
            (data.idx_to_station[s], data.idx_to_station[t]) for s, t in data.edges
        ],
        title="Edges",
        figsize=(10, 10),
    )


@app.cell
def _(data, pwf):
    pwf.viz.plot_station_features_df(
        df=data.weather_df, station_id=235, features=list(data.feature_to_idx)
    )


@app.cell
def _():
    # pwf.viz.plot_station_features_df(
    #     df=data.weather_df,
    #     station_id=235,
    #     features=list(data.feature_to_idx),
    #     start=datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC),
    #     end=datetime.datetime(2016, 12, 31, tzinfo=datetime.UTC),
    # )
    return


@app.cell
def _(SPLITS, data, pwf):
    train_arr, val_arr, test_arr = pwf.dataset.prepare_split_arr(
        df=data.weather_df,
        splits=SPLITS,
        station_to_idx=data.station_to_idx,
        feature_to_idx=data.feature_to_idx,
    )
    return test_arr, train_arr, val_arr


@app.cell
def _(data, pwf, test_arr, train_arr, val_arr):
    train_arr_scaled, val_arr_scaled, test_arr_scaled, scaler = (
        pwf.preprocess.scale_feature(
            train_arr=train_arr,
            val_arr=val_arr,
            test_arr=test_arr,
            idx_to_feature=data.idx_to_feature,
            skip_features=["day_cos", "day_sin", "hour_cos", "hour_sin"],
        )
    )
    return test_arr_scaled, train_arr_scaled, val_arr_scaled


@app.cell
def _(data, pwf, test_arr_scaled, train_arr_scaled, val_arr_scaled):
    pwf.viz.visualise_feature_scaling(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        feature_to_idx=data.feature_to_idx,
    )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
