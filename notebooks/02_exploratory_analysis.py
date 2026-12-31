import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exploratory Analysis
    """)


@app.cell
def _():
    import marimo as mo

    import time
    import datetime
    from pathlib import Path
    from pprint import pprint
    from dataclasses import dataclass, field

    import numpy as np
    import polars as pl
    import sklearn as sk

    import matplotlib.pyplot as plt

    import torch

    import physics_weather_forecast as pwf

    pwf.viz.set_theme(context="paper", style="whitegrid")
    return Path, dataclass, datetime, field, mo, plt, pprint, pwf


@app.cell
def _(Path, dataclass, datetime, field, pprint):
    @dataclass(frozen=True)
    class Config:
        # data
        stations_data_path: Path = Path("./data/meta/stations_meta.csv")
        weather_data_path: Path = Path(
            "./data/processed/weather_data_processed.parquet"
        )

        splits: dict = field(
            default_factory=lambda: {
                "train": (
                    datetime.datetime(2002, 1, 1, tzinfo=datetime.timezone.utc),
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
        )

    cfg = Config()
    pprint(cfg)
    return (cfg,)


@app.cell
def _(pwf):
    data = pwf.dataset.load_weather_data(
        weather_data_path="./data/processed/weather_data_processed.parquet",
        stations_data_path="./data/meta/stations_meta.csv",
        max_km=100,
    )
    return (data,)


@app.cell(hide_code=True, expand_output=True)
def _(data, pwf):
    pwf.viz.plot_stations_as_graph(
        stations_df=data.stations_df,
        edge_connections=[
            (data.idx_to_station[s], data.idx_to_station[t]) for s, t in data.edges
        ],
        edge_dist_km=data.edge_dist_km,
        title="Edges and Haversine Distances",
        figsize=(10, 10),
    )


@app.cell(hide_code=True)
def _(data, datetime, plt, pwf):
    def _():
        fig, outer_axes = plt.subplots(
            2,
            2,
            figsize=(24, 16),
            constrained_layout=True,
        )

        features = list(data.feature_to_idx)

        for outer_ax, (start, end) in zip(
            outer_axes.flat,
            [
                (None, None),
                (
                    datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC),
                    datetime.datetime(2016, 12, 31, tzinfo=datetime.UTC),
                ),
                (
                    datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC),
                    datetime.datetime(2016, 1, 31, tzinfo=datetime.UTC),
                ),
                (
                    datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC),
                    datetime.datetime(2016, 1, 7, tzinfo=datetime.UTC),
                ),
            ],
        ):
            outer_ax.remove()

            subfig = fig.add_subfigure(outer_ax.get_subplotspec())

            inner_axes = subfig.subplots(len(features), 1, sharex=True)

            pwf.viz.plot_station_features_df(
                df=data.weather_df,
                station_id=235,
                features=features,
                start=start,
                end=end,
                axes=inner_axes,
            )

        fig.suptitle("Different Time Slices")

        return fig

    _()


@app.cell(hide_code=True)
def _(cfg, data, pwf):
    train_arr, val_arr, test_arr = pwf.dataset.prepare_split_arr(
        df=data.weather_df,
        splits=cfg.splits,
        station_to_idx=data.station_to_idx,
        feature_to_idx=data.feature_to_idx,
    )

    assert train_arr.shape[-1] == len(data.feature_to_idx), (
        train_arr.shape,
        len(data.feature_to_idx),
    )

    train_arr_scaled, val_arr_scaled, test_arr_scaled, scaler = (
        pwf.preprocess.scale_feature(
            train_arr=train_arr,
            val_arr=val_arr,
            test_arr=test_arr,
            idx_to_feature=data.idx_to_feature,
            skip_features=["day_cos", "day_sin", "hour_cos", "hour_sin"],
        )
    )

    pwf.viz.visualise_feature_scaling(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        feature_to_idx=data.feature_to_idx,
    )


if __name__ == "__main__":
    app.run()
