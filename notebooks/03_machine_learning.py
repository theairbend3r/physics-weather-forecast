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

    import os
    import random
    import datetime
    import functools
    from pathlib import Path
    from typing import Literal
    from dataclasses import dataclass, field, asdict

    import scipy as sp
    import numpy as np
    import polars as pl
    import sklearn as sk

    import seaborn as sns
    import matplotlib.pyplot as plt

    import torch
    import torch_geometric

    from ignite.metrics import Loss, RootMeanSquaredError
    from ignite.engine import (
        Events,
        create_supervised_trainer,
        create_supervised_evaluator,
    )

    import physics_weather_forecast as pwf

    SEED = 99
    return (
        Events,
        Literal,
        Loss,
        Path,
        RootMeanSquaredError,
        asdict,
        create_supervised_evaluator,
        create_supervised_trainer,
        dataclass,
        datetime,
        field,
        mo,
        np,
        os,
        pl,
        plt,
        pwf,
        random,
        sk,
        torch,
    )


@app.cell
def _(Path, dataclass, datetime, field, np, os, random, torch):
    def seed_everything(seed: int):
        os.environ["PYTHONHASHSEED"] = str(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @dataclass(frozen=True)
    class Config:
        # experiment
        seed: int = 99
        device: str = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

        # ml
        output_feature: str = "temp_c"
        history_hours: int = 6
        forecast_hours: int = 3

    cfg = Config()
    return cfg, seed_everything


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load data

    Station and Weather data (with feature engineering)
    """)


@app.cell
def _():
    # edge_index = torch.tensor(edges, dtype=torch.long).T.contiguous()
    # edge_index
    return


@app.cell
def _(pwf):
    data = pwf.dataset.load_weather_data(
        weather_data_path="./data/processed/weather_data_processed.parquet",
        stations_data_path="./data/meta/stations_meta.csv",
        max_km=100,
    )
    return (data,)


@app.cell
def _(data):
    data.weather_df


@app.cell
def _(data):
    data.feature_to_idx


@app.cell(hide_code=True, expand_output=True)
def _(data, pwf):
    pwf.viz.plot_stations_as_graph(
        stations_df=data.stations_df,
        edge_connections=[
            (data.idx_to_station[s], data.idx_to_station[t]) for s, t in data.edges
        ],
        title="Edges",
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


@app.cell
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
    return scaler, test_arr_scaled, train_arr_scaled, val_arr_scaled


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Create dataset
    """)


@app.cell
def _(np, torch):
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

            self.x = torch.from_numpy(np.ascontiguousarray(arr)).float()

            self.history_len = history_len
            self.forecast_len = forecast_len
            self.input_feature_idx = input_feature_idx
            self.output_feature_idx = output_feature_idx
            self.all_stations_per_batch = all_stations_per_batch

            self.n_windows = self.x.shape[1] - self.history_len - self.forecast_len + 1
            self.n_stations = self.x.shape[0]

            if self.all_stations_per_batch:
                self.n = self.n_windows
            else:
                self.n = self.n_stations * self.n_windows

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            if self.all_stations_per_batch:
                t = idx
                x = self.x[:, t : t + self.history_len, self.input_feature_idx]
                y = self.x[
                    :,
                    t + self.history_len + self.forecast_len - 1,
                    self.output_feature_idx,
                ]
            else:
                s, t = divmod(idx, self.n_windows)
                x = self.x[s, t : t + self.history_len, self.input_feature_idx]
                y = self.x[
                    s,
                    t + self.history_len + self.forecast_len - 1,
                    self.output_feature_idx,
                ]

            return x, y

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

    return WindowDataset, arr_from_dataset


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Modelling
    """)


@app.cell(hide_code=True)
def _(Literal, dataclass):
    @dataclass(frozen=True)
    class Result:
        model: str
        model_type: Literal["shared_station", "per_station"]
        input_features: str | None
        output_feature: str
        train_rmse: float | None
        val_rmse: float
        test_rmse: float

    return (Result,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: average diurnal cycle

    Predicted output is the average of (ordinal) daily output per station
    """)


@app.cell(hide_code=True)
def _(Result, asdict, pl):
    def model_diurnal_per_station(df, splits, forecast_hours, output_feature):
        train_df = df.filter(
            pl.col("datetime").is_between(*splits["train"], closed="left")
        ).select(["station_id", "datetime", output_feature])
        val_df = df.filter(pl.col("datetime").is_between(*splits["val"], closed="left"))
        test_df = df.filter(
            pl.col("datetime").is_between(*splits["test"], closed="left")
        )

        model = (
            train_df.sort("station_id", "datetime")
            .with_columns(
                future_output=pl.col(output_feature)
                .shift(-forecast_hours)
                .over("station_id"),
                hour=pl.col("datetime").dt.hour(),
                day=pl.col("datetime").dt.ordinal_day(),
            )
            .drop_nulls("future_output")
            .group_by(["station_id", "hour", "day"], maintain_order=True)
            .agg(
                pred_future_output=pl.col("future_output").mean(),
                n=pl.len(),
            )
        )

        val_df_error = (
            val_df.sort("station_id", "datetime")
            .with_columns(
                true_future_output=pl.col(output_feature)
                .shift(-forecast_hours)
                .over("station_id"),
                hour=pl.col("datetime").dt.hour(),
                day=pl.col("datetime").dt.ordinal_day(),
            )
            .drop_nulls("true_future_output")
            .select(
                [
                    "station_id",
                    "hour",
                    "day",
                    output_feature,
                    "true_future_output",
                ]
            )
            .join(model, on=["station_id", "hour", "day"], how="left")
            .with_columns(
                error=pl.col("pred_future_output") - pl.col("true_future_output")
            )
        )

        test_df_error = (
            test_df.sort("station_id", "datetime")
            .with_columns(
                true_future_output=pl.col(output_feature)
                .shift(-forecast_hours)
                .over("station_id"),
                hour=pl.col("datetime").dt.hour(),
                day=pl.col("datetime").dt.ordinal_day(),
            )
            .drop_nulls("true_future_output")
            .select(
                [
                    "station_id",
                    "hour",
                    "day",
                    output_feature,
                    "true_future_output",
                ]
            )
            .join(model, on=["station_id", "hour", "day"], how="left")
            .with_columns(
                error=pl.col("pred_future_output") - pl.col("true_future_output")
            )
        )

        test_rmse = (test_df_error["error"] ** 2).mean() ** 0.5
        val_rmse = (val_df_error["error"] ** 2).mean() ** 0.5

        return asdict(
            Result(
                model="diurnal",
                model_type="per_station",
                input_features=output_feature,
                output_feature=output_feature,
                train_rmse=None,
                val_rmse=val_rmse,
                test_rmse=test_rmse,
            )
        )

    return (model_diurnal_per_station,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: persistence

    Temp after N hours remains the same.
    """)


@app.cell(hide_code=True)
def _():
    # def model_persistence_per_station(
    #     df, splits, forecast_hours, output_feature
    # ):
    #     train_df = df.filter(
    #         pl.col("datetime").is_between(
    #             *splits["train"],
    #             closed="left",
    #         )
    #     ).select(["station_id", "datetime", output_feature])

    #     val_df = df.filter(
    #         pl.col("datetime").is_between(
    #             *splits["val"],
    #             closed="left",
    #         )
    #     )

    #     test_df = df.filter(
    #         pl.col("datetime").is_between(
    #             *splits["test"],
    #             closed="left",
    #         )
    #     )

    #     train_error_df = (
    #         train_df.sort("station_id", "datetime")
    #         .select(["station_id", "datetime", output_feature])
    #         .with_columns(
    #             true_future_output=pl.col(output_feature)
    #             .shift(-forecast_hours)
    #             .over("station_id")
    #         )
    #         .drop_nulls("true_future_output")
    #         .with_columns(
    #             error=pl.col(output_feature) - pl.col("true_future_output")
    #         )
    #     )

    #     val_error_df = (
    #         val_df.sort("station_id", "datetime")
    #         .select(["station_id", "datetime", output_feature])
    #         .with_columns(
    #             true_future_output=pl.col(output_feature)
    #             .shift(-forecast_hours)
    #             .over("station_id")
    #         )
    #         .drop_nulls("true_future_output")
    #         .with_columns(
    #             error=pl.col(output_feature) - pl.col("true_future_output")
    #         )
    #     )

    #     test_error_df = (
    #         test_df.sort("station_id", "datetime")
    #         .select(["station_id", "datetime", output_feature])
    #         .with_columns(
    #             true_future_output=pl.col(output_feature)
    #             .shift(-forecast_hours)
    #             .over("station_id")
    #         )
    #         .drop_nulls("true_future_output")
    #         .with_columns(
    #             error=pl.col(output_feature) - pl.col("true_future_output")
    #         )
    #     )

    #     train_rmse = (train_error_df["error"] ** 2).mean() ** 0.5
    #     val_rmse = (val_error_df["error"] ** 2).mean() ** 0.5
    #     test_rmse = (test_error_df["error"] ** 2).mean() ** 0.5

    #     return asdict(
    #         Result(
    #             model="persistence",
    #             model_type="per_station",
    #             input_features=output_feature,
    #             output_feature=output_feature,
    #             train_rmse=train_rmse,
    #             val_rmse=val_rmse,
    #             test_rmse=test_rmse,
    #         )
    #     )
    return


@app.cell
def _(Result, asdict, make_loader_from_arr, predict, sk, torch):
    class Persistence(torch.nn.Module):
        def __init__(self, output_feature_idx):
            super().__init__()
            self.output_feature_idx = output_feature_idx

        def forward(self, x):
            # x: (B, W, F)
            # y: last observed hour of the window
            y = x[:, -1, self.output_feature_idx]

            return y

    def model_persistence_per_station(
        train_arr_scaled,
        val_arr_scaled,
        test_arr_scaled,
        history_hours,
        forecast_hours,
        input_features,
        output_feature,
        feature_to_idx,
        scaler,
        batch_size,
        seed,
        device,
    ):
        input_feature_idx = [feature_to_idx[f] for f in input_features]
        output_feature_idx = feature_to_idx[output_feature]
        std = scaler.std_[output_feature_idx]

        rmses = {}
        for name, arr in [
            ("train", train_arr_scaled),
            ("val", val_arr_scaled),
            ("test", test_arr_scaled),
        ]:
            loader = make_loader_from_arr(
                arr=arr,
                history_hours=history_hours,
                forecast_hours=forecast_hours,
                input_feature_idx=input_feature_idx,
                output_feature_idx=output_feature_idx,
                all_stations_per_batch=False,
                batch_size=batch_size,
                shuffle=False,
                seed=seed,
            )

            model = Persistence(output_feature_idx).to(device)
            y_true, y_pred = predict(model, loader, device)
            rmses[f"{name}_rmse"] = float(
                sk.metrics.root_mean_squared_error(y_true, y_pred) * std
            )

        return asdict(
            Result(
                model="persistence",
                model_type="per_station",
                input_features=",".join(input_features),
                output_feature=output_feature,
                **rmses,
            )
        )

    return (model_persistence_per_station,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: classical ML
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Per station
    """)


@app.cell(hide_code=True)
def _():
    # def model_ml_per_station(
    #     train_dataset,
    #     val_dataset,
    #     test_dataset,
    #     input_features,
    #     output_feature,
    #     feature_to_idx,
    #     scaler,
    #     model_name,
    #     model_fn,
    # ):
    #     x_train, y_train = arr_from_dataset(dataset=train_dataset)
    #     x_val, y_val = arr_from_dataset(dataset=val_dataset)
    #     x_test, y_test = arr_from_dataset(dataset=test_dataset)

    #     in_idx = [feature_to_idx[f] for f in input_features]
    #     out_idx = feature_to_idx[output_feature]
    #     std = scaler.std_[out_idx]

    #     x_train = x_train[..., in_idx]
    #     x_val = x_val[..., in_idx]
    #     x_test = x_test[..., in_idx]

    #     y_train_pred, y_val_pred, y_test_pred = [], [], []
    #     for s in data.station_to_idx.values():
    #         model = model_fn()

    #         xtr = x_train[s, ...]
    #         xvl = x_val[s, ...]
    #         xte = x_test[s, ...]

    #         xtr = xtr.reshape(xtr.shape[0], -1)
    #         xvl = xvl.reshape(xvl.shape[0], -1)
    #         xte = xte.reshape(xte.shape[0], -1)

    #         model.fit(xtr, y_train[s, ...])

    #         y_train_pred.append(model.predict(xtr))
    #         y_val_pred.append(model.predict(xvl))
    #         y_test_pred.append(model.predict(xte))

    #     y_train_pred = np.concatenate(y_train_pred)
    #     y_val_pred = np.concatenate(y_val_pred)
    #     y_test_pred = np.concatenate(y_test_pred)

    #     train_rmse = (
    #         sk.metrics.root_mean_squared_error(y_train.flatten(), y_train_pred) * std
    #     )
    #     val_rmse = sk.metrics.root_mean_squared_error(y_val.flatten(), y_val_pred) * std
    #     test_rmse = (
    #         sk.metrics.root_mean_squared_error(y_test.flatten(), y_test_pred) * std
    #     )

    #     return asdict(
    #         Result(
    #             model=model_name,
    #             model_type="per_station",
    #             input_features=",".join(input_features),
    #             output_feature=output_feature,
    #             train_rmse=train_rmse,
    #             val_rmse=val_rmse,
    #             test_rmse=test_rmse,
    #         )
    #     )
    return


@app.cell
def _():
    # input_features = [
    #     "temp_c",
    #     "dewpoint_c",
    #     "wind_u_ms",
    #     "wind_v_ms",
    #     "radiation_wm2",
    #     "precip_log1p",
    #     "hour_sin",
    #     "hour_cos",
    #     "day_sin",
    #     "day_cos",
    # ]
    # input_feature_idx = [data.feature_to_idx[f] for f in input_features]
    # output_feature_idx = data.feature_to_idx[cfg.output_feature]

    # dataset = WindowDataset(
    #     arr=train_arr_scaled,
    #     history_len=cfg.history_hours,
    #     forecast_len=cfg.forecast_hours,
    #     input_feature_idx=input_feature_idx,
    #     output_feature_idx=output_feature_idx,
    #     all_stations_per_batch=True,
    # )

    # x_train, y_train = arr_from_dataset(dataset)
    # x_train.shape, y_train.shape
    return


@app.cell
def _(
    Result,
    WindowDataset,
    arr_from_dataset,
    asdict,
    cfg,
    data,
    np,
    scaler,
    sk,
    test_arr_scaled,
    train_arr_scaled,
    val_arr_scaled,
):
    def model_ml_per_station(
        train_arr_scaled,
        val_arr_scaled,
        test_arr_scaled,
        history_hours,
        forecast_hours,
        input_features,
        output_feature,
        feature_to_idx,
        scaler,
        model_name,
        model_fn,
    ):

        input_feature_idx = [feature_to_idx[f] for f in input_features]
        output_feature_idx = feature_to_idx[output_feature]
        std = scaler.std_[output_feature_idx]

        train_dataset = WindowDataset(
            arr=train_arr_scaled,
            history_len=history_hours,
            forecast_len=forecast_hours,
            input_feature_idx=input_feature_idx,
            output_feature_idx=output_feature_idx,
            all_stations_per_batch=True,
        )

        val_dataset = WindowDataset(
            arr=val_arr_scaled,
            history_len=history_hours,
            forecast_len=forecast_hours,
            input_feature_idx=input_feature_idx,
            output_feature_idx=output_feature_idx,
            all_stations_per_batch=True,
        )

        test_dataset = WindowDataset(
            arr=test_arr_scaled,
            history_len=history_hours,
            forecast_len=forecast_hours,
            input_feature_idx=input_feature_idx,
            output_feature_idx=output_feature_idx,
            all_stations_per_batch=True,
        )

        x_train, y_train = arr_from_dataset(dataset=train_dataset)
        x_val, y_val = arr_from_dataset(dataset=val_dataset)
        x_test, y_test = arr_from_dataset(dataset=test_dataset)

        y_train_pred, y_val_pred, y_test_pred = [], [], []
        for s in range(train_arr_scaled.shape[0]):
            model = model_fn()

            xtr = x_train[s, ...]
            xvl = x_val[s, ...]
            xte = x_test[s, ...]

            xtr = xtr.reshape(xtr.shape[0], -1)
            xvl = xvl.reshape(xvl.shape[0], -1)
            xte = xte.reshape(xte.shape[0], -1)

            model.fit(xtr, y_train[s, ...])

            y_train_pred.append(model.predict(xtr))
            y_val_pred.append(model.predict(xvl))
            y_test_pred.append(model.predict(xte))

        y_train_pred = np.concatenate(y_train_pred)
        y_val_pred = np.concatenate(y_val_pred)
        y_test_pred = np.concatenate(y_test_pred)

        train_rmse = (
            sk.metrics.root_mean_squared_error(y_train.flatten(), y_train_pred) * std
        )
        val_rmse = sk.metrics.root_mean_squared_error(y_val.flatten(), y_val_pred) * std
        test_rmse = (
            sk.metrics.root_mean_squared_error(y_test.flatten(), y_test_pred) * std
        )

        return asdict(
            Result(
                model=model_name,
                model_type="per_station",
                input_features=",".join(input_features),
                output_feature=output_feature,
                train_rmse=train_rmse,
                val_rmse=val_rmse,
                test_rmse=test_rmse,
            )
        )

    model_ml_per_station(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        history_hours=cfg.history_hours,
        forecast_hours=cfg.forecast_hours,
        input_features=["temp_c"],
        output_feature=cfg.output_feature,
        feature_to_idx=data.feature_to_idx,
        scaler=scaler,
        model_name="linear_regression",
        model_fn=lambda: sk.linear_model.LinearRegression(),
    )
    return (model_ml_per_station,)


@app.cell
def _(
    cfg,
    data,
    model_ml_per_station,
    scaler,
    sk,
    test_arr_scaled,
    train_arr_scaled,
    val_arr_scaled,
):
    model_ml_per_station(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        history_hours=cfg.history_hours,
        forecast_hours=cfg.forecast_hours,
        input_features=[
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
        ],
        output_feature=cfg.output_feature,
        feature_to_idx=data.feature_to_idx,
        scaler=scaler,
        model_name="linear_regression",
        model_fn=lambda: sk.linear_model.LinearRegression(),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Shared across stations
    """)


@app.cell(hide_code=True)
def _(Result, arr_from_dataset, asdict, sk):
    def model_ml_shared_station(
        train_dataset,
        val_dataset,
        test_dataset,
        input_features,
        output_feature,
        feature_to_idx,
        scaler,
        model_name,
        model_fn,
    ):
        x_train, y_train = arr_from_dataset(dataset=train_dataset)
        x_val, y_val = arr_from_dataset(dataset=val_dataset)
        x_test, y_test = arr_from_dataset(dataset=test_dataset)

        in_idx = [feature_to_idx[f] for f in input_features]
        out_idx = feature_to_idx[output_feature]
        std = scaler.std_[out_idx]

        x_train = x_train[..., in_idx].reshape(x_train.shape[0] * x_train.shape[1], -1)
        x_val = x_val[..., in_idx].reshape(x_val.shape[0] * x_val.shape[1], -1)
        x_test = x_test[..., in_idx].reshape(x_test.shape[0] * x_test.shape[1], -1)

        y_train = y_train.flatten()
        y_val = y_val.flatten()
        y_test = y_test.flatten()

        model = model_fn()
        model.fit(x_train, y_train)

        y_train_pred = model.predict(x_train)
        y_val_pred = model.predict(x_val)
        y_test_pred = model.predict(x_test)

        return asdict(
            Result(
                model=model_name,
                model_type="shared_station",
                input_features=",".join(input_features),
                output_feature=output_feature,
                train_rmse=sk.metrics.root_mean_squared_error(y_train, y_train_pred)
                * std,
                val_rmse=sk.metrics.root_mean_squared_error(y_val, y_val_pred) * std,
                test_rmse=sk.metrics.root_mean_squared_error(y_test, y_test_pred) * std,
            )
        )

    return (model_ml_shared_station,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: MLP + RNN
    """)


@app.cell(hide_code=True)
def _(WindowDataset, torch):
    def make_loader_from_arr(
        arr,
        history_hours,
        forecast_hours,
        input_feature_idx,
        output_feature_idx,
        all_stations_per_batch,
        batch_size,
        shuffle,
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
        )

    return (make_loader_from_arr,)


@app.cell(hide_code=True)
def _(torch):
    class MLP(torch.nn.Module):
        def __init__(self, n_input, n_hidden: list[int], n_output):
            super().__init__()

            layers = []
            n = n_input

            for h in n_hidden:
                layers += [
                    torch.nn.Linear(n, h),
                    torch.nn.LayerNorm(h),
                    torch.nn.GELU(),
                    torch.nn.Dropout(0.1),
                ]
                n = h

            self.net = torch.nn.Sequential(*layers)
            self.head = torch.nn.Linear(h, n_output)

        def forward(self, x):
            B, W, F = x.shape
            x = x.reshape(B, -1)
            h = self.net(x)
            y = self.head(h)
            y = y.squeeze(-1)  # from [B,1] to [B,] for loss_fn

            return y

    return (MLP,)


@app.cell(hide_code=True)
def _(
    Events,
    Loss,
    RootMeanSquaredError,
    create_supervised_evaluator,
    create_supervised_trainer,
    seed_everything,
    torch,
):
    def train_nn(
        model_fn,
        train_loader,
        val_loader,
        epochs,
        lr,
        weight_decay,
        loss_fn,
        device,
        seed,
    ):
        seed_everything(seed)

        model = model_fn().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        trainer = create_supervised_trainer(model, optimizer, loss_fn, device=device)

        train_evaluator = create_supervised_evaluator(
            model,
            metrics={"loss": Loss(loss_fn), "rmse": RootMeanSquaredError()},
            device=device,
        )
        val_evaluator = create_supervised_evaluator(
            model,
            metrics={"loss": Loss(loss_fn), "rmse": RootMeanSquaredError()},
            device=device,
        )

        @trainer.on(Events.EPOCH_COMPLETED)
        def log_results(trainer):
            train_evaluator.run(train_loader)
            val_evaluator.run(val_loader)
            tm = train_evaluator.state.metrics
            vm = val_evaluator.state.metrics
            print(
                f"Epoch {trainer.state.epoch:3d}  "
                f"train_loss {tm['loss']:.4f}  train_rmse {tm['rmse']:.4f}  |  "
                f"val_loss {vm['loss']:.4f}  val_rmse {vm['rmse']:.4f}"
            )

        trainer.run(train_loader, max_epochs=epochs)

        return model

    @torch.no_grad()
    def predict(model, loader, device):
        model.eval()
        y_trues, y_preds = [], []

        for x, y in loader:
            x = x.to(device)
            pred = model(x)
            y_trues.append(y.cpu())
            y_preds.append(pred.cpu())

        y_true = torch.cat(y_trues, dim=0)
        y_pred = torch.cat(y_preds, dim=0)

        return y_true.numpy(), y_pred.numpy()

    return predict, train_nn


@app.cell
def _(Result, asdict, make_loader_from_arr, predict, sk, torch, train_nn):
    def model_nn_shared_station(
        train_arr_scaled,
        val_arr_scaled,
        test_arr_scaled,
        history_hours,
        forecast_hours,
        input_features,
        output_feature,
        all_stations_per_batch,
        feature_to_idx,
        scaler,
        model_name,
        model_fn,
        batch_size,
        epochs,
        lr,
        seed,
        device,
    ):
        input_feature_idx = [feature_to_idx[f] for f in input_features]
        output_feature_idx = feature_to_idx[output_feature]
        std = scaler.std_[output_feature_idx]

        train_loader = make_loader_from_arr(
            arr=train_arr_scaled,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_feature_idx=input_feature_idx,
            output_feature_idx=output_feature_idx,
            all_stations_per_batch=all_stations_per_batch,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
        )
        val_loader = make_loader_from_arr(
            arr=val_arr_scaled,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_feature_idx=input_feature_idx,
            output_feature_idx=output_feature_idx,
            all_stations_per_batch=all_stations_per_batch,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )
        test_loader = make_loader_from_arr(
            arr=test_arr_scaled,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_feature_idx=input_feature_idx,
            output_feature_idx=output_feature_idx,
            all_stations_per_batch=all_stations_per_batch,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )

        model = train_nn(
            model_fn,
            train_loader,
            val_loader,
            epochs=epochs,
            lr=lr,
            weight_decay=1e-4,
            loss_fn=torch.nn.MSELoss(),
            device=device,
            seed=seed,
        )

        y_train, y_train_pred = predict(model, train_loader, device)
        y_val, y_val_pred = predict(model, val_loader, device)
        y_test, y_test_pred = predict(model, test_loader, device)

        train_rmse = sk.metrics.root_mean_squared_error(y_train, y_train_pred) * std
        val_rmse = sk.metrics.root_mean_squared_error(y_val, y_val_pred) * std
        test_rmse = sk.metrics.root_mean_squared_error(y_test, y_test_pred) * std

        return asdict(
            Result(
                model=model_name,
                model_type="shared_station",
                input_features=",".join(input_features),
                output_feature=output_feature,
                train_rmse=train_rmse,
                val_rmse=val_rmse,
                test_rmse=test_rmse,
            )
        )

    return (model_nn_shared_station,)


@app.cell
def _(
    MLP,
    cfg,
    data,
    model_nn_shared_station,
    scaler,
    test_arr_scaled,
    train_arr_scaled,
    val_arr_scaled,
):
    model_nn_shared_station(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        history_hours=cfg.history_hours,
        forecast_hours=cfg.forecast_hours,
        input_features=data.features,
        output_feature=cfg.output_feature,
        all_stations_per_batch=False,
        feature_to_idx=data.feature_to_idx,
        scaler=scaler,
        model_name="mlp",
        model_fn=lambda: MLP(
            n_input=cfg.history_hours * len(data.features),
            n_hidden=[128, 32],
            n_output=1,
        ),
        batch_size=512,
        epochs=5,
        lr=1e-3,
        seed=cfg.seed,
        device=cfg.device,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### shared across stations
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Results
    """)


@app.cell
def _(
    cfg,
    data,
    model_diurnal_per_station,
    model_ml_per_station,
    model_ml_shared_station,
    model_persistence_per_station,
    pl,
    scaler,
    sk,
    test_arr_scaled,
    test_dataset,
    train_arr_scaled,
    train_dataset,
    val_arr_scaled,
    val_dataset,
):
    results = [
        model_diurnal_per_station(
            df=data.weather_df,
            splits=cfg.splits,
            forecast_hours=cfg.forecast_hours,
            output_feature=cfg.output_feature,
        ),
        model_persistence_per_station(
            train_arr_scaled=train_arr_scaled,
            val_arr_scaled=val_arr_scaled,
            test_arr_scaled=test_arr_scaled,
            history_hours=cfg.history_hours,
            forecast_hours=cfg.forecast_hours,
            input_features=data.features,
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            batch_size=2048,
            seed=cfg.seed,
            device=cfg.device,
        ),
        model_ml_per_station(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            input_features=["temp_c"],
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="linear_regression",
            model_fn=lambda: sk.linear_model.LinearRegression(),
        ),
        model_ml_per_station(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            input_features=[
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
            ],
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="linear_regression",
            model_fn=lambda: sk.linear_model.LinearRegression(),
        ),
        model_ml_per_station(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            input_features=[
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
            ],
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="hist_gradientboost",
            model_fn=lambda: sk.ensemble.HistGradientBoostingRegressor(
                max_iter=100, early_stopping=True
            ),
        ),
        model_ml_shared_station(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            input_features=[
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
            ],
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="hist_gradientboost",
            model_fn=lambda: sk.ensemble.HistGradientBoostingRegressor(
                max_iter=500, early_stopping=True, max_leaf_nodes=127
            ),
        ),
    ]

    pl.from_dicts(results).with_columns(pl.col("input_features").str.split(by=","))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
