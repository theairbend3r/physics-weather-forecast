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
    from pathlib import Path
    from dataclasses import dataclass, field, asdict

    import scipy as sp
    import numpy as np
    import polars as pl
    import sklearn as sk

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
    return (
        Path,
        asdict,
        dataclass,
        datetime,
        field,
        mo,
        np,
        pl,
        plt,
        pwf,
        sk,
        torch,
    )


@app.cell
def _(Path, dataclass, datetime, field):
    @dataclass(frozen=True)
    class Config:
        # experiment
        seed: int = 99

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
        batch_size: int = 256

    cfg = Config()
    return (cfg,)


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
def _(cfg, data, test_arr_scaled, torch, train_arr_scaled, val_arr_scaled):
    class Dataset(torch.utils.data.Dataset):
        def __init__(self, arr, history_len, forecast_len, output_idx):

            self.x = torch.from_numpy(arr)
            self.history_len = history_len
            self.forecast_len = forecast_len
            self.output_idx = output_idx
            # self.scaler_std = float(scaler_std[output_idx])

            self.n = self.x.shape[1] - self.history_len - self.forecast_len + 1

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            t_start = idx
            t_end = t_start + self.history_len + self.forecast_len

            row = self.x[:, t_start:t_end, :]

            x = row[:, : self.history_len, :]
            y = row[:, -1, self.output_idx]

            return x, y

    g = torch.Generator().manual_seed(cfg.seed)

    train_loader = torch.utils.data.DataLoader(
        dataset=Dataset(
            arr=train_arr_scaled,
            history_len=cfg.history_hours,
            forecast_len=cfg.forecast_hours,
            output_idx=data.feature_to_idx[cfg.output_feature],
        ),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset=Dataset(
            arr=val_arr_scaled,
            history_len=cfg.history_hours,
            forecast_len=cfg.forecast_hours,
            output_idx=data.feature_to_idx[cfg.output_feature],
        ),
        batch_size=cfg.batch_size,
        shuffle=False,
    )
    test_loader = torch.utils.data.DataLoader(
        dataset=Dataset(
            arr=test_arr_scaled,
            history_len=cfg.history_hours,
            forecast_len=cfg.forecast_hours,
            output_idx=data.feature_to_idx[cfg.output_feature],
        ),
        batch_size=cfg.batch_size,
        shuffle=False,
    )
    return test_loader, train_loader, val_loader


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Modelling
    """)


@app.cell
def _(dataclass, np):
    @dataclass(frozen=True)
    class Result:
        model: str
        features: str | None
        train_rmse: float | None
        val_rmse: float
        test_rmse: float

    def arr_from_dataloader(dataloader):
        x_arr, y_arr = [], []

        for x, y in dataloader:
            x_arr.append(x.numpy())
            y_arr.append(y.numpy())

        x_arr = np.concatenate(x_arr)
        x_arr = np.moveaxis(x_arr, 1, 0)  # (station, hours, history, features)
        y_arr = np.concatenate(y_arr)
        y_arr = np.moveaxis(y_arr, 1, 0)  # (station, hours)

        return x_arr, y_arr

    return Result, arr_from_dataloader


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: persistence

    Temp after N hours remais the same.
    """)


@app.cell
def _(Result, asdict, pl):
    def model_persistence(df, splits, forecast_hours, output_feature):
        train_df = df.filter(
            pl.col("datetime").is_between(*splits["train"], closed="left")
        ).select(["station_id", "datetime", output_feature])
        val_df = df.filter(pl.col("datetime").is_between(*splits["val"], closed="left"))
        test_df = df.filter(
            pl.col("datetime").is_between(*splits["test"], closed="left")
        )

        train_error_df = (
            train_df.sort("station_id", "datetime")
            .select(["station_id", "datetime", output_feature])
            .with_columns(
                true_future_output=pl.col(output_feature)
                .shift(-forecast_hours)
                .over("station_id")
            )
            .drop_nulls("true_future_output")
            .with_columns(error=pl.col(output_feature) - pl.col("true_future_output"))
        )

        val_error_df = (
            val_df.sort("station_id", "datetime")
            .select(["station_id", "datetime", output_feature])
            .with_columns(
                true_future_output=pl.col(output_feature)
                .shift(-forecast_hours)
                .over("station_id")
            )
            .drop_nulls("true_future_output")
            .with_columns(error=pl.col(output_feature) - pl.col("true_future_output"))
        )

        test_error_df = (
            test_df.sort("station_id", "datetime")
            .select(["station_id", "datetime", output_feature])
            .with_columns(
                true_future_output=pl.col(output_feature)
                .shift(-forecast_hours)
                .over("station_id")
            )
            .drop_nulls("true_future_output")
            .with_columns(error=pl.col(output_feature) - pl.col("true_future_output"))
        )

        train_rmse = (train_error_df["error"] ** 2).mean() ** 0.5
        val_rmse = (val_error_df["error"] ** 2).mean() ** 0.5
        test_rmse = (test_error_df["error"] ** 2).mean() ** 0.5

        return asdict(
            Result(
                model="persistence",
                features=output_feature,
                train_rmse=train_rmse,
                val_rmse=val_rmse,
                test_rmse=test_rmse,
            )
        )

    return (model_persistence,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: average diurnal cycle
    """)


@app.cell(hide_code=True)
def _(Result, asdict, pl):
    def model_diurnal(df, splits, forecast_hours, output_feature):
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
                features=output_feature,
                train_rmse=None,
                val_rmse=val_rmse,
                test_rmse=test_rmse,
            )
        )

    return (model_diurnal,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model: linear regression
    """)


@app.cell
def _(Result, arr_from_dataloader, asdict, data, np, sk):
    def model_classical_ml(
        train_loader,
        val_loader,
        test_loader,
        output_feature,
        use_all_features_as_input: bool,
        output_idx,
        scaler,
        model_name,
        model_fn,
    ):
        x_train, y_train = arr_from_dataloader(dataloader=train_loader)
        x_val, y_val = arr_from_dataloader(dataloader=val_loader)
        x_test, y_test = arr_from_dataloader(dataloader=test_loader)

        std = scaler.std_[output_idx]

        if not use_all_features_as_input:
            x_train = x_train[..., output_idx]
            x_val = x_val[..., output_idx]
            x_test = x_test[..., output_idx]

        train_mse_per_station, val_mse_per_station, test_mse_per_station = (
            [],
            [],
            [],
        )
        for s in data.station_to_idx.values():
            model = model_fn()

            xtr = x_train[s, ...]
            xvl = x_val[s, ...]
            xte = x_test[s, ...]

            xtr = xtr.reshape(xtr.shape[0], -1)
            xvl = xvl.reshape(xvl.shape[0], -1)
            xte = xte.reshape(xte.shape[0], -1)

            model.fit(xtr, y_train[s, ...])

            y_train_pred = model.predict(xtr)
            y_val_pred = model.predict(xvl)
            y_test_pred = model.predict(xte)

            train_mse_per_station.append(
                sk.metrics.mean_squared_error(y_train[s, ...], y_train_pred)
            )
            val_mse_per_station.append(
                sk.metrics.mean_squared_error(y_val[s, ...], y_val_pred)
            )
            test_mse_per_station.append(
                sk.metrics.mean_squared_error(y_test[s, ...], y_test_pred)
            )

        train_rmse = float(np.sqrt(np.array(train_mse_per_station).mean()) * std)
        val_rmse = float(np.sqrt(np.array(val_mse_per_station).mean()) * std)
        test_rmse = float(np.sqrt(np.array(test_mse_per_station).mean()) * std)

        feat = "all" if use_all_features_as_input else output_feature
        return asdict(
            Result(
                model=model_name,
                features=feat,
                train_rmse=train_rmse,
                val_rmse=val_rmse,
                test_rmse=test_rmse,
            )
        )

    return (model_classical_ml,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Results
    """)


@app.cell
def _(
    cfg,
    data,
    model_classical_ml,
    model_diurnal,
    model_persistence,
    pl,
    scaler,
    sk,
    test_loader,
    train_loader,
    val_loader,
):
    results = [
        model_diurnal(
            df=data.weather_df,
            splits=cfg.splits,
            forecast_hours=cfg.forecast_hours,
            output_feature=cfg.output_feature,
        ),
        model_persistence(
            df=data.weather_df,
            splits=cfg.splits,
            forecast_hours=cfg.forecast_hours,
            output_feature=cfg.output_feature,
        ),
        model_classical_ml(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            output_feature=cfg.output_feature,
            use_all_features_as_input=False,
            output_idx=data.feature_to_idx[cfg.output_feature],
            scaler=scaler,
            model_name="linear_regression",
            model_fn=lambda: sk.linear_model.LinearRegression(),
        ),
        model_classical_ml(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            output_feature=cfg.output_feature,
            use_all_features_as_input=True,
            output_idx=data.feature_to_idx[cfg.output_feature],
            scaler=scaler,
            model_name="linear_regression",
            model_fn=lambda: sk.linear_model.LinearRegression(),
        ),
    ]

    pl.from_dicts(results)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
