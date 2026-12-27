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

    return (
        Path,
        dataclass,
        datetime,
        field,
        mo,
        np,
        pl,
        plt,
        pprint,
        pwf,
        time,
        torch,
    )


@app.cell
def _(Path, dataclass, datetime, field, pprint, torch):
    @dataclass(frozen=True)
    class Config:
        # experiment
        seed: int = 99
        device: str = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cpu")
        )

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
    pprint(cfg)
    return (cfg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load data

    Station and Weather data (with feature engineering)
    """)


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
        edge_dist_km=data.edge_dist_km,
        title="Edges and Haversine Distances",
        figsize=(10, 10),
    )


@app.cell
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
    ### Results
    """)


@app.cell
def _(
    cfg,
    data,
    np,
    pl,
    pprint,
    pwf,
    scaler,
    test_arr_scaled,
    time,
    train_arr_scaled,
    val_arr_scaled,
):
    experiments = [
        # lambda: pwf.models.model_persistence_per_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=[cfg.output_feature],
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     batch_size=1024,
        #     seed=cfg.seed,
        #     device="cpu",
        # ),
        # lambda: pwf.models.model_ml_per_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=[cfg.output_feature],
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="linear_regression",
        #     model_fn=lambda: sk.linear_model.LinearRegression(),
        # ),
        # lambda: pwf.models.model_ml_per_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=[
        #         "temp_c",
        #         "dewpoint_c",
        #         "wind_u_ms",
        #         "wind_v_ms",
        #         "radiation_wm2",
        #         "precip_log1p",
        #         "hour_sin",
        #         "hour_cos",
        #         "day_sin",
        #         "day_cos",
        #     ],
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="linear_regression",
        #     model_fn=lambda: sk.linear_model.LinearRegression(),
        # ),
        # lambda: pwf.models.model_ml_per_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=[
        #         "temp_c",
        #         "dewpoint_c",
        #         "wind_u_ms",
        #         "wind_v_ms",
        #         "radiation_wm2",
        #         "precip_log1p",
        #         "hour_sin",
        #         "hour_cos",
        #         "day_sin",
        #         "day_cos",
        #     ],
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="hist_gradientboosting",
        #     model_fn=lambda: sk.ensemble.HistGradientBoostingRegressor(
        #         max_iter=200,
        #         early_stopping=True,
        #         max_leaf_nodes=64,
        #         random_state=cfg.seed,
        #     ),
        # ),
        # lambda: pwf.models.model_ml_shared_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=[
        #         "temp_c",
        #         "dewpoint_c",
        #         "wind_u_ms",
        #         "wind_v_ms",
        #         "radiation_wm2",
        #         "precip_log1p",
        #         "hour_sin",
        #         "hour_cos",
        #         "day_sin",
        #         "day_cos",
        #         "station_x",
        #         "station_y",
        #         "station_altitude",
        #     ],
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="hist_gradientboost",
        #     model_fn=lambda: sk.ensemble.HistGradientBoostingRegressor(
        #         max_iter=200,
        #         early_stopping=True,
        #         max_leaf_nodes=64,
        #         random_state=cfg.seed,
        #     ),
        # ),
        # # === NN =====================================
        # lambda: pwf.models.model_nn_shared_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=data.features,
        #     output_feature=cfg.output_feature,
        #     all_stations_per_batch=False,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="mlp",
        #     model_fn=lambda: pwf.models.MLP(
        #         n_input=cfg.history_hours * len(data.features),
        #         n_hidden=[128, 64, 32],
        #         n_output=1,
        #     ),
        #     batch_size=2048,
        #     epochs=100,
        #     lr=3e-4,
        #     patience=10,
        #     seed=cfg.seed,
        #     device=cfg.device,
        # ),
        # lambda: pwf.models.model_nn_shared_station(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=data.features,
        #     output_feature=cfg.output_feature,
        #     all_stations_per_batch=False,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="gru",
        #     model_fn=lambda: pwf.models.GRU(
        #         n_features=len(data.features),
        #         n_hidden=128,
        #         n_layers=3,
        #         n_output=1,
        #     ),
        #     batch_size=2048,
        #     epochs=100,
        #     lr=3e-4,
        #     patience=10,
        #     seed=cfg.seed,
        #     device=cfg.device,
        # ),
        # # == GNN ================================
        # lambda: pwf.models.model_gnn(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=data.features,
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="gcn",
        #     model_fn=lambda: pwf.models.GCN(
        #         in_channels=cfg.history_hours * len(data.features),
        #         hidden_channels=128,
        #         dropout=0.3,
        #     ),
        #     edge_index=np.array(data.edges).T,
        #     batch_size=2048,
        #     epochs=100,
        #     lr=3e-4,
        #     patience=10,
        #     seed=cfg.seed,
        #     device=cfg.device,
        # ),
        # lambda: pwf.models.model_gnn(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=data.features,
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="graphconv",
        #     model_fn=lambda: pwf.models.GraphNet(
        #         in_channels=cfg.history_hours * len(data.features),
        #         hidden_channels=128,
        #         dropout=0.3,
        #     ),
        #     edge_index=np.array(data.edges).T,
        #     batch_size=2048,
        #     epochs=100,
        #     lr=3e-4,
        #     patience=10,
        #     seed=cfg.seed,
        #     device=cfg.device,
        # ),
        # lambda: pwf.models.model_gnn(
        #     train_arr_scaled=train_arr_scaled,
        #     val_arr_scaled=val_arr_scaled,
        #     test_arr_scaled=test_arr_scaled,
        #     history_hours=cfg.history_hours,
        #     forecast_hours=cfg.forecast_hours,
        #     input_features=data.features,
        #     output_feature=cfg.output_feature,
        #     feature_to_idx=data.feature_to_idx,
        #     scaler=scaler,
        #     model_name="gat",
        #     model_fn=lambda: pwf.models.GAT(
        #         in_channels=cfg.history_hours * len(data.features),
        #         hidden_channels=64,
        #         heads=8,
        #         dropout=0.3,
        #     ),
        #     edge_index=np.array(data.edges).T,
        #     batch_size=2048,
        #     epochs=100,
        #     lr=3e-4,
        #     patience=10,
        #     seed=cfg.seed,
        #     device=cfg.device,
        # ),
        lambda: pwf.models.model_gnn(
            train_arr_scaled=train_arr_scaled,
            val_arr_scaled=val_arr_scaled,
            test_arr_scaled=test_arr_scaled,
            history_hours=cfg.history_hours,
            forecast_hours=cfg.forecast_hours,
            input_features=data.features,
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="gated_gcn",
            model_fn=lambda: pwf.models.GatedGCN(
                in_channels=cfg.history_hours * len(data.features),
                hidden_channels=128,
                dropout=0.3,
                edge_dim=None,
            ),
            edge_index=np.array(data.edges).T,
            edge_attr=None,
            batch_size=2048,
            epochs=100,
            lr=3e-4,
            patience=10,
            seed=cfg.seed,
            device=cfg.device,
        ),
        lambda: pwf.models.model_gnn(
            train_arr_scaled=train_arr_scaled,
            val_arr_scaled=val_arr_scaled,
            test_arr_scaled=test_arr_scaled,
            history_hours=cfg.history_hours,
            forecast_hours=cfg.forecast_hours,
            input_features=data.features,
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="gated_gcn_edgeattr",
            model_fn=lambda: pwf.models.GatedGCN(
                in_channels=cfg.history_hours * len(data.features),
                hidden_channels=128,
                dropout=0.3,
                edge_dim=1,
            ),
            edge_index=np.array(data.edges).T,
            edge_attr=data.edge_attr,
            batch_size=2048,
            epochs=100,
            lr=3e-4,
            patience=10,
            seed=cfg.seed,
            device=cfg.device,
        ),
        lambda: pwf.models.model_gnn(
            train_arr_scaled=train_arr_scaled,
            val_arr_scaled=val_arr_scaled,
            test_arr_scaled=test_arr_scaled,
            history_hours=cfg.history_hours,
            forecast_hours=cfg.forecast_hours,
            input_features=data.features,
            output_feature=cfg.output_feature,
            feature_to_idx=data.feature_to_idx,
            scaler=scaler,
            model_name="gated_gcn_edgeattr_gru",
            model_fn=lambda: pwf.models.GatedGCN_GRU(
                n_features=len(data.features),
                history_hours=cfg.history_hours,
                hidden_channels=128,
                gru_hidden=64,
                dropout=0.3,
                edge_dim=1,
            ),
            edge_index=np.array(data.edges).T,
            edge_attr=data.edge_attr,
            batch_size=1024,
            epochs=100,
            lr=3e-4,
            patience=10,
            seed=cfg.seed,
            device=cfg.device,
        ),
    ]

    results = []
    for i, fn in enumerate(experiments, start=1):
        print(f"\n[{i}/{len(experiments)}] started...")

        t0 = time.perf_counter()
        res = fn()
        results.append(res)

        print(f"[{i}/{len(experiments)}] finished in {time.perf_counter() - t0:.1f}s")
        pprint(res)

    df = pl.from_dicts(results).with_columns(pl.col("input_features").str.split(by=","))
    print(df)
    df.with_columns(pl.col("input_features").list.join(",")).write_csv("./results.csv")
    df


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
