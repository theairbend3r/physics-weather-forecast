import time
import datetime
from pathlib import Path
from pprint import pprint
from dataclasses import dataclass, field

import numpy as np
import polars as pl
import sklearn as sk


import torch

import physics_weather_forecast as pwf


@dataclass(frozen=True)
class Config:
    # experiment
    seed: int = 99
    device: torch.device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    # data
    stations_data_path: Path = Path("./data/meta/stations_meta.csv")
    weather_data_path: Path = Path("./data/processed/weather_data_processed.parquet")

    splits: dict = field(
        default_factory=lambda: {
            "train": (
                datetime.datetime(2002, 1, 1, tzinfo=datetime.UTC),
                datetime.datetime(2022, 1, 1, tzinfo=datetime.UTC),
            ),
            "val": (
                datetime.datetime(2022, 1, 1, tzinfo=datetime.UTC),
                datetime.datetime(2023, 1, 1, tzinfo=datetime.UTC),
            ),
            "test": (
                datetime.datetime(2023, 1, 1, tzinfo=datetime.UTC),
                datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC),
            ),
        }
    )

    # ml
    output_feature: str = "temp_c"
    history_hours: int = 6
    forecast_hours: int = 3


cfg = Config()
pprint(cfg)


data = pwf.dataset.load_weather_data(
    weather_data_path="./data/processed/weather_data_processed.parquet",
    stations_data_path="./data/meta/stations_meta.csv",
    max_km=100,
)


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

experiments = [
    lambda: pwf.models.model_persistence_per_station(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        history_hours=cfg.history_hours,
        forecast_hours=cfg.forecast_hours,
        input_features=[cfg.output_feature],
        output_feature=cfg.output_feature,
        feature_to_idx=data.feature_to_idx,
        scaler=scaler,
        batch_size=1024,
        seed=cfg.seed,
        device="cpu",
    ),
    lambda: pwf.models.model_ml_per_station(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        history_hours=cfg.history_hours,
        forecast_hours=cfg.forecast_hours,
        input_features=[cfg.output_feature],
        output_feature=cfg.output_feature,
        feature_to_idx=data.feature_to_idx,
        scaler=scaler,
        model_name="linear_regression",
        model_fn=lambda: sk.linear_model.LinearRegression(),
    ),
    lambda: pwf.models.model_ml_per_station(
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
    ),
    lambda: pwf.models.model_ml_per_station(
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
        model_name="hist_gradientboosting",
        model_fn=lambda: sk.ensemble.HistGradientBoostingRegressor(
            max_iter=200,
            early_stopping=True,
            max_leaf_nodes=64,
            random_state=cfg.seed,
        ),
    ),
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
    #         max_iter=150,
    #         early_stopping=True,
    #         max_leaf_nodes=32,
    #         random_state=cfg.seed,
    #     ),
    # ),
    # === NN =====================================
    lambda: pwf.models.model_nn_shared_station(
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
        model_fn=lambda: pwf.models.MLP(
            n_input=cfg.history_hours * len(data.features),
            n_hidden=[128, 64, 32],
            n_output=1,
        ),
        batch_size=1024,
        epochs=100,
        lr=3e-4,
        patience=10,
        seed=cfg.seed,
        device=cfg.device,
    ),
    lambda: pwf.models.model_nn_shared_station(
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
        model_name="gru",
        model_fn=lambda: pwf.models.GRU(
            n_features=len(data.features),
            n_hidden=128,
            n_layers=3,
            n_output=1,
        ),
        batch_size=1024,
        epochs=100,
        lr=3e-4,
        patience=10,
        seed=cfg.seed,
        device=cfg.device,
    ),
    # # == GNN ================================
    # # lambda: pwf.models.model_gnn(
    # #     train_arr_scaled=train_arr_scaled,
    # #     val_arr_scaled=val_arr_scaled,
    # #     test_arr_scaled=test_arr_scaled,
    # #     history_hours=cfg.history_hours,
    # #     forecast_hours=cfg.forecast_hours,
    # #     input_features=data.features,
    # #     output_feature=cfg.output_feature,
    # #     feature_to_idx=data.feature_to_idx,
    # #     scaler=scaler,
    # #     model_name="gcn",
    # #     model_fn=lambda: pwf.models.GCN(
    # #         in_channels=cfg.history_hours * len(data.features),
    # #         hidden_channels=128,
    # #         dropout=0.3,
    # #     ),
    # #     edge_index=np.array(data.edges).T,
    # #     batch_size=1024,
    # #     epochs=100,
    # #     lr=3e-4,
    # #     patience=10,
    # #     seed=cfg.seed,
    # #     device=cfg.device,
    # # ),
    # # lambda: pwf.models.model_gnn(
    # #     train_arr_scaled=train_arr_scaled,
    # #     val_arr_scaled=val_arr_scaled,
    # #     test_arr_scaled=test_arr_scaled,
    # #     history_hours=cfg.history_hours,
    # #     forecast_hours=cfg.forecast_hours,
    # #     input_features=data.features,
    # #     output_feature=cfg.output_feature,
    # #     feature_to_idx=data.feature_to_idx,
    # #     scaler=scaler,
    # #     model_name="graphconv",
    # #     model_fn=lambda: pwf.models.GraphNet(
    # #         in_channels=cfg.history_hours * len(data.features),
    # #         hidden_channels=128,
    # #         dropout=0.3,
    # #     ),
    # #     edge_index=np.array(data.edges).T,
    # #     batch_size=1024,
    # #     epochs=100,
    # #     lr=3e-4,
    # #     patience=10,
    # #     seed=cfg.seed,
    # #     device=cfg.device,
    # # ),
    # # lambda: pwf.models.model_gnn(
    # #     train_arr_scaled=train_arr_scaled,
    # #     val_arr_scaled=val_arr_scaled,
    # #     test_arr_scaled=test_arr_scaled,
    # #     history_hours=cfg.history_hours,
    # #     forecast_hours=cfg.forecast_hours,
    # #     input_features=data.features,
    # #     output_feature=cfg.output_feature,
    # #     feature_to_idx=data.feature_to_idx,
    # #     scaler=scaler,
    # #     model_name="gat",
    # #     model_fn=lambda: pwf.models.GAT(
    # #         in_channels=cfg.history_hours * len(data.features),
    # #         hidden_channels=64,
    # #         heads=8,
    # #         dropout=0.3,
    # #     ),
    # #     edge_index=np.array(data.edges).T,
    # #     batch_size=1024,
    # #     epochs=100,
    # #     lr=3e-4,
    # #     patience=10,
    # #     seed=cfg.seed,
    # #     device=cfg.device,
    # # ),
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
        model_name="gatedgraphconv",
        model_fn=lambda: pwf.models.GatedGraphConv(
            in_channels=cfg.history_hours * len(data.features),
            hidden_channels=128,
            dropout=0.1,
            edge_dim=None,
        ),
        edge_index=np.array(data.edges).T,
        edge_attr=None,
        batch_size=1024,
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
        model_name="gatedgraphconv_edgeattr",
        model_fn=lambda: pwf.models.GatedGraphConv(
            in_channels=cfg.history_hours * len(data.features),
            hidden_channels=128,
            dropout=0.1,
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
        model_name="gatedgraphconv_edgeattr_gru",
        model_fn=lambda: pwf.models.GatedGraphConv_GRU(
            n_features=len(data.features),
            gru_layers=3,
            gru_hidden=64,
            hidden_channels=128,
            dropout=0.1,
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
        model_name="gatedgraphconv_edgeattr_gru",
        model_fn=lambda: pwf.models.GatedGraphConv_GRU_Interleaved(
            n_features=len(data.features),
            history_hours=cfg.history_hours,
            gru_layers=3,
            gru_hidden=64,
            hidden_channels=128,
            dropout=0.1,
            edge_dim=1,
        ),
        edge_index=np.array(data.edges).T,
        edge_attr=data.edge_attr,
        batch_size=512,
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

    try:
        res, details = fn()
    except Exception as e:
        print(f"[{i}/{len(experiments)}] FAILED: {e!r}", flush=True)
        continue

    print(f"[{i}/{len(experiments)}] finished in {time.perf_counter() - t0:.1f}s")
    pprint({k: v for k, v in res.items() if k not in ["y_test_pred", "y_test_true"]})

    test_metrics = pwf.results.calc_metrics(
        y_true=res["y_test_true"], y_pred=res["y_test_pred"]
    )
    test_metrics = {f"test_{k}": v for k, v in test_metrics.items()}

    res = {k: v for k, v in res.items() if k not in ["y_test_true", "y_test_pred"]}

    row = {**res, **test_metrics}
    results.append(row)

    if details is not None and res["model"] == "gatedgraphconv_edgeattr_gru":
        # full model
        torch.save(details["model"], f"artefacts/{res['model']}_bin.pt")
        # scaler, cfg, edge_index
        torch.save(
            {k: v for k, v in details.items() if k != "model"},
            f"artefacts/{res['model']}_data.pt",
        )


# create df
df = pl.from_dicts(results).with_columns(pl.col("input_features").str.split(by=","))

# calc skill
persist_rmse = df.filter(pl.col("model") == "persistence")["test_rmse"][0]
df = df.with_columns(
    (1 - pl.col("test_rmse") / persist_rmse).alias("test_skill_vs_persistence")
)

print(df)

# write to disk
path = Path("./results.csv")
df.with_columns(pl.col("input_features").list.join(",")).write_csv(path)
print(f"\nResults saved here: {path}.\n")
