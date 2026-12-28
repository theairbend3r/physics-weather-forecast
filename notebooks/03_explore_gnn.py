import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Explore Graph Neural Networks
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
    import torch.nn.functional as F
    import ignite
    import torch_geometric

    from ignite.engine import (
        Events,
        create_supervised_evaluator,
        create_supervised_trainer,
    )

    import physics_weather_forecast as pwf

    SEED = 99
    return F, SEED, datetime, ignite, mo, np, pl, pwf, torch, torch_geometric


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load data
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Weather data (with feature engineering)
    """)


@app.cell
def _(np, pl):
    # weather data ==========
    weather_df = pl.read_parquet(
        "./data/processed/weather_data_processed.parquet"
    ).sort("station_id", "datetime")

    weather_df = weather_df.with_columns(
        precip_log1p=pl.col("precip_mm_h").log1p(),
        hour_sin=(2 * np.pi * pl.col("datetime").dt.hour() / 24).sin(),
        hour_cos=(2 * np.pi * pl.col("datetime").dt.hour() / 24).cos(),
        day_sin=(2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25).sin(),
        day_cos=(2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25).cos(),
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
    ]

    idx_to_feature = dict(enumerate(features))
    feature_to_idx = {sid: i for i, sid in idx_to_feature.items()}

    weather_df.select(features).null_count()
    return feature_to_idx, idx_to_feature, weather_df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Station meta data
    """)


@app.cell
def _(pl, pwf, weather_df):
    # station data ========
    stations_df = pl.read_csv("./data/meta/stations_meta.csv").sort("station_id")

    # keep only the stations that are in the weather data
    stations_df = stations_df.filter(
        pl.col("station_id").is_in(weather_df["station_id"].unique().sort().to_list())
    ).sort("station_id")

    x_km, y_km = pwf.graph.latlon_to_xy(
        lat=stations_df["lat"].to_numpy(), lon=stations_df["lon"].to_numpy()
    )
    stations_df = stations_df.with_columns(x_km=pl.Series(x_km), y_km=pl.Series(y_km))

    idx_to_station = dict(enumerate(sorted(stations_df["station_id"].to_list())))
    station_to_idx = {sid: i for i, sid in idx_to_station.items()}

    assert (
        stations_df["station_id"].to_list()
        == weather_df["station_id"].unique().sort().to_list()
    ), "station mismatch between weather data and metadata"

    idx_to_station
    return idx_to_station, station_to_idx, stations_df


@app.cell(expand_output=True)
def _(idx_to_station, pwf, stations_df):
    edges = pwf.graph.create_edges(
        xy=stations_df.select("x_km", "y_km").to_numpy(),
        method="delaunay",
        max_km=100,
    )

    pwf.viz.plot_stations_as_graph(
        stations_df=stations_df,
        edge_connections=[(idx_to_station[s], idx_to_station[t]) for s, t in edges],
        edge_dist_km=None,
        title="Edges",
        figsize=(10, 10),
    )
    return (edges,)


@app.cell
def _(feature_to_idx, pwf, weather_df):
    pwf.viz.plot_station_features_df(
        df=weather_df, station_id=235, features=list(feature_to_idx)
    )


@app.cell
def _(datetime, feature_to_idx, pwf, weather_df):
    pwf.viz.plot_station_features_df(
        df=weather_df,
        station_id=235,
        features=list(feature_to_idx),
        start=datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC),
        end=datetime.datetime(2016, 12, 31, tzinfo=datetime.UTC),
    )


@app.cell
def _(datetime, feature_to_idx, pwf, station_to_idx, weather_df):
    df_splits = pwf.dataset._split_into_trainvaltest(
        df=weather_df,
        splits={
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
        },
    )

    train_arr = pwf.dataset._create_arr_from_df(
        df=df_splits["train"],
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    val_arr = pwf.dataset._create_arr_from_df(
        df=df_splits["val"],
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    test_arr = pwf.dataset._create_arr_from_df(
        df=df_splits["test"],
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )

    train_arr.shape, val_arr.shape, test_arr.shape
    return test_arr, train_arr, val_arr


@app.cell
def _(idx_to_feature, pwf, test_arr, train_arr, val_arr):
    # normalise data
    feature_idx_to_normalise = [
        i
        for i, f in idx_to_feature.items()
        if f not in ["day_cos", "day_sin", "hour_cos", "hour_sin"]
    ]

    scaler = pwf.preprocess.Scaler(feature_idx_to_normalise)

    train_arr_scaled = scaler.fit_transform(arr=train_arr)
    val_arr_scaled = scaler.transform(arr=val_arr)
    test_arr_scaled = scaler.transform(arr=test_arr)

    train_arr_scaled.shape, val_arr_scaled.shape, test_arr_scaled.shape
    return scaler, test_arr_scaled, train_arr_scaled, val_arr_scaled


@app.cell
def _(feature_to_idx, pwf, test_arr_scaled, train_arr_scaled, val_arr_scaled):
    pwf.viz.visualise_feature_scaling(
        train_arr_scaled=train_arr_scaled,
        val_arr_scaled=val_arr_scaled,
        test_arr_scaled=test_arr_scaled,
        feature_to_idx=feature_to_idx,
    )


@app.cell
def _(edges, torch):
    HISTORY_HOURS = 6
    FORECAST_HOURS = 3
    BATCH_SIZE = 256

    edge_index = torch.tensor(edges, dtype=torch.long).T.contiguous()
    edge_index
    return BATCH_SIZE, FORECAST_HOURS, HISTORY_HOURS, edge_index


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### GNN (pytorch-raw vs pytorch-geometric)
    """)


@app.cell
def _(torch):
    def basic_gnn_mechanics():
        x = torch.tensor(
            [
                [1.0, 1.0],  # node 0
                [2.0, 2.0],  # node 1
                [3.0, 3.0],  # node 2
            ]
        )

        edge_index = torch.tensor(
            [
                [0, 2, 1],  # src
                [1, 1, 0],  # dst
            ]
        )
        src, tgt = edge_index
        print(src)
        print(tgt)

        x_agg = torch.zeros_like(x)

        print()
        print("agg\n", x_agg)
        print()

        # create message + aggregate message
        # can replace the loop with a vectorised version  ===
        # loop ==
        # for i in range(x.shape[0]):
        #     neighbours = src[dst == i]
        #     x_agg[i] = x[neighbours].sum(dim=0)
        # vectorised ==
        x_j = x[src]
        x_agg.index_add_(0, tgt, x_j)

        # update message
        lin_self = torch.nn.Linear(2, 4, bias=False)
        lin_neigh = torch.nn.Linear(2, 4, bias=True)
        x_out = torch.relu(lin_self(x) + lin_neigh(x_agg))

        print("=" * 10)
        print("x: ", x)
        print("agg:", x_agg)
        print("update:", x_out)

    basic_gnn_mechanics()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PyTorch Raw
    """)


@app.cell
def _(torch):
    class DatasetRaw(torch.utils.data.Dataset):
        def __init__(self, arr, history_len, forecast_len, output_idx, scaler_std):

            self.x = torch.from_numpy(arr)
            self.history_len = history_len
            self.forecast_len = forecast_len
            self.output_idx = output_idx
            self.scaler_std = float(scaler_std[output_idx])

            self.n = self.x.shape[1] - self.history_len - self.forecast_len + 1

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            t_start = idx
            t_end = t_start + self.history_len + self.forecast_len

            row = self.x[:, t_start:t_end, :]

            x = row[:, : self.history_len, :]

            y_t = row[:, self.history_len - 1, self.output_idx]
            y_tn = row[:, -1, self.output_idx]
            y = (y_tn - y_t) * self.scaler_std

            return x, y

    def collate_fn(batch, edge_index):
        """
        Collate similar to how pytorch_geometric does it
        """
        xs, ys = zip(*batch)
        batch_size = len(xs)
        num_nodes = xs[0].shape[0]

        x = torch.cat(xs, dim=0).flatten(1)
        y = torch.cat(ys, dim=0)

        offsets = (
            torch.arange(batch_size).repeat_interleave(edge_index.shape[1]) * num_nodes
        )
        e_idx = edge_index.repeat(1, batch_size) + offsets

        return x, y, e_idx

    class GNNRaw(torch.nn.Module):
        def __init__(self, n_input, n_hidden, n_output):
            super().__init__()
            self.lin_self = torch.nn.Linear(n_input, n_hidden, bias=False)
            self.lin_neigh = torch.nn.Linear(n_input, n_hidden, bias=True)
            self.out = torch.nn.Linear(n_hidden, n_output, bias=True)

        def forward(self, x, edge_index):
            src, tgt = edge_index
            # create message
            x_j = x[:, src]

            # aggregate message
            x_agg = torch.zeros_like(x)
            x_agg.index_add_(1, tgt, x_j)

            # update node features
            x_out = self.lin_self(x) + self.lin_neigh(x_agg)
            x_out = torch.relu(x_out)

            # output
            y = self.out(x_out).squeeze(-1)

            return y

    return DatasetRaw, GNNRaw


@app.cell
def _(SEED, torch):
    g = torch.Generator().manual_seed(SEED)
    return (g,)


@app.cell
def _(
    BATCH_SIZE,
    DatasetRaw,
    FORECAST_HOURS,
    HISTORY_HOURS,
    feature_to_idx,
    g,
    scaler,
    test_arr_scaled,
    torch,
    train_arr_scaled,
    val_arr_scaled,
):
    train_loader_raw = torch.utils.data.DataLoader(
        dataset=DatasetRaw(
            arr=train_arr_scaled,
            history_len=HISTORY_HOURS,
            forecast_len=FORECAST_HOURS,
            output_idx=feature_to_idx["temp_c"],
            scaler_std=scaler.std_,
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        # collate_fn=functools.partial(collate_fn, edge_index=edge_index),
        generator=g,
    )
    val_loader_raw = torch.utils.data.DataLoader(
        dataset=DatasetRaw(
            arr=val_arr_scaled,
            history_len=HISTORY_HOURS,
            forecast_len=FORECAST_HOURS,
            output_idx=feature_to_idx["temp_c"],
            scaler_std=scaler.std_,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        # collate_fn=functools.partial(collate_fn, edge_index=edge_index),
    )
    test_loader_raw = torch.utils.data.DataLoader(
        dataset=DatasetRaw(
            arr=test_arr_scaled,
            history_len=HISTORY_HOURS,
            forecast_len=FORECAST_HOURS,
            output_idx=feature_to_idx["temp_c"],
            scaler_std=scaler.std_,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        # collate_fn=functools.partial(collate_fn, edge_index=edge_index),
    )
    return test_loader_raw, train_loader_raw, val_loader_raw


@app.cell
def _(
    GNNRaw,
    edge_index,
    ignite,
    test_loader_raw,
    torch,
    train_loader_raw,
    val_loader_raw,
):
    def train_raw(edge_index):
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = GNNRaw(n_input=60, n_hidden=30, n_output=1).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()
        edge_index = edge_index.to(device)

        def train_step(engine, batch):
            model.train()
            x, y = batch
            x = x.flatten(2).to(device)  # [B, N, 60]
            y = y.to(device)  # [B, N]

            pred = model(x, edge_index)
            loss = loss_fn(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            return loss.item()

        def eval_step(engine, batch):
            model.eval()
            with torch.no_grad():
                x, y = batch
                x = x.flatten(2).to(device)
                y = y.to(device)
                pred = model(x, edge_index)

            return pred.reshape(-1), y.reshape(-1)

        trainer = ignite.engine.Engine(train_step)
        evaluator = ignite.engine.Engine(eval_step)

        ignite.metrics.RunningAverage(output_transform=lambda loss: loss).attach(
            trainer, "loss"
        )

        ignite.metrics.RootMeanSquaredError().attach(evaluator, "rmse")

        @trainer.on(ignite.engine.Events.EPOCH_COMPLETED)
        def log_epoch(engine):
            evaluator.run(val_loader_raw)
            train_rmse = engine.state.metrics["loss"] ** 0.5
            val_rmse = evaluator.state.metrics["rmse"]
            print(
                f"epoch {engine.state.epoch:2d} | train RMSE {train_rmse:.3f} Celsius | val RMSE {val_rmse:.3f} Celsius"
            )

        trainer.run(train_loader_raw, max_epochs=50)
        evaluator.run(test_loader_raw)

        print(f"test RMSE {evaluator.state.metrics['rmse']:.3f} Celsius")

    train_raw(edge_index)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### PyTorch Geometric
    """)


@app.cell
def _(torch, torch_geometric):
    class DatasetPyG(torch_geometric.data.Dataset):
        def __init__(
            self,
            arr,
            edge_index,
            history_len,
            forecast_len,
            output_idx,
            scaler_std,
            transform=None,
        ):
            super().__init__(root=None, transform=transform)

            self.x = torch.from_numpy(arr).float()
            self.edge_index = edge_index.long()
            self.history_len = history_len
            self.forecast_len = forecast_len
            self.output_idx = output_idx
            self.scaler_std = float(scaler_std[output_idx])

            self.n = self.x.shape[1] - self.history_len - self.forecast_len + 1

        def len(self):
            return self.n

        def get(self, idx):
            t_start = idx
            t_end = t_start + self.history_len + self.forecast_len

            row = self.x[:, t_start:t_end, :]

            x = row[:, : self.history_len, :]

            y_t = row[:, self.history_len - 1, self.output_idx]
            y_tn = row[:, -1, self.output_idx]
            y = (y_tn - y_t) * self.scaler_std

            return torch_geometric.data.Data(
                x=x,
                edge_index=self.edge_index,
                y=y,
            )

    return (DatasetPyG,)


@app.cell
def _(
    BATCH_SIZE,
    DatasetPyG,
    FORECAST_HOURS,
    HISTORY_HOURS,
    edge_index,
    feature_to_idx,
    g,
    scaler,
    test_arr_scaled,
    torch_geometric,
    train_arr_scaled,
    val_arr_scaled,
):
    train_loader_pyg = torch_geometric.loader.DataLoader(
        dataset=DatasetPyG(
            arr=train_arr_scaled,
            edge_index=edge_index,
            history_len=HISTORY_HOURS,
            forecast_len=FORECAST_HOURS,
            output_idx=feature_to_idx["temp_c"],
            scaler_std=scaler.std_,
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=g,
    )
    val_loader_pyg = torch_geometric.loader.DataLoader(
        dataset=DatasetPyG(
            arr=val_arr_scaled,
            edge_index=edge_index,
            history_len=HISTORY_HOURS,
            forecast_len=FORECAST_HOURS,
            output_idx=feature_to_idx["temp_c"],
            scaler_std=scaler.std_,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader_pyg = torch_geometric.loader.DataLoader(
        dataset=DatasetPyG(
            arr=test_arr_scaled,
            edge_index=edge_index,
            history_len=HISTORY_HOURS,
            forecast_len=FORECAST_HOURS,
            output_idx=feature_to_idx["temp_c"],
            scaler_std=scaler.std_,
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    return train_loader_pyg, val_loader_pyg


@app.cell
def _(F, torch, torch_geometric):
    class GNNPyG(torch.nn.Module):
        def __init__(self, n_input, n_hidden, n_output):
            super().__init__()
            self.conv = torch_geometric.nn.GraphConv(n_input, n_hidden, aggr="add")
            self.out = torch.nn.Linear(n_hidden, n_output)

        def forward(self, x, edge_index):
            y = torch.relu(self.conv(x, edge_index))
            y = self.out(y)

            return y

    class GCN(torch.nn.Module):
        def __init__(self, in_channels, hidden_channels):
            super().__init__()
            self.conv1 = torch_geometric.nn.GCNConv(in_channels, hidden_channels)
            self.conv2 = torch_geometric.nn.GCNConv(hidden_channels, 1)

        def forward(self, x, edge_index):
            x = F.relu(self.conv1(x, edge_index))
            x = F.dropout(x, training=self.training)
            x = self.conv2(x, edge_index).squeeze(-1)
            return x

    return (GCN,)


@app.cell
def _(
    DatasetPyG,
    FORECAST_HOURS,
    HISTORY_HOURS,
    edge_index,
    feature_to_idx,
    scaler,
    train_arr_scaled,
):
    dataset = DatasetPyG(
        arr=train_arr_scaled,
        edge_index=edge_index,
        history_len=HISTORY_HOURS,
        forecast_len=FORECAST_HOURS,
        output_idx=feature_to_idx["temp_c"],
        scaler_std=scaler.std_,
    )
    return (dataset,)


@app.cell
def _(dataset):
    dataset[3]


@app.cell
def _(
    GCN,
    HISTORY_HOURS,
    torch,
    train_arr_scaled,
    train_loader_pyg,
    val_loader_pyg,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N_FEATURES = train_arr_scaled.shape[-1]

    model = GCN(
        in_channels=HISTORY_HOURS * N_FEATURES,  # flatten time into features
        hidden_channels=32,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    def run_epoch(loader, train):
        model.train() if train else model.eval()
        total, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for batch in loader:
                batch = batch.to(device)
                x = batch.x.reshape(-1, HISTORY_HOURS * N_FEATURES)  # [B*28, 6*10]
                pred = model(x, batch.edge_index)
                loss = loss_fn(pred, batch.y)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += loss.item() * batch.num_graphs
                n += batch.num_graphs
        return total / n

    EPOCHS = 10
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(train_loader_pyg, train=True)
        val_loss = run_epoch(val_loader_pyg, train=False)
        print(
            f"epoch {epoch:2d} | train MSE {train_loss:8.4f} | val MSE {val_loss:8.4f}"
        )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
