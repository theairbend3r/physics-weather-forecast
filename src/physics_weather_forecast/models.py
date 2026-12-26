from dataclasses import asdict

import numpy as np
import polars as pl
import sklearn as sk

import torch
import torch.nn.functional as F

import torch_geometric
from ignite.metrics import Loss, RootMeanSquaredError
from ignite.engine import (
    Engine,
    Events,
    create_supervised_trainer,
    create_supervised_evaluator,
)


from physics_weather_forecast.utils import seed_everything
from physics_weather_forecast.results import Result
from physics_weather_forecast.dataset import (
    make_loader_from_arr,
    arr_from_dataset,
    WindowDataset,
    make_graph_loader_from_arr,
)


def model_diurnal_per_station(df, splits, forecast_hours, output_feature):
    train_df = df.filter(
        pl.col("datetime").is_between(*splits["train"], closed="left")
    ).select(["station_id", "datetime", output_feature])
    val_df = df.filter(pl.col("datetime").is_between(*splits["val"], closed="left"))
    test_df = df.filter(pl.col("datetime").is_between(*splits["test"], closed="left"))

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
        .with_columns(error=pl.col("pred_future_output") - pl.col("true_future_output"))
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
        .with_columns(error=pl.col("pred_future_output") - pl.col("true_future_output"))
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


class Persistence(torch.nn.Module):
    def __init__(self, output_feature_idx):
        super().__init__()
        self.output_feature_idx = output_feature_idx

    def forward(self, x):
        # x: (B, W, F)
        # y: last observed hour of the window
        y = x[:, -1, self.output_feature_idx]

        return y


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
    test_rmse = sk.metrics.root_mean_squared_error(y_test.flatten(), y_test_pred) * std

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


def model_ml_shared_station(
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

    x_train = x_train.reshape(x_train.shape[0] * x_train.shape[1], -1)
    x_val = x_val.reshape(x_val.shape[0] * x_val.shape[1], -1)
    x_test = x_test.reshape(x_test.shape[0] * x_test.shape[1], -1)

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
            train_rmse=sk.metrics.root_mean_squared_error(y_train, y_train_pred) * std,
            val_rmse=sk.metrics.root_mean_squared_error(y_val, y_val_pred) * std,
            test_rmse=sk.metrics.root_mean_squared_error(y_test, y_test_pred) * std,
        )
    )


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


class GRU(torch.nn.Module):
    def __init__(self, n_features, n_hidden=64, n_layers=1, n_output=1, dropout=0.1):
        super().__init__()
        self.gru = torch.nn.GRU(
            input_size=n_features,
            hidden_size=n_hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = torch.nn.Linear(n_hidden, n_output)

    def forward(self, x):
        # x: [B, W, F]
        out, _ = self.gru(x)
        y = self.head(out[:, -1])
        y = y.squeeze(-1)  # last timestep of [B,]

        return y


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
    print("model on:", next(model.parameters()).device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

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


# ========= GNN ==============
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()

        self.conv1 = torch_geometric.nn.GCNConv(in_channels, hidden_channels)
        self.conv2 = torch_geometric.nn.GCNConv(hidden_channels, 1)

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index

        x = x.reshape(x.shape[0], -1)
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index).squeeze(-1)

        return x


class GraphNet(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = torch_geometric.nn.GraphConv(in_channels, hidden_channels)
        self.conv2 = torch_geometric.nn.GraphConv(hidden_channels, 1)

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        x = x.reshape(x.shape[0], -1)

        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index).squeeze(-1)

        return x


def train_gnn(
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
    print("model on:", next(model.parameters()).device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def train_step(engine, batch):
        model.train()
        batch = batch.to(device)
        optimizer.zero_grad()
        y_pred = model(batch)
        loss = loss_fn(y_pred, batch.y)
        loss.backward()
        optimizer.step()
        return {"loss": loss.item()}

    trainer = Engine(train_step)

    def eval_step(engine, batch):
        model.eval()
        with torch.no_grad():
            batch = batch.to(device)
            y_pred = model(batch)
            return y_pred, batch.y

    train_evaluator = Engine(eval_step)
    Loss(loss_fn).attach(train_evaluator, "loss")
    RootMeanSquaredError().attach(train_evaluator, "rmse")

    val_evaluator = Engine(eval_step)
    Loss(loss_fn).attach(val_evaluator, "loss")
    RootMeanSquaredError().attach(val_evaluator, "rmse")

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
def predict_gnn(model, loader, device):
    model.eval()
    ys, preds = [], []
    for batch in loader:
        batch = batch.to(device)
        ys.append(batch.y.cpu())
        preds.append(model(batch).cpu())
    return torch.cat(ys).numpy(), torch.cat(preds).numpy()


def model_gnn(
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
    edge_index,
    batch_size,
    epochs,
    lr,
    seed,
    device,
):
    input_feature_idx = [feature_to_idx[f] for f in input_features]
    output_feature_idx = feature_to_idx[output_feature]
    std = scaler.std_[output_feature_idx]

    train_loader = make_graph_loader_from_arr(
        arr=train_arr_scaled,
        edge_index=edge_index,
        history_hours=history_hours,
        forecast_hours=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_loader = make_graph_loader_from_arr(
        arr=val_arr_scaled,
        edge_index=edge_index,
        history_hours=history_hours,
        forecast_hours=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )
    test_loader = make_graph_loader_from_arr(
        arr=test_arr_scaled,
        edge_index=edge_index,
        history_hours=history_hours,
        forecast_hours=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    model = train_gnn(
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

    y_train, y_train_pred = predict_gnn(model, train_loader, device)
    y_val, y_val_pred = predict_gnn(model, val_loader, device)
    y_test, y_test_pred = predict_gnn(model, test_loader, device)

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
