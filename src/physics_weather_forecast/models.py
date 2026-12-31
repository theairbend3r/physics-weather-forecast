import time
import copy
from dataclasses import asdict

import numpy as np
import sklearn as sk

import torch
import torch.nn.functional as F

import torch_geometric
from ignite.handlers import LRScheduler, EarlyStopping
from ignite.metrics import Loss, RootMeanSquaredError, RunningAverage
from ignite.engine import (
    Engine,
    Events,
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
    y_test_true = y_test_pred = None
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
            drop_last=False,
            shuffle=False,
            seed=seed,
        )

        model = Persistence(output_feature_idx).to(device)
        y_true, y_pred = predict(model, loader, device)
        rmses[f"{name}_rmse"] = float(
            sk.metrics.root_mean_squared_error(y_true, y_pred) * std
        )
        if name == "test":
            y_test_true = y_true.astype(np.float32)
            y_test_pred = y_pred.astype(np.float32)

    result = asdict(
        Result(
            model="persistence",
            num_params=None,
            model_type="per_station",
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_features=",".join(input_features),
            output_feature=output_feature,
            train_rmse=rmses["train_rmse"],
            val_rmse=rmses["val_rmse"],
            test_rmse=rmses["test_rmse"],
            y_test_true=scaler.inverse_transform_1d(y_test_true, output_feature_idx),
            y_test_pred=scaler.inverse_transform_1d(y_test_pred, output_feature_idx),
        )
    )

    return result, None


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

    train_rmse = float(
        sk.metrics.root_mean_squared_error(y_train.flatten(), y_train_pred) * std
    )
    val_rmse = float(
        sk.metrics.root_mean_squared_error(y_val.flatten(), y_val_pred) * std
    )
    test_rmse = float(
        sk.metrics.root_mean_squared_error(y_test.flatten(), y_test_pred) * std
    )

    result = asdict(
        Result(
            model=model_name,
            model_type="per_station",
            num_params=None,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_features=",".join(input_features),
            output_feature=output_feature,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
            test_rmse=test_rmse,
            y_test_true=scaler.inverse_transform_1d(
                y_test, output_feature_idx
            ).flatten(),
            y_test_pred=scaler.inverse_transform_1d(y_test_pred, output_feature_idx),
        )
    )

    return result, None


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

    train_rmse = float(sk.metrics.root_mean_squared_error(y_train, y_train_pred) * std)
    val_rmse = float(sk.metrics.root_mean_squared_error(y_val, y_val_pred) * std)
    test_rmse = float(sk.metrics.root_mean_squared_error(y_test, y_test_pred) * std)

    result = asdict(
        Result(
            model=model_name,
            model_type="shared_station",
            num_params=None,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_features=",".join(input_features),
            output_feature=output_feature,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
            test_rmse=test_rmse,
            y_test_true=scaler.inverse_transform_1d(y_test, output_feature_idx),
            y_test_pred=scaler.inverse_transform_1d(y_test_pred, output_feature_idx),
        )
    )

    return result, None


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
        B, num_windows, num_feat = x.shape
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
    patience,
    loss_fn,
    device,
    seed,
):
    seed_everything(seed)

    model = model_fn().to(device)
    print("model on:", next(model.parameters()).device)
    # model = torch.compile(model)
    model.compile()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # trainer
    def train_step(engine, batch):
        model.train()
        optimizer.zero_grad()

        x, y = batch  # match your current prepare_batch unpacking
        x, y = x.to(device), y.to(device)

        y_pred = model(x)
        loss = loss_fn(y_pred, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        return loss.item()

    trainer = Engine(train_step)

    trainer.add_event_handler(Events.EPOCH_COMPLETED, LRScheduler(scheduler))
    RunningAverage(output_transform=lambda x: x).attach(trainer, "avg_loss")

    # validation logger
    val_evaluator = create_supervised_evaluator(
        model,
        metrics={"loss": Loss(loss_fn), "rmse": RootMeanSquaredError()},
        device=device,
    )

    @trainer.on(Events.EPOCH_STARTED)
    def _t0(e):
        e.state.t0 = time.perf_counter()

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_results(trainer):
        val_evaluator.run(val_loader)
        vm = val_evaluator.state.metrics

        print(
            f"Epoch {trainer.state.epoch:3d}/{trainer.state.max_epochs:<3d}"
            f"  |  loss {trainer.state.metrics['avg_loss']:.4f}"
            f"  |  val_loss {vm['loss']:.4f}"
            f"  |  val_rmse {vm['rmse']:.4f}"
            f"  |  {time.perf_counter() - trainer.state.t0:.1f}s"
        )

    # validation: early stopping + checkpoint
    best = {"rmse": float("inf"), "state": None}

    @val_evaluator.on(Events.EPOCH_COMPLETED)
    def track_best(engine):
        vm = engine.state.metrics
        if vm["rmse"] < best["rmse"]:
            best["rmse"] = vm["rmse"]
            best["state"] = copy.deepcopy(model.state_dict())

    es = EarlyStopping(
        patience=patience,
        score_function=lambda engine: -engine.state.metrics["rmse"],
        min_delta=1e-4,
        trainer=trainer,
    )

    val_evaluator.add_event_handler(Events.EPOCH_COMPLETED, es)

    # train model
    trainer.run(train_loader, max_epochs=epochs)

    # load best model
    model.load_state_dict(best["state"])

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
    patience,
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
        drop_last=True,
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
        drop_last=False,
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
        drop_last=False,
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
        patience=patience,
        loss_fn=torch.nn.MSELoss(),
        device=device,
        seed=seed,
    )

    y_train, y_train_pred = predict(model, train_loader, device)
    y_val, y_val_pred = predict(model, val_loader, device)
    y_test, y_test_pred = predict(model, test_loader, device)

    train_rmse = float(sk.metrics.root_mean_squared_error(y_train, y_train_pred) * std)
    val_rmse = float(sk.metrics.root_mean_squared_error(y_val, y_val_pred) * std)
    test_rmse = float(sk.metrics.root_mean_squared_error(y_test, y_test_pred) * std)

    result = asdict(
        Result(
            model=model_name,
            model_type="shared_station",
            num_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_features=",".join(input_features),
            output_feature=output_feature,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
            test_rmse=test_rmse,
            y_test_true=scaler.inverse_transform_1d(y_test, output_feature_idx),
            y_test_pred=scaler.inverse_transform_1d(y_test_pred, output_feature_idx),
        )
    )

    return result, None


# ========= GNN ==============
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout):
        super().__init__()

        self.conv1 = torch_geometric.nn.GCNConv(in_channels, hidden_channels)
        self.conv2 = torch_geometric.nn.GCNConv(hidden_channels, hidden_channels)
        self.conv3 = torch_geometric.nn.GCNConv(hidden_channels, 1)

        self.drop1 = torch.nn.Dropout(dropout)
        self.drop2 = torch.nn.Dropout(dropout)

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        x = x.reshape(x.shape[0], -1)

        x = self.drop1(F.relu(self.conv1(x, edge_index)))
        x = self.drop2(F.relu(self.conv2(x, edge_index)))
        x = self.conv3(x, edge_index).squeeze(-1)

        return x


class GraphNet(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout):
        super().__init__()
        self.conv1 = torch_geometric.nn.GraphConv(in_channels, hidden_channels)
        self.conv2 = torch_geometric.nn.GraphConv(hidden_channels, hidden_channels)
        self.conv3 = torch_geometric.nn.GraphConv(hidden_channels, 1)
        self.drop1 = torch.nn.Dropout(dropout)
        self.drop2 = torch.nn.Dropout(dropout)

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        x = x.reshape(x.shape[0], -1)
        x = self.drop1(F.relu(self.conv1(x, edge_index)))
        x = self.drop2(F.relu(self.conv2(x, edge_index)))
        x = self.conv3(x, edge_index).squeeze(-1)

        return x


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, heads, dropout):
        super().__init__()
        self.conv1 = torch_geometric.nn.GATConv(
            in_channels, hidden_channels, heads=heads, concat=True
        )
        self.conv2 = torch_geometric.nn.GATConv(
            hidden_channels * heads, hidden_channels, heads=heads, concat=True
        )
        self.conv3 = torch_geometric.nn.GATConv(
            hidden_channels * heads, 1, heads=1, concat=False
        )

        self.drop1 = torch.nn.Dropout(dropout)
        self.drop2 = torch.nn.Dropout(dropout)

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        x = x.reshape(x.shape[0], -1)

        x = self.drop1(F.elu(self.conv1(x, edge_index)))
        x = self.drop2(F.elu(self.conv2(x, edge_index)))
        x = self.conv3(x, edge_index).squeeze(-1)

        return x


class GatedGraphConv(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout, edge_dim: int | None):
        super().__init__()
        self.node_embed = torch.nn.Linear(in_channels, hidden_channels)
        self.edge_embed = (
            torch.nn.Linear(edge_dim, hidden_channels) if edge_dim else None
        )

        self.convs = torch.nn.ModuleList(
            [
                torch_geometric.nn.ResGatedGraphConv(
                    hidden_channels,
                    hidden_channels,
                    edge_dim=hidden_channels if edge_dim else None,
                )
                for _ in range(3)
            ]
        )
        self.norms = torch.nn.ModuleList(
            [torch.nn.BatchNorm1d(hidden_channels) for _ in range(3)]
        )

        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_channels, 1),
        )

    def forward(self, batch):
        x, edge_index = batch.x, batch.edge_index
        edge_attr = getattr(batch, "edge_attr", None)

        assert (edge_attr is not None) == (self.edge_embed is not None), (
            "edge_attr from dataloader does not match edge_dim from the model."
        )

        if self.edge_embed is not None:
            edge_attr = self.edge_embed(edge_attr)

        x = x.reshape(x.shape[0], -1)
        x = self.node_embed(x)

        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x, edge_index, edge_attr)))

        y = self.head(x).squeeze(-1)

        return y


class GatedGraphConv_GRU(torch.nn.Module):
    def __init__(
        self,
        n_features,
        history_hours,
        gru_layers,
        gru_hidden,
        hidden_channels,
        dropout,
        edge_dim: int | None,
    ):
        super().__init__()
        self.node_embed = torch.nn.GRU(
            input_size=n_features,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.fuse = torch.nn.Linear(
            n_features * history_hours + gru_hidden, hidden_channels
        )

        self.edge_embed = (
            torch.nn.Linear(edge_dim, hidden_channels) if edge_dim else None
        )

        self.convs = torch.nn.ModuleList(
            torch_geometric.nn.ResGatedGraphConv(
                hidden_channels,
                hidden_channels,
                edge_dim=hidden_channels if edge_dim else None,
            )
            for _ in range(3)
        )

        self.norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(hidden_channels) for _ in range(3)]
        )

        self.drop = torch.nn.Dropout(dropout)

        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.LayerNorm(hidden_channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_channels, 1),
        )

        # decay for time = exp(log_decay)
        self.log_decay = torch.nn.Parameter(torch.tensor(-1.0))

    def forward(self, batch):
        x_raw, edge_index = batch.x, batch.edge_index
        edge_attr = getattr(batch, "edge_attr", None)

        assert (edge_attr is not None) == (self.edge_embed is not None), (
            "edge_attr from dataloader does not match edge_dim from the model."
        )
        if self.edge_embed is not None:
            edge_attr = self.edge_embed(edge_attr)

        x, _ = self.node_embed(x_raw)  # [N, L, hidden]

        T = x.shape[1]
        t = torch.arange(T, device=x.device, dtype=x.dtype)
        w = torch.exp(-torch.exp(self.log_decay) * (T - 1 - t))
        w = w / w.sum()
        x = (x * w.view(1, T, 1)).sum(dim=1)  # (N, gru_hidden)
        # x = h[:, -1]

        x = self.fuse(torch.cat([x_raw.reshape(x_raw.shape[0], -1), x], dim=-1))

        for conv, norm in zip(self.convs, self.norms):
            x = self.drop(F.gelu(norm(conv(x, edge_index, edge_attr))))

        y = self.head(x).squeeze(-1)

        return y


class GatedGraphConv_GRU_Interleaved(torch.nn.Module):
    def __init__(
        self,
        n_features,
        history_hours,
        gru_layers,
        gru_hidden,
        hidden_channels,
        dropout,
        edge_dim: int | None,
    ):
        super().__init__()
        self.in_proj = torch.nn.Linear(n_features, hidden_channels)
        self.edge_embed = (
            torch.nn.Linear(edge_dim, hidden_channels) if edge_dim else None
        )

        # shared across all timesteps
        self.convs = torch.nn.ModuleList(
            torch_geometric.nn.ResGatedGraphConv(
                hidden_channels,
                hidden_channels,
                edge_dim=hidden_channels if edge_dim else None,
            )
            for _ in range(3)
        )
        self.norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(hidden_channels) for _ in range(3)]
        )
        self.drop = torch.nn.Dropout(dropout)

        self.gru = torch.nn.GRU(
            hidden_channels,
            gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.fuse = torch.nn.Linear(
            n_features * history_hours + gru_hidden, hidden_channels
        )

        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.LayerNorm(hidden_channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_channels, 1),
        )

        # decay for time = exp(log_decay)
        self.log_decay = torch.nn.Parameter(torch.tensor(-1.0))

    def forward(self, batch):
        x_raw, edge_index = batch.x, batch.edge_index  # (N, T, F)
        edge_attr = getattr(batch, "edge_attr", None)

        assert (edge_attr is not None) == (self.edge_embed is not None)
        if self.edge_embed is not None:
            edge_attr = self.edge_embed(edge_attr)  # (E, hidden)

        N, T, _ = x_raw.shape
        z = self.in_proj(x_raw)  # (N, T, hidden)

        # gnn on every timestep
        outs = []
        for t in range(T):
            h = z[:, t]  # (N, hidden)
            for conv, norm in zip(self.convs, self.norms):
                h = self.drop(F.gelu(norm(conv(h, edge_index, edge_attr))))
            outs.append(h)
        z = torch.stack(outs, dim=1)  # (N, T, hidden)

        # temporal: GRU over GNN outputs
        z, _ = self.gru(z)  # (N, T, gru_hidden)

        w_t = torch.arange(T, device=z.device, dtype=z.dtype)
        w = torch.exp(-torch.exp(self.log_decay) * (T - 1 - w_t))
        w = w / w.sum()
        z = (z * w.view(1, T, 1)).sum(dim=1)  # (N, gru_hidden)

        # keep full raw history available
        z = self.fuse(torch.cat([x_raw.reshape(N, -1), z], dim=-1))

        y = self.head(z).squeeze(-1)  # delta

        return y


def train_gnn(
    model_fn,
    train_loader,
    val_loader,
    epochs,
    lr,
    weight_decay,
    patience,
    loss_fn,
    device,
    seed,
):
    seed_everything(seed)

    model = model_fn().to(device)
    print("model on:", next(model.parameters()).device)
    # model = torch.compile(model)
    model.compile()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # train step
    def train_step(engine, batch):
        model.train()
        optimizer.zero_grad()

        batch = batch.to(device)
        y_pred = model(batch)
        loss = loss_fn(y_pred, batch.y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        return {"loss": loss.item()}

    trainer = Engine(train_step)
    trainer.add_event_handler(Events.EPOCH_COMPLETED, LRScheduler(scheduler))
    RunningAverage(output_transform=lambda x: x["loss"]).attach(trainer, "avg_loss")

    # validation: logger
    def eval_step(engine, batch):
        model.eval()
        with torch.no_grad():
            batch = batch.to(device)
            y_pred = model(batch)
            return y_pred, batch.y

    val_evaluator = Engine(eval_step)
    Loss(loss_fn).attach(val_evaluator, "loss")
    RootMeanSquaredError().attach(val_evaluator, "rmse")

    @trainer.on(Events.EPOCH_STARTED)
    def _t0(e):
        e.state.t0 = time.perf_counter()

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_results(trainer):
        val_evaluator.run(val_loader)
        vm = val_evaluator.state.metrics

        print(
            f"Epoch {trainer.state.epoch:3d}/{trainer.state.max_epochs:<3d}"
            f"  |  loss {trainer.state.metrics['avg_loss']:.4f}"
            f"  |  val_loss {vm['loss']:.4f}"
            f"  |  val_rmse {vm['rmse']:.4f}"
            f"  |  {time.perf_counter() - trainer.state.t0:.1f}s"
        )

    # validation: early stopping + checkpoint
    best = {"rmse": float("inf"), "state": None}

    @val_evaluator.on(Events.EPOCH_COMPLETED)
    def track_best(engine):
        vm = engine.state.metrics
        if vm["rmse"] < best["rmse"]:
            best["rmse"] = vm["rmse"]
            best["state"] = copy.deepcopy(model.state_dict())

    es = EarlyStopping(
        patience=patience,
        score_function=lambda engine: -engine.state.metrics["rmse"],
        min_delta=1e-4,
        trainer=trainer,
    )

    val_evaluator.add_event_handler(Events.EPOCH_COMPLETED, es)

    # train model
    trainer.run(train_loader, max_epochs=epochs)

    # load best model
    model.load_state_dict(best["state"])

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
    edge_attr: None | np.ndarray,
    batch_size,
    epochs,
    lr,
    patience,
    seed,
    device,
):
    input_feature_idx = [feature_to_idx[f] for f in input_features]
    output_feature_idx = feature_to_idx[output_feature]
    std = scaler.std_[output_feature_idx]

    train_loader = make_graph_loader_from_arr(
        arr=train_arr_scaled,
        edge_index=edge_index,
        edge_attr=edge_attr,
        history_hours=history_hours,
        forecast_hours=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        batch_size=batch_size,
        drop_last=True,
        shuffle=True,
        seed=seed,
    )
    val_loader = make_graph_loader_from_arr(
        arr=val_arr_scaled,
        edge_index=edge_index,
        edge_attr=edge_attr,
        history_hours=history_hours,
        forecast_hours=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
        seed=seed,
    )
    test_loader = make_graph_loader_from_arr(
        arr=test_arr_scaled,
        edge_index=edge_index,
        edge_attr=edge_attr,
        history_hours=history_hours,
        forecast_hours=forecast_hours,
        input_feature_idx=input_feature_idx,
        output_feature_idx=output_feature_idx,
        batch_size=batch_size,
        drop_last=False,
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
        patience=patience,
        loss_fn=torch.nn.MSELoss(),
        device=device,
        seed=seed,
    )

    y_train, y_train_pred = predict_gnn(model, train_loader, device)
    y_val, y_val_pred = predict_gnn(model, val_loader, device)
    y_test, y_test_pred = predict_gnn(model, test_loader, device)

    train_rmse = float(sk.metrics.root_mean_squared_error(y_train, y_train_pred) * std)
    val_rmse = float(sk.metrics.root_mean_squared_error(y_val, y_val_pred) * std)
    test_rmse = float(sk.metrics.root_mean_squared_error(y_test, y_test_pred) * std)

    result = asdict(
        Result(
            model=model_name,
            num_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            model_type="shared_station",
            history_hours=history_hours,
            forecast_hours=forecast_hours,
            input_features=",".join(input_features),
            output_feature=output_feature,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
            test_rmse=test_rmse,
            y_test_true=scaler.inverse_transform_1d(y_test, output_feature_idx),
            y_test_pred=scaler.inverse_transform_1d(y_test_pred, output_feature_idx),
        )
    )

    model_details = {
        "model": model,
        "scaler": scaler,
        "history_hours": history_hours,
        "forecast_hours": forecast_hours,
        "input_features": list(input_features),
        "output_feature": output_feature,
        "feature_to_idx": feature_to_idx,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }

    return result, model_details
