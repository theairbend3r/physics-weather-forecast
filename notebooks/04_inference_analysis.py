import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell
def _():
    import datetime

    import numpy as np
    import polars as pl

    import torch
    import torch_geometric

    import matplotlib.pyplot as plt

    import physics_weather_forecast as pwf

    return datetime, np, pl, plt, pwf, torch, torch_geometric


@app.cell
def _(torch):
    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    return (device,)


@app.cell
def _(device, torch):
    model = torch.load(
        "artefacts/gatedgraphconv_edgeattr_gru_bin.pt", weights_only=False
    ).to(device)
    model_data = torch.load(
        "artefacts/gatedgraphconv_edgeattr_gru_data.pt", weights_only=False
    )
    model.eval()
    return model, model_data


@app.cell
def _(pwf):
    data = pwf.dataset.load_weather_data(
        weather_data_path="./data/processed/weather_data_processed.parquet",
        stations_data_path="./data/meta/stations_meta.csv",
        max_km=100,
    )
    return (data,)


@app.cell
def _(data, datetime, model_data):
    current_datetime = datetime.datetime(2023, 1, 5, 17, tzinfo=datetime.timezone.utc)

    history_hours = model_data["history_hours"]
    forecast_hours = model_data["forecast_hours"]

    input_features = list(data.feature_to_idx)
    output_feature = model_data["output_feature"]
    output_feature_idx = model_data["feature_to_idx"][output_feature]
    return forecast_hours, history_hours, input_features, output_feature_idx


@app.cell
def _():
    # start = current_datetime - datetime.timedelta(hours=history_hours - 1)
    # x_df = data.weather_df.filter(pl.col("datetime").is_between(start, current_datetime)).sort(
    #     "station_id", "datetime"
    # )
    # # [stations, history, features]
    # x_arr = np.stack(
    #     [
    #         x_df.filter(pl.col("station_id") == data.idx_to_station[i])
    #         .sort("datetime")
    #         .select(input_features)
    #         .to_numpy()
    #         for i in range(len(data.station_to_idx))
    #     ]
    # ).astype(np.float32)

    # assert x_arr.shape == (len(data.station_to_idx), history_hours, len(input_features)), (
    #     x_arr.shape
    # )

    # x_arr_scaled = model_data["scaler"].transform(x_arr)

    # x_input = torch_geometric.data.Data(
    #     x=torch.from_numpy(x_arr_scaled),
    #     edge_index=torch.tensor(model_data["edge_index"]),
    #     edge_attr=torch.tensor(model_data["edge_attr"])
    #     if model_data["edge_attr"] is not None
    #     else None,
    # )

    # with torch.no_grad():
    #     y_pred = model(x_input.to(device)).cpu().numpy()
    #     y_pred_celsius = model_data["scaler"].inverse_transform_1d(y_pred, output_feature_idx)

    # target = current_datetime + datetime.timedelta(hours=forecast_hours)
    # y_df = data.weather_df.filter(pl.col("datetime") == target).sort("station_id")

    # y_out = y_df.with_columns(pl.Series("y_pred_c", y_pred_celsius)).select(
    #     "station_id", "datetime", "temp_c", "y_pred_c"
    # )
    return


@app.cell
def _():
    return


@app.cell
def _(
    data,
    datetime,
    device,
    forecast_hours,
    history_hours,
    input_features,
    model,
    model_data,
    np,
    output_feature_idx,
    pl,
    torch,
    torch_geometric,
):
    station_id = 235
    day = datetime.datetime(2022, 1, 5, 0, tzinfo=datetime.timezone.utc)

    rows = []
    for i in range(24):
        current = day + datetime.timedelta(hours=i)
        start = current - datetime.timedelta(hours=history_hours - 1)
        x_df = data.weather_df.filter(pl.col("datetime").is_between(start, current))

        x_arr = np.stack(
            [
                x_df.filter(pl.col("station_id") == data.idx_to_station[j])
                .sort("datetime")
                .select(input_features)
                .to_numpy()
                for j in range(len(data.station_to_idx))
            ]
        ).astype(np.float32)

        x_in = torch_geometric.data.Data(
            x=torch.from_numpy(model_data["scaler"].transform(x_arr)),
            edge_index=torch.tensor(model_data["edge_index"]),
            edge_attr=torch.tensor(model_data["edge_attr"]),
        )
        with torch.no_grad():
            yp = model(x_in.to(device)).cpu().numpy().ravel()
        yp_c = model_data["scaler"].inverse_transform_1d(yp, output_feature_idx)

        target = current + datetime.timedelta(hours=forecast_hours)
        true_c = data.weather_df.filter(
            (pl.col("station_id") == station_id) & (pl.col("datetime") == target)
        )["temp_c"][0]
        rows.append(
            {
                "target": target,
                "true": true_c,
                "pred": yp_c[data.station_to_idx[station_id]],
            }
        )

    plot_df = pl.DataFrame(rows).sort("target")
    return plot_df, station_id


@app.cell
def _(plot_df, plt, station_id):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(plot_df["target"], plot_df["true"], marker="o", label="true")
    ax.plot(plot_df["target"], plot_df["pred"], marker="x", label="pred (+3h)")
    ax.set_title(f"station {station_id}, 2022-01-05")
    ax.set_ylabel("temp_c")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
