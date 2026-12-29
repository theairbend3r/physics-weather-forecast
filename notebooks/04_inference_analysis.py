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

    weather_df = data.weather_df
    idx_to_station = data.idx_to_station
    return data, weather_df


@app.cell
def _(model_data):
    history_hours = model_data["history_hours"]
    forecast_hours = model_data["forecast_hours"]

    scaler = model_data["scaler"]

    input_features = model_data["input_features"]
    output_feature = model_data["output_feature"]
    output_feature_idx = model_data["feature_to_idx"][output_feature]
    edge_index = model_data["edge_index"]
    edge_attr = model_data["edge_attr"]
    return (
        edge_attr,
        edge_index,
        forecast_hours,
        history_hours,
        input_features,
        output_feature_idx,
        scaler,
    )


@app.cell
def _(datetime, np, pl, torch, torch_geometric):
    def build_window(df, current_datetime, history_hours, forecast_hours):
        start_datetime = current_datetime - datetime.timedelta(hours=history_hours - 1)
        target_datetime = current_datetime + datetime.timedelta(hours=forecast_hours)

        x_df = df.filter(
            pl.col("datetime").is_between(start_datetime, current_datetime)
        ).sort("station_id", "datetime")

        y_df = df.filter(pl.col("datetime") == target_datetime).sort("station_id")

        return x_df, y_df

    def prepare_input(x_df, input_features, idx_to_station):
        # [stations, history, features]
        x_arr = np.stack(
            [
                x_df.filter(pl.col("station_id") == idx_to_station[i])
                .sort("datetime")
                .select(input_features)
                .to_numpy()
                for i in range(len(idx_to_station))
            ]
        ).astype(np.float32)

        return x_arr

    def run_inference(
        x_arr, output_feature_idx, edge_index, edge_attr, model, scaler, device
    ):
        x_arr = scaler.transform(x_arr)
        x_arr = torch_geometric.data.Data(
            x=torch.from_numpy(x_arr),
            edge_index=torch.tensor(edge_index),
            edge_attr=torch.tensor(edge_attr) if edge_attr is not None else None,
        )

        with torch.no_grad():
            y_pred = model(x_arr.to(device)).cpu().numpy()
            y_pred_unscaled = scaler.inverse_transform_1d(y_pred, output_feature_idx)

        return y_pred_unscaled

    return build_window, prepare_input, run_inference


@app.cell
def _():
    # x_df, y_df = build_window(
    #     df=weather_df,
    #     current_datetime=current_datetime,
    #     history_hours=history_hours,
    #     forecast_hours=forecast_hours,
    # )

    # x_arr = prepare_input(x_df=x_df, input_features=input_features, idx_to_station=idx_to_station)
    # assert x_arr.shape == (len(idx_to_station), history_hours, len(input_features))

    # y_pred_arr = run_inference(
    #     x_arr=x_arr,
    #     output_feature_idx=output_feature_idx,
    #     edge_index=edge_index,
    #     edge_attr=edge_attr,
    #     model=model,
    #     scaler=scaler,
    #     device=device,
    # )

    # y_out = y_df.with_columns(pl.Series("y_pred", y_pred_arr)).select(
    #     "station_id", "datetime", "temp_c", "y_pred"
    # )

    # y_out
    return


@app.cell
def _(
    build_window,
    data,
    datetime,
    device,
    edge_attr,
    edge_index,
    forecast_hours,
    history_hours,
    input_features,
    model,
    output_feature_idx,
    pl,
    prepare_input,
    run_inference,
    scaler,
    weather_df,
):
    station_id = 235
    current_datetime = datetime.datetime(2023, 1, 5, 17, tzinfo=datetime.timezone.utc)

    rows = []
    for i in range(24):
        current = current_datetime + datetime.timedelta(hours=i)
        x_df, y_df = build_window(weather_df, current, history_hours, forecast_hours)
        x_arr = prepare_input(x_df, input_features, data.idx_to_station)

        if x_arr.shape[1] != history_hours:
            continue

        y_pred = run_inference(
            x_arr=x_arr,
            edge_index=edge_index,
            edge_attr=edge_attr,
            model=model,
            scaler=scaler,
            output_feature_idx=output_feature_idx,
            device=device,
        )

        y_out = y_df.with_columns(pl.Series("y_pred", y_pred)).select(
            "station_id", "datetime", "temp_c", "y_pred"
        )
        rows.append(y_out)

    plot_df = (
        pl.concat(rows).filter(pl.col("station_id") == station_id).sort("datetime")
    )
    return (plot_df,)


@app.cell
def _(
    build_window,
    datetime,
    df,
    end,
    pl,
    prepare_input,
    run_inference,
    start,
):
    def predict_range(
        weather_df,
        start_datetime,
        end_datetime,
        model,
        model_data,
        data,
        device,
        step_hours=1,
    ):
        history_hours = model_data["history_hours"]
        forecast_hours = model_data["forecast_hours"]
        input_features = list(data.feature_to_idx)
        output_feature_idx = model_data["feature_to_idx"][model_data["output_feature"]]
        edge_index = model_data["edge_index"]
        edge_attr = model_data["edge_attr"]
        scaler = model_data["scaler"]

        rows = []
        current = start
        while current < end:
            x_df, y_df = build_window(
                df=df,
                current_datetime=current,
                history_hours=history_hours,
                forecast_hours=forecast_hours,
            )
            x_arr = prepare_input(
                x_df=x_df,
                input_features=input_features,
                idx_to_station=data.idx_to_station,
            )
            if x_arr.shape[1] == history_hours:
                y_pred = run_inference(
                    x_arr=x_arr,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    model=model,
                    scaler=scaler,
                    output_feature_idx=output_feature_idx,
                    device=device,
                ).ravel()
                rows.append(
                    y_df.with_columns(pl.Series("y_pred", y_pred)).select(
                        "station_id", "datetime", "temp_c", "y_pred"
                    )
                )
            current += datetime.timedelta(hours=step_hours)

        return pl.concat(rows).sort("station_id", "datetime")

    return


@app.cell
def _(plot_df):
    plot_df


@app.cell
def _(plot_df, plt):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(plot_df["datetime"], plot_df["temp_c"], marker="o", label="true")
    ax.plot(plot_df["datetime"], plot_df["y_pred"], marker="x", label="pred (+3h)")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
