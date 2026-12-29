import datetime

import numpy as np
import polars as pl

import torch
import torch_geometric


def load_model(model_bin_path, model_data_path, device):
    model = torch.load(model_bin_path, weights_only=False).to(device)
    model_data = torch.load(model_data_path, weights_only=False)

    return model, model_data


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
        model.eval()
        y_pred = model(x_arr.to(device)).cpu().numpy()
        y_pred_unscaled = scaler.inverse_transform_1d(y_pred, output_feature_idx)

    return y_pred_unscaled


def make_rolling_predictions(
    weather_df,
    stations_df,
    start_datetime,
    output_feature_idx,
    end_datetime,
    history_hours,
    forecast_hours,
    input_features,
    idx_to_station,
    edge_index,
    edge_attr,
    model,
    scaler,
    step_hours,
    device,
):
    # check if (start_datetime - history_hours) has enough data
    earliest_datetime = weather_df["datetime"].min()
    if start_datetime - datetime.timedelta(hours=history_hours - 1) < earliest_datetime:
        raise ValueError(f"not enough history before {start_datetime}")

    # step through hours from start to end and make predictions
    rows = []
    current = start_datetime
    while current < end_datetime:
        x_df, y_df = build_window(
            df=weather_df,
            current_datetime=current,
            history_hours=history_hours,
            forecast_hours=forecast_hours,
        )
        x_arr = prepare_input(
            x_df=x_df, input_features=input_features, idx_to_station=idx_to_station
        )

        y_pred = run_inference(
            x_arr=x_arr,
            edge_index=edge_index,
            edge_attr=edge_attr,
            model=model,
            scaler=scaler,
            output_feature_idx=output_feature_idx,
            device=device,
        )

        rows.append(
            y_df.with_columns(pl.Series("temp_c_pred", y_pred)).select(
                "station_id", "datetime", "temp_c", "temp_c_pred"
            )
        )
        current += datetime.timedelta(hours=step_hours)

    df = (
        pl.concat(rows)
        .sort("station_id", "datetime")
        .join(
            stations_df.select("station_id", "lat", "lon", "altitude"),
            on="station_id",
            how="left",
        )
    )

    return df
