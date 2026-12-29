import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Inference Analysis
    """)


@app.cell
def _():
    import datetime
    import marimo as mo
    import physics_weather_forecast as pwf

    device = "cpu"
    return datetime, device, mo, pwf


@app.cell
def _(datetime, device, pwf):
    data = pwf.dataset.load_weather_data(
        weather_data_path="./data/processed/weather_data_processed.parquet",
        stations_data_path="./data/meta/stations_meta.csv",
        max_km=100,
    )
    model, model_data = pwf.inference.load_model(
        model_bin_path="artefacts/gatedgraphconv_edgeattr_gru_bin.pt",
        model_data_path="artefacts/gatedgraphconv_edgeattr_gru_data.pt",
        device=device,
    )

    plot_df = pwf.inference.make_rolling_predictions(
        weather_df=data.weather_df,
        stations_df=data.stations_df,
        start_datetime=datetime.datetime(2022, 1, 5, 0, tzinfo=datetime.timezone.utc),
        end_datetime=datetime.datetime(2022, 1, 10, 0, tzinfo=datetime.timezone.utc),
        history_hours=model_data["history_hours"],
        forecast_hours=model_data["forecast_hours"],
        input_features=list(data.feature_to_idx),
        output_feature_idx=model_data["feature_to_idx"][model_data["output_feature"]],
        idx_to_station=data.idx_to_station,
        edge_index=model_data["edge_index"],
        edge_attr=model_data["edge_attr"],
        model=model,
        scaler=model_data["scaler"],
        step_hours=1,
        device=device,
    )
    return data, model_data, plot_df


@app.cell(expand_output=True)
def _(data, model_data, plot_df, pwf):
    pwf.viz.plot_predictions(
        station_ids=data.station_to_idx.keys(),
        history_hours=model_data["history_hours"],
        forecast_hours=model_data["forecast_hours"],
        plot_df=plot_df,
        ncols=4,
    )


if __name__ == "__main__":
    app.run()
