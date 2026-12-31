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
    import polars as pl
    import seaborn as sns
    import matplotlib.pyplot as plt
    import physics_weather_forecast as pwf

    pwf.viz.set_theme(context="paper", style="whitegrid")

    device = "cpu"
    return datetime, device, mo, pl, plt, pwf, sns


@app.cell
def _(pl, plt, sns):
    def _():
        results = pl.read_csv("./results/results.csv").with_columns(
            label=pl.when(pl.col("input_features") == "temp_c")
            .then(pl.col("model") + " (temp only)")
            .otherwise(pl.col("model"))
        )

        fig, axes = plt.subplot_mosaic(
            """
            ab
            cc
            """,
            figsize=(14, 7),
            constrained_layout=True,
        )

        pdf = results.to_pandas()

        sns.barplot(
            data=pdf.sort_values("test_rmse"), x="test_rmse", y="label", ax=axes["a"]
        ).set(title="Test RMSE by model", xlabel="RMSE", ylabel="model")

        sns.barplot(
            data=pdf.sort_values("test_skill_vs_persistence", ascending=False),
            x="test_skill_vs_persistence",
            y="label",
            ax=axes["b"],
            color="C1",
        ).set(title="Test Skill vs Persistence", xlabel="skill", ylabel="model")

        d = results.drop_nulls(subset=["num_params"]).sort("num_params").to_pandas()
        sns.lineplot(
            data=d,
            x="num_params",
            y="test_rmse",
            marker="o",
            markersize=10,
            ax=axes["c"],
        )
        for _, r in d.iterrows():
            axes["c"].annotate(
                r["label"],
                (r["num_params"], r["test_rmse"]),
                fontsize=10,
                xytext=(5, 4),
                textcoords="offset points",
            )
        axes["c"].set(title="Params vs Test RMSE", xlabel="num params", ylabel="RMSE")

        return fig

    _()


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

    df = pwf.inference.make_rolling_predictions(
        weather_df=data.weather_df,
        stations_df=data.stations_df,
        start_datetime=datetime.datetime(2024, 1, 1, 0, tzinfo=datetime.timezone.utc),
        end_datetime=datetime.datetime(2024, 1, 4, 0, tzinfo=datetime.timezone.utc),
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
    return data, df, model_data


@app.cell(expand_output=True)
def _(data, df, model_data, pwf):
    pwf.viz.plot_predictions(
        station_ids=data.station_to_idx.keys(),
        history_hours=model_data["history_hours"],
        forecast_hours=model_data["forecast_hours"],
        plot_df=df,
        ncols=3,
    )


@app.cell
def _(data, df, pwf):
    fig, err = pwf.viz.plot_station_errors(plot_df=df, stations_df=data.stations_df)
    return err, fig


@app.cell(expand_output=True)
def _(fig):
    fig


@app.cell(expand_output=True)
def _(data, err, pwf):
    pwf.viz.plot_stations_on_map_nl(
        df=err.join(
            data.stations_df.select("station_id", "lat", "lon"), on="station_id"
        ),
        title="RMSE by Station",
        hue="rmse",
        figsize=(10, 10),
        dark_theme=False,
    )


if __name__ == "__main__":
    app.run()
