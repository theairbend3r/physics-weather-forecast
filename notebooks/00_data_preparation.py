import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data Preparation
    """)


@app.cell
def _():
    import marimo as mo

    import math
    from pathlib import Path
    from datetime import datetime, timezone

    import polars as pl

    import seaborn as sns
    import matplotlib.pyplot as plt

    import physics_weather_forecast as pwf

    pwf.viz.set_theme(context="paper", style="whitegrid")
    return Path, datetime, math, mo, pl, plt, pwf, sns, timezone


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load data

    **Source:** Column descriptions taken from hourly KNMI station data.


    | Column | Unit | Description |
    |:--|:--|:--|
    | `station_id` | — | Station number |
    | `YYYYMMDD` | date | Date |
    | `HH` | 1–24 | Hour (UT); see codes below |
    | `DD` | degrees | Mean wind direction over the 10 minutes before the observation timestamp; see codes below |
    | `FH` | 0.1 m/s | Mean wind speed over the hour before the observation timestamp |
    | `FF` | 0.1 m/s | Mean wind speed over the 10 minutes before the observation timestamp |
    | `FX` | 0.1 m/s | Maximum wind gust (3-second mean wind speed) in the preceding hour |
    | `T` | 0.1 °C | Temperature at 1.50 m at the time of observation |
    | `T10N` | 0.1 °C | Minimum temperature at 0.10 m over the preceding 6 hours |
    | `TD` | 0.1 °C | Dew point temperature at 1.50 m at the time of observation |
    | `SQ` | 0.1 h | Sunshine duration during the hour, calculated from global radiation (−1 = < 0.05 h) |
    | `Q` | J/cm² | Global radiation during the hour |
    | `DR` | 0.1 h | Precipitation duration during the hour |
    | `RH` | 0.1 mm | Hourly precipitation amount (−1 = < 0.05 mm) |
    | `P` | 0.1 hPa | Air pressure reduced to mean sea level, at the time of observation |
    | `VV` | code | Horizontal visibility at the time of observation; see codes below |
    | `N` | octants | Cloud cover at the time of observation (9 = sky invisible) |
    | `U` | % | Relative humidity at 1.50 m at the time of observation |
    | `WW` | 00–99 | Present weather code for the hour, observed visually (WW) or automatically (WaWa); see [KNMI weather codes](https://cdn.knmi.nl/knmi/pdf/bibliotheek/scholierenpdf/weercodes_Nederland.pdf) |
    | `IX` | code | Indicator for how the weather code was observed; see codes below |
    | `M` | 0/1 | Fog in the preceding hour and/or at the time of observation |
    | `R` | 0/1 | Rain in the preceding hour and/or at the time of observation |
    | `S` | 0/1 | Snow in the preceding hour and/or at the time of observation |
    | `O` | 0/1 | Thunder in the preceding hour and/or at the time of observation |
    | `Y` | 0/1 | Ice formation in the preceding hour and/or at the time of observation |

    **Codes**

    - **`HH`**: hours are in UT; 12 UT = 13 CET = 14 CEST. Hour 05 covers 04:00–05:00 UT.
    - **`DD`**: 360 = north, 90 = east, 180 = south, 270 = west, 0 = calm, 990 = variable.
    - **`VV`**: 0 = < 100 m, 1 = 100–200 m, 2 = 200–300 m, …, 49 = 4900–5000 m, 50 = 5–6 km, 56 = 6–7 km, 57 = 7–8 km, …, 79 = 29–30 km, 80 = 30–35 km, 81 = 35–40 km, …, 89 = > 70 km.
    - **`IX`**: 1 = manned, recorded (visual code); 2, 3 = manned, omitted (no significant weather / no data); 4 = automatic, recorded (visual code); 5, 6 = automatic, omitted (no significant weather / no data); 7 = automatic,
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Station meta information
    """)


@app.cell
def _(Path, meta_path, pl, pwf):
    stations_meta_path = Path("./data/meta/stations_meta.csv")

    if not stations_meta_path.exists():
        pwf.data.fetch_knmi_station_metadata(
            url="https://www.daggevens.knmi.nl/klimatologie/uurgegevens",
            save_path=meta_path,
        )

    stations_meta = pl.read_csv(stations_meta_path)
    stations_meta
    return (stations_meta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Weather data
    """)


@app.cell
def _(Path, pl, pwf):
    weather_data_path = Path("./data/raw/knmi_data.parquet")

    if not weather_data_path.exists():
        # read raw zipfiles and concat together (multiple stations, multiple decades)
        zip_paths = sorted(Path("./data/raw/knmi_data").glob("uurgeg_*.zip"))
        _df = pl.concat([pwf.data.read_knmi_zip(p) for p in zip_paths])
        _df.write_parquet("./data/raw/knmi_data.parquet")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Create a datetime column
    """)


@app.cell
def _(pl):
    df = pl.read_parquet("./data/raw/knmi_data.parquet")

    df = (
        df.with_columns(
            datetime=(
                pl.col("YYYYMMDD")
                .cast(pl.String)
                .str.strptime(pl.Date, "%Y%m%d")
                .cast(pl.Datetime)
                + pl.duration(hours=pl.col("HH"))
            ).dt.replace_time_zone("UTC")
        )
        .sort("STN", "datetime")
        .select(
            pl.selectors.by_index(0, 1),
            "datetime",
            ~(pl.selectors.by_index(0, 1) | pl.selectors.by_name("datetime")),
        )
    )

    rename_col_dict = {
        "STN": "station_id",
        # temperature / humidity
        "T": "temp_c",
        "TD": "dewpoint_c",
        "T10N": "temp_min_10cm_6h_c",
        "U": "rel_humidity_pct",
        # wind
        "DD": "wind_dir_deg",
        "FH": "wind_speed_hourly_ms",
        "FF": "wind_speed_10min_ms",
        "FX": "wind_gust_max_ms",
        # pressure / radiation / sun
        "P": "pressure_msl_hpa",
        "Q": "radiation_wm2",
        "SQ": "sunshine_h",
        # precipitation
        "RH": "precip_mm_h",
        "DR": "precip_duration_h",
        # sky / visibility
        "N": "cloud_cover_octants",
        "VV": "visibility_code",
        "WW": "present_weather_code_h",
        "IX": "how_weather_code_observed",
        # event flags (0/1, preceding hour)
        "M": "fog",
        "R": "rain",
        "S": "snow",
        "O": "thunder",
        "Y": "ice",
    }

    df = df.rename({k: v for k, v in rename_col_dict.items() if k in df.columns})
    return (df,)


@app.cell
def _(df):
    df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Handle missing values
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Missing hours per station

    How many hours (entire rows) are missing per station over the whole duration?
    """)


@app.cell
def _(datetime, timezone):
    dt_start = datetime(2001, 1, 1, 1, tzinfo=timezone.utc)
    dt_end = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    return dt_end, dt_start


@app.cell
def _(df, dt_end, dt_start, pl):
    expected_datetimes = df.select(
        pl.datetime_range(dt_start, dt_end, "1h").alias("datetime")
    )

    stations_unique = df.select("station_id").unique().sort("station_id")

    missing_hours_per_station = (
        stations_unique.join(expected_datetimes, how="cross")
        .join(
            df.select("station_id", "datetime"),
            on=["station_id", "datetime"],
            how="anti",
        )
        .sort("station_id", "datetime")
    )

    missing_hours_summary = (
        stations_unique.join(
            missing_hours_per_station.group_by("station_id").agg(
                missing_hours=pl.len()
            ),
            on="station_id",
            how="left",
        )
        .with_columns(pl.col("missing_hours").fill_null(0))
        .with_columns(
            pct_missing=(
                pl.col("missing_hours") / expected_datetimes.height * 100
            ).round(2)
        )
        .sort("pct_missing", descending=True)
    )

    missing_hours_summary
    return (missing_hours_summary,)


@app.cell
def _(missing_hours_summary, pl):
    stations_with_missing_hours = missing_hours_summary.filter(
        pl.col("pct_missing") > 0
    )["station_id"].to_list()

    stations_with_missing_hours
    return (stations_with_missing_hours,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Null sensor values per station

    How many sensor values (columns) are null per station over the whole duration?
    """)


@app.cell
def _(df, dt_end, dt_start, pl):
    feature_cols = [
        c for c in df.columns if c not in ("station_id", "YYYYMMDD", "HH", "datetime")
    ]

    feature_nonnull_pct = (
        df.filter(pl.col("datetime").is_between(dt_start, dt_end))
        .group_by("station_id")
        .agg(
            [
                (pl.col(c).is_not_null().mean() * 100).round(1).alias(c)
                for c in feature_cols
            ]
        )
        .sort("station_id")
    )

    feature_nonnull_pct
    return (feature_nonnull_pct,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### All stations on a map
    """)


@app.cell(expand_output=True)
def _(pwf, stations_meta):
    pwf.viz.plot_stations_on_map_nl(
        stations_meta, title="All Stations on Map", dark_theme=False
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Readings (% present) per station, clustered by missingness pattern
    """)


@app.cell
def _(feature_nonnull_pct, plt, sns, stations_meta):
    def _():
        hm = feature_nonnull_pct.join(
            stations_meta.select("station_id", "name"),
            on="station_id",
            how="left",
        ).sort("station_id")

        labels = [f"{s} {n}" for s, n in zip(hm["station_id"], hm["name"])]
        values = hm.drop("station_id", "name")

        g = sns.clustermap(
            values.to_numpy(),
            xticklabels=values.columns,
            yticklabels=labels,
            col_cluster=False,
            cmap="rocket",
            vmin=0,
            vmax=100,
            linewidths=0.3,
            linecolor="white",
            annot=True,
            fmt=".1f",
            annot_kws={"fontsize": 7},
            figsize=(15, 15),
            cbar_pos=(0.35, 0.92, 0.45, 0.02),
            cbar_kws={"orientation": "horizontal", "label": "% present"},
        )

        g.ax_heatmap.set_xlabel("feature")
        g.ax_heatmap.set_ylabel("station")
        g.ax_heatmap.tick_params(axis="x", rotation=90)
        g.ax_heatmap.tick_params(axis="y", rotation=0)
        g.figure.suptitle(
            "Readings (% present) per station, clustered by missingness pattern",
            y=0.98,
        )

        plt.show()

    _()


@app.cell(hide_code=True, expand_output=True)
def _(mo):
    mo.md(r"""
    ## Prepare data for machine learning
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Select a subset of measurement-fields and stations
    """)


@app.cell
def _(stations_with_missing_hours):
    features_ml = [
        "wind_dir_deg",
        "wind_speed_hourly_ms",
        "wind_speed_10min_ms",
        "wind_gust_max_ms",
        "temp_c",
        "dewpoint_c",
        "sunshine_h",
        "radiation_wm2",
        "precip_mm_h",
        "precip_duration_h",
        "rel_humidity_pct",
    ]
    station_ids_ml = [
        275,
        278,
        323,
        380,
        377,
        375,
        370,
        356,
        350,
        348,
        344,
        319,
        310,
        286,
        283,
        280,
        279,
        277,
        270,
        269,
        267,
        260,
        249,
        235,
        240,
        273,
        391,
        290,
        251,
        330,
    ]
    station_ids_ml = [s for s in station_ids_ml if s not in stations_with_missing_hours]
    return features_ml, station_ids_ml


@app.cell
def _(
    feature_nonnull_pct,
    features_ml,
    pl,
    plt,
    sns,
    station_ids_ml,
    stations_meta,
):
    def _():
        hm = (
            feature_nonnull_pct.filter(pl.col("station_id").is_in(station_ids_ml))
            .join(
                stations_meta.select("station_id", "name"),
                on="station_id",
                how="left",
            )
            .sort("station_id")
        )

        labels = [f"{n} {s}" for s, n in zip(hm["station_id"], hm["name"])]
        values = hm.select([c for c in features_ml if c in hm.columns])

        g = sns.clustermap(
            values.to_numpy(),
            xticklabels=values.columns,
            yticklabels=labels,
            col_cluster=False,
            cmap="rocket",
            vmin=0,
            vmax=100,
            linewidths=0.3,
            linecolor="white",
            annot=True,
            fmt=".1f",
            annot_kws={"fontsize": 7},
            figsize=(10, 10),
            cbar_pos=(0.35, 0.92, 0.45, 0.02),
            cbar_kws={"orientation": "horizontal", "label": "% present"},
        )

        g.ax_heatmap.set_xlabel("feature")
        g.ax_heatmap.set_ylabel("station")
        g.ax_heatmap.tick_params(axis="x", rotation=90)
        g.ax_heatmap.tick_params(axis="y", rotation=0)
        g.figure.suptitle(
            "Most complete readings (% present) per station for ML",
            y=0.98,
        )

        plt.show()

    _()


@app.cell(expand_output=True)
def _(pl, pwf, station_ids_ml, stations_meta):
    pwf.viz.plot_stations_on_map_nl(
        stations_meta.filter(pl.col("station_id").is_in(station_ids_ml)),
        title="Selected Stations Based on Readings Available",
        dark_theme=False,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Create df for machine learning
    """)


@app.cell
def _(df, dt_end, dt_start, features_ml, pl, station_ids_ml):
    df_ml = (
        df.filter(pl.col("station_id").is_in(station_ids_ml))
        .select("station_id", "datetime", *features_ml)
        .filter(pl.col("datetime").is_between(dt_start, dt_end))
        .sort("station_id", "datetime")
        .with_columns(pl.col(features_ml).forward_fill().over("station_id"))
        .with_columns(
            # convert raw values units to physical units
            # 0.1 units -> whole units
            pl.col(
                "temp_c",
                "dewpoint_c",  # 0.1 °C -> °C
                "wind_speed_hourly_ms",
                "wind_speed_10min_ms",
                "wind_gust_max_ms",  # 0.1 m/s -> m/s
                "precip_duration_h",  # 0.1 h -> h
            )
            / 10,
            # -1 = trace (< 0.05) -> 0, otherwise 0.1 units -> whole units
            pl.col("precip_mm_h", "sunshine_h").replace(-1, 0) / 10,
            # J/cm² per hour -> mean W/m²
            radiation_wm2=pl.col("radiation_wm2") * 10_000 / 3600,
        )
        .with_columns(pl.col("precip_duration_h").clip(upper_bound=1.0))
        .with_columns(
            wind_u_ms=pl.when(pl.col("wind_dir_deg").is_in([0, 990]))
            .then(0.0)
            .otherwise(
                -pl.col("wind_speed_10min_ms") * pl.col("wind_dir_deg").radians().sin()
            ),
            wind_v_ms=pl.when(pl.col("wind_dir_deg").is_in([0, 990]))
            .then(0.0)
            .otherwise(
                -pl.col("wind_speed_10min_ms") * pl.col("wind_dir_deg").radians().cos()
            ),
        )
        .drop(["wind_dir_deg", "wind_speed_10min_ms"])
    )

    df_ml
    return (df_ml,)


@app.cell
def _(df_ml, math, plt, sns):
    def _():
        cols = [c for c in df_ml.columns if c not in ["station_id", "datetime"]]
        log_y_cols = ["precip_mm_h", "precip_duration_h", "sunshine_h", "radiation_wm2"]

        ncols = 4
        nrows = math.ceil(len(cols) / ncols)

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(15, 3 * nrows), constrained_layout=True
        )
        axes = axes.ravel()

        for ax, c in zip(axes, cols):
            sns.histplot(df_ml.get_column(c).drop_nulls().to_numpy(), bins=60, ax=ax)
            ax.set_xlabel("")
            ax.set_ylabel("")
            if c in log_y_cols:
                ax.set_yscale("log")
            ax.set_title(f"{c} (log count)" if c in log_y_cols else c)

        for ax in axes[len(cols) :]:
            ax.set_visible(False)

        fig.suptitle("Feature distributions (selected channels and features)")
        plt.show()

    _()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Save to disk
    """)


@app.cell
def _():
    # df_ml.write_parquet("./data/processed/weather_data_processed.parquet")
    return


if __name__ == "__main__":
    app.run()
