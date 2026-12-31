import datetime
import functools
from typing import Literal

import numpy as np
import polars as pl
import cartopy as cpy
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def plot_theme(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        ax = func(*args, **kwargs)
        ax.spines["top"].set_color(sns.axes_style()["grid.color"])
        ax.spines["right"].set_color(sns.axes_style()["grid.color"])
        return ax

    return wrapper


def set_theme(
    context: Literal["notebook", "paper", "talk", "poster"],
    style: Literal["white", "dark", "whitegrid", "darkgrid"],
):
    """The base context is "notebook", and the other contexts are
    "paper", "talk", and 'poster", which are version of the notebook
    parameters scaled by .8, 1.3, and 1.6, respectively.


    Ref 1: https://github.com/mwaskom/seaborn/blob/master/seaborn/rcmod.py
    Ref 2: https://seaborn.pydata.org/tutorial/aesthetics.html

    Parameters
    ----------
    context : Literal["paper", "notebook", "talk", "poster"]

    style : Literal["white", "dark", "whitegrid", "darkgrid"]


    Returns
    -------
    sns.set_theme()

    """
    if style in ["dark", "darkgrid"]:
        return _dark_theme(context, style)
    if style in ["white", "whitegrid"]:
        return _light_theme(context, style)
    else:
        raise ValueError(
            "style can be one of ['white', 'whitegrid', 'dark', 'darkgrid']"
        )


def _dark_theme(context, style):
    return sns.set_theme(
        context=context,
        style=style,
        rc={
            "text.color": "#ffffff",
            "figure.facecolor": "#333333",
            "axes.facecolor": "#333333",
            "axes.edgecolor": "#eeeeee",
            "axes.labelcolor": "#ffffff",
            "axes.titleweight": "bold",
            "axes.labelweight": "roman",
            "axes.linewidth": 1.0,
            "grid.linewidth": 0.8,
            "grid.color": "#888888",
            "grid.linestyle": "-",
            "xtick.color": "#888888",
            "ytick.color": "#888888",
            "xtick.labelcolor": "#ffffff",
            "ytick.labelcolor": "#ffffff",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 12,
            "figure.dpi": 96,
            "figure.titlesize": 12.5,
            "figure.titleweight": "bold",
        },
    )


def _light_theme(context, style):
    return sns.set_theme(
        context=context,
        style=style,
        rc={
            "text.color": "#000000",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#dddddd",
            "axes.labelcolor": "#000000",
            "axes.titleweight": "bold",
            "axes.labelweight": "roman",
            "axes.linewidth": 1.0,
            "grid.linewidth": 0.8,
            "grid.color": "#eeeeee",
            "grid.linestyle": "-",
            "xtick.color": "#eeeeee",
            "ytick.color": "#eeeeee",
            "xtick.labelcolor": "#000000",
            "ytick.labelcolor": "#000000",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 12,
            "figure.dpi": 96,
            "figure.titlesize": 12.5,
            "figure.titleweight": "bold",
        },
    )


def plot_basemap_nl(figsize, ax=None, dark_theme: bool = True):

    nl_extent = [3.2, 7.3, 50.7, 53.7]
    if ax is None:
        fig, ax = plt.subplots(
            figsize=figsize,
            subplot_kw={"projection": cpy.crs.PlateCarree()},
            constrained_layout=True,
        )
    else:
        fig = ax.figure

    if dark_theme:
        ax.set_extent(nl_extent)
        ax.add_feature(cpy.feature.LAND, facecolor="#3d3d3d", edgecolor="none")
        ax.add_feature(
            cpy.feature.COASTLINE.with_scale("10m"), edgecolor="#aaaaaa", linewidth=0.6
        )
        ax.add_feature(
            cpy.feature.BORDERS.with_scale("10m"),
            edgecolor="#888888",
            linewidth=0.5,
            linestyle=":",
        )
    else:
        ax.set_extent(nl_extent)
        ax.add_feature(cpy.feature.LAND, facecolor="#f2f2f2")
        ax.add_feature(cpy.feature.COASTLINE.with_scale("10m"), linewidth=0.6)
        ax.add_feature(
            cpy.feature.BORDERS.with_scale("10m"), linewidth=0.5, linestyle=":"
        )

    return fig, ax


def plot_stations_on_map_nl(
    df: pl.DataFrame,
    title: str,
    hue: str | None = None,
    palette: dict[str, str] | None = None,
    figsize: tuple[int, int] = (15, 15),
    dark_theme: bool = True,
):
    required = {"station_id", "lat", "lon"} | ({hue} if hue else set())
    missing = required - set(df.columns)

    assert not missing, f"df is missing columns: {sorted(missing)}"

    fig, ax = plot_basemap_nl(figsize=(10, 10), dark_theme=dark_theme)
    sns.scatterplot(
        data=df.to_pandas(),
        x="lon",
        y="lat",
        hue=hue,
        palette="rocket",
        s=120,
        ax=ax,
        zorder=3,
        edgecolor="white" if dark_theme else "black",
        linewidth=0.5,
    )
    for r in df.iter_rows(named=True):
        ax.annotate(
            str(r["station_id"]),
            (r["lon"], r["lat"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=10,
            color="white" if dark_theme else "black",
        )
    leg = ax.legend(loc="lower right")

    if dark_theme:
        for t in leg.get_texts():
            t.set_color("white")

        leg.get_frame().set_facecolor("#333333")
        ax.set_title(title, color="white")
    else:
        ax.set_title(title)

    return fig


def plot_stations_as_graph(
    stations_df: pl.DataFrame,
    edge_connections: None | list[tuple[int, int]],
    edge_dist_km: None | list[float],
    title,
    figsize,
):
    fig, ax = plt.subplots(figsize=figsize)

    segments = []
    if edge_connections is not None:
        for i, ei in enumerate(edge_connections):
            src, tgt = ei[0], ei[1]
            src_details = stations_df.filter(pl.col("station_id") == src)
            x_src, y_src = (
                src_details["x_km"].item(),
                src_details["y_km"].item(),
            )
            tgt_details = stations_df.filter(pl.col("station_id") == tgt)
            x_tgt, y_tgt = (
                tgt_details["x_km"].item(),
                tgt_details["y_km"].item(),
            )

            segments.append([(x_src, y_src), (x_tgt, y_tgt)])

            if edge_dist_km is not None:
                xm, ym = (x_src + x_tgt) / 2, (y_src + y_tgt) / 2
                ax.annotate(
                    f"{edge_dist_km[i]:.0f} km",
                    (xm, ym),
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color="#555555",
                    zorder=3,
                )
        ax.add_collection(
            LineCollection(segments, colors="#999999", linewidths=0.8, zorder=1)
        )

    x = stations_df["x_km"].to_numpy()
    y = stations_df["y_km"].to_numpy()
    ax.scatter(
        x,
        y,
        s=60,
        c="C0",
        zorder=2,
    )

    for r in stations_df.iter_rows(named=True):
        ax.annotate(
            f"{r['station_id']}",
            # f"{r['station_id']}\n{r['name']}",
            (r["x_km"], r["y_km"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_aspect("equal")
    ax.set_xlabel("x (km, east)")
    ax.set_ylabel("y (km, north)")

    n_edges = len(edge_connections) if edge_connections else 0
    ax.set_title(f"{title} ({n_edges} edges)")

    return fig


def plot_station_features_df(df, station_id, features, start=None, end=None, axes=None):
    d = df.filter(pl.col("station_id") == station_id).sort("datetime")
    if start is not None and end is not None:
        d = d.filter(pl.col("datetime").is_between(start, end, closed="left"))

    if axes is None:
        fig, axes = plt.subplots(
            len(features),
            1,
            figsize=(14, len(features)),
            sharex=True,
            constrained_layout=True,
        )
    else:
        fig = axes[0].figure

    axes = np.atleast_1d(axes)

    t = d["datetime"].to_numpy()

    for ax, f in zip(axes, features):
        ax.plot(t, d[f].to_numpy(), lw=0.4)
        ax.set_ylabel(f, rotation=0, ha="right", va="center", fontsize=9)

    if start is not None and end is not None:
        title_dates = f"{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC"
    else:
        title_dates = f"{d['datetime'].min():%Y-%m-%d} to {d['datetime'].max():%Y-%m-%d} (full period)"

    fig.suptitle(
        f"Station {station_id} (all features in respective physical units)\n{title_dates}",
    )

    return fig


def visualise_feature_scaling(
    train_arr_scaled, val_arr_scaled, test_arr_scaled, feature_to_idx
):
    rows = []
    for name, a in [
        ("train", train_arr_scaled),
        ("val", val_arr_scaled),
        ("test", test_arr_scaled),
    ]:
        for f, i in feature_to_idx.items():
            rows.append(
                {
                    "split": name,
                    "feature": f,
                    "mean": float(a[..., i].mean()),
                    "std": float(a[..., i].std()),
                    "min": float(a[..., i].min()),
                    "max": float(a[..., i].max()),
                }
            )

    stats = pl.DataFrame(rows).unpivot(
        index=["split", "feature"],
        on=["mean", "std"],
        variable_name="stat",
        value_name="value",
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 4), sharex=True, constrained_layout=True
    )
    for ax, stat, ref in zip(axes, ["mean", "std"], [0, 1]):
        sns.barplot(
            data=stats.filter(pl.col("stat") == stat).to_pandas(),
            x="feature",
            y="value",
            hue="split",
            order=list(feature_to_idx),
            hue_order=["train", "val", "test"],
            ax=ax,
        )
        ax.axhline(ref, color="grey", ls="--", lw=0.8)
        ax.set(title=f"{stat} of scaled features", xlabel="", ylabel=stat)
        ax.tick_params(axis="x", rotation=45)

    plt.suptitle("Scaled Features")

    return fig


def humanize_timedelta(td: datetime.timedelta) -> str:
    total = int(td.total_seconds())
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    months, days = divmod(days, 30)
    parts = []
    if months:
        parts.append(f"{months} months")
    if days:
        parts.append(f"{days} days")
    if hours:
        parts.append(f"{hours} hours")
    return " and ".join(parts) if parts else "0 hours"


def plot_predictions(
    station_ids: list[int], history_hours: int, forecast_hours: int, plot_df, ncols: int
):
    n = len(station_ids)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 4 * nrows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()

    tmin, tmax = plot_df["datetime"].min(), plot_df["datetime"].max()
    span = humanize_timedelta(tmax - tmin)
    fig.suptitle(
        f"Data: targets {tmin} to {tmax} ({span})\nHistory {history_hours}h, Forecast +{forecast_hours}h",
        fontsize=20,
    )

    for ax, station_id in zip(axes, station_ids):
        d = plot_df.filter(pl.col("station_id") == station_id).sort("datetime")
        ax.plot(d["datetime"], d["temp_c"], marker="o", label="true")
        ax.plot(d["datetime"], d["temp_c_pred"], marker="x", label="forecast")
        ax.set_title(f"station {station_id}")
        ax.legend()
        ax.tick_params(axis="x", rotation=45)

    for ax in axes[n:]:
        ax.axis("off")

    return fig


def plot_station_errors(plot_df, stations_df, figsize=(15, 5)):
    err = (
        plot_df.with_columns((pl.col("temp_c_pred") - pl.col("temp_c")).alias("error"))
        .group_by("station_id")
        .agg(
            rmse=(pl.col("error").pow(2).mean()).sqrt(),
            mae=pl.col("error").abs().mean(),
        )
        .join(
            stations_df.select("station_id", "name", "altitude"),
            on="station_id",
            how="left",
        )
        .with_columns(label=pl.format("{} ({})", pl.col("name"), pl.col("station_id")))
        .sort("rmse", descending=True)
    )

    fig = plt.figure(figsize=figsize, constrained_layout=True)

    stats = err.unpivot(
        index=["label", "altitude"],
        on=["rmse", "mae"],
        variable_name="metric",
        value_name="value",
    ).with_columns(pl.col("metric").str.to_uppercase())

    sns.barplot(
        data=stats.to_pandas(),
        x="label",
        y="value",
        hue="metric",
    )
    plt.xticks(rotation=45, ha="right")

    plt.suptitle("Error across Stations")

    return fig, err
