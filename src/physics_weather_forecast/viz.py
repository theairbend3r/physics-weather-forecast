import polars as pl
import cartopy as cpy
import seaborn as sns
import matplotlib.pyplot as plt


def plot_basemap_nl(figsize, ax=None):

    nl_extent = [3.2, 7.3, 50.7, 53.7]
    if ax is None:
        fig, ax = plt.subplots(
            figsize=figsize,
            subplot_kw={"projection": cpy.crs.PlateCarree()},
            constrained_layout=True,
        )
    else:
        fig = ax.figure

    ax.set_extent(nl_extent)
    ax.add_feature(cpy.feature.LAND, facecolor="#f2f2f2")
    ax.add_feature(cpy.feature.COASTLINE.with_scale("10m"), linewidth=0.6)
    ax.add_feature(cpy.feature.BORDERS.with_scale("10m"), linewidth=0.5, linestyle=":")

    return fig, ax


def plot_stations_on_map_nl(
    df: pl.DataFrame,
    title: str,
    hue: str | None = None,
    palette: dict[str, str] | None = None,
    figsize: tuple[int, int] = (15, 15),
):
    required = {"station_id", "lat", "lon"} | ({hue} if hue else set())
    missing = required - set(df.columns)

    assert not missing, f"df is missing columns: {sorted(missing)}"

    fig, ax = plot_basemap_nl(figsize=figsize, ax=None)

    sns.scatterplot(
        data=df.to_pandas(),
        x="lon",
        y="lat",
        hue=hue,
        palette=palette,
        s=100,
        ax=ax,
        zorder=3,
    )

    for r in df.iter_rows(named=True):
        ax.annotate(
            str(r["station_id"]),
            (r["lon"], r["lat"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=12,
        )

    if hue is not None:
        ax.legend(loc="lower right")
    ax.set_title(title)

    return fig
