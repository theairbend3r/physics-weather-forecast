import pyproj
import polars as pl
import numpy as np
import scipy as sp


def latlon_to_xy(lat, lon):
    # lat/lon (WGS84, EPSG:4326) -> Dutch RD New (EPSG:28992), in metres
    to_rd = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)

    x_m, y_m = to_rd.transform(lon, lat)
    x_km, y_km = x_m / 1000, y_m / 1000

    return x_km, y_km


def create_edges(xy, method, max_km=100):
    edges = []
    dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)

    if method == "delaunay":
        for a, b, c in sp.spatial.Delaunay(xy).simplices:
            for i, j in [(a, b), (b, c), (a, c)]:
                if dist[i, j] <= max_km:
                    edges.append((int(i), int(j)))
                    edges.append((int(j), int(i)))

        return sorted(set(edges))
    else:
        raise ValueError("Unsupported method.")


def calc_edge_attr(stations_df, edges, idx_to_station):
    edge_dist_km = []
    geod = pyproj.Geod(ellps="WGS84")

    for stn_src_idx, stn_tgt_idx in edges:
        stn_src = idx_to_station[stn_src_idx]
        stn_tgt = idx_to_station[stn_tgt_idx]
        lat_src, lon_src = stations_df.filter(pl.col("station_id") == stn_src)[
            "lat", "lon"
        ].row(0)

        lat_tgt, lon_tgt = stations_df.filter(pl.col("station_id") == stn_tgt)[
            "lat", "lon"
        ].row(0)

        _, _, dist_m = geod.inv(lon_src, lat_src, lon_tgt, lat_tgt)
        d_km = dist_m / 1000.0

        edge_dist_km.append(d_km)

    edge_dist_km = np.array(edge_dist_km, dtype=np.float32)
    sigma = np.median(edge_dist_km)

    edge_attr = np.exp(-edge_dist_km / sigma).astype(np.float32).reshape(-1, 1)

    return edge_dist_km, edge_attr
