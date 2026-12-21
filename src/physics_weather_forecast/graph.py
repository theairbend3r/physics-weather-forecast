import pyproj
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
