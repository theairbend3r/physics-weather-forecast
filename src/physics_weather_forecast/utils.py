import numpy as np
import polars as pl


def create_arr_from_df(df, station_ids: list[int], features: list[str]):
    arr = []
    for s in station_ids:
        d = df.filter(pl.col("station_id") == s).sort("datetime").select(features)
        arr.append(d.to_numpy())

    arr = np.stack(arr).astype(np.float32)

    return arr
