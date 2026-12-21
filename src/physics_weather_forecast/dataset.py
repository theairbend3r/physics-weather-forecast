import datetime
import polars as pl

import torch


def split_into_trainvaltest(df, splits) -> dict[str, pl.DataFrame]:
    splits = {
        name: df.filter(pl.col("datetime").is_between(*bounds, closed="left"))
        for name, bounds in splits.items()
    }

    return splits
