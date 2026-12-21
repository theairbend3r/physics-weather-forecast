import io
import re
import zipfile
import urllib.parse
import urllib.request
from pathlib import Path

import polars as pl


def fetch_knmi_station_metadata(
    url: str = "https://www.daggegevens.knmi.nl/klimatologie/uurgegevens",
    save_path: Path = Path("./data/meta/stations_meta.csv"),
) -> None:

    data = urllib.parse.urlencode(
        {
            "stns": "ALL",
            "vars": "T",
            "start": "2024010101",
            "end": "2024010102",
        }
    ).encode()

    with urllib.request.urlopen(
        url,
        data=data,
        timeout=60,
    ) as r:
        text = r.read().decode("latin-1")

    pat = re.compile(r"^#\s*(\d+):?\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+(.+?)\s*$")
    rows = [m.groups() for line in text.splitlines() if (m := pat.match(line))]

    stations_meta = pl.DataFrame(
        rows,
        schema=["station_id", "lon", "lat", "alt", "name"],
        orient="row",
    ).with_columns(
        pl.col("station_id").cast(pl.Int32),
        pl.col("lon", "lat", "alt").cast(pl.Float64),
        pl.col("name").str.to_titlecase(),
    )

    stations_meta.write_csv(save_path)
    print(f"Saved station meta data at = {save_path}")


def read_knmi_zip(data_dir: Path) -> pl.DataFrame:
    with zipfile.ZipFile(data_dir) as zf:
        txt_name = next(n for n in zf.namelist() if n.endswith(".txt"))
        text = zf.read(txt_name).decode("latin-1")

    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("# STN"))
    header = lines[start].lstrip("# ")
    rows = [line for line in lines[start + 1 :] if line.strip()]

    df = pl.read_csv(io.StringIO("\n".join([header, *rows])), infer_schema_length=0)
    df = df.rename({c: c.strip() for c in df.columns}).with_columns(
        pl.all().str.strip_chars().replace("", None).cast(pl.Int32)
    )

    return df
