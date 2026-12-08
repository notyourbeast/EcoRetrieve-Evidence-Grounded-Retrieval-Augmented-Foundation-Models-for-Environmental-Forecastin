"""Load the station record and preserve raw targets for evaluation."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
FEATURES = ["PM2.5", "PM10", "TEMP", "PRES", "DEWP", "WSPM"]


def load_station(path: Path, station: str) -> pd.DataFrame:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        urlretrieve(DATA_URL, temporary)
        temporary.replace(path)
    if path.suffix.lower() == ".csv":
        data = pd.read_csv(path)
        data = data.loc[data["station"].eq(station)].copy()
    else:
        with ZipFile(path) as outer:
            nested = [name for name in outer.namelist() if name.endswith(".zip")]
            if nested:
                with ZipFile(BytesIO(outer.read(nested[0]))) as inner:
                    data = read_station_csv(inner, station)
            else:
                data = read_station_csv(outer, station)
    index = pd.to_datetime(data[["year", "month", "day", "hour"]])
    values = data[FEATURES].set_axis(index).sort_index()
    return values.asfreq("h")


def read_station_csv(archive: ZipFile, station: str) -> pd.DataFrame:
    matches = [
        name for name in archive.namelist()
        if Path(name).name.startswith(f"PRSA_Data_{station}_") and name.endswith(".csv")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one CSV for {station}, found {len(matches)}")
    with archive.open(matches[0]) as source:
        return pd.read_csv(source)
