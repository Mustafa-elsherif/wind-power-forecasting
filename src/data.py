import zipfile
import numpy as np
import pandas as pd

ZIPS = ["Kelmarsh_SCADA_2019_3085.zip", "Kelmarsh_SCADA_2020_3086.zip"]
TURBINES = [1, 2, 3, 4, 5, 6]
COLUMNS = {
    "# Date and time": "time",
    "Wind speed (m/s)": "wind",
    "Wind direction (°)": "direction",
    "Power (kW)": "power",
}
CAPACITY = 2050


def find_file(z, kind, turbine):
    for name in z.namelist():
        if name.startswith(kind) and f"Kelmarsh_{turbine}_" in name:
            return name


def load_scada(raw_dir):
    parts = []
    for zip_name in ZIPS:
        z = zipfile.ZipFile(f"{raw_dir}/{zip_name}")
        for t in TURBINES:
            df = pd.read_csv(z.open(find_file(z, "Turbine_Data", t)), skiprows=9, usecols=list(COLUMNS))
            df = df.rename(columns=COLUMNS)
            df["turbine"] = t
            parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values(["turbine", "time"]).reset_index(drop=True)


def load_events(raw_dir):
    parts = []
    for zip_name in ZIPS:
        z = zipfile.ZipFile(f"{raw_dir}/{zip_name}")
        for t in TURBINES:
            ev = pd.read_csv(z.open(find_file(z, "Status", t)), skiprows=9)
            ev["turbine"] = t
            parts.append(ev)
    ev = pd.concat(parts, ignore_index=True)
    ev = ev[ev["Timestamp end"] != "-"].copy()
    ev["start"] = pd.to_datetime(ev["Timestamp start"])
    ev["end"] = pd.to_datetime(ev["Timestamp end"])
    ev["minutes"] = (ev["end"] - ev["start"]).dt.total_seconds() / 60
    ev = ev.rename(columns={"Status": "status", "Message": "message", "IEC category": "iec"})
    return ev[["turbine", "start", "end", "minutes", "status", "message", "iec"]].reset_index(drop=True)


def get_stops(events, min_minutes=10):
    stops = events[(events["status"] == "Stop") & (events["minutes"] >= min_minutes)]
    stops = stops.sort_values(["turbine", "start"]).drop_duplicates(["turbine", "start", "end"])
    merged = []
    for t, g in stops.groupby("turbine"):
        cur = None
        for s, e in zip(g["start"], g["end"]):
            if cur and s <= cur[2]:
                cur[2] = max(cur[2], e)
            else:
                if cur:
                    merged.append(cur)
                cur = [t, s, e]
        merged.append(cur)
    stops = pd.DataFrame(merged, columns=["turbine", "start", "end"])
    stops["minutes"] = (stops["end"] - stops["start"]).dt.total_seconds() / 60
    return stops
