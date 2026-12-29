"""Reads the Kelmarsh archives and finds the stops in the event log."""

import zipfile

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


def find_file(archive, kind, turbine):
    """The name of one turbine's file of a kind ("Turbine_Data" or "Status")."""
    for name in archive.namelist():
        if name.startswith(kind) and f"Kelmarsh_{turbine}_" in name:
            return name
    raise FileNotFoundError(f"no {kind} file for turbine {turbine} in {archive.filename}")


def load_scada(raw_dir):
    """Ten-minute readings of every turbine: turbine, time, wind, direction, power."""
    parts = []
    for zip_name in ZIPS:
        with zipfile.ZipFile(f"{raw_dir}/{zip_name}") as archive:
            for t in TURBINES:
                with archive.open(find_file(archive, "Turbine_Data", t)) as f:
                    df = pd.read_csv(f, skiprows=9, usecols=list(COLUMNS))
                df = df.rename(columns=COLUMNS)
                df["turbine"] = t
                parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values(["turbine", "time"]).reset_index(drop=True)


def load_events(raw_dir):
    """The event log: one row per event that has an end."""
    parts = []
    for zip_name in ZIPS:
        with zipfile.ZipFile(f"{raw_dir}/{zip_name}") as archive:
            for t in TURBINES:
                with archive.open(find_file(archive, "Status", t)) as f:
                    ev = pd.read_csv(f, skiprows=9)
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
    """Stops of at least min_minutes, with overlapping ones merged."""
    stops = events[(events["status"] == "Stop") & (events["minutes"] >= min_minutes)]
    stops = stops.sort_values(["turbine", "start"]).drop_duplicates(["turbine", "start", "end"])
    merged = []
    for t, g in stops.groupby("turbine"):
        current = None
        for start, end in zip(g["start"], g["end"]):
            if current and start <= current[2]:
                current[2] = max(current[2], end)
            else:
                if current:
                    merged.append(current)
                current = [t, start, end]
        merged.append(current)
    stops = pd.DataFrame(merged, columns=["turbine", "start", "end"])
    stops["minutes"] = (stops["end"] - stops["start"]).dt.total_seconds() / 60
    return stops
