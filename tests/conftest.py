import zipfile

import numpy as np
import pandas as pd
import pytest

from windpower import data


def write_archives(folder, turbines=(1,), seed=0):
    """Two archives in the layout of the Kelmarsh ones, filled with invented readings."""
    rng = np.random.default_rng(seed)
    for zip_name, year in zip(data.ZIPS, (2019, 2020)):
        with zipfile.ZipFile(folder / zip_name, "w", zipfile.ZIP_DEFLATED) as archive:
            for t in turbines:
                time = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="10min", inclusive="left")
                n = len(time)
                walk = np.convolve(rng.normal(size=n + 143), np.ones(144) / 12, "valid")
                wind = np.clip(8 + 3 * walk + rng.normal(0, 0.4, n), 0, 25)
                power = np.clip((wind - 3) / 9, 0, 1) ** 3 * 2050 + rng.normal(0, 20, n)
                starts = np.sort(rng.choice(np.arange(200, n - 200, 60), 150, replace=False))
                events = []
                for i in starts:
                    minutes = int(rng.integers(12, 240))
                    start = time[i] + pd.Timedelta("3min")
                    end = start + pd.Timedelta(minutes=minutes)
                    power[(time >= start) & (time < end)] = -2
                    events.append([start, end, "Stop", "Cable autounwind", "Forced outage"])
                events.append([time[5], "-", "Stop", "No end written", ""])
                events.append([time[9], time[12], "Warning", "Not a stop", ""])
                readings = pd.DataFrame(
                    {
                        "# Date and time": time,
                        "Wind speed (m/s)": wind.round(2),
                        "Wind direction (°)": rng.uniform(0, 360, n).round(1),
                        "Power (kW)": power.round(1),
                    }
                )
                columns = ["Timestamp start", "Timestamp end", "Status", "Message", "IEC category"]
                name = f"Kelmarsh_{t}_{year}-01-01_-_{year + 1}-01-01_{200 + t}.csv"
                preamble = "# an invented file\n" * 9
                archive.writestr(f"Turbine_Data_{name}", preamble + readings.to_csv(index=False))
                archive.writestr(f"Status_{name}", preamble + pd.DataFrame(events, columns=columns).to_csv(index=False))


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    write_archives(folder)
    return folder


@pytest.fixture(scope="session")
def readings(raw):
    kept, data.TURBINES = data.TURBINES, [1]
    try:
        return data.load_scada(raw), data.get_stops(data.load_events(raw))
    finally:
        data.TURBINES = kept
