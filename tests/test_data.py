import pandas as pd

from windpower.data import get_stops


def test_archives_are_read_whole(readings):
    df, stops = readings
    assert len(df) == (365 + 366) * 144
    assert set(df.columns) == {"turbine", "time", "wind", "direction", "power"}
    assert (stops["minutes"] >= 10).all()


def test_overlapping_stops_become_one_and_short_ones_are_left_out():
    t = pd.Timestamp("2020-01-01")
    m = pd.Timedelta("1min")
    rows = [(0, 30, "Stop"), (20, 60, "Stop"), (100, 105, "Stop"), (200, 230, "Warning"), (300, 340, "Stop")]
    events = pd.DataFrame(
        [{"turbine": 1, "start": t + a * m, "end": t + b * m, "minutes": b - a, "status": s} for a, b, s in rows]
    )
    assert get_stops(events)["minutes"].tolist() == [60, 40]
