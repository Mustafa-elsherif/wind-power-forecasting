"""Turns readings into model inputs, using only what is known at the time of the forecast."""

import numpy as np
import pandas as pd

HISTORY = 18  # readings kept: the last 3 hours
LAGS = 6  # readings given to the model one by one: the last hour
HORIZON = 3  # readings ahead: 30 minutes
STEP = pd.Timedelta("10min")
SPLITS = [
    ("train", "2019-01-01", "2020-01-01"),
    ("validation", "2020-01-01", "2020-07-01"),
    ("test", "2020-07-01", "2021-01-01"),
]


def add_status(g, stops):
    """Adds what the turbine is doing at the time of the forecast.

    stopped: 1 if a stop has begun and has not ended.
    n_clean: complete readings since the last restart, at most HISTORY.
    """
    origin = g["time"] + STEP  # a reading is known when its ten minutes are over
    starts = stops["start"].values
    ends = stops["end"].values
    i = np.searchsorted(starts, origin.values, side="left") - 1
    stopped = np.zeros(len(g), dtype=int)
    has = i >= 0
    stopped[has] = (ends[i[has]] > origin.values[has]).astype(int)
    ended = np.sort(ends)
    j = np.searchsorted(ended, origin.values, side="right") - 1
    last_end = pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns]")
    last_end[j >= 0] = ended[j[j >= 0]]
    first_clean = last_end.dt.ceil("10min")
    n_clean = ((g["time"] - first_clean) / STEP).fillna(10**6) + 1
    g["stopped"] = stopped
    g["n_clean"] = n_clean.clip(lower=0, upper=HISTORY).astype(int)
    return g


def make_table(df, stops):
    """One row per forecast. A row is kept only if its target falls in the same split."""
    parts = []
    for t, g in df.groupby("turbine"):
        g = g.sort_values("time").reset_index(drop=True)
        lags = {}
        for k in range(HISTORY):
            lags[f"p{k}"] = g["power"].shift(k)
            lags[f"w{k}"] = g["wind"].shift(k)
        g = pd.concat([g, pd.DataFrame(lags)], axis=1)
        rad = np.deg2rad(g["direction"])
        g["dir_sin"] = np.sin(rad)
        g["dir_cos"] = np.cos(rad)
        g["target"] = g["power"].shift(-HORIZON)
        g["target_time"] = g["time"].shift(-HORIZON)
        g = add_status(g, stops[stops["turbine"] == t].sort_values("start"))
        parts.append(g)
    tab = pd.concat(parts, ignore_index=True)
    tab["split"] = None
    for name, a, b in SPLITS:
        inside = (tab["time"] >= a) & (tab["target_time"] < b)
        tab.loc[inside, "split"] = name
    lag_cols = [f"p{k}" for k in range(HISTORY)] + [f"w{k}" for k in range(HISTORY)]
    tab = tab.dropna(subset=lag_cols + ["dir_sin", "target", "split"])
    tab["after_restart"] = ((tab["stopped"] == 0) & (tab["n_clean"] < HISTORY)).astype(int)
    tab["normal"] = ((tab["stopped"] == 0) & (tab["n_clean"] >= HISTORY)).astype(int)
    keep = ["turbine", "time", "split", "target", "stopped", "n_clean", "after_restart", "normal", "dir_sin", "dir_cos"]
    return tab[keep + lag_cols].reset_index(drop=True)


def cut_history(h, n_clean, reset):
    """Replaces readings from before the restart with the first reading after it.

    Column 0 is the newest reading, so the ones to replace are those from n_clean on.
    """
    if not reset:
        return h.copy()
    first_after = np.clip(n_clean, 1, HISTORY) - 1
    columns = np.minimum(np.arange(HISTORY), first_after[:, None])
    return np.take_along_axis(h, columns, axis=1)


def make_X(tab, reset_power=False, reset_wind=False, state=False):
    """The model's inputs. See feature_names for the columns."""
    P = tab[[f"p{k}" for k in range(HISTORY)]].values
    W = tab[[f"w{k}" for k in range(HISTORY)]].values
    n = tab["n_clean"].values
    P = cut_history(P, n, reset_power)
    W = cut_history(W, n, reset_wind)
    cols = [
        P[:, :LAGS] / 1000,
        P.mean(1, keepdims=True) / 1000,
        W[:, :LAGS],
        W.mean(1, keepdims=True),
        tab[["dir_sin", "dir_cos"]].values,
    ]
    if state:
        cols.append(tab[["stopped"]].values)
        cols.append(tab[["n_clean"]].values / HISTORY)
    return np.hstack(cols)


def feature_names(state=False):
    names = [f"power_lag{k}" for k in range(LAGS)] + ["power_mean_3h"]
    names += [f"wind_lag{k}" for k in range(LAGS)] + ["wind_mean_3h", "dir_sin", "dir_cos"]
    if state:
        names += ["stopped", "time_since_restart"]
    return names
