"""Errors, overall and by what the turbine was doing."""

import numpy as np
import pandas as pd

from windpower.data import CAPACITY


def mae(y, p):
    """Mean absolute error, in the unit of y."""
    return np.mean(np.abs(y - p))


def nrmse(y, p):
    """Root mean squared error as a percentage of the turbine's capacity."""
    return np.sqrt(np.mean((y - p) ** 2)) / CAPACITY * 100


def report(tab, preds):
    """One row per model, with both errors for all rows and for each state of the turbine."""
    groups = {
        "all": np.ones(len(tab), bool),
        "normal": tab["normal"].values == 1,
        "after_restart": tab["after_restart"].values == 1,
        "stopped": tab["stopped"].values == 1,
    }
    y = tab["target"].values
    rows = []
    for name, p in preds.items():
        row = {"model": name}
        for group, m in groups.items():
            row[f"mae_{group}"] = mae(y[m], p[m]) if m.any() else np.nan
            row[f"nrmse_{group}"] = nrmse(y[m], p[m]) if m.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").round(2)
