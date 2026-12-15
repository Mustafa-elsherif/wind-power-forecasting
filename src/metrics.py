import numpy as np
import pandas as pd

CAPACITY = 2050


def mae(y, p):
    return np.mean(np.abs(y - p))


def nrmse(y, p):
    return np.sqrt(np.mean((y - p) ** 2)) / CAPACITY * 100


def report(tab, preds):
    rows = []
    groups = {"all": np.ones(len(tab), bool),
              "normal": tab["normal"].values == 1,
              "after_restart": tab["after_restart"].values == 1,
              "stopped": tab["stopped"].values == 1}
    y = tab["target"].values
    for name, p in preds.items():
        row = {"model": name}
        for g, m in groups.items():
            row[f"mae_{g}"] = mae(y[m], p[m])
            row[f"nrmse_{g}"] = nrmse(y[m], p[m])
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").round(2)
