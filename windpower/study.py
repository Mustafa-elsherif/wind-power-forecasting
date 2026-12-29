"""The whole study: choose settings, choose the history, train, test once, save.

python -m windpower.study --raw data/raw
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from windpower.data import get_stops, load_events, load_scada
from windpower.features import HISTORY, make_table, make_X
from windpower.metrics import mae, report
from windpower.models import GradientBoosting, Persistence, Ridge
from windpower.pipeline import ForecastPipeline

CHOICES = {
    "keep all": (False, False),
    "reset power": (True, False),
    "reset wind": (False, True),
    "reset all": (True, True),
}
BLOCKS = [("2019-07-01", "2019-10-01"), ("2019-10-01", "2020-01-01")]


def choose_settings(train, val, alphas=(0.1, 10, 1000, 100000), depths=(3, 4), n_trees=200):
    """The ridge penalty and tree depth with the lowest nRMSE on the validation period."""
    X, y, X_val = make_X(train), train["target"].values, make_X(val)
    preds = {a: Ridge(a).fit(X, y).predict(X_val) for a in alphas}
    alpha = float(report(val, preds)["nrmse_all"].idxmin())
    preds = {d: GradientBoosting(n_trees, d).fit(X, y).predict(X_val) for d in depths}
    depth = int(report(val, preds)["nrmse_all"].idxmin())
    return {"ridge_alpha": alpha, "boosting": {"n_trees": n_trees, "depth": depth}}


def choose_history(train, boosting, blocks=BLOCKS):
    """The history with the lowest error after restarts, on blocks inside the training year."""
    rows = []
    for start, end in blocks:
        fit = train[train["time"] < pd.Timestamp(start) - pd.Timedelta("30min")]
        held = train[(train["time"] >= start) & (train["time"] < end) & (train["after_restart"] == 1)]
        for name, (rp, rw) in CHOICES.items():
            model = GradientBoosting(**boosting).fit(make_X(fit, rp, rw), fit["target"].values)
            error = mae(held["target"].values, model.predict(make_X(held, rp, rw)))
            rows.append([start, name, len(held), error])
    scores = pd.DataFrame(rows, columns=["block", "choice", "rows", "mae_after_restart"])
    best = scores.groupby("choice")["mae_after_restart"].mean().idxmin()
    return {"choice": best, "reset_power": CHOICES[best][0], "reset_wind": CHOICES[best][1]}, scores


def final_test(train, test, settings, selection):
    """Trains on the training period and scores the test period once."""
    y = train["target"].values

    def boosting(rp=False, rw=False, state=False):
        model = GradientBoosting(**settings["boosting"]).fit(make_X(train, rp, rw, state), y)
        return model, model.predict(make_X(test, rp, rw, state))

    rp, rw = selection["reset_power"], selection["reset_wind"]
    ridge = Ridge(settings["ridge_alpha"]).fit(make_X(train), y)
    fixed, keep_all = boosting()
    selective, proposed = boosting(rp, rw)
    reset_all = boosting(True, True)[1]
    results = {
        "persistence": Persistence().predict(test),
        "ridge (fixed history)": ridge.predict(make_X(test)),
        "boosting (fixed history)": keep_all,
        "reset after restart": reset_all,
        "operating-state aware": boosting(state=True)[1],
        "proposed (selective)": proposed,
    }
    ablation = {
        "keep all": keep_all,
        "reset all": reset_all,
        "reset power only": boosting(True, False)[1],
        "reset wind only": boosting(False, True)[1],
        "proposed + state features": boosting(rp, rw, True)[1],
    }
    return fixed, selective, results, ablation


def restarts(tab):
    """A number for each restart in the rows after a restart."""
    began = tab["time"] - pd.to_timedelta(tab["n_clean"] * 10, unit="min")
    return tab["turbine"].astype(str) + " " + began.astype(str)


def difference_interval(tab, first, second, draws=2000, seed=0):
    """Mean error of `second` minus that of `first` after restarts, with a 95% interval.

    Rows after the same restart are alike, so whole restarts are drawn, not rows.
    """
    m = tab["after_restart"].values == 1
    y = tab["target"].values[m]
    d = np.abs(y - second[m]) - np.abs(y - first[m])
    groups = pd.DataFrame({"restart": restarts(tab[m]).values, "d": d}).groupby("restart")["d"]
    total, count = groups.sum().values, groups.count().values
    pick = np.random.default_rng(seed).integers(0, len(total), (draws, len(total)))
    means = total[pick].sum(1) / count[pick].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"restarts": len(total), "difference_kw": d.mean(), "low": low, "high": high}


def example(row, name):
    """One row of the test period as raw readings, for the web page."""
    return {
        "name": name,
        "power": [round(float(row[f"p{k}"]), 1) for k in reversed(range(HISTORY))],
        "wind": [round(float(row[f"w{k}"]), 2) for k in reversed(range(HISTORY))],
        "direction": round(math.degrees(math.atan2(row["dir_sin"], row["dir_cos"])) % 360, 1),
        "minutes_since_restart": None if row["n_clean"] >= HISTORY else int(row["n_clean"]) * 10,
        "actual_kw": round(float(row["target"]), 1),
    }


def pick_examples(test, turbine=2):
    """The first row of each kind for one turbine, so that none is chosen for its error."""
    t = test[test["turbine"] == turbine]
    windy = (t["after_restart"] == 1) & (t["w0"] > 6)
    kinds = {
        "Normal operation": (t["normal"] == 1) & t["p0"].between(800, 1200),
        "20 minutes after a restart": windy & (t["n_clean"] == 2),
        "2 hours after a restart": windy & (t["n_clean"] == 12),
    }
    return [example(t[m].iloc[0], name) for name, m in kinds.items() if m.any()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw", help="folder with the two Kelmarsh archives")
    ap.add_argument("--out", default=".", help="folder that receives configs/, results/ and web/")
    args = ap.parse_args()
    out = Path(args.out)
    for folder in ("configs", "results", "web"):
        (out / folder).mkdir(parents=True, exist_ok=True)

    print("reading the archives", flush=True)
    tab = make_table(load_scada(args.raw), get_stops(load_events(args.raw)))
    train, val, test = (tab[tab["split"] == s] for s in ("train", "validation", "test"))
    print(f"{len(train):,} training rows, {len(val):,} validation, {len(test):,} test", flush=True)

    settings = choose_settings(train, val)
    (out / "configs/params.json").write_text(json.dumps(settings, indent=2))
    print("settings:", settings, flush=True)

    selection, scores = choose_history(train, settings["boosting"])
    (out / "configs/selection.json").write_text(json.dumps(selection, indent=2))
    scores.to_csv(out / "results/selection_blocks.csv", index=False)
    print("history:", selection["choice"], flush=True)

    fixed, selective, results, ablation = final_test(train, test, settings, selection)
    table = report(test, results)
    table.to_csv(out / "results/test_results.csv")
    report(test, ablation).to_csv(out / "results/ablation_results.csv")
    print(table.filter(like="mae").to_string(), flush=True)

    base = results["boosting (fixed history)"]
    rows = {
        name: difference_interval(test, base, results[name])
        for name in ("reset after restart", "operating-state aware", "proposed (selective)")
    }
    intervals = pd.DataFrame(rows).T.rename_axis("model").round(2)
    intervals.to_csv(out / "results/restart_intervals.csv")
    print(intervals.to_string(), flush=True)

    ours = table.loc["proposed (selective)"]
    typical = {k: round(float(ours[f"mae_{k}"]), 1) for k in ("normal", "after_restart")}
    ForecastPipeline(
        selective, fixed, selection["reset_power"], selection["reset_wind"], typical, pick_examples(test)
    ).save(out / "web/model.json")
    print("saved web/model.json", flush=True)


if __name__ == "__main__":
    main()
