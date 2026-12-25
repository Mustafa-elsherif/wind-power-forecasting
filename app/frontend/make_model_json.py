# Makes model.json for the page (examples, and the trees for the online demo).
# model.json is already in the repo. Run this only after training again.
import sys
import json
import math
import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.features import HISTORY, LAGS


def export(model):
    trees = []
    for tree in model.trees:
        nodes = {}
        for node, t in tree.items():
            if t[0] == "leaf":
                nodes[str(node)] = [float(t[1])]
            else:
                nodes[str(node)] = [int(t[1]), int(t[2])]
        trees.append(nodes)
    return {"base": float(model.base), "edges": [e.tolist() for e in model.edges], "trees": trees}


def example(row, name):
    return {
        "name": name,
        "power": [round(float(row[f"p{k}"]), 1) for k in reversed(range(HISTORY))],
        "wind": [round(float(row[f"w{k}"]), 2) for k in reversed(range(HISTORY))],
        "direction": 0.0,
        "minutes_since_restart": None if row["n_clean"] >= HISTORY else int(row["n_clean"]) * 10,
        "actual_kw": round(float(row["target"]), 1),
    }


pipeline = pickle.load(open(ROOT / "models" / "pipeline.pkl", "rb"))
tab = pd.read_parquet(ROOT / "data" / "processed" / "table.parquet")
test = tab[(tab["split"] == "test") & (tab["turbine"] == 2)]
normal = test[(test["normal"] == 1) & (test["p0"].between(800, 1200))].iloc[0]
just = test[(test["after_restart"] == 1) & (test["n_clean"] == 2) & (test["w0"] > 6)].iloc[0]
later = test[(test["after_restart"] == 1) & (test["n_clean"] == 12) & (test["w0"] > 6)].iloc[0]
examples = []
for row, name in [(normal, "Normal operation"), (just, "20 minutes after a restart"), (later, "2 hours after a restart")]:
    e = example(row, name)
    e["direction"] = round(math.degrees(math.atan2(row["dir_sin"], row["dir_cos"])) % 360, 1)
    examples.append(e)

out = {
    "history": HISTORY,
    "lags": LAGS,
    "selection": {"reset_power": pipeline.reset_power, "reset_wind": pipeline.reset_wind},
    "typical_error": pipeline.typical_error,
    "selective": export(pipeline.selective),
    "fixed": export(pipeline.fixed),
    "examples": examples,
}
json.dump(out, open(Path(__file__).parent / "model.json", "w"))
print("saved", len(out["selective"]["trees"]), "trees")
