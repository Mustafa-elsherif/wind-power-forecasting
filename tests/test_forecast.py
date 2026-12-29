"""The saved model: known answers, the same answers in the browser, and the service."""

import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from windpower.pipeline import ForecastPipeline

ROOT = Path(__file__).resolve().parents[1]
pipeline = ForecastPipeline.load(ROOT / "web/model.json")
client = TestClient(app)


def request(e):
    return {k: e[k] for k in ("power", "wind", "direction", "minutes_since_restart")}


def test_the_forecast_of_the_report():
    after_restart = next(e for e in pipeline.examples if e["minutes_since_restart"] == 20)
    answer = pipeline.predict(**request(after_restart))
    assert answer["forecast_kw"] == 650.1
    assert answer["fixed_history_kw"] == 595.6
    assert answer["history_reset"] and answer["reset_power"] and not answer["reset_wind"]


def test_the_page_quotes_the_error_in_the_results():
    with open(ROOT / "results/test_results.csv", encoding="utf-8") as f:
        ours = next(r for r in csv.DictReader(f) if r["model"] == "proposed (selective)")
    for state in ("normal", "after_restart"):
        assert pipeline.typical_error[state] == pytest.approx(float(ours[f"mae_{state}"]), abs=0.051)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_browser_gives_the_same_forecasts():
    rng = np.random.default_rng(3)
    cases = []
    for i in range(400):
        power = np.clip(np.cumsum(rng.normal(0, 150, 18)) + rng.uniform(0, 2000), -20, 2100)
        wind = np.clip(np.cumsum(rng.normal(0, 0.6, 18)) + rng.uniform(2, 16), 0, 30)
        cases.append(
            {
                "power": power.round(1).tolist(),
                "wind": wind.round(2).tolist(),
                "direction": round(float(rng.uniform(0, 360)), 1),
                "minutes_since_restart": None if i % 4 == 0 else int(rng.integers(0, 190)),
            }
        )
    done = subprocess.run(
        ["node", str(ROOT / "tests/browser_forecast.mjs")],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        check=True,
    )
    for case, got in zip(cases, json.loads(done.stdout), strict=True):
        want = pipeline.predict(**case)
        assert got["forecast_kw"] == pytest.approx(want["forecast_kw"], abs=0.051)
        assert got["fixed_history_kw"] == pytest.approx(want["fixed_history_kw"], abs=0.051)
        assert got["history_reset"] == want["history_reset"]


def test_the_service_answers_like_the_model():
    e = request(pipeline.examples[0])
    r = client.post("/predict", json=e)
    assert r.status_code == 200
    assert r.json() == pipeline.predict(**e)
    assert client.get("/health").json() == {"status": "ok"}
    assert "<title>" in client.get("/").text


def test_wrong_readings_are_refused_and_named():
    e = request(pipeline.examples[0])
    r = client.post("/predict", json=e | {"power": e["power"][:-1]})
    assert r.status_code == 422 and "power" in r.json()["details"][0]
    r = client.post("/predict", json=e | {"wind": [-3.0] + e["wind"][1:]})
    assert r.status_code == 422 and r.json()["details"][0].startswith("wind value 1")


def test_the_table_on_the_page_is_the_table_of_results():
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    shown = [
        [float(v) for v in re.findall(r"<td>([\d.]+)</td>", row)] for row in re.findall(r"<tr.*?</tr>", page, re.S)
    ]
    order = [
        "persistence",
        "ridge (fixed history)",
        "boosting (fixed history)",
        "proposed (selective)",
        "reset after restart",
        "operating-state aware",
    ]
    with open(ROOT / "results/test_results.csv", encoding="utf-8") as f:
        results = {r["model"]: r for r in csv.DictReader(f)}
    shown = [r for r in shown if r]
    assert len(shown) == len(order) == len(results)
    for row, name in zip(shown, order):
        want = [float(results[name][f"mae_{k}"]) for k in ("normal", "after_restart", "stopped")]
        assert row == pytest.approx(want, abs=0.051)
