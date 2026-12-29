"""The study from raw archives to saved model, on invented readings of one turbine."""

import numpy as np

from windpower.features import make_table
from windpower.metrics import report
from windpower.pipeline import ForecastPipeline
from windpower.study import choose_history, choose_settings, difference_interval, final_test, pick_examples


def test_the_study_runs_from_archives_to_a_saved_model(readings, tmp_path):
    tab = make_table(*readings)
    train, val, test = (tab[tab["split"] == s] for s in ("train", "validation", "test"))
    settings = choose_settings(train, val, alphas=(0.1, 1000), depths=(2,), n_trees=12)
    selection, scores = choose_history(train, settings["boosting"])
    assert len(scores) == 8 and (scores["rows"] > 0).all()

    fixed, selective, results, ablation = final_test(train, test, settings, selection)
    table = report(test, results)
    assert table.loc["boosting (fixed history)", "mae_all"] > 0
    assert set(ablation) >= {"keep all", "reset all"}

    base = results["boosting (fixed history)"]
    same = difference_interval(test, base, base)
    assert same["difference_kw"] == 0 and same["low"] == same["high"] == 0
    worse = difference_interval(test, base, base + 5000)
    assert 0 < worse["low"] <= worse["difference_kw"] <= worse["high"]

    examples = pick_examples(test, turbine=1)
    saved = ForecastPipeline(fixed, selective, True, False, {"normal": 1.0, "after_restart": 2.0}, examples)
    saved.save(tmp_path / "model.json")
    loaded = ForecastPipeline.load(tmp_path / "model.json")
    e = {k: v for k, v in examples[0].items() if k in ("power", "wind", "direction", "minutes_since_restart")}
    assert loaded.predict(**e) == saved.predict(**e)
    assert np.isfinite(loaded.predict(**e)["forecast_kw"])
