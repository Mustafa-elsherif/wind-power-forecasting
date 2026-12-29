import numpy as np
import pandas as pd
import pytest

from windpower.features import HISTORY, SPLITS, cut_history, feature_names, make_table, make_X


@pytest.fixture(scope="module")
def table(readings):
    return make_table(*readings)


def test_inputs_do_not_change_when_the_future_does(readings, table):
    df, stops = readings
    now = pd.Timestamp("2020-03-10 12:00")
    changed = df.copy()
    later = changed["time"] > now
    changed.loc[later, ["power", "wind"]] = 999.0
    known = stops[stops["start"] <= now + pd.Timedelta("10min")]
    again = make_table(changed, known)
    inputs = [c for c in table.columns if c not in ("target", "split")]
    a = table[table["time"] <= now].reset_index(drop=True)[inputs]
    b = again[again["time"] <= now].reset_index(drop=True)[inputs]
    pd.testing.assert_frame_equal(a, b)


def test_every_target_is_inside_its_own_split(table):
    for name, start, end in SPLITS:
        time = table.loc[table["split"] == name, "time"]
        assert time.min() >= pd.Timestamp(start)
        assert time.max() + pd.Timedelta("30min") < pd.Timestamp(end)


def test_each_row_is_in_one_state(table):
    assert (table[["stopped", "after_restart", "normal"]].sum(axis=1) == 1).all()


def test_history_from_before_the_restart_is_replaced():
    h = np.arange(HISTORY, dtype=float)[None, :].repeat(3, axis=0)
    cut = cut_history(h, np.array([0, 2, HISTORY]), True)
    assert cut[0].tolist() == [0] * HISTORY
    assert cut[1].tolist() == [0] + [1] * (HISTORY - 1)
    assert cut[2].tolist() == h[2].tolist()
    assert (cut_history(h, np.array([0, 2, HISTORY]), False) == h).all()


def test_only_rows_after_a_restart_are_touched(table):
    normal = table[table["normal"] == 1]
    assert np.array_equal(make_X(normal), make_X(normal, True, True))


def test_names_match_the_columns(table):
    assert make_X(table[:5]).shape[1] == len(feature_names())
    assert make_X(table[:5], state=True).shape[1] == len(feature_names(state=True))
