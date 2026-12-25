import math
import pandas as pd
from src.features import make_X, HISTORY


class ForecastPipeline:
    """Preprocessing and trained models in one object: raw readings in, forecast out."""

    def __init__(self, selective, fixed, reset_power, reset_wind, typical_error):
        self.selective = selective
        self.fixed = fixed
        self.reset_power = reset_power
        self.reset_wind = reset_wind
        self.typical_error = typical_error

    def prepare(self, power, wind, direction, minutes_since_restart=None):
        row = {}
        for k in range(HISTORY):
            row[f"p{k}"] = power[-1 - k]
            row[f"w{k}"] = wind[-1 - k]
        row["dir_sin"] = math.sin(math.radians(direction))
        row["dir_cos"] = math.cos(math.radians(direction))
        row["n_clean"] = HISTORY
        if minutes_since_restart is not None:
            row["n_clean"] = min(int(minutes_since_restart // 10), HISTORY)
        return pd.DataFrame([row])

    def predict(self, power, wind, direction, minutes_since_restart=None):
        tab = self.prepare(power, wind, direction, minutes_since_restart)
        recent_restart = bool(tab["n_clean"][0] < HISTORY)
        X = make_X(tab, self.reset_power, self.reset_wind)
        return {
            "forecast_kw": round(float(self.selective.predict(X)[0]), 1),
            "fixed_history_kw": round(float(self.fixed.predict(make_X(tab))[0]), 1),
            "typical_error_kw": self.typical_error["after_restart" if recent_restart else "normal"],
            "history_reset": recent_restart,
            "reset_power": self.reset_power and recent_restart,
            "reset_wind": self.reset_wind and recent_restart,
        }
