import sys
import json
import math
import pickle
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.features import make_X, HISTORY

selection = json.load(open(ROOT / "configs" / "selection.json"))
selective_model = pickle.load(open(ROOT / "models" / "selective_boosting.pkl", "rb"))
fixed_model = pickle.load(open(ROOT / "models" / "fixed_boosting.pkl", "rb"))

app = FastAPI(title="Kelmarsh 30-minute wind power forecast")


class PredictRequest(BaseModel):
    power: List[float] = Field(min_length=HISTORY, max_length=HISTORY, description="last 18 values of power in kW, oldest first")
    wind: List[float] = Field(min_length=HISTORY, max_length=HISTORY, description="last 18 values of wind speed in m/s, oldest first")
    direction: float = Field(ge=0, le=360, description="current wind direction in degrees")
    minutes_since_restart: Optional[float] = Field(default=None, ge=0, description="leave empty if there was no restart in the last 3 hours")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    details = [" -> ".join(str(x) for x in e["loc"][1:]) + ": " + e["msg"] for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "Invalid input", "details": details})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(req: PredictRequest):
    for v in req.power:
        if not -50 <= v <= 2200:
            return JSONResponse(status_code=422, content={"error": "Invalid input", "details": ["power values must be between -50 and 2200 kW"]})
    for v in req.wind:
        if not 0 <= v <= 40:
            return JSONResponse(status_code=422, content={"error": "Invalid input", "details": ["wind values must be between 0 and 40 m/s"]})
    row = {}
    for k in range(HISTORY):
        row[f"p{k}"] = req.power[-1 - k]
        row[f"w{k}"] = req.wind[-1 - k]
    rad = math.radians(req.direction)
    row["dir_sin"] = math.sin(rad)
    row["dir_cos"] = math.cos(rad)
    if req.minutes_since_restart is None:
        row["n_clean"] = HISTORY
    else:
        row["n_clean"] = min(int(req.minutes_since_restart // 10), HISTORY)
    tab = pd.DataFrame([row])
    X_sel = make_X(tab, selection["reset_power"], selection["reset_wind"])
    X_fix = make_X(tab)
    forecast = float(selective_model.predict(X_sel)[0])
    fixed = float(fixed_model.predict(X_fix)[0])
    return {
        "forecast_kw": round(forecast, 1),
        "fixed_history_kw": round(fixed, 1),
        "history_reset": row["n_clean"] < HISTORY,
        "reset_power": selection["reset_power"] and row["n_clean"] < HISTORY,
        "reset_wind": selection["reset_wind"] and row["n_clean"] < HISTORY,
    }


@app.get("/")
def home():
    return FileResponse(ROOT / "app" / "frontend" / "index.html")


@app.get("/model.json")
def model_file():
    return FileResponse(ROOT / "app" / "frontend" / "model.json")
