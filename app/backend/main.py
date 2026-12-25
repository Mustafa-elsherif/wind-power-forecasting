import sys
import pickle
from pathlib import Path
from typing import Annotated, List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.features import HISTORY

# the saved pipeline (preprocessing + models) is loaded once, when the server starts
with open(ROOT / "models" / "pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

app = FastAPI(title="Kelmarsh 30-minute wind power forecast")

Power = Annotated[float, Field(ge=-50, le=2200)]
Wind = Annotated[float, Field(ge=0, le=40)]


class PredictRequest(BaseModel):
    power: List[Power] = Field(min_length=HISTORY, max_length=HISTORY, description="last 18 values of power in kW, oldest first")
    wind: List[Wind] = Field(min_length=HISTORY, max_length=HISTORY, description="last 18 values of wind speed in m/s, oldest first")
    direction: float = Field(ge=0, le=360, description="current wind direction in degrees")
    minutes_since_restart: Optional[float] = Field(default=None, ge=0, description="leave empty if there was no restart in the last 3 hours")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        where = [str(x) for x in e["loc"][1:]]
        if len(where) == 2 and where[1].isdigit():
            where = [where[0], f"value {int(where[1]) + 1}"]
        details.append(" ".join(where) + ": " + e["msg"])
    return JSONResponse(status_code=422, content={"error": "Invalid input", "details": details})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": pipeline is not None}


@app.post("/predict")
def predict(req: PredictRequest):
    return pipeline.predict(req.power, req.wind, req.direction, req.minutes_since_restart)


@app.get("/")
def home():
    return FileResponse(ROOT / "app" / "frontend" / "index.html")


@app.get("/model.json")
def model_file():
    return FileResponse(ROOT / "app" / "frontend" / "model.json")
