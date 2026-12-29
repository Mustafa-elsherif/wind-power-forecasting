"""The forecast as an HTTP service, with the web page at /.

uvicorn api.main:app
"""

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from windpower.features import HISTORY
from windpower.pipeline import ForecastPipeline

WEB = Path(__file__).resolve().parents[1] / "web"
pipeline = ForecastPipeline.load(WEB / "model.json")
app = FastAPI(title="Wind turbine power, 30 minutes ahead")

Power = Annotated[float, Field(ge=-50, le=2200)]
Wind = Annotated[float, Field(ge=0, le=40)]


class Readings(BaseModel):
    power: list[Power] = Field(
        min_length=HISTORY, max_length=HISTORY, description="the last 18 ten-minute means of power in kW, oldest first"
    )
    wind: list[Wind] = Field(
        min_length=HISTORY, max_length=HISTORY, description="the last 18 ten-minute means of wind in m/s, oldest first"
    )
    direction: float = Field(ge=0, le=360, description="wind direction now, in degrees")
    minutes_since_restart: float | None = Field(
        default=None, ge=0, description="leave out if there was no restart in the last 3 hours"
    )


@app.exception_handler(RequestValidationError)
async def explain(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        where = [str(x) for x in e["loc"][1:]]
        if len(where) == 2 and where[1].isdigit():
            where = [where[0], f"value {int(where[1]) + 1}"]
        details.append(" ".join(where) + ": " + e["msg"])
    return JSONResponse(status_code=422, content={"error": "Invalid input", "details": details})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(r: Readings):
    return pipeline.predict(r.power, r.wind, r.direction, r.minutes_since_restart)


app.mount("/", StaticFiles(directory=WEB, html=True))
