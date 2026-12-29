# Wind turbine power, 30 minutes ahead

[**Try it**](https://mustafa-elsherif.github.io/wind-power-forecasting/) &nbsp;|&nbsp; [Report](docs/report.pdf) &nbsp;|&nbsp; [Slides](docs/slides.pdf) &nbsp;|&nbsp; [![ci](https://github.com/Mustafa-elsherif/wind-power-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-elsherif/wind-power-forecasting/actions/workflows/ci.yml)

A wind turbine stops, stands still, and starts again. Its last three hours now contain readings from before the stop. Should a forecasting model still trust them?

This project answers with 631,584 ten-minute readings from the six turbines of the Kelmarsh wind farm in England, and with models written from scratch in NumPy.

[![Three hours of power and wind readings that can be dragged, with the two forecasts](docs/preview.jpg)](https://mustafa-elsherif.github.io/wind-power-forecasting/)

## What came out

Mean error in kW on July to December 2020, which no model had seen (156,568 forecasts, turbines of 2,050 kW).

| Model | Normal running | First 3 hours after a restart | While stopped |
|---|---:|---:|---:|
| No change from now | 149.7 | 124.3 | **11.8** |
| Ridge, keeps everything | 146.5 | 129.9 | 84.2 |
| Boosted trees, keep everything | 145.9 | 124.4 | 111.5 |
| **Boosted trees, forget the old power** | 145.9 | 121.9 | 147.4 |
| Boosted trees, forget power and wind | 145.9 | **121.7** | 158.1 |
| Boosted trees, told when the turbine is stopped | 145.9 | 122.5 | 97.2 |

- **Old power misleads, but only a little.** Forgetting it cuts the error after a restart by 2%. It was closer after 42% of the 109 restarts and further off after 39%.
- **Old wind does not.** The wind keeps blowing while a turbine stands still. Forgetting it as well changes almost nothing.
- **Forgetting costs during a stop.** When a second stop follows soon, the model has lost the zeros that would have warned it. Telling the model that the turbine is stopped works almost as well after restarts and far better during stops.

## How it works

```mermaid
flowchart LR
  A[Turbine readings<br>every 10 minutes] --> C[Last 3 hours<br>per forecast]
  B[Event log] --> D[Stops of<br>10 minutes or more] --> C
  C --> E{Restarted in<br>the last 3 hours?}
  E -- no --> F[Boosted trees]
  E -- yes --> G[Power from before the stop<br>becomes the first power after it] --> F
  F --> H[Power in 30 minutes]
```

1. A reading counts only once its ten minutes are over, so nothing from the future enters. [A test](tests/test_features.py) changes the future and checks that no input moves.
2. Stops come from the event log, not from low power. 57,492 readings without power are simply calm weather.
3. Models train on 2019. Settings are chosen on January to June 2020, and what to forget on blocks inside 2019. The test period is scored once.

## Use it

```sh
pip install ".[api]"
uvicorn api.main:app        # the page at http://127.0.0.1:8000, the API at /docs
```

```python
from windpower.pipeline import ForecastPipeline

model = ForecastPipeline.load("web/model.json")
model.predict(power, wind, direction=216, minutes_since_restart=20)  # 18 readings each, oldest first
# {'forecast_kw': 650.1, 'fixed_history_kw': 595.6, 'typical_error_kw': 121.9, ...}
```

With Docker: `docker build -t windpower . && docker run -p 8000:8000 windpower`

## Repeat the study

Put the two archives named in [data/README.md](data/README.md) in `data/raw`, then:

```sh
python -m windpower.study --raw data/raw
```

It takes about 20 minutes on a laptop, without a GPU, and rewrites `configs/`, `results/` and `web/model.json`. The [notebooks](notebooks) show the same steps with the exploration around them.

## What is where

| Folder | |
|---|---|
| `windpower/` | Reading the archives, features, models, errors, the study and the saved pipeline |
| `web/` | The page. It runs the same trees in JavaScript, with no server |
| `api/` | The FastAPI service |
| `tests/` | 20 tests, among them: Python and the browser give the same forecast on 400 random cases |
| `notebooks/` | Ten notebooks, from raw data to why the model gave one forecast |
| `results/` | Every table behind the numbers above |
| `docs/` | Report, slides and figures |

## Limits

One wind farm and two years. 109 restarts is a small sample, so the 2% could be luck. No weather forecast is used. At 30 minutes, "no change from now" is hard to beat on average error; the models win on large errors (10.5% against 11.1% of capacity, root mean square). The model was not tested on other turbine types.

## Team

| | |
|---|---|
| Mustafa Nabil (lead) | Problem, related work, data loading |
| Ahmed Alham Mahmoud | Features, ridge and boosting from scratch, choice of history |
| Mohamed Osama Emara | Stops and event log, exploration, explanation of the model |
| Omar Ahmed Wafik | Final test, saved pipeline, first service and page |

Data: [Kelmarsh wind farm](https://zenodo.org/records/16807551), Cubico Sustainable Investments, CC BY 4.0. Typeface: Hanken Grotesk, [SIL Open Font License](web/fonts/OFL.txt).
