# Selective Use of Pre-Interruption History for Short-Term Wind Power Forecasting

Machine Learning course project. We forecast the active power of each Kelmarsh wind turbine 30 minutes ahead from 10-minute SCADA data. After a turbine stops and restarts, the power history from before the stop can be misleading, while the wind history may still be useful. We test whether keeping only part of the history after a restart gives better forecasts than keeping everything or resetting everything.

Team: Ahmed Alham Mahmoud, Mustafa Nabil, Mohamed Osama Emara, Omar Ahmed Wafik.

## Data

Kelmarsh wind farm data, version 4 (six Senvion MM92 turbines, 2.05 MW each), CC BY 4.0: https://zenodo.org/records/16807551

We use all six turbines and the years 2019 and 2020. See `data/README.md` for the files to download.

## Project structure

```
report.pdf, slides.pdf     report and presentation
data/                      data/README.md (download link), data_dictionary.csv
notebooks/                 01 to 08, run in order
src/                       data loading, features, models (written from scratch), metrics
configs/                   split plan, chosen settings, chosen history
models/                    saved models
reports/                   result tables and figures
app/backend/main.py        FastAPI service
app/frontend/index.html    web page
```

## Run the notebooks

```
python -m venv .venv
.venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

Notebooks 05 to 07 train the boosting models and take about 30 minutes in total.

## Run the app

```
python app/frontend/make_model_json.py
uvicorn app.backend.main:app --port 8000
```

- Web page: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

`POST /predict` takes the last 18 values (3 hours) of power and wind speed, the current wind direction and the minutes since the last restart (or `null`), and returns the forecast in kW.

Online demo (same model, runs in the browser): https://mustafa-elsherif.github.io/wind-power-demo/
