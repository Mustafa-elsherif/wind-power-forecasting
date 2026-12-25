# After a wind turbine restarts, which part of the past still helps?

**Short-term wind power forecasting that keeps the wind it remembers and forgets the power it does not trust.**

[**Try the forecast**](https://mustafa-elsherif.github.io/wind-power-demo/) · [Report (PDF)](report.pdf) · [Slides (PDF)](slides.pdf) · [Report on this page](reports/report.md)

![Power and forecast around a turbine's restart](reports/figures/restart_forecast_example.png)

A forecast for the next half hour leans on the last hours. When a turbine stops, its power reads zero while the wind goes on blowing. Just after it starts again, the memory of power misleads and the memory of wind does not. We forecast the power of six turbines thirty minutes ahead and test four ways to treat the past after a restart: keep all of it, forget all of it, forget only the power, or forget only the wind.

## What came out

Six turbines of the Kelmarsh wind farm, 2019 and 2020, 631,584 readings and 642 stops. Mean error in kilowatts on the test months, for turbines of 2,050 kW:

| Model | All readings | First 3 hours after a restart |
|---|---:|---:|
| Nothing changes (persistence) | 145.5 | 124.3 |
| Ridge regression, all history | 144.6 | 129.9 |
| Boosted trees, all history | 144.7 | 124.4 |
| Boosted trees, forget everything | 146.1 | **121.7** |
| Boosted trees that know the turbine's state | **144.3** | 122.5 |
| Boosted trees, forget the power (our choice) | 145.7 | 121.9 |

Forgetting the power helps after a restart, by about 2%, and costs a little the rest of the time. Forgetting everything does as well after a restart, and telling the model that the turbine has restarted does best overall. At half an hour ahead every gain over "nothing changes" is small. The report says when the choice helps, when it hurts, and how sure that is.

All models, ridge regression and histogram boosting, are written from scratch in NumPy.

**Team:** Ahmed Alham Mahmoud, Mustafa Nabil, Mohamed Osama Emara, Omar Ahmed Wafik. Machine Learning course, supervised by Dr. Ashraf Adel Mohamed.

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
