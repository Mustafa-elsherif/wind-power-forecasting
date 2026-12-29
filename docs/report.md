---
title: "Selective Use of Pre-Interruption History for Short-Term Wind Power Forecasting"
---

**CET351 Machine Learning, group project.** Team: Mustafa Nabil (leader), Ahmed Alham Mahmoud, Mohamed Osama Emara, Omar Ahmed Wafik. Course coordinator: Dr. Mohanad Ayman. Teaching assistant: Eng. Ashraf Adel Mohamed.

## 1. Problem Definition

Wind farm operators need to know how much power each turbine will produce in the next minutes, for example to plan the grid and to sell energy. A common short-term forecast uses the recent power and wind measured by the turbine (its *history*).

Turbines often stop for a while (maintenance, cable unwinding, faults, grid loss) and then start again. During a stop the power is zero, but the wind is still measured. So right after a restart the recent **power** history says "zero" and can mislead the model, while the **wind** history may still be useful.

**Task.** For each of the six Kelmarsh turbines, forecast the actual active power (kW) of the 10-minute interval that ends 30 minutes after the forecast time, using only data known at that time.

**Question.** After an observed restart, is it better to keep all history, reset all history, or keep only part of it (for example reset power but keep wind)?

**Who uses it.** Wind farm operators and energy traders who need short-term forecasts for each turbine.

**Success.** Overall MAE (kW) and capacity-normalised RMSE (nRMSE, % of 2050 kW), the same errors during normal operation and in the first 3 hours after a restart, and how often the selective history is better or worse than the fixed history.

## 2. Related Work and Comparison

| Work | Method | Data and task | Reported result |
|---|---|---|---|
| Meisenbacher et al., 2025 [1] | Deep learning that uses past power, against power-curve models that use only weather | Two 1.5 MW turbines in Germany with many shutdowns, day-ahead | Power-curve model AutoWP: nMAE 0.69 and 0.61. Best model with past power: 0.73 and 0.66 |
| UniWind, 2026 [2] | Model that knows the operating state (shutdown, curtailment, regular) | **Kelmarsh**, whole farm (12.3 MW), day-ahead, weather forecasts | MAE 1.33 MW (10.8% of capacity), RMSE 1.79 MW (14.6%). LightGBM: MAE 1.47 MW |
| Fourier Geometric, 2026 [3] | Graph model with SCADA and weather data | **Kelmarsh**, per turbine, 1 to 3 hours ahead, test year 2020 | MAE about 175.6 kW (8.6% of capacity) |
| Heteroscedastic GP, 2025 [4] | Probabilistic power curve; the event log is used to remove stops and warnings | **Kelmarsh**, one turbine, 2016-2021 | NLPD 6.94, against 7.20 for a standard GP |
| Weibull SDE, 2026 [5] | Wind simulation and an XGBoost power curve, after removing rows with zero power in good wind | **Kelmarsh**, turbine 1, one month ahead | CRPS 1.57 m/s for wind; monthly energy 7% too low |
| MSKC, 2026 [6] | Predicts the class of a power ramp 30 minutes ahead | **Kelmarsh** and Penmanshiel, 2024 | Macro-F1 0.273. Near-zero power in high wind was downtime, not curtailment, in 96% of cases |
| **Ours, proposed** | Gradient boosting that resets the power history after a restart | **Kelmarsh**, per turbine, 30 minutes ahead, test Jul-Dec 2020 | MAE 145.7 kW (7.1% of capacity), nRMSE 10.7% |
| **Ours, persistence** | Last power value | Same test rows | MAE 145.5 kW (7.1%), nRMSE 11.1% |

The percentages of capacity for [2] and [3] are our calculation from their numbers. **Our lower error does not mean a better model:** we forecast only 30 minutes ahead, and the error grows with the horizon. The fair comparison is with our own baselines on the same test rows (Section 7). The two learners we wrote are standard methods: gradient boosting [7] and ridge regression [8].

## 3. Research Gap

Earlier work either **removes** stop periods from the training data [4, 5], treats past power as unreliable and drops it [1], or **adds the operating state** as an input [2]. All of them treat the history as one block. We did not find work that, after an observed restart, treats the **power history and the wind history separately** and checks which part is still useful. This is the question Eng. Ashraf asked us to study.

## 4. Contribution

1. **Event-based restart detection on Kelmarsh:** we checked that the event log marks stops reliably, kept missing telemetry separate from stops, and counted 642 stops (10 minutes or longer) over six turbines and two years.
2. **Selective history:** after a restart we try four choices (keep all, reset power, reset wind, reset all). The choice is made on held-out blocks of the training year, using the error after restarts.
3. **A fair comparison** with persistence, ridge, gradient boosting, a reset-all model and an operating-state-aware model, plus ablations and the share of cases where the selective history helps or hurts.

**What we reused:** the Kelmarsh dataset [9] and the general ridge and gradient boosting methods [7, 8]. Both are written from scratch in NumPy (`src/models.py`); no ready-made model library is used.

## 5. Data and Preprocessing

**Dataset.** Kelmarsh wind farm, version 4 [9], licence CC BY 4.0: https://zenodo.org/records/16807551. Six Senvion MM92 turbines (2.05 MW). We use **2019 and 2020** and **all six turbines**: the four signals we need are available for all of them in these years. That gives 631,584 rows (10-minute means) and 16,237 events.

**Data dictionary** (`data/data_dictionary.csv`): time (start of the 10-minute interval, UTC), wind (m/s), direction (deg), power (kW), turbine (1-6).

**Target distribution.** This is regression, so there are no classes. Power has mean 642 kW, median 412 kW and standard deviation 638 kW. It is 0 kW or less in 10.2% of rows and 2,000 kW or more in 5.4%. Wind, direction and power are missing in 0.51% of rows.

**Timestamp check.** Around long stops, the row labelled with the stop start minute already has lower power (191 kW vs 499 kW before) and the next row is zero. So the timestamp marks the **start** of the interval, and a row is known 10 minutes after its timestamp.

**Interruptions.** An interruption is an event with status `Stop` that lasts at least 10 minutes; overlapping stops are merged. Result: **642 stops** (105, 96, 101, 126, 103, 111 per turbine), median 15.6 minutes, 452 shorter than 30 minutes and 22 longer than 12 hours. Most common causes: cable autounwind (211), hydraulic oil flushing (103), manual stop on site (98).

**Is the event log reliable?** All rows fully inside a stop have power of 20 kW or less (mean -2.2 kW). So we use the log to find stops and restarts.

**Low power and missing data are not stops.** 57,492 rows with power 0 kW or less are outside any stop (low wind), so low power alone does not mean a stop or a curtailment. 1,961 rows with missing values are outside stops (communication gaps). We never mark a stop from low power or missing data, and rows with missing values are removed from fitting and scoring. We forecast the *actual* power and never treat curtailed output as the available power.

**Preprocessing.** No scaling before the split: the ridge scaler and the boosting bin edges are fitted on the training data only. Wind direction becomes sine and cosine.

## 6. Method and Model Design

![Steps of the project](figures/pipeline.png){width=80%}

**Features at the forecast origin** (16): power in the last 6 rows (1 hour), mean power over the last 3 hours, wind in the last 6 rows, mean wind over 3 hours, sin and cos of the current wind direction. No future wind is used.

**Status known at the origin.** *Stopped now* (a stop has started and has not ended) and *time since the last restart* (number of complete rows after the stop end). The stop end is used only after it has happened.

**Selective history.** If a restart happened less than 3 hours ago, "reset" replaces the values from before the restart with the first value after it. Power and wind can be reset separately, which gives four choices.

**Models compared.** (1) Persistence: the forecast is the last power value. (2) Ridge and (3) gradient boosting with a fixed 3-hour history. (4) Reset model: reset all history after a restart. (5) Operating-state-aware model: fixed history plus the two status features. (6) Proposed: gradient boosting with the history choice selected on training blocks. Gradient boosting: 200 trees, depth 3, learning rate 0.1, 32 bins, at least 50 rows per leaf.

**Chronological split** (same dates for all turbines, `configs/split_plan.csv`): train 2019 (313,591 rows, 308 restarts), validation Jan-Jun 2020 (153,819 rows, 208 restarts), test Jul-Dec 2020 (156,568 rows, 122 restarts). A row is kept only if its target is in the same period, so no training target reaches into later periods.

**Tuning and selection.** Ridge alpha and tree depth are chosen by nRMSE on the validation period. Alpha 0.1, 10, 1000 and 100000 gave 11.34, 11.34, 11.35 and 12.21; depth 3 and 4 both gave 11.36. We took alpha 0.1 and depth 3. The history choice is made **inside 2019**: train on the months before a block, score the rows after restarts in the block (Jul-Sep and Oct-Dec 2019). Mean MAE after restart: reset power 87.6, reset all 87.9, keep all 90.8, reset wind 91.1 kW. So the selected history is **reset power, keep wind**.

**Saved pipeline.** `models/pipeline.pkl` holds the preprocessing and the trained models in one object (`src/pipeline.py`). It takes raw readings and returns the forecast.

## 7. Results and Discussion

Test period, Jul-Dec 2020 (156,568 rows; 1,446 rows after 109 restarts; 4,492 rows while stopped):

| Model | MAE all | nRMSE all | MAE normal | MAE after restart | nRMSE after restart |
|---|---|---|---|---|---|
| Persistence | 145.5 | 11.10 | 149.7 | 124.3 | 11.24 |
| Ridge, fixed history | 144.6 | **10.45** | 146.5 | 129.9 | 10.57 |
| Boosting, fixed history | 144.7 | 10.53 | **145.9** | 124.4 | 10.05 |
| Reset after restart | 146.1 | 10.72 | 145.9 | **121.7** | 10.12 |
| Operating-state aware | **144.3** | 10.50 | 145.9 | 122.5 | **9.79** |
| Proposed (reset power, keep wind) | 145.7 | 10.70 | 145.9 | 121.9 | 10.19 |

**Ablation** (MAE after restart): keep all 124.4, reset wind only 123.8, reset power only 121.9, reset all 121.7, proposed + state features 125.1.

**How often does it help?** Over the 1,446 rows after a restart, the selective history is better than the fixed history in 45.8% of rows and worse in 41.6% (12.7% within 1 kW). Per restart: better for 42.2% and worse for 38.5% of the 109 restarts. By time after restart, the MAE goes from 139.6 to 135.6 kW (0-1 h), 111.1 to 107.6 (1-2 h) and 120.0 to 120.2 (2-3 h).

**Discussion.**

- Resetting the **power** history is what helps after a restart: MAE after restart drops from 124.4 to about 121.8 kW. Resetting only the wind does almost nothing. This supports the idea that old power is misleading but old wind is still fine.
- The gain is **small** (about 2%) and the selective history is worse for many restarts, so we cannot call it a clear improvement.
- The operating-state-aware model has the best nRMSE after restart (9.79) and the best overall MAE. A simple state feature is a strong baseline.
- The proposed model is worse **while the turbine is still stopped** (MAE 147.4 vs 111.5 kW). When a second stop starts soon after a restart, the reset history gives the model a wrong picture. This is why its overall nRMSE is higher than the fixed history.
- During normal operation all models are almost the same (145.9 kW), as expected: the history choice only changes rows near a restart.
- Persistence has a low MAE but a higher nRMSE: it is good when power does not change but makes big errors when it does.

![Error after a restart](figures/error_after_restart.png){width=42%}

**How the model decides** (notebook 10). The forecast starts at the training mean, 589 kW, and each of the 200 trees adds a small correction. The validation MAE falls from 600.2 kW with no trees to 283.5 after 10 and 151.5 after 200. The model depends mostly on recent power: if we shuffle the current power in the validation period, the MAE grows by 298.4 kW; for power 10 to 50 minutes ago the growth is 116.9, and for each wind input it is 35.0 or less. This is why resetting wind changes so little.

The table explains one forecast, 20 minutes after a restart (kW). We follow the path in each tree and give each change to the input that was asked about.

| Part | All history | Proposed |
|---|---|---|
| Start (training mean) | 589 | 589 |
| Power now (668 kW) | +100 | +101 |
| Power 10 to 50 minutes ago | -104 | -63 |
| Mean power, 3 hours | -9 | -4 |
| Wind speed inputs | +1 | +4 |
| Wind direction | +19 | +23 |
| **Forecast** | **596** | **650** |

The reset weakens the pull of the old low power. This explains the decision, not the accuracy: the actual power was 528 kW, so here the fixed-history model was closer.

## 8. Validation

- Chronological split, same dates for all turbines; the test period was used **once** (notebook 07).
- Scalers, bins, settings and the history choice were fitted on training or validation data only.
- Overfitting check (proposed model): train MAE 145.1 kW, test MAE 145.7 kW, so no overfitting.
- Results are given for all rows, normal operation, after restart and while stopped, and as better/worse shares per row and per restart.
- Reproducibility: notebooks 02 to 09 were run again in order on a second computer and gave exactly the same result tables. The boosting has no randomness, and the EDA sample uses `random_state=42`.

## 9. Experimental Setup

| Item | Value |
|---|---|
| Machine | AMD Ryzen 7 7435HS, 16 GB RAM, Windows. Training uses the CPU only |
| Python | 3.12.10 |
| Libraries | NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1, Matplotlib 3.11.2, FastAPI 0.168.1, Pydantic 2.14.4, Uvicorn 0.57.0 |
| Training time | About 80 seconds for one boosting model on 2019. Tuning (05) 3 minutes, history selection (06) 7 minutes, final models and ablations (07) 9.5 minutes |

## 10. Web Application

![App architecture](figures/app_architecture.png){width=85%}

- **Backend (FastAPI).** The saved pipeline is loaded once, when the server starts, so the app uses the same preprocessing as in training. `POST /predict` takes the last 18 values of power and wind, the wind direction and the minutes since the last restart. A Pydantic schema checks the input, and wrong input returns code 422 with a clear message. `GET /health` shows that the model is loaded and `/docs` is the API page.
- **Frontend (HTML and JavaScript).** Labelled inputs, three real examples from the test period, one invalid example and a Predict button. The result shows the forecast in kW, the average test error of the model and which history was used.

<div class="shots">
<img src="figures/app_prediction.png"><img src="figures/app_invalid.png">
</div>

*Left: forecast 20 minutes after a restart. Right: invalid input (17 power values and a negative wind speed).*

## 11. Limitations and Future Work

**Limitations.** One wind farm and two years only; 109 test restarts is a small number, so the small gain may be noise. Only one fixed reset rule (replace with the first value after restart) and one 3-hour window. No weather forecast is used. The model is worse when a new stop starts soon after a restart, and the app does not ask whether the turbine is stopped now. We do not reconstruct the power that curtailment removed.

**Future work.** Apply the reset only when the turbine is running (combine it with the stop flag). Choose the history per time-since-restart (for example reset for the first hour only). Use more years, add a confidence interval and test on other wind farms.

## 12. Team Contributions

| Member | Responsible for | Files |
|---|---|---|
| Mustafa Nabil (leader) | Problem, related work and comparison, data loading, timestamp check | Notebooks 01 and 08, `src/data.py` |
| Mohamed Osama Emara | Interruptions, event log checks, data analysis, explanation of the model decisions | Notebooks 02, 03 and 10 |
| Ahmed Alham Mahmoud | Split, features, ridge and boosting from scratch, history selection | Notebooks 04, 05 and 06, `src/features.py`, `src/models.py` |
| Omar Ahmed Wafik | Final test, saved pipeline, FastAPI backend, web page and demo | Notebooks 07 and 09, `src/metrics.py`, `src/pipeline.py`, `app/` |

## Use of AI tools

We used an AI assistant in most parts of this project: writing the code in `src/`, the notebooks and `app/`, searching for related work, and drafting this report and the slides. Every result in this report comes from the notebooks, run on the real Kelmarsh data. Each member studied the part listed above and can explain its code.

## References

[1] S. Meisenbacher et al., "On autoregressive deep learning models for day-ahead wind power forecasts with irregular shutdowns due to redispatching," *at - Automatisierungstechnik*, 73(10), 752-766, 2025. doi:10.1515/auto-2024-0171

[2] R. Xu et al., "UniWind: Toward Unified Day-Ahead Wind Power Forecasting via Physics-Informed State Routing," arXiv:2607.01670, 2026.

[3] S. Piao et al., "Fourier Geometric Wind Power Forecasting with Numerical Weather Prediction," arXiv:2607.17095, 2026.

[4] D. Ladopoulou, D. M. Hong and P. Dellaportas, "Probabilistic Wind Power Modelling via Heteroscedastic Non-Stationary Gaussian Processes," arXiv:2505.09026, 2025.

[5] L. Di Persio and M. Ghadiri, "Weibull-Stationary Stochastic Differential Equations for Conditional Long-Horizon Wind Power Forecasting," arXiv:2606.12097, 2026.

[6] P. Sengupta, A. S. Varde and E. J. Njor, "Minimum-Sufficient Knowledge and Computation for Wind Energy Predictive Analysis," arXiv:2611.08558, 2026.

[7] J. H. Friedman, "Greedy function approximation: a gradient boosting machine," *Annals of Statistics*, 29(5), 1189-1232, 2001.

[8] A. E. Hoerl and R. W. Kennard, "Ridge regression: biased estimation for nonorthogonal problems," *Technometrics*, 12(1), 55-67, 1970.

[9] Cubico Sustainable Investments, "Kelmarsh wind farm data," version 4, Zenodo, 2025. https://zenodo.org/records/16807551 (CC BY 4.0).
