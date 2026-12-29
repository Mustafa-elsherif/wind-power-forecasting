# Method

## Readings and stops

Each reading is a ten-minute mean, stamped with the **start** of its interval, so it is known ten minutes later. Forecasts are made from readings that were complete at that moment.

A stop is an event marked `Stop` in the turbine's log that lasts ten minutes or more. Overlapping stops are merged. That leaves 642 stops in two years, with a median length of 15.6 minutes.

The log is a better guide than the power itself. Inside a stop the power is always 20 kW or less, but 57,492 readings with no power are outside any stop: the wind was simply too weak. Another 1,961 readings are missing outside stops. They are left out and never counted as a stop.

## Inputs

Sixteen numbers per forecast: power for each of the last six readings and its three-hour mean, wind the same way, and the sine and cosine of the wind direction. No future wind is used.

After a restart, readings from before it can be replaced with the first reading after it. Power and wind can be replaced separately, which gives four choices.

## Periods

| | From | To | Forecasts | In the first 3 hours after a restart |
|---|---|---|---:|---:|
| Training | Jan 2019 | Dec 2019 | 313,591 | 4,691 |
| Validation | Jan 2020 | Jun 2020 | 153,819 | 2,699 |
| Test | Jul 2020 | Dec 2020 | 156,568 | 1,446 |

A forecast belongs to a period only if the moment it predicts does too.

## Choices, and where each was made

- **Penalty of the ridge regression and depth of the trees:** on the validation period. Penalties of 0.1, 10 and 1,000 were level, and depths of 3 and 4 were level, so the simpler of each was kept: 0.1 and 3.
- **What to forget:** inside 2019, by training on the months before a block and scoring the block.

| Mean error after a restart, kW | Jul to Sep 2019 | Oct to Dec 2019 | Mean |
|---|---:|---:|---:|
| Forget the power | 60.0 | 115.2 | **87.6** |
| Forget both | 59.1 | 116.7 | 87.9 |
| Keep everything | 59.6 | 122.1 | 90.8 |
| Forget the wind | 59.4 | 122.8 | 91.1 |

The first block shows no difference; the choice rests on the second.

## Models

Gradient boosting: 200 trees of depth 3, learning rate 0.1, inputs cut into 32 bins, at least 50 readings in a leaf. The ridge regression and "no change from now" are the baselines.

## Errors in full

Test period. MAE in kW, then root mean square error as a percentage of 2,050 kW.

| Model | All | Normal running | After a restart | While stopped |
|---|---:|---:|---:|---:|
| No change from now | 145.5 / 11.1 | 149.7 / 11.2 | 124.3 / 11.2 | 11.8 / 5.0 |
| Ridge, keeps everything | 144.6 / 10.5 | 146.5 / 10.6 | 129.9 / 10.6 | 84.2 / 6.3 |
| Boosted trees, keep everything | 144.7 / 10.5 | 145.9 / 10.5 | 124.4 / 10.1 | 111.5 / 11.0 |
| Boosted trees, forget the old power | 145.7 / 10.7 | 145.9 / 10.5 | 121.9 / 10.2 | 147.4 / 15.6 |
| Boosted trees, forget power and wind | 146.1 / 10.7 | 145.9 / 10.5 | 121.7 / 10.1 | 158.1 / 16.1 |
| Boosted trees, told when stopped | 144.3 / 10.5 | 145.9 / 10.5 | 122.5 / 9.8 | 97.2 / 9.8 |

The tables behind this page are in [`results/`](../results).
