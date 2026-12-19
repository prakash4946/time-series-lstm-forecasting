# Time-Series Forecasting — LSTM cell + honest baselines

## Problem
Forecast one step ahead from a 28-step window and compare a recurrent
model against strong simple baselines under a proper backtest.

## Approach
- `src/lstm/data.py`: **synthetic** series (trend + period-7
  seasonality + AR(1) noise), sliding windows, standardisation fitted
  on train data only.
- `src/lstm/model.py`: LSTM cell (input/forget/output gates, cell
  state) implemented in NumPy. **Honest training note:** gate weights
  are fixed seeded random features (reservoir/echo-state style); only
  the linear readout is trained (ridge), on the final hidden state
  plus explicit lag features; windows are made relative to the last
  value so the trend does not saturate the gates.
  This is not BPTT-trained LSTM.
- Baselines: seasonal-naive (lag-7) and ridge autoregression.
- Evaluation: 3 expanding-window backtest folds, RMSE/MAE in original
  units. Whatever wins is reported as-is in `results.json`.

## How to run
```bash
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

## Actual results (from `python demo.py`, synthetic data)
```json
{
  "dataset": "SYNTHETIC series: trend + period-7 seasonality + AR(1) noise, n=900",
  "window": 28,
  "horizon": 1,
  "autocorrelation_lags_1_14": [
    0.8599,
    0.642,
    0.5373,
    0.5307,
    0.6212,
    0.8207,
    0.937,
    0.8109,
    0.6042,
    0.5084,
    0.5072,
    0.6002,
    0.8,
    0.9161
  ],
  "seasonal_profile_period7": [
    0.7675,
    3.0869,
    1.9818,
    1.1742,
    -0.0169,
    -3.2332,
    -3.4299
  ],
  "backtest_folds": 3,
  "model_note": "LSTM gates fixed random (reservoir); ridge readout trained. Not BPTT-trained.",
  "results": {
    "lstm_reservoir": {
      "rmse_mean": 1.0117,
      "mae_mean": 0.8015,
      "rmse_per_fold": [
        0.96,
        0.9935,
        1.0817
      ]
    },
    "seasonal_naive": {
      "rmse_mean": 1.3494,
      "mae_mean": 1.0758,
      "rmse_per_fold": [
        1.2411,
        1.2975,
        1.5097
      ]
    },
    "ridge_ar": {
      "rmse_mean": 0.7958,
      "mae_mean": 0.627,
      "rmse_per_fold": [
        0.7644,
        0.8076,
        0.8154
      ]
    }
  },
  "lstm_skill_vs_seasonal_naive": 0.2503,
  "lstm_skill_vs_ridge_ar": -0.2713,
  "lstm_residual_interval_90pct": {
    "level": 0.9,
    "lower_offset": -1.6779,
    "upper_offset": 1.7179,
    "residual_std": 1.015
  },
  "recursive_7step_example": {
    "forecast": [
      32.95,
      29.992,
      29.367,
      33.521,
      35.263,
      34.912,
      34.32
    ],
    "actual": [
      33.834,
      30.435,
      30.724,
      35.207,
      37.86,
      36.201,
      36.295
    ]
  }
}
```

## Limitations
- Reservoir readout ≠ trained LSTM; gate weights never learn.
- Synthetic, univariate, single horizon, no exogenous variables,
  no prediction intervals.

## Scale-up requirements
PyTorch LSTM/GRU (or temporal transformer) trained with BPTT,
multi-horizon probabilistic outputs, real data with calendar/exogenous
features, and rolling-origin evaluation.
