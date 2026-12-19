"""Backtest: expanding-window folds, LSTM-reservoir vs seasonal-naive
vs ridge-AR. Writes results.json. Metrics in original units."""
import json, sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from lstm.data import (make_series, sliding_windows, Standardiser,
                       autocorrelation, seasonal_profile)
from lstm.model import (LSTMForecaster, seasonal_naive_predict, ridge_fit,
                        ridge_predict, rmse, mae, recursive_forecast, residual_interval,
                        forecast_skill)

def main(window=28, period=7):
    series=make_series(900,seed=3)
    X,y=sliding_windows(series,window=window)
    folds=[(500,620),(620,740),(740,len(X))]  # (train_end, test_end)
    scores={k:{"rmse":[],"mae":[]} for k in ["lstm_reservoir","seasonal_naive","ridge_ar"]}
    lstm_residuals=[]
    for train_end,test_end in folds:
        scaler=Standardiser().fit(series[:train_end+window])
        Xtr,ytr=scaler.transform(X[:train_end]),scaler.transform(y[:train_end])
        Xte,yte=X[train_end:test_end],y[train_end:test_end]
        lstm=LSTMForecaster(hidden=24,lam=1.0).fit(X[:train_end],y[:train_end])
        pred_lstm=lstm.predict(Xte)
        w=ridge_fit(Xtr,ytr,lam=10.0)
        pred_ridge=scaler.inverse(ridge_predict(scaler.transform(Xte),w))
        pred_naive=seasonal_naive_predict(Xte,period)
        lstm_residuals.extend((yte-pred_lstm).tolist())
        for name,pred in [("lstm_reservoir",pred_lstm),("seasonal_naive",pred_naive),("ridge_ar",pred_ridge)]:
            scores[name]["rmse"].append(rmse(yte,pred)); scores[name]["mae"].append(mae(yte,pred))
    summary={k:{"rmse_mean":round(float(np.mean(v["rmse"])),4),
                "mae_mean":round(float(np.mean(v["mae"])),4),
                "rmse_per_fold":[round(x,4) for x in v["rmse"]]} for k,v in scores.items()}
    results={"dataset":"SYNTHETIC series: trend + period-7 seasonality + AR(1) noise, n=900",
      "window":window,"horizon":1,"autocorrelation_lags_1_14":autocorrelation(series),
      "seasonal_profile_period7":seasonal_profile(series),"backtest_folds":len(folds),
      "model_note":"LSTM gates fixed random (reservoir); ridge readout trained. Not BPTT-trained.",
      "results":summary,
      "lstm_skill_vs_seasonal_naive":forecast_skill(summary["lstm_reservoir"]["rmse_mean"],summary["seasonal_naive"]["rmse_mean"]),
      "lstm_skill_vs_ridge_ar":forecast_skill(summary["lstm_reservoir"]["rmse_mean"],summary["ridge_ar"]["rmse_mean"]),
      "lstm_residual_interval_90pct":residual_interval(np.array(lstm_residuals)),
      "recursive_7step_example":{"forecast":[round(float(v),3) for v in recursive_forecast(
          LSTMForecaster(hidden=24).fit(X,y), series[-window-7:-7], steps=7)],
          "actual":[round(float(v),3) for v in series[-7:]]}}
    pathlib.Path("results.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2)); return results
if __name__=="__main__": main()
