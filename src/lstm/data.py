"""Synthetic univariate series: trend + weekly seasonality + AR noise.
Labelled synthetic; structure is known so baselines are meaningful."""
import numpy as np

def make_series(n=900, seed=0, period=7):
    rng=np.random.default_rng(seed); t=np.arange(n)
    trend=0.015*t
    seasonal=3*np.sin(2*np.pi*t/period)+1.2*np.sin(2*np.pi*t/period*2+0.7)
    ar=np.zeros(n); eps=rng.normal(0,0.7,n)
    for i in range(1,n): ar[i]=0.65*ar[i-1]+eps[i]
    return 20+trend+seasonal+ar

def sliding_windows(series, window=28, horizon=1):
    """X (N,window) past values, y (N,) value `horizon` steps ahead."""
    X=[]; y=[]
    for i in range(len(series)-window-horizon+1):
        X.append(series[i:i+window]); y.append(series[i+window+horizon-1])
    return np.array(X),np.array(y)

class Standardiser:
    def fit(self,x): self.mu=float(np.mean(x)); self.sd=float(np.std(x)+1e-9); return self
    def transform(self,x): return (np.asarray(x,float)-self.mu)/self.sd
    def inverse(self,x): return np.asarray(x,float)*self.sd+self.mu

def difference(series, period=1):
    """Lag-`period` differencing — removes trend/seasonality for
    stationarity checks and as an alternative model input."""
    series=np.asarray(series,float)
    return series[period:]-series[:-period]

def autocorrelation(series, max_lag=14):
    """Sample autocorrelation at lags 1..max_lag (diagnostic for
    choosing window/period; period-7 seasonality should spike at 7)."""
    x=np.asarray(series,float); x=x-x.mean(); denom=np.sum(x*x)
    return [round(float(np.sum(x[lag:]*x[:-lag])/denom),4) for lag in range(1,max_lag+1)]

def seasonal_profile(series, period=7):
    """Mean detrended value per position in the period — the shape a
    seasonal model has to capture."""
    x=np.asarray(series,float)
    trend=np.convolve(x,np.ones(period)/period,mode="same")
    detrended=x-trend
    return [round(float(np.mean(detrended[i::period])),4) for i in range(period)]

def train_test_windows(series, window=28, split=0.7):
    """Chronological split of sliding windows (never shuffled — that
    would leak future into train for time series)."""
    X,y=sliding_windows(series,window=window)
    cut=int(len(X)*split)
    return X[:cut],y[:cut],X[cut:],y[cut:]
