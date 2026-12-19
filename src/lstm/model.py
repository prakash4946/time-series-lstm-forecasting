"""LSTM cell forecaster in numpy.

Honest training description: the LSTM gates use fixed seeded random
weights (a reservoir / echo-state style recurrent feature extractor);
only the linear readout on the final hidden state is trained, by
ridge regression. Full BPTT training of gate weights would need
autograd or hand-derived gradients and is listed as scale-up.
Baselines: seasonal-naive and ridge autoregression.
"""
import numpy as np

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

class LSTMCell:
    def __init__(self, input_dim=1, hidden=16, seed=0):
        rng=np.random.default_rng(seed); self.hidden=hidden
        scale=np.sqrt(1/(input_dim+hidden))
        # gate order: input, forget, output, candidate
        self.W=rng.normal(0,scale,(4*hidden,input_dim))
        self.U=rng.normal(0,scale,(4*hidden,hidden))
        self.b=np.zeros(4*hidden); self.b[hidden:2*hidden]=1.0  # forget bias
    def step(self,x,h,c):
        z=self.W@np.atleast_1d(x)+self.U@h+self.b; H=self.hidden
        i=sigmoid(z[:H]); f=sigmoid(z[H:2*H]); o=sigmoid(z[2*H:3*H]); g=np.tanh(z[3*H:])
        c=f*c+i*g; h=o*np.tanh(c)
        return h,c
    def encode(self,seq):
        """seq (T,) -> final hidden state (hidden,)."""
        h=np.zeros(self.hidden); c=np.zeros(self.hidden)
        for x in seq: h,c=self.step(np.array([x]),h,c)
        return h
    def encode_batch(self,X):
        """Vectorised over batch: X (N,T) -> final hidden (N,hidden)."""
        X=np.asarray(X,float); H=self.hidden
        h=np.zeros((len(X),H)); c=np.zeros((len(X),H))
        for t in range(X.shape[1]):
            z=X[:,t:t+1]@self.W.T+h@self.U.T+self.b
            i=sigmoid(z[:,:H]); f=sigmoid(z[:,H:2*H]); o=sigmoid(z[:,2*H:3*H])
            g=np.tanh(z[:,3*H:]); c=f*c+i*g; h=o*np.tanh(c)
        return h

def ridge_fit(X,y,lam=1.0):
    Xb=np.hstack([X,np.ones((len(X),1))])
    A=Xb.T@Xb+lam*np.eye(Xb.shape[1]); A[-1,-1]-=lam  # don't penalise bias
    return np.linalg.solve(A,Xb.T@y)
def ridge_predict(X,w):
    return np.hstack([X,np.ones((len(X),1))])@w

class LSTMForecaster:
    """Forecasts the change from the last observed value.

    Inputs are made relative to each window's last value (removing the
    trend level that would saturate the gates) and scaled by the
    training target-change std. The ridge readout sees the final LSTM
    hidden state plus explicit lag features (last change, lag-7 and
    lag-14 relative values) — a skip connection, stated openly.
    """
    def __init__(self, hidden=24, lam=1.0, seed=0):
        self.cell=LSTMCell(hidden=hidden,seed=seed); self.lam=lam
    def _features(self,X):
        rel=(X-X[:,-1:])/self.scale
        H=self.cell.encode_batch(rel)
        lags=np.hstack([rel[:,-1:],rel[:,-2:-1],rel[:,-7:-6],rel[:,-14:-13],
                        rel.mean(axis=1,keepdims=True)])
        return np.hstack([H,lags])
    def fit(self,X,y):
        self.scale=float(np.std(y-X[:,-1])+1e-9)
        target=(y-X[:,-1])/self.scale
        self.w=ridge_fit(self._features(X),target,self.lam); return self
    def predict(self,X):
        return X[:,-1]+ridge_predict(self._features(X),self.w)*self.scale

def seasonal_naive_predict(X, period=7):
    """Forecast = value one period before the target (last period point)."""
    return X[:,-period].copy()
def rmse(a,b): return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
def mae(a,b): return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))

def recursive_forecast(forecaster, window, steps=7):
    """Multi-step forecast by feeding each prediction back as input.
    Errors compound — compare against the 1-step backtest RMSE."""
    hist=list(np.asarray(window,float)); out=[]
    for _ in range(steps):
        nxt=float(forecaster.predict(np.array([hist[-len(window):]]))[0])
        out.append(nxt); hist.append(nxt)
    return np.array(out)

def residual_interval(residuals, level=0.9):
    """Empirical symmetric interval half-width from backtest residuals
    (no Gaussian assumption)."""
    alpha=1-level
    lo,hi=np.quantile(residuals,[alpha/2,1-alpha/2])
    return {"level":level,"lower_offset":round(float(lo),4),
            "upper_offset":round(float(hi),4),
            "residual_std":round(float(np.std(residuals)),4)}

def forecast_skill(model_rmse, baseline_rmse):
    """Skill score vs a baseline: >0 beats it, 0 ties, <0 loses.
    Reported against both baselines so losses are not hidden."""
    return round(float(1-model_rmse/baseline_rmse),4)
