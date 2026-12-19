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
        return np.stack([self.encode(row) for row in X])

def ridge_fit(X,y,lam=1.0):
    Xb=np.hstack([X,np.ones((len(X),1))])
    A=Xb.T@Xb+lam*np.eye(Xb.shape[1]); A[-1,-1]-=lam  # don't penalise bias
    return np.linalg.solve(A,Xb.T@y)
def ridge_predict(X,w):
    return np.hstack([X,np.ones((len(X),1))])@w

class LSTMForecaster:
    def __init__(self, hidden=16, lam=1.0, seed=0):
        self.cell=LSTMCell(hidden=hidden,seed=seed); self.lam=lam
    def fit(self,X,y):
        H=self.cell.encode_batch(X); self.w=ridge_fit(H,y,self.lam); return self
    def predict(self,X):
        return ridge_predict(self.cell.encode_batch(X),self.w)

def seasonal_naive_predict(X, period=7):
    """Forecast = value one period before the target (last period point)."""
    return X[:,-period].copy()
def rmse(a,b): return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
def mae(a,b): return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))))
