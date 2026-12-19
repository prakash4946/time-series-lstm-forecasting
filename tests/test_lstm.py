import sys, pathlib, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from lstm.data import make_series, sliding_windows, Standardiser
from lstm.model import LSTMCell, LSTMForecaster, seasonal_naive_predict, rmse
class TestLSTM(unittest.TestCase):
    def test_windows_shapes_and_alignment(self):
        s=np.arange(50.); X,y=sliding_windows(s,window=10)
        self.assertEqual(X.shape,(40,10)); self.assertEqual(y[0],10); self.assertEqual(X[0,-1],9)
    def test_cell_state_shapes_and_bounds(self):
        cell=LSTMCell(hidden=8); h=cell.encode(np.random.default_rng(0).normal(size=20))
        self.assertEqual(h.shape,(8,)); self.assertTrue(np.all(np.abs(h)<=1))
    def test_forecaster_beats_mean_on_seasonal(self):
        s=make_series(600,seed=1); X,y=sliding_windows(s,28)
        sc=Standardiser().fit(s[:450])
        m=LSTMForecaster(hidden=16).fit(sc.transform(X[:400]),sc.transform(y[:400]))
        pred=sc.inverse(m.predict(sc.transform(X[400:])))
        self.assertLess(rmse(y[400:],pred),rmse(y[400:],np.full_like(y[400:],y[:400].mean())))
    def test_seasonal_naive_picks_period_lag(self):
        X=np.arange(14.).reshape(1,14)
        self.assertEqual(seasonal_naive_predict(X,7)[0],7)
    def test_standardiser_roundtrip(self):
        sc=Standardiser().fit(np.array([1.,2,3,4]))
        np.testing.assert_allclose(sc.inverse(sc.transform([5.])),[5.])
if __name__=="__main__": unittest.main()
