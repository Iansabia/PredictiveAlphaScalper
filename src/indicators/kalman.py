from filterpy.kalman import KalmanFilter as FilterPyKalman
from filterpy.common import Q_discrete_white_noise
import numpy as np
import pandas as pd


class KalmanFilter:
    """1D Kalman Filter for price denoising."""

    def __init__(self, R: float = 1.0, Q: float = 0.001):
        self.R = R
        self.Q = Q
        self.kf = None
        self._initialize()

    def _initialize(self):
        self.kf = FilterPyKalman(dim_x=2, dim_z=1)
        self.kf.F = np.array([[1., 1.], [0., 1.]])  # State transition
        self.kf.H = np.array([[1., 0.]])             # Measurement
        self.kf.R = np.array([[self.R]])             # Measurement noise
        self.kf.Q = Q_discrete_white_noise(dim=2, dt=1., var=self.Q)
        self.kf.P *= 1.0                             # Initial covariance
        self.kf.x = np.array([[0.], [0.]])           # Initial state

    def update(self, measurement: float) -> tuple[float, float]:
        """Update filter with new measurement. Returns (estimate, slope)."""
        self.kf.predict()
        self.kf.update(np.array([[measurement]]))
        return self.kf.x[0, 0], self.kf.x[1, 0]

    def filter_series(self, prices: pd.Series) -> pd.DataFrame:
        """Batch process a price series."""
        self._initialize()

        # Initialize state with first price
        if len(prices) > 0:
            self.kf.x = np.array([[prices.iloc[0]], [0.]])

        estimates, slopes = [], []

        for price in prices:
            est, slope = self.update(price)
            estimates.append(est)
            slopes.append(slope)

        return pd.DataFrame({
            'kalman_price': estimates,
            'kalman_slope': slopes
        }, index=prices.index)

    def reset(self):
        self._initialize()
