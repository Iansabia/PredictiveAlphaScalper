from filterpy.kalman import KalmanFilter as FilterPyKalman
from filterpy.common import Q_discrete_white_noise
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
import copy


@dataclass
class KalmanState:
    """Serializable state for Kalman filter persistence."""
    x: np.ndarray          # State vector [price_estimate, slope]
    P: np.ndarray          # Covariance matrix
    last_price: float      # Last processed price
    n_updates: int         # Number of updates processed

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return {
            'x': self.x.tolist(),
            'P': self.P.tolist(),
            'last_price': self.last_price,
            'n_updates': self.n_updates
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'KalmanState':
        """Reconstruct from dict."""
        return cls(
            x=np.array(d['x']),
            P=np.array(d['P']),
            last_price=d['last_price'],
            n_updates=d['n_updates']
        )


class KalmanFilter:
    """
    1D Kalman Filter for price denoising with state persistence.

    State Model:
        x = [price, velocity]  (2D state: price estimate and rate of change)
        F = [[1, 1], [0, 1]]   (constant velocity model)
        H = [[1, 0]]           (we observe price only)

    Noise Parameters:
        R: Measurement noise covariance (higher = trust measurements less)
        Q: Process noise covariance (higher = expect more price variability)

    Key Features:
        - State persistence: Save/restore filter state between sessions
        - Incremental updates: Process new data without re-filtering history
        - Slope extraction: Get price trend direction from velocity estimate
    """

    def __init__(self, R: float = 1.0, Q: float = 0.001):
        self.R = R
        self.Q = Q
        self.kf = None
        self._n_updates = 0
        self._last_price = 0.0
        self._initialized_with_price = False
        self._initialize()

    def _initialize(self):
        """Initialize the underlying filterpy Kalman filter."""
        self.kf = FilterPyKalman(dim_x=2, dim_z=1)
        self.kf.F = np.array([[1., 1.], [0., 1.]])  # State transition (constant velocity)
        self.kf.H = np.array([[1., 0.]])             # Measurement matrix
        self.kf.R = np.array([[self.R]])             # Measurement noise
        self.kf.Q = Q_discrete_white_noise(dim=2, dt=1., var=self.Q)
        self.kf.P *= 1.0                             # Initial covariance
        self.kf.x = np.array([[0.], [0.]])           # Initial state
        self._n_updates = 0
        self._initialized_with_price = False

    def update(self, measurement: float) -> tuple[float, float]:
        """
        Update filter with new measurement.

        Args:
            measurement: New price observation

        Returns:
            Tuple of (filtered_price_estimate, slope/velocity)
        """
        # Smart initialization: set initial state to first measurement
        if not self._initialized_with_price:
            self.kf.x = np.array([[measurement], [0.]])
            self._initialized_with_price = True

        self.kf.predict()
        self.kf.update(np.array([[measurement]]))
        self._last_price = measurement
        self._n_updates += 1
        return self.kf.x[0, 0], self.kf.x[1, 0]

    def filter_series(self, prices: pd.Series, preserve_state: bool = False) -> pd.DataFrame:
        """
        Batch process a price series.

        Args:
            prices: Pandas Series of prices to filter
            preserve_state: If True, continues from current state instead of resetting.
                           Use this for incremental updates in live trading.

        Returns:
            DataFrame with 'kalman_price' and 'kalman_slope' columns
        """
        if not preserve_state:
            self._initialize()
            # Initialize state with first price
            if len(prices) > 0:
                self.kf.x = np.array([[prices.iloc[0]], [0.]])
                self._initialized_with_price = True

        estimates, slopes = [], []

        for price in prices:
            est, slope = self.update(price)
            estimates.append(est)
            slopes.append(slope)

        return pd.DataFrame({
            'kalman_price': estimates,
            'kalman_slope': slopes
        }, index=prices.index)

    def update_incremental(self, new_prices: pd.Series) -> pd.DataFrame:
        """
        Process new prices while preserving existing state.

        Use this method in live trading to update with new bars
        without losing the filter's learned state.

        Args:
            new_prices: New price observations to process

        Returns:
            DataFrame with filtered values for the new prices only
        """
        return self.filter_series(new_prices, preserve_state=True)

    def get_state(self) -> KalmanState:
        """
        Get current filter state for persistence.

        Use this to save state between trading sessions or for recovery.
        """
        return KalmanState(
            x=self.kf.x.copy(),
            P=self.kf.P.copy(),
            last_price=self._last_price,
            n_updates=self._n_updates
        )

    def set_state(self, state: KalmanState):
        """
        Restore filter from saved state.

        Args:
            state: Previously saved KalmanState
        """
        self.kf.x = state.x.copy()
        self.kf.P = state.P.copy()
        self._last_price = state.last_price
        self._n_updates = state.n_updates
        self._initialized_with_price = True

    def get_current_estimate(self) -> tuple[float, float]:
        """Get current price estimate and slope without updating."""
        return self.kf.x[0, 0], self.kf.x[1, 0]

    def predict_next(self, steps: int = 1) -> tuple[float, float]:
        """
        Predict future price without updating state.

        Args:
            steps: Number of time steps ahead to predict

        Returns:
            Tuple of (predicted_price, predicted_slope)
        """
        # Make a copy to avoid modifying actual state
        temp_kf = copy.deepcopy(self.kf)
        for _ in range(steps):
            temp_kf.predict()
        return temp_kf.x[0, 0], temp_kf.x[1, 0]

    @property
    def is_warmed_up(self) -> bool:
        """Check if filter has processed enough data to be reliable."""
        return self._n_updates >= 10

    @property
    def confidence(self) -> float:
        """
        Get confidence in current estimate (inverse of position variance).

        Higher values indicate more certainty in the estimate.
        Returns value between 0 and 1.
        """
        variance = self.kf.P[0, 0]
        # Normalize: high variance (>1) -> low confidence, low variance (<0.1) -> high confidence
        return 1.0 / (1.0 + variance)

    def reset(self):
        """Reset filter to initial state."""
        self._initialize()
