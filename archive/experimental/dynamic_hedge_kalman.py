"""
Dynamic Hedge Ratio Kalman Filter for Pairs Trading.

This module provides a specialized Kalman Filter to dynamically estimate the
hedge ratio and intercept in a pairs trading context. It models the
relationship `y = (hedge_ratio * x) + intercept` and updates the parameters
in real-time as new price data for x and y arrive.
"""

import numpy as np

class DynamicHedgeKalmanFilter:
    """
    A Kalman Filter to dynamically estimate the hedge ratio between two assets.

    The state being estimated is [intercept, hedge_ratio].
    The model assumes this state follows a random walk.
    
    State Equation:
        beta_t = beta_{t-1} + w_t,  w_t ~ N(0, Q)
    
    Measurement Equation:
        y_t = H_t * beta_t + v_t,   v_t ~ N(0, R)
    
    where H_t = [1, x_t], and beta_t = [intercept, hedge_ratio]'
    """

    def __init__(self, delta=1e-4, R=1e-3):
        """
        Initializes the filter.

        Args:
            delta: Controls the evolution noise (Q). A smaller delta assumes
                   the hedge ratio is more stable.
            R: Measurement noise variance.
        """
        # State transition matrix (models a random walk)
        self.F = np.eye(2)

        # Measurement noise
        self.R = R

        # Process noise covariance matrix (Q)
        # Represents the variability of the hedge ratio and intercept over time.
        self.Q = delta / (1 - delta) * np.eye(2)
        
        # Initialize state vector [intercept, hedge_ratio] and covariance matrix P
        self.x = np.zeros(2)  # [intercept, hedge_ratio]
        self.P = np.eye(2)

    def update(self, y: float, x: float):
        """
        Update the filter with a new measurement (a new price for each asset).

        Args:
            y: The price of the dependent asset (e.g., asset 1).
            x: The price of the independent asset (e.g., asset 2).
        """
        # Form the measurement matrix H for the current time step
        H = np.array([1., x])
        
        # --- Prediction Step ---
        # State prediction is simple due to the random walk model
        self.x = np.dot(self.F, self.x)
        # Covariance prediction
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        # --- Update Step ---
        # Calculate system uncertainty
        S = np.dot(H, np.dot(self.P, H.T)) + self.R
        
        # Calculate Kalman gain
        K = np.dot(self.P, H.T) / S
        
        # Calculate measurement residual (error)
        residual = y - np.dot(H, self.x)
        
        # Update state estimate
        self.x = self.x + K * residual
        
        # Update state covariance
        self.P = self.P - np.outer(K, H) * self.P

    def get_hedge_ratio(self) -> float:
        """Returns the current estimated hedge ratio."""
        return self.x[1]

    def get_intercept(self) -> float:
        """Returns the current estimated intercept."""
        return self.x[0]

    def get_spread(self, y: float, x: float) -> float:
        """
        Calculates the current spread based on the dynamic hedge ratio.
        Spread = y - (hedge_ratio * x + intercept)
        """
        intercept, hedge_ratio = self.get_intercept(), self.get_hedge_ratio()
        return y - (hedge_ratio * x + intercept)

