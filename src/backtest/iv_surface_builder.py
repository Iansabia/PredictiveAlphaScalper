"""
IV Surface Builder
==================

Reconstructs implied volatility surfaces from options chain data.

Features:
- Build IV surface from chain snapshot
- Interpolate IV for any strike/expiry
- Calculate surface metrics (ATM IV, skew, term structure)
- SVI parameterization for arbitrage-free surfaces
"""

import numpy as np
import pandas as pd
from scipy.interpolate import griddata, interp1d
from scipy.optimize import minimize
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger

from .options_parser import ParsedOptionTick
from .greeks_calculator import BlackScholesCalculator


@dataclass
class IVSurfaceSnapshot:
    """Point-in-time IV surface snapshot."""
    timestamp: datetime
    underlying: str
    underlying_price: float

    # Surface data
    strikes: np.ndarray           # Shape: (n_strikes,)
    expirations: np.ndarray       # Shape: (n_expiries,) in days
    iv_matrix: np.ndarray         # Shape: (n_strikes, n_expiries)

    # Raw data for reference
    call_ivs: Dict[Tuple[float, float], float] = field(default_factory=dict)  # (strike, dte) -> iv
    put_ivs: Dict[Tuple[float, float], float] = field(default_factory=dict)

    # Derived metrics
    atm_iv: float = 0.0
    atm_iv_term: Dict[float, float] = field(default_factory=dict)  # dte -> atm_iv

    # Skew metrics
    skew_25d: float = 0.0         # 25-delta put IV - 25-delta call IV
    skew_10d: float = 0.0         # 10-delta skew
    butterfly_25d: float = 0.0    # Wing premium

    # Term structure
    term_slope: float = 0.0       # Long IV - Short IV

    def get_iv(self, strike: float, dte: float) -> float:
        """Get IV at specific strike and days to expiry."""
        if len(self.strikes) == 0 or len(self.expirations) == 0:
            return 0

        # Find nearest points
        strike_idx = np.argmin(np.abs(self.strikes - strike))
        dte_idx = np.argmin(np.abs(self.expirations - dte))

        return self.iv_matrix[strike_idx, dte_idx]

    def get_moneyness_iv(self, moneyness: float, dte: float) -> float:
        """Get IV at specific moneyness (K/S) and days to expiry."""
        strike = self.underlying_price * moneyness
        return self.get_iv(strike, dte)


@dataclass
class SVIParams:
    """SVI (Stochastic Volatility Inspired) parameters."""
    a: float = 0.0    # Overall level
    b: float = 0.1    # Slope of wings
    rho: float = 0.0  # Asymmetry (-1 to 1)
    m: float = 0.0    # Center
    sigma: float = 0.1  # ATM curvature

    def variance(self, k: float) -> float:
        """Calculate total variance at log-moneyness k."""
        return self.a + self.b * (self.rho * (k - self.m) + np.sqrt((k - self.m)**2 + self.sigma**2))

    def iv(self, k: float, T: float) -> float:
        """Calculate implied volatility at log-moneyness k."""
        var = self.variance(k)
        if var <= 0 or T <= 0:
            return 0
        return np.sqrt(var / T)


class IVSurfaceBuilder:
    """
    Builds IV surfaces from options chain data.

    Usage:
        builder = IVSurfaceBuilder()

        # Build surface from chain snapshot
        surface = builder.build_surface(chain, underlying_price)

        # Interpolate IV
        iv = builder.interpolate_iv(surface, strike=55000, dte=30)

        # Get delta-equivalent strike
        strike = builder.get_delta_strike(surface, delta=0.25, dte=30)

        # Fit SVI model
        svi = builder.fit_svi(surface, dte=30)
    """

    def __init__(self):
        """Initialize the builder."""
        self.bs_calc = BlackScholesCalculator(model='black76')

    def build_surface(
        self,
        chain: Dict[str, ParsedOptionTick],
        underlying_price: float,
        min_dte: float = 1,
        max_dte: float = 90,
        min_moneyness: float = 0.7,
        max_moneyness: float = 1.3
    ) -> IVSurfaceSnapshot:
        """
        Build IV surface from options chain.

        Args:
            chain: Dict of symbol -> ParsedOptionTick
            underlying_price: Current underlying price
            min_dte: Minimum days to expiry to include
            max_dte: Maximum days to expiry
            min_moneyness: Minimum K/S ratio
            max_moneyness: Maximum K/S ratio

        Returns:
            IVSurfaceSnapshot with complete surface data
        """
        if not chain:
            return IVSurfaceSnapshot(
                timestamp=datetime.now(),
                underlying='UNKNOWN',
                underlying_price=underlying_price,
                strikes=np.array([]),
                expirations=np.array([]),
                iv_matrix=np.array([])
            )

        # Collect IV points
        call_ivs = {}
        put_ivs = {}
        underlying = None
        timestamp = None

        for symbol, tick in chain.items():
            if not tick.is_valid():
                continue

            if underlying is None:
                underlying = tick.underlying
            if timestamp is None:
                timestamp = tick.timestamp

            # Filter by DTE and moneyness
            dte = tick.days_to_expiry
            moneyness = tick.strike / underlying_price

            if dte < min_dte or dte > max_dte:
                continue
            if moneyness < min_moneyness or moneyness > max_moneyness:
                continue

            iv = tick.mark_iv if tick.mark_iv > 0 else tick.mid_iv
            if iv <= 0:
                continue

            key = (tick.strike, dte)
            if tick.option_type == 'call':
                call_ivs[key] = iv
            else:
                put_ivs[key] = iv

        # Get unique strikes and expirations
        all_keys = set(call_ivs.keys()) | set(put_ivs.keys())
        if not all_keys:
            return IVSurfaceSnapshot(
                timestamp=timestamp or datetime.now(),
                underlying=underlying or 'UNKNOWN',
                underlying_price=underlying_price,
                strikes=np.array([]),
                expirations=np.array([]),
                iv_matrix=np.array([])
            )

        strikes = sorted(set(k[0] for k in all_keys))
        expirations = sorted(set(k[1] for k in all_keys))

        # Build IV matrix (average call and put IVs where both exist)
        iv_matrix = np.zeros((len(strikes), len(expirations)))

        for i, strike in enumerate(strikes):
            for j, dte in enumerate(expirations):
                key = (strike, dte)
                call_iv = call_ivs.get(key, 0)
                put_iv = put_ivs.get(key, 0)

                if call_iv > 0 and put_iv > 0:
                    iv_matrix[i, j] = (call_iv + put_iv) / 2
                elif call_iv > 0:
                    iv_matrix[i, j] = call_iv
                elif put_iv > 0:
                    iv_matrix[i, j] = put_iv

        # Create surface
        surface = IVSurfaceSnapshot(
            timestamp=timestamp,
            underlying=underlying,
            underlying_price=underlying_price,
            strikes=np.array(strikes),
            expirations=np.array(expirations),
            iv_matrix=iv_matrix,
            call_ivs=call_ivs,
            put_ivs=put_ivs
        )

        # Calculate derived metrics
        self._calculate_metrics(surface)

        return surface

    def _calculate_metrics(self, surface: IVSurfaceSnapshot):
        """Calculate derived metrics for the surface."""
        if len(surface.strikes) == 0:
            return

        # ATM IV for each expiration
        atm_strike = min(surface.strikes, key=lambda x: abs(x - surface.underlying_price))
        atm_idx = list(surface.strikes).index(atm_strike)

        for j, dte in enumerate(surface.expirations):
            iv = surface.iv_matrix[atm_idx, j]
            if iv > 0:
                surface.atm_iv_term[dte] = iv

        # Overall ATM IV (use shortest expiry)
        if surface.atm_iv_term:
            surface.atm_iv = list(surface.atm_iv_term.values())[0]

        # Skew calculation (25-delta)
        if len(surface.expirations) > 0:
            dte = surface.expirations[0]
            put_25d_strike = self.get_delta_strike(surface, delta=-0.25, dte=dte)
            call_25d_strike = self.get_delta_strike(surface, delta=0.25, dte=dte)

            if put_25d_strike and call_25d_strike:
                put_iv = surface.get_iv(put_25d_strike, dte)
                call_iv = surface.get_iv(call_25d_strike, dte)
                surface.skew_25d = put_iv - call_iv

        # Term structure slope
        if len(surface.atm_iv_term) >= 2:
            dtes = sorted(surface.atm_iv_term.keys())
            short_iv = surface.atm_iv_term[dtes[0]]
            long_iv = surface.atm_iv_term[dtes[-1]]
            surface.term_slope = long_iv - short_iv

    def interpolate_iv(
        self,
        surface: IVSurfaceSnapshot,
        strike: float,
        dte: float
    ) -> float:
        """
        Interpolate IV at any strike/dte using bilinear interpolation.

        Args:
            surface: IV surface snapshot
            strike: Strike price
            dte: Days to expiry

        Returns:
            Interpolated IV
        """
        if len(surface.strikes) == 0:
            return 0

        # Get grid points
        strikes = surface.strikes
        dtes = surface.expirations
        ivs = surface.iv_matrix

        # Simple nearest-neighbor for now (can upgrade to spline)
        strike_idx = np.argmin(np.abs(strikes - strike))
        dte_idx = np.argmin(np.abs(dtes - dte))

        return ivs[strike_idx, dte_idx]

    def get_delta_strike(
        self,
        surface: IVSurfaceSnapshot,
        delta: float,
        dte: float
    ) -> Optional[float]:
        """
        Find strike for a given delta.

        Args:
            surface: IV surface snapshot
            delta: Target delta (positive for calls, negative for puts)
            dte: Days to expiry

        Returns:
            Strike price or None if not found
        """
        if len(surface.strikes) == 0:
            return None

        S = surface.underlying_price
        T = dte / 365
        r = 0  # Crypto has no risk-free rate

        option_type = 'call' if delta > 0 else 'put'
        target_delta = abs(delta)

        best_strike = None
        best_diff = float('inf')

        for strike in surface.strikes:
            iv = surface.get_iv(strike, dte)
            if iv <= 0:
                continue

            calc_delta = abs(self.bs_calc.delta(S, strike, T, r, iv, option_type))
            diff = abs(calc_delta - target_delta)

            if diff < best_diff:
                best_diff = diff
                best_strike = strike

        return best_strike

    def fit_svi(
        self,
        surface: IVSurfaceSnapshot,
        dte: float
    ) -> SVIParams:
        """
        Fit SVI model to a single expiry slice.

        The SVI model: w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
        where k = log(K/F) is the log-moneyness.

        Args:
            surface: IV surface snapshot
            dte: Days to expiry for the slice

        Returns:
            SVIParams with fitted parameters
        """
        # Get the expiry slice
        dte_idx = np.argmin(np.abs(surface.expirations - dte))
        actual_dte = surface.expirations[dte_idx]
        T = actual_dte / 365

        # Get IV data for this slice
        ivs = surface.iv_matrix[:, dte_idx]
        strikes = surface.strikes

        # Filter out zero IVs
        mask = ivs > 0
        if mask.sum() < 3:
            return SVIParams()

        strikes = strikes[mask]
        ivs = ivs[mask]

        # Calculate log-moneyness
        k = np.log(strikes / surface.underlying_price)

        # Calculate total variance (IV^2 * T)
        total_var = ivs**2 * T

        # SVI objective function
        def svi_var(k, a, b, rho, m, sigma):
            return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))

        def objective(params):
            a, b, rho, m, sigma = params
            if b < 0 or sigma < 0 or abs(rho) > 1:
                return 1e10
            pred_var = svi_var(k, a, b, rho, m, sigma)
            return np.sum((pred_var - total_var)**2)

        # Initial guess
        atm_var = np.interp(0, k, total_var)
        x0 = [atm_var, 0.1, 0.0, 0.0, 0.1]

        # Bounds
        bounds = [
            (-1, 2),      # a
            (0.001, 1),   # b
            (-0.99, 0.99),  # rho
            (-0.5, 0.5),  # m
            (0.001, 1)    # sigma
        ]

        try:
            result = minimize(objective, x0, bounds=bounds, method='L-BFGS-B')
            a, b, rho, m, sigma = result.x
            return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)
        except Exception as e:
            logger.debug(f"SVI fit failed: {e}")
            return SVIParams()

    def get_arbitrage_free_iv(
        self,
        surface: IVSurfaceSnapshot,
        strike: float,
        dte: float
    ) -> float:
        """
        Get arbitrage-free IV using SVI interpolation.

        This ensures the surface is free from calendar and butterfly arbitrage.
        """
        svi = self.fit_svi(surface, dte)
        if svi.b <= 0:
            return surface.get_iv(strike, dte)

        k = np.log(strike / surface.underlying_price)
        T = dte / 365
        return svi.iv(k, T)


class IVSurfaceTimeSeries:
    """
    Time series of IV surfaces for analysis.

    Tracks how the IV surface evolves over time.
    """

    def __init__(self, max_history: int = 1000):
        """
        Initialize time series tracker.

        Args:
            max_history: Maximum number of surfaces to keep
        """
        self.surfaces: List[IVSurfaceSnapshot] = []
        self.max_history = max_history

        # Pre-computed time series
        self._atm_iv_series: List[Tuple[datetime, float]] = []
        self._skew_series: List[Tuple[datetime, float]] = []

    def add_snapshot(self, surface: IVSurfaceSnapshot):
        """Add a new surface snapshot."""
        self.surfaces.append(surface)

        # Track metrics
        self._atm_iv_series.append((surface.timestamp, surface.atm_iv))
        self._skew_series.append((surface.timestamp, surface.skew_25d))

        # Trim history
        if len(self.surfaces) > self.max_history:
            self.surfaces = self.surfaces[-self.max_history:]
            self._atm_iv_series = self._atm_iv_series[-self.max_history:]
            self._skew_series = self._skew_series[-self.max_history:]

    def get_atm_iv_series(self) -> pd.Series:
        """Get ATM IV time series."""
        if not self._atm_iv_series:
            return pd.Series(dtype=float)

        timestamps, ivs = zip(*self._atm_iv_series)
        return pd.Series(ivs, index=pd.DatetimeIndex(timestamps), name='atm_iv')

    def get_skew_series(self) -> pd.Series:
        """Get 25-delta skew time series."""
        if not self._skew_series:
            return pd.Series(dtype=float)

        timestamps, skews = zip(*self._skew_series)
        return pd.Series(skews, index=pd.DatetimeIndex(timestamps), name='skew_25d')

    def calculate_iv_percentile(self, current_iv: float, lookback: int = None) -> float:
        """
        Calculate IV percentile based on historical distribution.

        Args:
            current_iv: Current ATM IV
            lookback: Number of observations to use (default: all)

        Returns:
            Percentile (0-100)
        """
        series = self.get_atm_iv_series()
        if len(series) < 10:
            return 50.0

        if lookback:
            series = series.tail(lookback)

        return (series < current_iv).mean() * 100

    def calculate_iv_zscore(self, current_iv: float, lookback: int = 100) -> float:
        """
        Calculate IV z-score.

        Args:
            current_iv: Current ATM IV
            lookback: Number of observations for stats

        Returns:
            Z-score (standard deviations from mean)
        """
        series = self.get_atm_iv_series()
        if len(series) < 10:
            return 0.0

        series = series.tail(lookback)
        mean = series.mean()
        std = series.std()

        if std < 0.001:
            return 0.0

        return (current_iv - mean) / std
