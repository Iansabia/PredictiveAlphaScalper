"""
GARCH Volatility Model - Forecasting realized volatility for IV spread trading.

Based on 2025 research showing 8.55% IV error reduction using ML-enhanced GARCH.
Trades opportunities when IV_market deviates significantly from GARCH forecast.

Key Components:
1. GARCH(1,1) base model for volatility clustering
2. GJR-GARCH extension for asymmetric effects (fear vs greed)
3. Rolling window adaptive fitting
4. IV spread signal generation

Trading Logic:
- When IV_market > GARCH_forecast + 2σ: IV is RICH -> Sell options
- When IV_market < GARCH_forecast - 2σ: IV is CHEAP -> Buy options
- Delta-hedge the position

Author: PredictiveAlpha Team
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from loguru import logger

# Optional GARCH packages
try:
    from arch import arch_model
    from arch.univariate import GARCH, EGARCH, FIGARCH
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    logger.warning("arch package not installed. Run: pip install arch")


class VolatilityRegime(Enum):
    """Volatility regime classification"""
    LOW = "low"           # Vol < 20th percentile
    NORMAL = "normal"     # Vol 20-80th percentile
    HIGH = "high"         # Vol > 80th percentile
    EXTREME = "extreme"   # Vol > 95th percentile


class IVSignal(Enum):
    """IV spread signal for trading"""
    IV_RICH = "rich"      # IV overpriced -> Sell premium
    IV_CHEAP = "cheap"    # IV underpriced -> Buy premium
    NEUTRAL = "neutral"   # No significant mispricing


@dataclass
class GARCHForecast:
    """GARCH volatility forecast output"""
    forecast_vol: float           # Forecasted volatility (annualized %)
    forecast_var: float           # Forecasted variance
    conditional_vol: float        # Current conditional volatility
    long_run_vol: float          # Long-run (unconditional) volatility
    persistence: float           # Vol persistence (alpha + beta)
    half_life: float             # Half-life of vol shock (days)
    forecast_horizon: int        # Days ahead
    confidence_95_lower: float   # 95% CI lower bound
    confidence_95_upper: float   # 95% CI upper bound
    model_params: Dict[str, float]
    timestamp: datetime


@dataclass
class IVSpreadSignal:
    """IV spread trading signal"""
    underlying: str
    signal: IVSignal
    iv_market: float              # Market implied volatility
    iv_garch: float               # GARCH forecasted volatility
    spread: float                 # iv_market - iv_garch
    spread_zscore: float          # Spread in standard deviations
    confidence: float             # Signal confidence (0-1)
    recommended_action: str       # "sell_straddle", "buy_straddle", "hold"
    timestamp: datetime


@dataclass
class GARCHState:
    """Current GARCH model state"""
    is_fitted: bool
    last_fit_time: Optional[datetime]
    num_observations: int
    current_vol: float
    regime: VolatilityRegime
    model_type: str


class GARCHVolatilityModel:
    """
    GARCH-based volatility forecasting for IV spread trading.

    Uses GARCH(1,1) as base with GJR-GARCH for asymmetry.
    Compares IV_market vs GARCH forecast to generate trading signals.

    Usage:
        model = GARCHVolatilityModel()

        # Fit model on historical returns
        returns = get_historical_returns("BTC", days=365)
        model.fit(returns)

        # Get volatility forecast
        forecast = model.forecast(horizon=1)  # 1-day ahead

        # Generate IV spread signal
        signal = model.get_iv_spread_signal(market_iv=65.0, underlying="BTC")
        if signal.signal == IVSignal.IV_RICH:
            # Execute short vol trade
            pass
    """

    # Signal thresholds
    SPREAD_THRESHOLD_STRONG = 2.0   # Z-score for strong signal
    SPREAD_THRESHOLD_WEAK = 1.5     # Z-score for weak signal

    # Model parameters
    DEFAULT_WINDOW = 252            # 1 year rolling window
    MIN_OBSERVATIONS = 100          # Minimum data points for fitting
    REFIT_INTERVAL_HOURS = 24       # Refit model every 24 hours

    def __init__(
        self,
        model_type: str = "GJR-GARCH",
        rolling_window: int = 252,
        refit_interval_hours: int = 24
    ):
        if not ARCH_AVAILABLE:
            logger.warning("arch package not available. GARCH features limited.")

        self.model_type = model_type
        self.rolling_window = rolling_window
        self.refit_interval_hours = refit_interval_hours

        # Model state
        self.model = None
        self.fitted_model = None
        self.is_fitted = False
        self.last_fit_time: Optional[datetime] = None

        # Data storage
        self.returns_history: deque = deque(maxlen=rolling_window * 2)
        self.vol_history: deque = deque(maxlen=1000)
        self.spread_history: deque = deque(maxlen=1000)

        # Cached parameters
        self.omega: float = 0.0
        self.alpha: float = 0.0
        self.beta: float = 0.0
        self.gamma: float = 0.0  # For GJR-GARCH asymmetry

        logger.info(f"GARCHVolatilityModel initialized ({model_type}, window={rolling_window})")

    def fit(
        self,
        returns: pd.Series,
        vol_targeting: bool = True,
        p: int = 1,
        q: int = 1
    ) -> bool:
        """
        Fit GARCH model on return series.

        Args:
            returns: Series of log returns (not in %)
            vol_targeting: Use volatility targeting for better estimates
            p: GARCH lag order
            q: ARCH lag order

        Returns:
            True if fitting successful
        """
        if not ARCH_AVAILABLE:
            logger.warning("Cannot fit GARCH: arch package not installed")
            return self._fit_simple(returns)

        if len(returns) < self.MIN_OBSERVATIONS:
            logger.warning(f"Insufficient data: {len(returns)} < {self.MIN_OBSERVATIONS}")
            return False

        try:
            # Convert returns to percentage for arch package
            returns_pct = returns * 100

            # Select model type
            if self.model_type == "GJR-GARCH":
                # GJR-GARCH captures asymmetric volatility (leverage effect)
                self.model = arch_model(
                    returns_pct,
                    vol="Garch",
                    p=p,
                    q=q,
                    o=1,  # Asymmetric term
                    dist="studentst"  # Fat tails
                )
            elif self.model_type == "EGARCH":
                # EGARCH for exponential specification
                self.model = arch_model(
                    returns_pct,
                    vol="EGARCH",
                    p=p,
                    q=q,
                    dist="studentst"
                )
            else:
                # Standard GARCH(1,1)
                self.model = arch_model(
                    returns_pct,
                    vol="Garch",
                    p=p,
                    q=q,
                    dist="studentst"
                )

            # Fit model
            self.fitted_model = self.model.fit(
                disp="off",
                show_warning=False
            )

            # Extract parameters
            params = self.fitted_model.params
            self.omega = params.get("omega", 0.01)
            self.alpha = params.get("alpha[1]", 0.1)
            self.beta = params.get("beta[1]", 0.85)
            self.gamma = params.get("gamma[1]", 0.0)  # GJR asymmetry

            # Store state
            self.is_fitted = True
            self.last_fit_time = datetime.now()

            # Store returns history
            for ret in returns:
                self.returns_history.append(ret)

            logger.info(
                f"GARCH fitted: ω={self.omega:.6f}, α={self.alpha:.4f}, "
                f"β={self.beta:.4f}, γ={self.gamma:.4f}"
            )

            return True

        except Exception as e:
            logger.error(f"GARCH fitting failed: {e}")
            return self._fit_simple(returns)

    def _fit_simple(self, returns: pd.Series) -> bool:
        """Simple volatility estimation fallback when arch not available"""
        try:
            # Use exponentially weighted moving average
            vol = returns.ewm(span=30).std() * np.sqrt(252) * 100

            self.is_fitted = True
            self.last_fit_time = datetime.now()

            # Simple GARCH(1,1) parameter estimates
            self.alpha = 0.10
            self.beta = 0.85
            self.omega = (returns.var() * 252 * 10000) * (1 - self.alpha - self.beta)

            for ret in returns:
                self.returns_history.append(ret)

            logger.info("Using simple volatility estimation (arch not available)")
            return True

        except Exception as e:
            logger.error(f"Simple fitting failed: {e}")
            return False

    def forecast(
        self,
        horizon: int = 1,
        method: str = "analytic"
    ) -> GARCHForecast:
        """
        Generate volatility forecast.

        Args:
            horizon: Days ahead to forecast
            method: "analytic" or "simulation"

        Returns:
            GARCHForecast object
        """
        if not self.is_fitted:
            logger.warning("Model not fitted. Using default forecast.")
            return self._default_forecast(horizon)

        try:
            if ARCH_AVAILABLE and self.fitted_model:
                # Use arch model forecast
                forecasts = self.fitted_model.forecast(horizon=horizon, method=method)

                # Get variance forecast (handle both pandas and numpy)
                variance = forecasts.variance
                if hasattr(variance, 'iloc'):
                    forecast_var = variance.iloc[-1, 0]
                elif isinstance(variance, np.ndarray):
                    forecast_var = variance[-1, 0] if variance.ndim > 1 else variance[-1]
                else:
                    forecast_var = float(variance.values[-1, 0]) if hasattr(variance, 'values') else float(variance)
                forecast_vol = np.sqrt(forecast_var) * np.sqrt(252)  # Annualized

                # Current conditional volatility (handle both pandas and numpy)
                cond_volatility = self.fitted_model.conditional_volatility
                if hasattr(cond_volatility, 'iloc'):
                    cond_vol = np.sqrt(cond_volatility.iloc[-1]) * np.sqrt(252)
                elif isinstance(cond_volatility, np.ndarray):
                    cond_vol = np.sqrt(cond_volatility[-1]) * np.sqrt(252)
                else:
                    cond_vol = np.sqrt(float(cond_volatility.values[-1])) * np.sqrt(252)

            else:
                # Manual GARCH(1,1) forecast
                forecast_var, forecast_vol, cond_vol = self._manual_forecast(horizon)

            # Calculate persistence and half-life
            persistence = self.alpha + self.beta + (self.gamma / 2)
            half_life = np.log(0.5) / np.log(persistence) if persistence < 1 else float('inf')

            # Long-run volatility
            long_run_var = self.omega / (1 - persistence) if persistence < 1 else self.omega * 10
            long_run_vol = np.sqrt(long_run_var) * np.sqrt(252)

            # Confidence interval (approximate)
            ci_width = forecast_vol * 0.2  # ~20% CI width
            ci_lower = max(0, forecast_vol - ci_width)
            ci_upper = forecast_vol + ci_width

            # Store in history
            self.vol_history.append((datetime.now(), forecast_vol))

            return GARCHForecast(
                forecast_vol=forecast_vol,
                forecast_var=forecast_var,
                conditional_vol=cond_vol,
                long_run_vol=long_run_vol,
                persistence=persistence,
                half_life=half_life,
                forecast_horizon=horizon,
                confidence_95_lower=ci_lower,
                confidence_95_upper=ci_upper,
                model_params={
                    "omega": self.omega,
                    "alpha": self.alpha,
                    "beta": self.beta,
                    "gamma": self.gamma
                },
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Forecast failed: {e}")
            return self._default_forecast(horizon)

    def _manual_forecast(self, horizon: int) -> Tuple[float, float, float]:
        """Manual GARCH(1,1) forecast when arch not available"""
        # Get last return
        if self.returns_history:
            last_return = self.returns_history[-1] * 100  # To percentage
        else:
            last_return = 0

        # Calculate current conditional variance
        current_var = self.omega + self.alpha * (last_return ** 2) + self.beta * self.omega

        # Multi-step forecast
        forecast_var = current_var
        for _ in range(horizon - 1):
            forecast_var = self.omega + (self.alpha + self.beta) * forecast_var

        # Annualize
        forecast_vol = np.sqrt(forecast_var) * np.sqrt(252)
        cond_vol = np.sqrt(current_var) * np.sqrt(252)

        return forecast_var, forecast_vol, cond_vol

    def _default_forecast(self, horizon: int) -> GARCHForecast:
        """Default forecast when model not fitted"""
        return GARCHForecast(
            forecast_vol=50.0,  # Default 50% vol for crypto
            forecast_var=25.0,
            conditional_vol=50.0,
            long_run_vol=50.0,
            persistence=0.95,
            half_life=14.0,
            forecast_horizon=horizon,
            confidence_95_lower=40.0,
            confidence_95_upper=60.0,
            model_params={},
            timestamp=datetime.now()
        )

    def get_iv_spread_signal(
        self,
        market_iv: float,
        underlying: str = "BTC"
    ) -> IVSpreadSignal:
        """
        Generate IV spread trading signal.

        Compares market IV against GARCH forecast to identify mispricing.

        Args:
            market_iv: Current market implied volatility (%)
            underlying: Asset symbol

        Returns:
            IVSpreadSignal with trading recommendation
        """
        # Get GARCH forecast
        forecast = self.forecast(horizon=1)
        garch_vol = forecast.forecast_vol

        # Calculate spread
        spread = market_iv - garch_vol

        # Calculate z-score using historical spread data
        if len(self.spread_history) > 30:
            spread_values = [s for _, s in self.spread_history]
            spread_std = np.std(spread_values)
            spread_zscore = spread / spread_std if spread_std > 0 else 0
        else:
            # Use typical spread std for crypto
            spread_zscore = spread / 10.0  # Assume 10% std

        # Store spread
        self.spread_history.append((datetime.now(), spread))

        # Determine signal
        if spread_zscore > self.SPREAD_THRESHOLD_STRONG:
            signal = IVSignal.IV_RICH
            confidence = min(1.0, abs(spread_zscore) / 3.0)
            action = "sell_straddle"  # Short vol
        elif spread_zscore < -self.SPREAD_THRESHOLD_STRONG:
            signal = IVSignal.IV_CHEAP
            confidence = min(1.0, abs(spread_zscore) / 3.0)
            action = "buy_straddle"  # Long vol
        elif abs(spread_zscore) > self.SPREAD_THRESHOLD_WEAK:
            signal = IVSignal.IV_RICH if spread_zscore > 0 else IVSignal.IV_CHEAP
            confidence = min(0.5, abs(spread_zscore) / 3.0)
            action = "hold"  # Signal not strong enough
        else:
            signal = IVSignal.NEUTRAL
            confidence = 0.0
            action = "hold"

        return IVSpreadSignal(
            underlying=underlying,
            signal=signal,
            iv_market=market_iv,
            iv_garch=garch_vol,
            spread=spread,
            spread_zscore=spread_zscore,
            confidence=confidence,
            recommended_action=action,
            timestamp=datetime.now()
        )

    def update(self, new_return: float) -> bool:
        """
        Update model with new return observation.

        Args:
            new_return: New log return (not in %)

        Returns:
            True if model was refitted
        """
        self.returns_history.append(new_return)

        # Check if refit needed
        should_refit = (
            self.last_fit_time is None or
            (datetime.now() - self.last_fit_time).total_seconds() > self.refit_interval_hours * 3600
        )

        if should_refit and len(self.returns_history) >= self.MIN_OBSERVATIONS:
            returns_series = pd.Series(list(self.returns_history))
            return self.fit(returns_series)

        return False

    def get_vol_regime(self) -> VolatilityRegime:
        """Determine current volatility regime"""
        if not self.is_fitted:
            return VolatilityRegime.NORMAL

        forecast = self.forecast()
        vol = forecast.conditional_vol

        # Crypto-specific thresholds
        if vol > 100:
            return VolatilityRegime.EXTREME
        elif vol > 70:
            return VolatilityRegime.HIGH
        elif vol > 30:
            return VolatilityRegime.NORMAL
        else:
            return VolatilityRegime.LOW

    def get_state(self) -> GARCHState:
        """Get current model state"""
        forecast = self.forecast() if self.is_fitted else self._default_forecast(1)

        return GARCHState(
            is_fitted=self.is_fitted,
            last_fit_time=self.last_fit_time,
            num_observations=len(self.returns_history),
            current_vol=forecast.conditional_vol,
            regime=self.get_vol_regime(),
            model_type=self.model_type
        )

    def get_term_structure_forecast(
        self,
        horizons: List[int] = [1, 7, 30, 90]
    ) -> Dict[int, float]:
        """
        Generate volatility term structure forecast.

        Args:
            horizons: List of forecast horizons (days)

        Returns:
            Dict mapping horizon -> forecast vol
        """
        term_structure = {}

        for h in horizons:
            forecast = self.forecast(horizon=h)
            term_structure[h] = forecast.forecast_vol

        return term_structure

    def calibrate_to_surface(
        self,
        market_ivs: Dict[float, float],
        current_price: float
    ) -> Dict[str, float]:
        """
        Calibrate GARCH parameters to match IV surface.

        Args:
            market_ivs: Dict of strike -> IV
            current_price: Current underlying price

        Returns:
            Calibrated parameters
        """
        # This is a simplified calibration
        # Full implementation would use optimization

        atm_iv = market_ivs.get(current_price, 50.0)
        vol_skew = {}

        for strike, iv in market_ivs.items():
            moneyness = strike / current_price
            vol_skew[moneyness] = iv

        # Estimate persistence from term structure
        # Higher persistence = steeper term structure
        persistence = min(0.99, max(0.8, self.alpha + self.beta))

        return {
            "atm_iv": atm_iv,
            "persistence": persistence,
            "vol_skew": vol_skew
        }


class RealizedVolatilityCalculator:
    """Calculate various realized volatility measures"""

    @staticmethod
    def close_to_close(returns: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
        """Standard close-to-close volatility"""
        vol = returns.rolling(window=window).std()
        if annualize:
            vol = vol * np.sqrt(252)
        return vol * 100  # In percentage

    @staticmethod
    def parkinson(high: pd.Series, low: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
        """Parkinson volatility (using high-low range)"""
        log_hl = np.log(high / low)
        vol = np.sqrt(1 / (4 * np.log(2)) * (log_hl ** 2).rolling(window=window).mean())
        if annualize:
            vol = vol * np.sqrt(252)
        return vol * 100

    @staticmethod
    def garman_klass(
        open_: pd.Series,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int = 20,
        annualize: bool = True
    ) -> pd.Series:
        """Garman-Klass volatility (using OHLC)"""
        log_hl = np.log(high / low) ** 2
        log_co = np.log(close / open_) ** 2

        gk_var = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        vol = np.sqrt(gk_var.rolling(window=window).mean())

        if annualize:
            vol = vol * np.sqrt(252)
        return vol * 100

    @staticmethod
    def yang_zhang(
        open_: pd.Series,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int = 20,
        annualize: bool = True
    ) -> pd.Series:
        """Yang-Zhang volatility (most accurate for gaps)"""
        # Overnight volatility
        log_oc_prev = np.log(open_ / close.shift(1))
        overnight_var = log_oc_prev.rolling(window=window).var()

        # Open-to-close volatility
        log_co = np.log(close / open_)
        oc_var = log_co.rolling(window=window).var()

        # Rogers-Satchell volatility
        rs_var = (
            np.log(high / close) * np.log(high / open_) +
            np.log(low / close) * np.log(low / open_)
        ).rolling(window=window).mean()

        # Yang-Zhang combination
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        yz_var = overnight_var + k * oc_var + (1 - k) * rs_var

        vol = np.sqrt(yz_var)
        if annualize:
            vol = vol * np.sqrt(252)
        return vol * 100


if __name__ == "__main__":
    # Test the GARCH model
    print("\n=== GARCH Volatility Model Test ===\n")

    # Generate sample return data (crypto-like)
    np.random.seed(42)
    n_samples = 500
    returns = np.random.normal(0, 0.03, n_samples)  # 3% daily vol

    # Add volatility clustering
    for i in range(1, n_samples):
        if abs(returns[i - 1]) > 0.05:  # After big move
            returns[i] *= 1.5  # Vol increase

    returns_series = pd.Series(returns)

    # Fit model
    model = GARCHVolatilityModel(model_type="GJR-GARCH")
    success = model.fit(returns_series)

    print(f"Model fitted: {success}")

    # Forecast
    forecast = model.forecast(horizon=1)
    print(f"\n1-Day Volatility Forecast: {forecast.forecast_vol:.1f}%")
    print(f"Current Conditional Vol: {forecast.conditional_vol:.1f}%")
    print(f"Long-run Vol: {forecast.long_run_vol:.1f}%")
    print(f"Persistence: {forecast.persistence:.3f}")
    print(f"Half-life: {forecast.half_life:.1f} days")

    # IV spread signal
    market_iv = 65.0
    signal = model.get_iv_spread_signal(market_iv, "BTC")

    print(f"\n=== IV Spread Signal ===")
    print(f"Market IV: {signal.iv_market:.1f}%")
    print(f"GARCH IV: {signal.iv_garch:.1f}%")
    print(f"Spread: {signal.spread:+.1f}%")
    print(f"Z-Score: {signal.spread_zscore:+.2f}")
    print(f"Signal: {signal.signal.value}")
    print(f"Confidence: {signal.confidence:.2f}")
    print(f"Action: {signal.recommended_action}")

    # Term structure
    print(f"\n=== Volatility Term Structure ===")
    ts = model.get_term_structure_forecast([1, 7, 30, 90])
    for horizon, vol in ts.items():
        print(f"  {horizon}d: {vol:.1f}%")

    # Model state
    state = model.get_state()
    print(f"\n=== Model State ===")
    print(f"Fitted: {state.is_fitted}")
    print(f"Observations: {state.num_observations}")
    print(f"Current Vol: {state.current_vol:.1f}%")
    print(f"Regime: {state.regime.value}")
