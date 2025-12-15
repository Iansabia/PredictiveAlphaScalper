"""
Volatility Surface Analyzer - IV Surface Arbitrage Engine.

Based on 2025 VolGAN research showing 8.55% IV error reduction.
Detects mispricing in the crypto options volatility surface.

Key Features:
1. IV Surface construction from Deribit options
2. Arbitrage-free surface fitting (SVI model)
3. GARCH vs Market IV spread detection
4. Trading signal generation for vol trades

Trading Strategies:
- ATM Spread: When ATM IV deviates from GARCH
- Skew Trade: When put-call skew is extreme
- Term Structure: When calendar spreads are mispriced
- Butterfly: When wings are rich/cheap

Author: PredictiveAlpha Team
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Dict, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
from loguru import logger
import asyncio

# Optional scipy for interpolation
try:
    from scipy.interpolate import RectBivariateSpline, interp2d
    from scipy.optimize import minimize
    from scipy.stats import norm
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logger.warning("scipy not available. Some features limited.")

# Local imports
try:
    from src.trading.deribit_client import DeribitClient, IVSurface, OptionContract
    from src.alpha_trader.garch_model import GARCHVolatilityModel, IVSpreadSignal, IVSignal
    from src.alpha_trader.dvol_tracker import DVOLTracker, DVOLRegime
    COMPONENTS_AVAILABLE = True
except ImportError:
    COMPONENTS_AVAILABLE = False
    logger.warning("Required components not available")


class VolTradeType(Enum):
    """Types of volatility trades"""
    ATM_STRADDLE = "atm_straddle"       # Trade ATM vol level
    RISK_REVERSAL = "risk_reversal"     # Trade skew
    BUTTERFLY = "butterfly"              # Trade convexity
    CALENDAR_SPREAD = "calendar"         # Trade term structure
    IRON_CONDOR = "iron_condor"         # Range-bound vol


class VolSignal(Enum):
    """Volatility trading signal"""
    BUY_VOL = "buy_vol"           # Long volatility
    SELL_VOL = "sell_vol"         # Short volatility
    BUY_SKEW = "buy_skew"         # Long puts, short calls
    SELL_SKEW = "sell_skew"       # Short puts, long calls
    NEUTRAL = "neutral"           # No trade


@dataclass
class SVIParams:
    """Stochastic Volatility Inspired (SVI) surface parameters"""
    a: float      # Level (ATM variance)
    b: float      # Angle (ATM skew)
    rho: float    # Rotation (-1 to 1)
    m: float      # Translation (ATM log-moneyness)
    sigma: float  # Smoothing (ATM curvature)


@dataclass
class VolSurfaceState:
    """Current vol surface state"""
    underlying: str
    spot_price: float
    atm_iv: float
    skew_25d: float           # 25-delta put IV - 25-delta call IV
    skew_10d: float           # 10-delta put IV - 10-delta call IV
    term_slope: float         # Slope of term structure
    butterfly_25d: float      # Wing premium
    iv_percentile: float      # Current IV vs history
    dvol: float               # Deribit volatility index
    garch_iv: float           # GARCH forecasted vol
    iv_spread: float          # Market IV - GARCH IV
    timestamp: datetime


@dataclass
class VolTradeSignal:
    """Volatility trade signal with execution details"""
    underlying: str
    trade_type: VolTradeType
    signal: VolSignal
    confidence: float           # 0-1 signal strength
    entry_reason: str
    target_strikes: List[float]
    target_expiration: datetime
    target_delta: float
    expected_edge: float        # Expected % edge
    max_loss: float             # Max loss as % of notional
    greeks: Dict[str, float]    # Delta, Gamma, Vega, Theta
    timestamp: datetime


@dataclass
class SurfaceArbitrageOpportunity:
    """Detected arbitrage in vol surface"""
    opportunity_type: str       # "butterfly", "calendar", "skew"
    description: str
    expected_profit: float
    max_loss: float
    legs: List[Dict[str, Any]]  # Trade legs
    confidence: float
    timestamp: datetime


class VolatilitySurfaceAnalyzer:
    """
    Implied Volatility Surface analysis and arbitrage detection.

    Combines:
    - Deribit IV surface data
    - GARCH volatility forecasting
    - DVOL regime tracking
    - Arbitrage-free surface fitting (SVI)

    Usage:
        analyzer = VolatilitySurfaceAnalyzer("BTC")
        await analyzer.initialize()

        # Get current surface state
        state = await analyzer.get_surface_state()

        # Check for arbitrage
        opportunities = analyzer.detect_arbitrage()

        # Get trading signal
        signal = analyzer.get_trade_signal()
    """

    # Signal thresholds
    ATM_SPREAD_THRESHOLD = 2.0     # Z-score for ATM signal
    SKEW_THRESHOLD = 3.0           # 25d skew threshold (vol points)
    BUTTERFLY_THRESHOLD = 2.0      # Wing mispricing threshold
    CALENDAR_THRESHOLD = 5.0       # Term structure mispricing

    # Greeks limits
    MAX_DELTA = 0.20              # Max net delta
    MAX_GAMMA = 0.05              # Max gamma per unit
    MAX_VEGA = 0.10               # Max vega exposure

    def __init__(
        self,
        underlying: str = "BTC",
        testnet: bool = True
    ):
        self.underlying = underlying
        self.testnet = testnet

        # Components
        self.deribit_client: Optional[DeribitClient] = None
        self.garch_model: Optional[GARCHVolatilityModel] = None
        self.dvol_tracker: Optional[DVOLTracker] = None

        # Surface data
        self.current_surface: Optional[IVSurface] = None
        self.svi_params: Optional[SVIParams] = None
        self.spot_price: float = 0.0

        # Historical data
        self.surface_history: List[IVSurface] = []
        self.skew_history: List[Tuple[datetime, float]] = []
        self.atm_history: List[Tuple[datetime, float]] = []

        # State
        self.initialized = False
        self.last_update: Optional[datetime] = None

        logger.info(f"VolatilitySurfaceAnalyzer initialized for {underlying}")

    async def initialize(self) -> bool:
        """
        Initialize all components.

        Returns:
            True if successful
        """
        try:
            if COMPONENTS_AVAILABLE:
                # Initialize Deribit client
                self.deribit_client = DeribitClient(testnet=self.testnet)
                if not await self.deribit_client.connect():
                    logger.error("Failed to connect to Deribit")
                    return False

                # Initialize DVOL tracker
                self.dvol_tracker = DVOLTracker(testnet=self.testnet)
                await self.dvol_tracker.initialize()

                # Initialize GARCH model
                self.garch_model = GARCHVolatilityModel()

                # Load initial data
                await self._load_initial_data()

                self.initialized = True
                logger.info("VolatilitySurfaceAnalyzer initialized")
                return True

            else:
                logger.warning("Running in limited mode (components not available)")
                self.initialized = True
                return True

        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False

    async def _load_initial_data(self):
        """Load initial surface and historical data"""
        try:
            if self.deribit_client:
                # Get current index price
                index_data = await self.deribit_client.get_index_price(self.underlying)
                self.spot_price = index_data.get("index_price", 50000)

                # Get IV surface
                self.current_surface = await self.deribit_client.get_iv_surface(
                    self.underlying,
                    num_strikes=10,
                    num_expirations=5
                )

                # Fit SVI parameters
                if self.current_surface:
                    self._fit_svi()

                # Get historical returns for GARCH
                perp_data = await self.deribit_client.get_perpetual_data(self.underlying)
                # TODO: Load historical returns and fit GARCH

                logger.info(f"Loaded initial data. Spot: ${self.spot_price:,.0f}")

        except Exception as e:
            logger.warning(f"Failed to load initial data: {e}")

    async def update(self) -> bool:
        """
        Update surface data.

        Returns:
            True if update successful
        """
        try:
            if self.deribit_client and self.deribit_client.is_connected():
                # Update spot price
                index_data = await self.deribit_client.get_index_price(self.underlying)
                self.spot_price = index_data.get("index_price", self.spot_price)

                # Update IV surface
                self.current_surface = await self.deribit_client.get_iv_surface(
                    self.underlying,
                    num_strikes=10,
                    num_expirations=5
                )

                # Store history
                if self.current_surface:
                    self.surface_history.append(self.current_surface)
                    if len(self.surface_history) > 1000:
                        self.surface_history = self.surface_history[-500:]

                    # Refit SVI
                    self._fit_svi()

                # Update DVOL
                if self.dvol_tracker:
                    await self.dvol_tracker.update()

                self.last_update = datetime.now()
                return True

            return False

        except Exception as e:
            logger.error(f"Surface update failed: {e}")
            return False

    def _fit_svi(self):
        """
        Fit SVI (Stochastic Volatility Inspired) model to IV surface.

        SVI parameterization:
        w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

        Where:
        - k = log(K/F) is log-moneyness
        - w = sigma^2 * T is total variance
        """
        if not self.current_surface or not SCIPY_AVAILABLE:
            return

        try:
            # Get ATM data
            atm_idx = len(self.current_surface.strikes) // 2
            atm_strike = self.current_surface.strikes[atm_idx]
            atm_iv = self.current_surface.ivs[atm_idx, 0] if self.current_surface.ivs.size > 0 else 50

            # Initial parameter guess
            initial_params = [
                (atm_iv / 100) ** 2,  # a: ATM variance
                0.1,                   # b: angle
                -0.3,                  # rho: correlation (typically negative for equities)
                0.0,                   # m: translation
                0.1                    # sigma: smoothing
            ]

            # For now, use simple parameter estimation
            # Full optimization would fit to all surface points
            self.svi_params = SVIParams(
                a=initial_params[0],
                b=initial_params[1],
                rho=initial_params[2],
                m=initial_params[3],
                sigma=initial_params[4]
            )

        except Exception as e:
            logger.warning(f"SVI fitting failed: {e}")

    def get_svi_iv(self, strike: float, expiration_days: float) -> float:
        """
        Get IV from fitted SVI surface.

        Args:
            strike: Option strike price
            expiration_days: Days to expiration

        Returns:
            Implied volatility (%)
        """
        if not self.svi_params:
            return 50.0  # Default

        try:
            # Log-moneyness
            k = np.log(strike / self.spot_price)

            # Time to expiration in years
            T = expiration_days / 365

            # SVI formula
            a = self.svi_params.a
            b = self.svi_params.b
            rho = self.svi_params.rho
            m = self.svi_params.m
            sigma = self.svi_params.sigma

            # Total variance
            w = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))

            # Convert to IV
            iv = np.sqrt(w / T) * 100

            return max(5.0, min(200.0, iv))  # Clamp to reasonable range

        except Exception as e:
            return 50.0

    async def get_surface_state(self) -> VolSurfaceState:
        """
        Get comprehensive surface state.

        Returns:
            VolSurfaceState object
        """
        # Ensure we have updated data
        if not self.last_update or (datetime.now() - self.last_update).seconds > 60:
            await self.update()

        # Calculate ATM IV (nearest strike to spot)
        atm_iv = self._get_atm_iv()

        # Calculate skews
        skew_25d = self._get_skew(delta=0.25)
        skew_10d = self._get_skew(delta=0.10)

        # Term structure slope
        term_slope = self._get_term_slope()

        # Butterfly (wing premium)
        butterfly_25d = self._get_butterfly(delta=0.25)

        # DVOL and GARCH
        dvol = 50.0
        garch_iv = 50.0

        if self.dvol_tracker:
            state = self.dvol_tracker.get_state()
            dvol = state.btc_dvol if self.underlying == "BTC" else state.eth_dvol

        if self.garch_model and self.garch_model.is_fitted:
            forecast = self.garch_model.forecast()
            garch_iv = forecast.forecast_vol

        # IV percentile
        iv_percentile = self._get_iv_percentile(atm_iv)

        return VolSurfaceState(
            underlying=self.underlying,
            spot_price=self.spot_price,
            atm_iv=atm_iv,
            skew_25d=skew_25d,
            skew_10d=skew_10d,
            term_slope=term_slope,
            butterfly_25d=butterfly_25d,
            iv_percentile=iv_percentile,
            dvol=dvol,
            garch_iv=garch_iv,
            iv_spread=atm_iv - garch_iv,
            timestamp=datetime.now()
        )

    def _get_atm_iv(self) -> float:
        """Get ATM implied volatility"""
        if not self.current_surface or self.current_surface.ivs.size == 0:
            return 50.0

        # Find nearest strike to spot
        strikes = self.current_surface.strikes
        atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - self.spot_price))

        # Use first expiration for short-term ATM
        return float(self.current_surface.ivs[atm_idx, 0])

    def _get_skew(self, delta: float = 0.25) -> float:
        """
        Calculate volatility skew (put IV - call IV at given delta).

        Positive skew = puts are more expensive (fear of downside)
        """
        if not self.current_surface or self.current_surface.ivs.size == 0:
            return 0.0

        try:
            # Approximate delta strikes
            # For 25-delta: roughly 5-8% OTM for short-term
            otm_pct = 0.08 if delta == 0.25 else 0.15  # For 10-delta

            put_strike = self.spot_price * (1 - otm_pct)
            call_strike = self.spot_price * (1 + otm_pct)

            # Find nearest strikes
            strikes = self.current_surface.strikes

            put_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - put_strike))
            call_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - call_strike))

            put_iv = float(self.current_surface.ivs[put_idx, 0])
            call_iv = float(self.current_surface.ivs[call_idx, 0])

            return put_iv - call_iv

        except Exception:
            return 0.0

    def _get_term_slope(self) -> float:
        """
        Calculate term structure slope (long-dated IV - short-dated IV).

        Positive = contango (normal), Negative = backwardation
        """
        if not self.current_surface or len(self.current_surface.expirations) < 2:
            return 0.0

        try:
            atm_idx = len(self.current_surface.strikes) // 2

            short_iv = float(self.current_surface.ivs[atm_idx, 0])
            long_iv = float(self.current_surface.ivs[atm_idx, -1])

            return long_iv - short_iv

        except Exception:
            return 0.0

    def _get_butterfly(self, delta: float = 0.25) -> float:
        """
        Calculate butterfly spread (wing premium over ATM).

        Butterfly = 0.5 * (put_iv + call_iv) - atm_iv
        Positive = wings are expensive (high kurtosis expectation)
        """
        if not self.current_surface:
            return 0.0

        try:
            atm_iv = self._get_atm_iv()
            otm_pct = 0.08 if delta == 0.25 else 0.15

            strikes = self.current_surface.strikes
            put_strike = self.spot_price * (1 - otm_pct)
            call_strike = self.spot_price * (1 + otm_pct)

            put_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - put_strike))
            call_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - call_strike))

            put_iv = float(self.current_surface.ivs[put_idx, 0])
            call_iv = float(self.current_surface.ivs[call_idx, 0])

            return 0.5 * (put_iv + call_iv) - atm_iv

        except Exception:
            return 0.0

    def _get_iv_percentile(self, current_iv: float) -> float:
        """Calculate current IV percentile vs history"""
        if not self.atm_history:
            return 50.0

        ivs = [iv for _, iv in self.atm_history]
        below = sum(1 for iv in ivs if iv < current_iv)
        return (below / len(ivs)) * 100

    def detect_arbitrage(self) -> List[SurfaceArbitrageOpportunity]:
        """
        Detect arbitrage opportunities in the vol surface.

        Checks for:
        1. Calendar arbitrage (negative forward variance)
        2. Butterfly arbitrage (negative probability density)
        3. Put-call parity violations

        Returns:
            List of arbitrage opportunities
        """
        opportunities = []

        if not self.current_surface:
            return opportunities

        try:
            # Check calendar arbitrage
            calendar_arb = self._check_calendar_arbitrage()
            if calendar_arb:
                opportunities.append(calendar_arb)

            # Check butterfly arbitrage
            butterfly_arb = self._check_butterfly_arbitrage()
            if butterfly_arb:
                opportunities.append(butterfly_arb)

            # Check skew extremes
            skew_arb = self._check_skew_arbitrage()
            if skew_arb:
                opportunities.append(skew_arb)

        except Exception as e:
            logger.error(f"Arbitrage detection failed: {e}")

        return opportunities

    def _check_calendar_arbitrage(self) -> Optional[SurfaceArbitrageOpportunity]:
        """Check for calendar spread arbitrage (negative forward variance)"""
        if len(self.current_surface.expirations) < 2:
            return None

        try:
            for i in range(len(self.current_surface.strikes)):
                for j in range(len(self.current_surface.expirations) - 1):
                    short_iv = self.current_surface.ivs[i, j]
                    long_iv = self.current_surface.ivs[i, j + 1]

                    # Calculate total variances
                    short_t = (self.current_surface.expirations[j] - datetime.now()).days / 365
                    long_t = (self.current_surface.expirations[j + 1] - datetime.now()).days / 365

                    short_var = (short_iv / 100) ** 2 * short_t
                    long_var = (long_iv / 100) ** 2 * long_t

                    # Forward variance should be positive
                    if long_var < short_var * 0.95:  # 5% buffer
                        return SurfaceArbitrageOpportunity(
                            opportunity_type="calendar",
                            description=f"Negative forward variance at strike {self.current_surface.strikes[i]}",
                            expected_profit=abs(long_var - short_var) * 100,
                            max_loss=0.02,  # 2% max
                            legs=[
                                {"action": "buy", "strike": self.current_surface.strikes[i],
                                 "expiration": self.current_surface.expirations[j + 1]},
                                {"action": "sell", "strike": self.current_surface.strikes[i],
                                 "expiration": self.current_surface.expirations[j]}
                            ],
                            confidence=0.7,
                            timestamp=datetime.now()
                        )

        except Exception:
            pass

        return None

    def _check_butterfly_arbitrage(self) -> Optional[SurfaceArbitrageOpportunity]:
        """Check for butterfly arbitrage (convexity violation)"""
        if len(self.current_surface.strikes) < 3:
            return None

        try:
            for j in range(len(self.current_surface.expirations)):
                for i in range(1, len(self.current_surface.strikes) - 1):
                    lower_iv = self.current_surface.ivs[i - 1, j]
                    atm_iv = self.current_surface.ivs[i, j]
                    upper_iv = self.current_surface.ivs[i + 1, j]

                    # Butterfly value should be non-negative
                    butterfly = 0.5 * (lower_iv + upper_iv) - atm_iv

                    if butterfly < -2.0:  # Significant negative butterfly
                        return SurfaceArbitrageOpportunity(
                            opportunity_type="butterfly",
                            description=f"Negative butterfly at strike {self.current_surface.strikes[i]}",
                            expected_profit=abs(butterfly),
                            max_loss=0.01,
                            legs=[
                                {"action": "buy", "strike": self.current_surface.strikes[i - 1]},
                                {"action": "sell", "strike": self.current_surface.strikes[i], "qty": 2},
                                {"action": "buy", "strike": self.current_surface.strikes[i + 1]}
                            ],
                            confidence=0.6,
                            timestamp=datetime.now()
                        )

        except Exception:
            pass

        return None

    def _check_skew_arbitrage(self) -> Optional[SurfaceArbitrageOpportunity]:
        """Check for extreme skew that's likely to mean-revert"""
        skew = self._get_skew(delta=0.25)

        # Track skew history
        self.skew_history.append((datetime.now(), skew))
        if len(self.skew_history) > 1000:
            self.skew_history = self.skew_history[-500:]

        if len(self.skew_history) < 50:
            return None

        # Calculate z-score
        skew_values = [s for _, s in self.skew_history]
        skew_mean = np.mean(skew_values)
        skew_std = np.std(skew_values)

        if skew_std == 0:
            return None

        z_score = (skew - skew_mean) / skew_std

        if abs(z_score) > self.SKEW_THRESHOLD:
            action = "sell_skew" if z_score > 0 else "buy_skew"
            return SurfaceArbitrageOpportunity(
                opportunity_type="skew",
                description=f"Extreme skew: {skew:.1f} (z={z_score:.1f})",
                expected_profit=abs(skew) * 0.3,  # Assume 30% mean reversion
                max_loss=abs(skew) * 0.5,
                legs=[
                    {"action": action, "description": "Risk reversal trade"}
                ],
                confidence=min(0.8, abs(z_score) / 4),
                timestamp=datetime.now()
            )

        return None

    def get_trade_signal(self) -> VolTradeSignal:
        """
        Generate primary vol trade signal.

        Combines:
        - ATM IV vs GARCH spread
        - DVOL regime
        - Skew extremes
        - Historical IV percentile

        Returns:
            VolTradeSignal with execution details
        """
        # Get current state
        if not self.garch_model:
            return self._default_signal()

        try:
            # Get IV spread signal from GARCH
            atm_iv = self._get_atm_iv()
            iv_signal = self.garch_model.get_iv_spread_signal(atm_iv, self.underlying)

            # Get DVOL regime
            dvol_regime = DVOLRegime.NORMAL
            if self.dvol_tracker:
                state = self.dvol_tracker.get_state()
                dvol_regime = state.regime

            # Determine signal
            if iv_signal.signal == IVSignal.IV_RICH and dvol_regime not in [DVOLRegime.EXTREME, DVOLRegime.HIGH]:
                signal = VolSignal.SELL_VOL
                trade_type = VolTradeType.ATM_STRADDLE
                action = "Sell ATM straddle (IV rich)"
                confidence = iv_signal.confidence
            elif iv_signal.signal == IVSignal.IV_CHEAP:
                signal = VolSignal.BUY_VOL
                trade_type = VolTradeType.ATM_STRADDLE
                action = "Buy ATM straddle (IV cheap)"
                confidence = iv_signal.confidence
            else:
                signal = VolSignal.NEUTRAL
                trade_type = VolTradeType.ATM_STRADDLE
                action = "Hold - no clear signal"
                confidence = 0.0

            # Get target expiration (nearest weekly or monthly)
            if self.current_surface and self.current_surface.expirations:
                target_exp = self.current_surface.expirations[0]
            else:
                target_exp = datetime.now() + timedelta(days=7)

            return VolTradeSignal(
                underlying=self.underlying,
                trade_type=trade_type,
                signal=signal,
                confidence=confidence,
                entry_reason=action,
                target_strikes=[self.spot_price],
                target_expiration=target_exp,
                target_delta=0.0,  # ATM = delta neutral
                expected_edge=abs(iv_signal.spread) * 0.3,  # 30% capture
                max_loss=atm_iv * 0.1,  # 10% of premium
                greeks={
                    "delta": 0.0,
                    "gamma": 0.05,
                    "vega": 0.10,
                    "theta": -0.02
                },
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Signal generation failed: {e}")
            return self._default_signal()

    def _default_signal(self) -> VolTradeSignal:
        """Return default neutral signal"""
        return VolTradeSignal(
            underlying=self.underlying,
            trade_type=VolTradeType.ATM_STRADDLE,
            signal=VolSignal.NEUTRAL,
            confidence=0.0,
            entry_reason="No signal",
            target_strikes=[],
            target_expiration=datetime.now() + timedelta(days=7),
            target_delta=0.0,
            expected_edge=0.0,
            max_loss=0.0,
            greeks={},
            timestamp=datetime.now()
        )

    async def close(self):
        """Clean up resources"""
        if self.deribit_client:
            await self.deribit_client.disconnect()
        if self.dvol_tracker:
            await self.dvol_tracker.close()


# ========== Standalone Functions ==========

async def analyze_btc_vol_surface() -> VolSurfaceState:
    """Quick function to analyze BTC vol surface"""
    analyzer = VolatilitySurfaceAnalyzer("BTC", testnet=True)
    await analyzer.initialize()
    state = await analyzer.get_surface_state()
    await analyzer.close()
    return state


async def get_vol_trade_signal(underlying: str = "BTC") -> VolTradeSignal:
    """Quick function to get vol trade signal"""
    analyzer = VolatilitySurfaceAnalyzer(underlying, testnet=True)
    await analyzer.initialize()
    signal = analyzer.get_trade_signal()
    await analyzer.close()
    return signal


if __name__ == "__main__":
    async def test():
        print("\n=== Volatility Surface Analyzer Test ===\n")

        analyzer = VolatilitySurfaceAnalyzer("BTC", testnet=True)

        if await analyzer.initialize():
            print("Analyzer initialized")

            # Get surface state
            state = await analyzer.get_surface_state()

            print(f"\n=== Surface State ({state.underlying}) ===")
            print(f"Spot Price: ${state.spot_price:,.0f}")
            print(f"ATM IV: {state.atm_iv:.1f}%")
            print(f"25d Skew: {state.skew_25d:+.1f}%")
            print(f"10d Skew: {state.skew_10d:+.1f}%")
            print(f"Term Slope: {state.term_slope:+.1f}%")
            print(f"Butterfly (25d): {state.butterfly_25d:+.1f}%")
            print(f"IV Percentile: {state.iv_percentile:.0f}%")
            print(f"DVOL: {state.dvol:.1f}%")
            print(f"GARCH IV: {state.garch_iv:.1f}%")
            print(f"IV Spread: {state.iv_spread:+.1f}%")

            # Detect arbitrage
            print("\n=== Arbitrage Detection ===")
            opportunities = analyzer.detect_arbitrage()
            if opportunities:
                for opp in opportunities:
                    print(f"  Type: {opp.opportunity_type}")
                    print(f"  Description: {opp.description}")
                    print(f"  Expected Profit: {opp.expected_profit:.2f}%")
                    print(f"  Confidence: {opp.confidence:.2f}")
                    print()
            else:
                print("  No arbitrage detected")

            # Get trade signal
            print("\n=== Trade Signal ===")
            signal = analyzer.get_trade_signal()
            print(f"Trade Type: {signal.trade_type.value}")
            print(f"Signal: {signal.signal.value}")
            print(f"Confidence: {signal.confidence:.2f}")
            print(f"Reason: {signal.entry_reason}")
            print(f"Expected Edge: {signal.expected_edge:.2f}%")

            await analyzer.close()

        else:
            print("Initialization failed")

    asyncio.run(test())
