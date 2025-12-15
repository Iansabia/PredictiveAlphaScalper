"""
DVOL Tracker - Real-time Deribit Volatility Index monitoring for crypto trading.

DVOL is the crypto equivalent of VIX - measures 30-day implied volatility from option prices.
Critical for crypto trading safety and position sizing.

Thresholds (based on historical BTC DVOL):
- DVOL > 100: EXTREME - Block new positions, reduce size by 75%
- DVOL 80-100: HIGH - Caution zone, reduce size by 50%
- DVOL 50-80: ELEVATED - Slightly reduce size by 25%
- DVOL 30-50: NORMAL - Standard position sizing
- DVOL < 30: LOW VOL - Can increase size, but watch for spike

Author: PredictiveAlpha Team
"""

import os
import asyncio
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Deque, Dict, Callable
from collections import deque
from dataclasses import dataclass
from enum import Enum
from loguru import logger
import numpy as np

# Optional: Use Deribit client for direct data
try:
    from src.trading.deribit_client import DeribitClient, DVOLData
    DERIBIT_AVAILABLE = True
except ImportError:
    DERIBIT_AVAILABLE = False
    logger.warning("Deribit client not available. Using fallback DVOL estimation.")


class DVOLRegime(Enum):
    """Market volatility regime based on DVOL"""
    EXTREME = "extreme"  # >100 - Crisis mode
    HIGH = "high"        # 80-100 - High fear
    ELEVATED = "elevated"  # 50-80 - Elevated caution
    NORMAL = "normal"    # 30-50 - Normal trading
    LOW = "low"          # <30 - Complacency risk


@dataclass
class DVOLState:
    """Current DVOL market state"""
    btc_dvol: float
    eth_dvol: float
    regime: DVOLRegime
    percentile_30d: float  # Current vs 30-day percentile
    change_1h: float       # % change last hour
    change_24h: float      # % change last 24h
    is_spiking: bool       # Rapid increase detected
    confidence_multiplier: float  # Position sizing factor
    timestamp: datetime


class DVOLTracker:
    """
    Real-time DVOL (Deribit Volatility Index) tracking for crypto trading.

    DVOL represents 30-day implied volatility from BTC/ETH options.
    It's the crypto market's fear gauge, similar to VIX for equities.

    Usage:
        tracker = DVOLTracker()
        await tracker.initialize()

        state = tracker.get_state()
        if state.regime == DVOLRegime.EXTREME:
            # Reduce position sizes or block trading
            pass

        # Get position sizing adjustment
        multiplier = tracker.get_confidence_multiplier()  # 0.0 to 1.0
    """

    # DVOL Thresholds (based on historical BTC DVOL distribution)
    DVOL_EXTREME = 100.0    # Crisis mode (block new positions)
    DVOL_HIGH = 80.0        # High fear (reduce size 50%)
    DVOL_ELEVATED = 50.0    # Elevated (reduce size 25%)
    DVOL_NORMAL = 30.0      # Normal trading

    # Spike detection
    SPIKE_THRESHOLD = 0.15   # 15% increase in 1 hour = spike
    RAPID_CHANGE_THRESHOLD = 0.08  # 8% in 15 minutes

    def __init__(
        self,
        deribit_api_key: Optional[str] = None,
        deribit_api_secret: Optional[str] = None,
        testnet: bool = True,
        history_length: int = 1000,
        update_interval_seconds: int = 30
    ):
        self.deribit_api_key = deribit_api_key or os.getenv("DERIBIT_API_KEY")
        self.deribit_api_secret = deribit_api_secret or os.getenv("DERIBIT_API_SECRET")
        self.testnet = testnet

        # Deribit client (optional, for direct API access)
        self.deribit_client: Optional[DeribitClient] = None

        # DVOL history for analysis
        self.btc_dvol_history: Deque[Tuple[datetime, float]] = deque(maxlen=history_length)
        self.eth_dvol_history: Deque[Tuple[datetime, float]] = deque(maxlen=history_length)

        # Current state
        self.current_btc_dvol: float = 50.0  # Default to normal
        self.current_eth_dvol: float = 50.0
        self.last_update: Optional[datetime] = None
        self.update_interval = timedelta(seconds=update_interval_seconds)

        # 30-day history for percentile calculation
        self.btc_dvol_30d: List[float] = []
        self.eth_dvol_30d: List[float] = []

        # Callback subscriptions for real-time updates
        self._callbacks: List[Callable] = []

        # Connected flag
        self.connected = False

        logger.info(f"DVOLTracker initialized (testnet={testnet})")

    async def initialize(self) -> bool:
        """
        Initialize DVOL tracker with Deribit connection.

        Returns:
            True if successfully connected
        """
        if not DERIBIT_AVAILABLE:
            logger.warning("Deribit client not available. Using estimated DVOL values.")
            self.connected = False
            return False

        try:
            self.deribit_client = DeribitClient(
                api_key=self.deribit_api_key,
                api_secret=self.deribit_api_secret,
                testnet=self.testnet
            )

            if await self.deribit_client.connect():
                self.connected = True

                # Load historical data
                await self._load_30d_history()

                # Initial update
                await self.update()

                logger.info("DVOLTracker connected to Deribit")
                return True

            return False

        except Exception as e:
            logger.error(f"Failed to initialize DVOLTracker: {e}")
            return False

    async def _load_30d_history(self):
        """Load 30 days of DVOL history for percentile calculation"""
        if not self.deribit_client:
            return

        try:
            # Get BTC DVOL history
            btc_history = await self.deribit_client.get_dvol_history("BTC", days=30)
            if not btc_history.empty:
                self.btc_dvol_30d = btc_history["close"].tolist()
                logger.info(f"Loaded {len(self.btc_dvol_30d)} days of BTC DVOL history")

            # Get ETH DVOL history
            eth_history = await self.deribit_client.get_dvol_history("ETH", days=30)
            if not eth_history.empty:
                self.eth_dvol_30d = eth_history["close"].tolist()
                logger.info(f"Loaded {len(self.eth_dvol_30d)} days of ETH DVOL history")

        except Exception as e:
            logger.warning(f"Failed to load DVOL history: {e}")

    async def update(self) -> Tuple[float, float]:
        """
        Fetch current DVOL levels.

        Returns:
            Tuple of (btc_dvol, eth_dvol)
        """
        try:
            # Check if update is needed
            if self.last_update and datetime.now() - self.last_update < self.update_interval:
                return self.current_btc_dvol, self.current_eth_dvol

            if self.deribit_client and self.connected:
                # Get live DVOL from Deribit
                btc_dvol_data = await self.deribit_client.get_dvol("BTC")
                eth_dvol_data = await self.deribit_client.get_dvol("ETH")

                self.current_btc_dvol = btc_dvol_data.value
                self.current_eth_dvol = eth_dvol_data.value

            else:
                # Fallback: estimate from external source or use default
                # In production, could use CCXT to fetch from exchange
                logger.debug("Using cached DVOL values (no Deribit connection)")

            # Store in history
            now = datetime.now()
            self.btc_dvol_history.append((now, self.current_btc_dvol))
            self.eth_dvol_history.append((now, self.current_eth_dvol))
            self.last_update = now

            logger.debug(f"DVOL updated: BTC={self.current_btc_dvol:.1f}, ETH={self.current_eth_dvol:.1f}")

            # Notify callbacks
            state = self.get_state()
            for callback in self._callbacks:
                try:
                    await callback(state)
                except Exception as e:
                    logger.error(f"DVOL callback error: {e}")

            return self.current_btc_dvol, self.current_eth_dvol

        except Exception as e:
            logger.warning(f"DVOL update failed: {e}")
            return self.current_btc_dvol, self.current_eth_dvol

    def get_regime(self, dvol: Optional[float] = None) -> DVOLRegime:
        """
        Determine current volatility regime based on DVOL.

        Args:
            dvol: Optional DVOL value (defaults to BTC DVOL)

        Returns:
            DVOLRegime enum
        """
        dvol = dvol or self.current_btc_dvol

        if dvol >= self.DVOL_EXTREME:
            return DVOLRegime.EXTREME
        elif dvol >= self.DVOL_HIGH:
            return DVOLRegime.HIGH
        elif dvol >= self.DVOL_ELEVATED:
            return DVOLRegime.ELEVATED
        elif dvol >= self.DVOL_NORMAL:
            return DVOLRegime.NORMAL
        else:
            return DVOLRegime.LOW

    def get_percentile(self, underlying: str = "BTC") -> float:
        """
        Calculate current DVOL percentile vs 30-day history.

        Args:
            underlying: "BTC" or "ETH"

        Returns:
            Percentile (0-100) where higher = more volatile than usual
        """
        history = self.btc_dvol_30d if underlying == "BTC" else self.eth_dvol_30d
        current = self.current_btc_dvol if underlying == "BTC" else self.current_eth_dvol

        if not history:
            return 50.0  # Default to middle

        below_count = sum(1 for v in history if v < current)
        percentile = (below_count / len(history)) * 100
        return percentile

    def get_change_1h(self, underlying: str = "BTC") -> float:
        """Get DVOL change over last hour as percentage"""
        history = self.btc_dvol_history if underlying == "BTC" else self.eth_dvol_history
        current = self.current_btc_dvol if underlying == "BTC" else self.current_eth_dvol

        if len(history) < 2:
            return 0.0

        one_hour_ago = datetime.now() - timedelta(hours=1)

        for ts, dvol in history:
            if ts >= one_hour_ago:
                return ((current - dvol) / dvol) * 100 if dvol > 0 else 0.0

        return 0.0

    def get_change_24h(self, underlying: str = "BTC") -> float:
        """Get DVOL change over last 24 hours as percentage"""
        history = self.btc_dvol_30d if underlying == "BTC" else self.eth_dvol_30d
        current = self.current_btc_dvol if underlying == "BTC" else self.current_eth_dvol

        if not history:
            return 0.0

        # Use last value in 30d history as approximation
        prev_day = history[-1] if history else current
        return ((current - prev_day) / prev_day) * 100 if prev_day > 0 else 0.0

    def is_spiking(self, underlying: str = "BTC") -> bool:
        """
        Detect if DVOL is spiking rapidly.

        Returns:
            True if DVOL increased >15% in last hour
        """
        change = self.get_change_1h(underlying)
        return change > self.SPIKE_THRESHOLD * 100  # Convert to percentage

    def get_confidence_multiplier(self, underlying: str = "BTC") -> float:
        """
        Get position sizing multiplier based on DVOL.

        Returns:
            Multiplier (0.0 to 1.0) to apply to position sizes

        Usage:
            base_size = 1000
            adjusted_size = base_size * tracker.get_confidence_multiplier()
        """
        dvol = self.current_btc_dvol if underlying == "BTC" else self.current_eth_dvol
        regime = self.get_regime(dvol)

        # Base multiplier by regime
        multipliers = {
            DVOLRegime.EXTREME: 0.0,    # Block new positions
            DVOLRegime.HIGH: 0.25,      # 25% of normal size
            DVOLRegime.ELEVATED: 0.50,  # 50% of normal size
            DVOLRegime.NORMAL: 1.0,     # Full size
            DVOLRegime.LOW: 1.0         # Full size (but be cautious of spike)
        }

        base_multiplier = multipliers[regime]

        # Reduce further if spiking
        if self.is_spiking(underlying) and base_multiplier > 0:
            base_multiplier *= 0.5  # Cut in half during spike

        # Gradual reduction within regime
        if regime == DVOLRegime.HIGH:
            # Linear reduction from 0.25 at DVOL=80 to 0.0 at DVOL=100
            slope = (0.0 - 0.25) / (self.DVOL_EXTREME - self.DVOL_HIGH)
            base_multiplier = 0.25 + slope * (dvol - self.DVOL_HIGH)
            base_multiplier = max(0.0, base_multiplier)

        elif regime == DVOLRegime.ELEVATED:
            # Linear reduction from 0.75 at DVOL=50 to 0.25 at DVOL=80
            slope = (0.25 - 0.75) / (self.DVOL_HIGH - self.DVOL_ELEVATED)
            base_multiplier = 0.75 + slope * (dvol - self.DVOL_ELEVATED)
            base_multiplier = max(0.25, min(0.75, base_multiplier))

        return base_multiplier

    def get_state(self) -> DVOLState:
        """Get comprehensive current DVOL state"""
        # Use BTC as primary (most liquid)
        btc_dvol = self.current_btc_dvol

        return DVOLState(
            btc_dvol=self.current_btc_dvol,
            eth_dvol=self.current_eth_dvol,
            regime=self.get_regime(),
            percentile_30d=self.get_percentile("BTC"),
            change_1h=self.get_change_1h("BTC"),
            change_24h=self.get_change_24h("BTC"),
            is_spiking=self.is_spiking("BTC"),
            confidence_multiplier=self.get_confidence_multiplier("BTC"),
            timestamp=datetime.now()
        )

    def is_safe_for_trading(self, underlying: str = "BTC") -> Tuple[bool, str]:
        """
        Check if market conditions allow trading.

        Returns:
            (is_safe, reason)
        """
        state = self.get_state()

        # Extreme regime check
        if state.regime == DVOLRegime.EXTREME:
            return False, f"DVOL EXTREME ({state.btc_dvol:.1f} > {self.DVOL_EXTREME})"

        # Spiking check
        if state.is_spiking:
            return False, f"DVOL SPIKING (+{state.change_1h:.1f}% in 1h)"

        # High regime check (allow but warn)
        if state.regime == DVOLRegime.HIGH:
            return True, f"DVOL HIGH ({state.btc_dvol:.1f}) - Reduced sizing applied"

        # All clear
        return True, f"DVOL {state.regime.value} ({state.btc_dvol:.1f})"

    def register_callback(self, callback: Callable):
        """Register callback for DVOL updates"""
        self._callbacks.append(callback)

    async def start_streaming(self):
        """Start streaming DVOL updates via WebSocket"""
        if not self.deribit_client or not self.connected:
            logger.warning("Cannot stream: not connected to Deribit")
            return

        async def on_btc_dvol(data):
            self.current_btc_dvol = data.get("index_price", self.current_btc_dvol)
            self.btc_dvol_history.append((datetime.now(), self.current_btc_dvol))

        async def on_eth_dvol(data):
            self.current_eth_dvol = data.get("index_price", self.current_eth_dvol)
            self.eth_dvol_history.append((datetime.now(), self.current_eth_dvol))

        await self.deribit_client.subscribe_dvol("BTC", on_btc_dvol)
        await self.deribit_client.subscribe_dvol("ETH", on_eth_dvol)

        logger.info("DVOL streaming started")

    async def close(self):
        """Clean up resources"""
        if self.deribit_client:
            await self.deribit_client.disconnect()
        self.connected = False

    # ========== Analysis Methods ==========

    def get_term_structure(self) -> Dict[str, float]:
        """
        Estimate DVOL term structure from current data.

        Returns:
            Dict with estimated short/medium/long term vol
        """
        # DVOL is 30-day implied vol
        # We can estimate term structure using DVOL level
        base_dvol = self.current_btc_dvol

        return {
            "7d_implied": base_dvol * 1.1,   # Short-term usually higher
            "30d_implied": base_dvol,         # DVOL itself
            "90d_implied": base_dvol * 0.9,   # Long-term usually lower
            "365d_implied": base_dvol * 0.85  # Yearly even lower
        }

    def get_vol_risk_premium(self) -> float:
        """
        Estimate volatility risk premium.

        VRP = Implied Vol - Realized Vol
        Positive VRP = Options are overpriced (sell premium)
        Negative VRP = Options are underpriced (buy premium)

        Returns:
            Estimated VRP (DVOL - estimated realized vol)
        """
        # Estimate realized vol from DVOL history
        if len(self.btc_dvol_history) < 20:
            return 0.0

        # Use DVOL changes to estimate realized vol
        dvol_values = [v for _, v in list(self.btc_dvol_history)[-20:]]
        dvol_returns = np.diff(dvol_values) / dvol_values[:-1]

        realized_vol = np.std(dvol_returns) * np.sqrt(365) * 100

        # VRP approximation
        vrp = self.current_btc_dvol - realized_vol
        return vrp

    def get_regime_duration(self) -> timedelta:
        """
        Calculate how long we've been in current regime.

        Returns:
            Duration in current regime
        """
        current_regime = self.get_regime()

        for ts, dvol in reversed(list(self.btc_dvol_history)):
            past_regime = self.get_regime(dvol)
            if past_regime != current_regime:
                return datetime.now() - ts

        # If all history is same regime
        if self.btc_dvol_history:
            return datetime.now() - self.btc_dvol_history[0][0]

        return timedelta(0)


# ========== Standalone Functions ==========

async def get_current_dvol() -> DVOLState:
    """Quick function to get current DVOL state"""
    tracker = DVOLTracker(testnet=True)
    await tracker.initialize()
    state = tracker.get_state()
    await tracker.close()
    return state


async def is_crypto_safe_to_trade() -> Tuple[bool, str]:
    """Quick check if crypto market conditions are safe"""
    tracker = DVOLTracker(testnet=True)
    await tracker.initialize()
    result = tracker.is_safe_for_trading()
    await tracker.close()
    return result


if __name__ == "__main__":
    async def test():
        print("\n=== DVOL Tracker Test ===\n")

        tracker = DVOLTracker(testnet=True)

        if await tracker.initialize():
            print("Connected to Deribit")

            # Get current state
            state = tracker.get_state()

            print(f"\nBTC DVOL: {state.btc_dvol:.1f}%")
            print(f"ETH DVOL: {state.eth_dvol:.1f}%")
            print(f"Regime: {state.regime.value.upper()}")
            print(f"30d Percentile: {state.percentile_30d:.1f}%")
            print(f"1h Change: {state.change_1h:+.2f}%")
            print(f"24h Change: {state.change_24h:+.2f}%")
            print(f"Spiking: {state.is_spiking}")
            print(f"Position Size Multiplier: {state.confidence_multiplier:.2f}x")

            # Safety check
            safe, reason = tracker.is_safe_for_trading()
            print(f"\nSafe to Trade: {safe}")
            print(f"Reason: {reason}")

            # Term structure
            print("\nTerm Structure Estimate:")
            ts = tracker.get_term_structure()
            for period, vol in ts.items():
                print(f"  {period}: {vol:.1f}%")

            # VRP
            vrp = tracker.get_vol_risk_premium()
            print(f"\nVol Risk Premium: {vrp:+.1f}%")

            await tracker.close()

        else:
            print("Using offline mode (no Deribit connection)")

            # Still works with defaults
            state = tracker.get_state()
            print(f"BTC DVOL (default): {state.btc_dvol:.1f}%")
            print(f"Regime: {state.regime.value}")

    asyncio.run(test())
