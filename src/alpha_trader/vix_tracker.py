"""
VIX Tracker - Real-time VIX monitoring for DTE selection safety.

Critical for 0 DTE trade safety:
- VIX > 25: BLOCK 0 DTE entirely
- VIX 20-25: 0 DTE with reduced confidence
- VIX < 20: 0 DTE allowed in optimal time windows

Author: PredictiveAlpha Team
"""

import os
import asyncio
from datetime import datetime, timedelta
from typing import Optional, Tuple, List, Deque
from collections import deque
from dataclasses import dataclass
from loguru import logger

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame


@dataclass
class VIXState:
    """Current VIX market state"""
    level: float
    percentile_30d: float
    change_1h: float
    change_1d: float
    is_elevated: bool  # > 20
    is_extreme: bool   # > 25
    timestamp: datetime


class VIXTracker:
    """
    Real-time VIX level tracking for DTE selection safety.

    Uses VIXY (ProShares VIX Short-Term Futures ETF) as a proxy since
    Alpaca doesn't provide direct ^VIX data. VIXY closely tracks VIX movements.

    Safety thresholds:
    - VIX > 25: BLOCK 0 DTE entirely (extreme fear)
    - VIX 20-25: 0 DTE with caution (elevated)
    - VIX 15-20: Normal, 0 DTE allowed
    - VIX < 15: Optimal for 0 DTE (low fear)
    """

    # VIX thresholds
    VIX_EXTREME = 25.0      # Block 0 DTE
    VIX_ELEVATED = 20.0     # Caution zone
    VIX_NORMAL = 15.0       # Normal market

    # VIXY to VIX approximation factor
    # VIXY trades at roughly 1/10th of VIX level (e.g., VIXY ~14 when VIX ~14)
    # This varies with term structure, but is a reasonable approximation
    VIXY_TO_VIX_FACTOR = 1.0  # Direct mapping, VIXY ~ VIX

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        history_length: int = 1000,
        update_interval_seconds: int = 60
    ):
        self.api_key = api_key or os.getenv('ALPACA_API_KEY')
        self.secret_key = secret_key or os.getenv('ALPACA_SECRET_KEY')

        self.client = StockHistoricalDataClient(self.api_key, self.secret_key)

        # VIX history for percentile calculation
        self.vix_history: Deque[Tuple[datetime, float]] = deque(maxlen=history_length)

        # Current state
        self.current_vix: float = 15.0  # Default to normal
        self.last_update: Optional[datetime] = None
        self.update_interval = timedelta(seconds=update_interval_seconds)

        # 30-day history for percentile (loaded on first update)
        self.vix_30d_values: List[float] = []

        logger.info("VIXTracker initialized")

    async def update(self) -> float:
        """
        Fetch current VIX level from VIXY proxy.

        Returns:
            Current VIX level estimate
        """
        try:
            # Check if update is needed
            if self.last_update and datetime.now() - self.last_update < self.update_interval:
                return self.current_vix

            loop = asyncio.get_event_loop()

            # Fetch recent VIXY bars
            end = datetime.now()
            start = end - timedelta(hours=1)

            request = StockBarsRequest(
                symbol_or_symbols="VIXY",
                timeframe=TimeFrame.Minute,
                start=start,
                end=end,
            )

            bars = await loop.run_in_executor(
                None,
                self.client.get_stock_bars,
                request
            )

            if "VIXY" in bars.data and len(bars.data["VIXY"]) > 0:
                latest_bar = bars.data["VIXY"][-1]
                vixy_price = float(latest_bar.close)

                # Convert VIXY price to VIX estimate
                # VIXY roughly tracks VIX level
                self.current_vix = vixy_price * self.VIXY_TO_VIX_FACTOR

                # Store in history
                self.vix_history.append((datetime.now(), self.current_vix))
                self.last_update = datetime.now()

                logger.debug(f"VIX updated: {self.current_vix:.2f} (from VIXY={vixy_price:.2f})")

            return self.current_vix

        except Exception as e:
            logger.warning(f"VIX update failed: {e}, using last value {self.current_vix:.2f}")
            return self.current_vix

    async def load_30d_history(self):
        """Load 30 days of VIX history for percentile calculation"""
        try:
            loop = asyncio.get_event_loop()

            end = datetime.now()
            start = end - timedelta(days=30)

            request = StockBarsRequest(
                symbol_or_symbols="VIXY",
                timeframe=TimeFrame.Day,
                start=start,
                end=end,
            )

            bars = await loop.run_in_executor(
                None,
                self.client.get_stock_bars,
                request
            )

            if "VIXY" in bars.data:
                self.vix_30d_values = [
                    float(bar.close) * self.VIXY_TO_VIX_FACTOR
                    for bar in bars.data["VIXY"]
                ]
                logger.info(f"Loaded {len(self.vix_30d_values)} days of VIX history")

        except Exception as e:
            logger.warning(f"Failed to load VIX 30d history: {e}")

    def get_vix_percentile(self) -> float:
        """
        Calculate current VIX percentile vs 30-day history.

        Returns:
            Percentile (0-100) where higher = more fearful market
        """
        if not self.vix_30d_values:
            return 50.0  # Default to middle

        below_count = sum(1 for v in self.vix_30d_values if v < self.current_vix)
        percentile = (below_count / len(self.vix_30d_values)) * 100
        return percentile

    def get_vix_change_1h(self) -> float:
        """Get VIX change over last hour"""
        if len(self.vix_history) < 2:
            return 0.0

        # Find reading from ~1 hour ago
        one_hour_ago = datetime.now() - timedelta(hours=1)

        for ts, vix in self.vix_history:
            if ts >= one_hour_ago:
                return (self.current_vix - vix) / vix if vix > 0 else 0.0

        return 0.0

    def get_state(self) -> VIXState:
        """Get current VIX state summary"""
        return VIXState(
            level=self.current_vix,
            percentile_30d=self.get_vix_percentile(),
            change_1h=self.get_vix_change_1h(),
            change_1d=0.0,  # TODO: implement
            is_elevated=self.current_vix >= self.VIX_ELEVATED,
            is_extreme=self.current_vix >= self.VIX_EXTREME,
            timestamp=datetime.now()
        )

    def is_safe_for_0dte(self) -> Tuple[bool, str]:
        """
        Check if market conditions allow 0 DTE trades.

        Returns:
            (is_safe, reason)
        """
        state = self.get_state()

        # VIX extreme check
        if state.is_extreme:
            return False, f"VIX extreme ({state.level:.1f} > {self.VIX_EXTREME})"

        # VIX elevated check (warning but allow)
        if state.is_elevated:
            return True, f"VIX elevated ({state.level:.1f}) - proceed with caution"

        # VIX spiking check
        if state.change_1h > 0.10:  # VIX up 10%+ in last hour
            return False, f"VIX spiking (+{state.change_1h:.1%} in 1h)"

        # All clear
        return True, "VIX normal"

    def get_0dte_confidence_adjustment(self) -> float:
        """
        Get confidence adjustment factor for 0 DTE based on VIX.

        Returns:
            Multiplier (0.0 to 1.0) to apply to 0 DTE confidence
        """
        if self.current_vix >= self.VIX_EXTREME:
            return 0.0  # Block entirely
        elif self.current_vix >= self.VIX_ELEVATED:
            # Linear reduction from 1.0 at VIX=20 to 0.0 at VIX=25
            return max(0.0, 1.0 - (self.current_vix - self.VIX_ELEVATED) / (self.VIX_EXTREME - self.VIX_ELEVATED))
        elif self.current_vix >= self.VIX_NORMAL:
            return 0.9  # Slight reduction
        else:
            return 1.0  # Full confidence
