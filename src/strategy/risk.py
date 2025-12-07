from dataclasses import dataclass, field
from datetime import date
from typing import Optional, List
from collections import deque
import numpy as np


@dataclass
class TradeResult:
    """Record of a completed trade for win rate tracking."""
    pnl_pct: float
    is_winner: bool
    timestamp: date


@dataclass
class RiskManager:
    """
    Advanced Risk Manager with multiple position sizing methods.

    Features:
    - Risk-based position sizing (fixed fractional)
    - Kelly Criterion sizing (optimal based on win rate)
    - Dynamic sizing based on volatility
    - Daily loss limits
    - Drawdown-based position scaling
    - Trade history for adaptive sizing
    """

    risk_per_trade: float = 0.01      # 1% per trade (fixed fractional)
    max_daily_loss: float = 0.03      # 3% daily max

    # Dynamic sizing based on volatility
    dynamic_sizing: bool = True
    high_vol_risk_factor: float = 0.5  # Reduce size in high vol
    max_atr_pct: float = 0.0025        # Threshold for "high vol"

    # Kelly Criterion settings
    use_kelly: bool = False
    kelly_fraction: float = 0.5       # Use half-Kelly for safety
    min_trades_for_kelly: int = 30    # Minimum trades before using Kelly
    default_win_rate: float = 0.55    # Assumed win rate before enough data
    default_win_loss_ratio: float = 1.5  # Assumed avg win / avg loss

    # Drawdown scaling
    use_drawdown_scaling: bool = True
    max_drawdown_threshold: float = 0.05  # 5% drawdown triggers scaling
    drawdown_scale_factor: float = 0.5    # Reduce to 50% size at max DD

    # Internal state
    daily_pnl: float = field(default=0.0, init=False)
    trade_date: date = field(default=None, init=False)
    _trade_history: deque = field(default_factory=lambda: deque(maxlen=100), init=False)
    _peak_equity: float = field(default=0.0, init=False)
    _current_drawdown: float = field(default=0.0, init=False)
    
    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_loss: float,
        max_order_value: float = None,
        min_order_value: float = 10.0,
        current_atr_pct: float = None,
        signal_confidence: float = 1.0  # Signal quality (0-1)
    ) -> float:
        """
        Calculate position size using multiple methods.

        Methods applied in order:
        1. Base risk (fixed fractional or Kelly)
        2. Volatility adjustment
        3. Drawdown scaling
        4. Signal confidence adjustment
        5. Value constraints

        Args:
            equity: Current account equity
            entry_price: Entry price per unit
            stop_loss: Stop loss price
            max_order_value: Maximum order value (defaults to 95% of equity)
            min_order_value: Minimum order value (Alpaca requirement)
            current_atr_pct: Current ATR as percentage of price
            signal_confidence: Signal quality score (0-1)

        Returns:
            Number of shares/units to trade
        """
        # Update drawdown tracking
        self._update_drawdown(equity)

        # Step 1: Determine base risk per trade
        effective_risk = self._calculate_effective_risk()

        # Step 2: Volatility adjustment
        if self.dynamic_sizing and current_atr_pct is not None:
            if current_atr_pct > self.max_atr_pct:
                effective_risk *= self.high_vol_risk_factor

        # Step 3: Drawdown scaling
        if self.use_drawdown_scaling and self._current_drawdown > 0:
            dd_scale = self._calculate_drawdown_scale()
            effective_risk *= dd_scale

        # Step 4: Signal confidence adjustment (reduce size for low confidence signals)
        if signal_confidence < 1.0:
            # Scale linearly: 50% confidence = 75% size, 100% = 100%
            confidence_scale = 0.5 + (signal_confidence * 0.5)
            effective_risk *= confidence_scale

        # Calculate risk amount and position size
        risk_amount = equity * effective_risk
        price_risk = abs(entry_price - stop_loss)

        if price_risk == 0:
            return 0

        shares = risk_amount / price_risk

        # Apply value constraints
        if max_order_value is None:
            max_order_value = equity * 0.95

        order_value = shares * entry_price
        if order_value > max_order_value:
            shares = max_order_value / entry_price

        order_value = shares * entry_price
        if order_value < min_order_value:
            shares = min_order_value / entry_price

        final_order_value = shares * entry_price
        if final_order_value > equity * 0.95:
            return 0

        return shares

    def _calculate_effective_risk(self) -> float:
        """Calculate base risk using fixed fractional or Kelly criterion."""
        if not self.use_kelly or len(self._trade_history) < self.min_trades_for_kelly:
            return self.risk_per_trade

        # Calculate Kelly from trade history
        win_rate, win_loss_ratio = self._calculate_kelly_inputs()
        kelly_pct = self._kelly_criterion(win_rate, win_loss_ratio)

        # Apply fractional Kelly for safety
        kelly_risk = kelly_pct * self.kelly_fraction

        # Cap Kelly at 2x fixed risk to prevent over-betting
        return min(kelly_risk, self.risk_per_trade * 2)

    def _calculate_kelly_inputs(self) -> tuple[float, float]:
        """Calculate win rate and win/loss ratio from trade history."""
        if len(self._trade_history) == 0:
            return self.default_win_rate, self.default_win_loss_ratio

        winners = [t for t in self._trade_history if t.is_winner]
        losers = [t for t in self._trade_history if not t.is_winner]

        win_rate = len(winners) / len(self._trade_history)

        if len(winners) == 0 or len(losers) == 0:
            return win_rate, self.default_win_loss_ratio

        avg_win = np.mean([t.pnl_pct for t in winners])
        avg_loss = abs(np.mean([t.pnl_pct for t in losers]))

        if avg_loss == 0:
            return win_rate, self.default_win_loss_ratio

        win_loss_ratio = avg_win / avg_loss
        return win_rate, win_loss_ratio

    def _kelly_criterion(self, win_rate: float, win_loss_ratio: float) -> float:
        """
        Calculate Kelly Criterion percentage.

        Kelly % = W - (1-W)/R
        Where:
            W = Win rate (probability of winning)
            R = Win/Loss ratio (average win / average loss)

        Returns optimal bet size as fraction of bankroll.
        """
        if win_loss_ratio <= 0:
            return 0

        kelly = win_rate - ((1 - win_rate) / win_loss_ratio)

        # Kelly can be negative (don't bet) or very high (dangerous)
        return max(0, min(kelly, 0.25))  # Cap at 25%

    def _update_drawdown(self, equity: float):
        """Track peak equity and current drawdown."""
        if equity > self._peak_equity:
            self._peak_equity = equity
            self._current_drawdown = 0.0
        elif self._peak_equity > 0:
            self._current_drawdown = (self._peak_equity - equity) / self._peak_equity

    def _calculate_drawdown_scale(self) -> float:
        """
        Calculate position size scale factor based on drawdown.

        As drawdown increases toward max_drawdown_threshold,
        position size decreases toward drawdown_scale_factor.
        """
        if self._current_drawdown <= 0:
            return 1.0

        if self._current_drawdown >= self.max_drawdown_threshold:
            return self.drawdown_scale_factor

        # Linear scaling between 1.0 and drawdown_scale_factor
        dd_ratio = self._current_drawdown / self.max_drawdown_threshold
        return 1.0 - (dd_ratio * (1.0 - self.drawdown_scale_factor))
    
    def record_trade(self, pnl_pct: float):
        """
        Record a completed trade for Kelly criterion calculations.

        Args:
            pnl_pct: Trade P&L as percentage (e.g., 0.02 for 2% profit)
        """
        trade = TradeResult(
            pnl_pct=pnl_pct,
            is_winner=pnl_pct > 0,
            timestamp=date.today()
        )
        self._trade_history.append(trade)

    def update_daily_pnl(self, pnl: float):
        """Track daily P&L in absolute terms."""
        today = date.today()
        if self.trade_date != today:
            self.daily_pnl = 0
            self.trade_date = today
        self.daily_pnl += pnl

    def can_trade(self, equity: float) -> bool:
        """Check if daily loss limit allows trading."""
        if self.daily_pnl < 0:
            loss_pct = abs(self.daily_pnl) / equity
            if loss_pct >= self.max_daily_loss:
                return False
        return True

    def get_daily_pnl_pct(self, equity: float) -> float:
        """Get daily P&L as percentage."""
        return self.daily_pnl / equity if equity > 0 else 0

    def get_current_drawdown(self) -> float:
        """Get current drawdown as percentage."""
        return self._current_drawdown

    def get_kelly_stats(self) -> dict:
        """Get current Kelly criterion statistics."""
        win_rate, win_loss_ratio = self._calculate_kelly_inputs()
        kelly_pct = self._kelly_criterion(win_rate, win_loss_ratio)

        return {
            'trades_recorded': len(self._trade_history),
            'win_rate': win_rate,
            'win_loss_ratio': win_loss_ratio,
            'full_kelly_pct': kelly_pct,
            'half_kelly_pct': kelly_pct * self.kelly_fraction,
            'using_kelly': self.use_kelly and len(self._trade_history) >= self.min_trades_for_kelly
        }

    def reset_drawdown_tracking(self, current_equity: float):
        """Reset drawdown tracking (e.g., at start of new session)."""
        self._peak_equity = current_equity
        self._current_drawdown = 0.0

    def get_risk_status(self, equity: float) -> dict:
        """Get comprehensive risk status for monitoring."""
        kelly_stats = self.get_kelly_stats()

        return {
            'daily_pnl': self.daily_pnl,
            'daily_pnl_pct': self.get_daily_pnl_pct(equity),
            'can_trade': self.can_trade(equity),
            'current_drawdown': self._current_drawdown,
            'peak_equity': self._peak_equity,
            'drawdown_scale': self._calculate_drawdown_scale() if self._current_drawdown > 0 else 1.0,
            'effective_risk': self._calculate_effective_risk(),
            **kelly_stats
        }