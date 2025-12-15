"""
Position Tracker
================

Tracks options positions and portfolio Greeks during backtesting.

Features:
- Per-position P&L tracking
- Portfolio-level Greeks aggregation
- Expiration handling
- P&L attribution (delta, gamma, theta, vega)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger

from .options_parser import ParsedOptionTick
from .execution_simulator import FillEvent, OrderSide
from .greeks_calculator import BlackScholesCalculator


class PositionSide(Enum):
    """Position side."""
    LONG = "long"
    SHORT = "short"


@dataclass
class BacktestOptionsPosition:
    """Single options position during backtest."""
    # Identification
    position_id: str
    symbol: str
    underlying: str
    strike: float
    expiry: datetime
    option_type: str

    # Position details
    side: PositionSide
    quantity: float          # Always positive, side indicates direction
    entry_price: float
    entry_time: datetime
    entry_iv: float

    # Current state (updated each tick)
    current_price: float = 0.0
    current_iv: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0

    # Greeks (adjusted for side and quantity)
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0

    # Underlying price at entry
    entry_underlying_price: float = 0.0
    current_underlying_price: float = 0.0

    # Tracking
    fees_paid: float = 0.0
    strategy_name: str = ""
    entry_reason: str = ""

    @property
    def is_long(self) -> bool:
        return self.side == PositionSide.LONG

    @property
    def signed_quantity(self) -> float:
        """Quantity with sign (+ for long, - for short)."""
        return self.quantity if self.is_long else -self.quantity

    @property
    def notional(self) -> float:
        """Current notional value."""
        return self.current_price * self.quantity

    @property
    def entry_notional(self) -> float:
        """Entry notional value."""
        return self.entry_price * self.quantity

    @property
    def pnl_pct(self) -> float:
        """P&L as percentage of entry notional."""
        if self.entry_notional <= 0:
            return 0
        return self.unrealized_pnl / self.entry_notional

    def is_expired(self, current_time: datetime) -> bool:
        """Check if position has expired."""
        return current_time >= self.expiry


@dataclass
class PortfolioGreeks:
    """Aggregated portfolio Greeks."""
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0      # Daily theta
    vega: float = 0.0       # Per 1% IV change

    # Dollar-adjusted Greeks
    delta_dollars: float = 0.0   # Delta * underlying_price
    gamma_dollars: float = 0.0   # Gamma * underlying_price^2 / 100
    vega_dollars: float = 0.0    # Vega in dollars

    def to_dict(self) -> Dict[str, float]:
        return {
            'delta': self.delta,
            'gamma': self.gamma,
            'theta': self.theta,
            'vega': self.vega,
            'delta_dollars': self.delta_dollars,
            'gamma_dollars': self.gamma_dollars,
            'vega_dollars': self.vega_dollars
        }


@dataclass
class ClosedTrade:
    """Record of a closed trade."""
    trade_id: str
    symbol: str
    underlying: str
    strike: float
    expiry: datetime
    option_type: str
    side: PositionSide

    # Entry
    entry_time: datetime
    entry_price: float
    entry_iv: float
    entry_underlying: float

    # Exit
    exit_time: datetime
    exit_price: float
    exit_iv: float
    exit_underlying: float
    exit_reason: str

    # P&L
    quantity: float
    gross_pnl: float
    fees: float
    net_pnl: float
    pnl_pct: float

    # Duration
    hold_time_seconds: float

    # P&L attribution
    delta_pnl: float = 0.0
    gamma_pnl: float = 0.0
    theta_pnl: float = 0.0
    vega_pnl: float = 0.0


class OptionsPositionTracker:
    """
    Tracks all options positions and calculates portfolio Greeks.

    Usage:
        tracker = OptionsPositionTracker()

        # Add position from fill
        tracker.add_position(fill_event)

        # Update with new market data
        tracker.update(chain_snapshot, underlying_price, timestamp)

        # Check for expirations
        expired = tracker.expire_positions(current_time)

        # Get portfolio Greeks
        greeks = tracker.get_portfolio_greeks(underlying_price)

        # Close position
        trade = tracker.close_position(symbol, exit_price, ...)
    """

    def __init__(self):
        """Initialize the tracker."""
        self.positions: Dict[str, BacktestOptionsPosition] = {}
        self.closed_trades: List[ClosedTrade] = []
        self.bs_calc = BlackScholesCalculator(model='black76')
        self._position_counter = 0

        # Running totals
        self.total_realized_pnl = 0.0
        self.total_fees = 0.0
        self.total_trades = 0

    def add_position(
        self,
        fill: FillEvent,
        underlying_price: float = 0.0,
        strategy_name: str = "",
        entry_reason: str = ""
    ) -> str:
        """
        Add a new position from a fill event.

        Args:
            fill: Fill event
            underlying_price: Current underlying price
            strategy_name: Name of strategy that opened position
            entry_reason: Reason for entry

        Returns:
            Position ID
        """
        # Parse symbol to get contract details
        parts = fill.symbol.split('-')
        if len(parts) < 4:
            logger.error(f"Invalid symbol format: {fill.symbol}")
            return ""

        underlying = parts[0]
        strike = float(parts[2])
        option_type = 'call' if parts[3] == 'C' else 'put'

        # Parse expiry from symbol
        from .options_parser import OptionsChainParser
        parser = OptionsChainParser()
        parsed = parser.parse_symbol(fill.symbol)
        expiry = parsed[1] if parsed else fill.timestamp + timedelta(days=30)

        # Check if position already exists
        if fill.symbol in self.positions:
            # Add to existing position
            existing = self.positions[fill.symbol]
            if fill.side == OrderSide.BUY:
                if existing.side == PositionSide.LONG:
                    # Adding to long
                    total_cost = existing.entry_price * existing.quantity + fill.price * fill.quantity
                    existing.quantity += fill.quantity
                    existing.entry_price = total_cost / existing.quantity
                else:
                    # Closing short
                    existing.quantity -= fill.quantity
                    if existing.quantity <= 0:
                        self.close_position(fill.symbol, fill.price, fill.timestamp, "Covered")
                        return fill.symbol
            else:
                if existing.side == PositionSide.SHORT:
                    # Adding to short
                    total_cost = existing.entry_price * existing.quantity + fill.price * fill.quantity
                    existing.quantity += fill.quantity
                    existing.entry_price = total_cost / existing.quantity
                else:
                    # Closing long
                    existing.quantity -= fill.quantity
                    if existing.quantity <= 0:
                        self.close_position(fill.symbol, fill.price, fill.timestamp, "Sold")
                        return fill.symbol

            existing.fees_paid += fill.fees
            return fill.symbol

        # Create new position
        self._position_counter += 1
        position_id = f"pos_{self._position_counter}"

        side = PositionSide.LONG if fill.side == OrderSide.BUY else PositionSide.SHORT

        position = BacktestOptionsPosition(
            position_id=position_id,
            symbol=fill.symbol,
            underlying=underlying,
            strike=strike,
            expiry=expiry,
            option_type=option_type,
            side=side,
            quantity=fill.quantity,
            entry_price=fill.price,
            entry_time=fill.timestamp,
            entry_iv=fill.iv,
            current_price=fill.price,
            current_iv=fill.iv,
            delta=fill.delta * (1 if side == PositionSide.LONG else -1) * fill.quantity,
            gamma=fill.gamma * fill.quantity,
            theta=fill.theta * (1 if side == PositionSide.LONG else -1) * fill.quantity,
            vega=fill.vega * (1 if side == PositionSide.LONG else -1) * fill.quantity,
            entry_underlying_price=underlying_price,
            current_underlying_price=underlying_price,
            fees_paid=fill.fees,
            strategy_name=strategy_name,
            entry_reason=entry_reason
        )

        self.positions[fill.symbol] = position
        self.total_trades += 1

        logger.debug(f"Opened {side.value} {fill.quantity} {fill.symbol} @ {fill.price:.4f}")

        return position_id

    def update(
        self,
        chain: Dict[str, ParsedOptionTick],
        underlying_price: float,
        timestamp: datetime
    ):
        """
        Update all positions with current market data.

        Args:
            chain: Current options chain snapshot
            underlying_price: Current underlying price
            timestamp: Current timestamp
        """
        for symbol, position in self.positions.items():
            tick = chain.get(symbol)

            if tick:
                # Update from tick data
                position.current_price = tick.mid_price if tick.mid_price > 0 else tick.mark_price
                position.current_iv = tick.mark_iv
                position.current_underlying_price = underlying_price

                # Update Greeks (adjusted for position side and quantity)
                sign = 1 if position.is_long else -1
                position.delta = tick.delta * sign * position.quantity
                position.gamma = tick.gamma * position.quantity  # Gamma is always positive
                position.theta = tick.theta * sign * position.quantity
                position.vega = tick.vega * sign * position.quantity

            # Calculate P&L
            if position.current_price > 0:
                price_diff = position.current_price - position.entry_price
                if position.is_long:
                    position.unrealized_pnl = price_diff * position.quantity
                else:
                    position.unrealized_pnl = -price_diff * position.quantity

    def close_position(
        self,
        symbol: str,
        exit_price: float,
        exit_time: datetime,
        exit_reason: str,
        fees: float = 0.0
    ) -> Optional[ClosedTrade]:
        """
        Close a position and record the trade.

        Args:
            symbol: Position symbol
            exit_price: Exit price
            exit_time: Exit timestamp
            exit_reason: Reason for closing
            fees: Exit fees

        Returns:
            ClosedTrade record or None if position not found
        """
        position = self.positions.get(symbol)
        if not position:
            return None

        # Calculate P&L
        price_diff = exit_price - position.entry_price
        if position.is_long:
            gross_pnl = price_diff * position.quantity
        else:
            gross_pnl = -price_diff * position.quantity

        total_fees = position.fees_paid + fees
        net_pnl = gross_pnl - total_fees

        # Calculate hold time
        hold_time = (exit_time - position.entry_time).total_seconds()

        # Calculate P&L attribution
        delta_pnl, gamma_pnl, theta_pnl, vega_pnl = self._calculate_pnl_attribution(
            position, exit_price, position.current_iv, hold_time
        )

        # Create closed trade record
        trade = ClosedTrade(
            trade_id=position.position_id,
            symbol=symbol,
            underlying=position.underlying,
            strike=position.strike,
            expiry=position.expiry,
            option_type=position.option_type,
            side=position.side,
            entry_time=position.entry_time,
            entry_price=position.entry_price,
            entry_iv=position.entry_iv,
            entry_underlying=position.entry_underlying_price,
            exit_time=exit_time,
            exit_price=exit_price,
            exit_iv=position.current_iv,
            exit_underlying=position.current_underlying_price,
            exit_reason=exit_reason,
            quantity=position.quantity,
            gross_pnl=gross_pnl,
            fees=total_fees,
            net_pnl=net_pnl,
            pnl_pct=net_pnl / position.entry_notional if position.entry_notional > 0 else 0,
            hold_time_seconds=hold_time,
            delta_pnl=delta_pnl,
            gamma_pnl=gamma_pnl,
            theta_pnl=theta_pnl,
            vega_pnl=vega_pnl
        )

        self.closed_trades.append(trade)
        self.total_realized_pnl += net_pnl
        self.total_fees += total_fees

        # Remove position
        del self.positions[symbol]

        logger.debug(f"Closed {symbol} | P&L: ${net_pnl:.2f} | Reason: {exit_reason}")

        return trade

    def expire_positions(self, current_time: datetime) -> List[ClosedTrade]:
        """
        Expire positions that have reached expiration.

        Args:
            current_time: Current timestamp

        Returns:
            List of closed trades from expiration
        """
        expired_trades = []

        for symbol in list(self.positions.keys()):
            position = self.positions[symbol]

            if position.is_expired(current_time):
                # Calculate intrinsic value at expiration
                if position.option_type == 'call':
                    intrinsic = max(0, position.current_underlying_price - position.strike)
                else:
                    intrinsic = max(0, position.strike - position.current_underlying_price)

                trade = self.close_position(
                    symbol=symbol,
                    exit_price=intrinsic,
                    exit_time=current_time,
                    exit_reason="Expiration"
                )

                if trade:
                    expired_trades.append(trade)

        return expired_trades

    def get_portfolio_greeks(self, underlying_price: float = 0.0) -> PortfolioGreeks:
        """
        Get aggregated portfolio Greeks.

        Args:
            underlying_price: Current underlying price for dollar calculations

        Returns:
            PortfolioGreeks with aggregated values
        """
        greeks = PortfolioGreeks()

        for position in self.positions.values():
            greeks.delta += position.delta
            greeks.gamma += position.gamma
            greeks.theta += position.theta
            greeks.vega += position.vega

        # Calculate dollar Greeks
        if underlying_price > 0:
            greeks.delta_dollars = greeks.delta * underlying_price
            greeks.gamma_dollars = greeks.gamma * underlying_price**2 / 100
            greeks.vega_dollars = greeks.vega  # Already in notional terms

        return greeks

    def get_position_pnl(self, symbol: str) -> float:
        """Get unrealized P&L for a specific position."""
        position = self.positions.get(symbol)
        return position.unrealized_pnl if position else 0.0

    def get_total_pnl(self) -> Tuple[float, float, float]:
        """
        Get total P&L breakdown.

        Returns:
            Tuple of (unrealized_pnl, realized_pnl, total_pnl)
        """
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        return unrealized, self.total_realized_pnl, unrealized + self.total_realized_pnl

    def get_positions_summary(self) -> pd.DataFrame:
        """Get DataFrame summary of all open positions."""
        if not self.positions:
            return pd.DataFrame()

        data = []
        for pos in self.positions.values():
            data.append({
                'symbol': pos.symbol,
                'side': pos.side.value,
                'quantity': pos.quantity,
                'entry_price': pos.entry_price,
                'current_price': pos.current_price,
                'unrealized_pnl': pos.unrealized_pnl,
                'pnl_pct': pos.pnl_pct,
                'delta': pos.delta,
                'gamma': pos.gamma,
                'theta': pos.theta,
                'vega': pos.vega,
                'entry_iv': pos.entry_iv,
                'current_iv': pos.current_iv,
                'days_held': (datetime.now() - pos.entry_time).days
            })

        return pd.DataFrame(data)

    def get_trades_summary(self) -> pd.DataFrame:
        """Get DataFrame summary of all closed trades."""
        if not self.closed_trades:
            return pd.DataFrame()

        data = []
        for trade in self.closed_trades:
            data.append({
                'symbol': trade.symbol,
                'side': trade.side.value,
                'quantity': trade.quantity,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'gross_pnl': trade.gross_pnl,
                'fees': trade.fees,
                'net_pnl': trade.net_pnl,
                'pnl_pct': trade.pnl_pct,
                'exit_reason': trade.exit_reason,
                'hold_time_hours': trade.hold_time_seconds / 3600,
                'delta_pnl': trade.delta_pnl,
                'gamma_pnl': trade.gamma_pnl,
                'theta_pnl': trade.theta_pnl,
                'vega_pnl': trade.vega_pnl
            })

        return pd.DataFrame(data)

    def _calculate_pnl_attribution(
        self,
        position: BacktestOptionsPosition,
        exit_price: float,
        exit_iv: float,
        hold_time_seconds: float
    ) -> Tuple[float, float, float, float]:
        """
        Calculate P&L attribution to Greeks.

        Simple attribution model:
        - Delta P&L: delta * (S_exit - S_entry)
        - Gamma P&L: 0.5 * gamma * (S_exit - S_entry)^2
        - Theta P&L: theta * days_held
        - Vega P&L: vega * (IV_exit - IV_entry) * 100

        Returns:
            Tuple of (delta_pnl, gamma_pnl, theta_pnl, vega_pnl)
        """
        underlying_change = position.current_underlying_price - position.entry_underlying_price
        iv_change = exit_iv - position.entry_iv
        days_held = hold_time_seconds / 86400

        # Use entry Greeks for attribution (simplified)
        sign = 1 if position.is_long else -1
        entry_delta = position.delta / position.quantity * sign if position.quantity > 0 else 0
        entry_gamma = position.gamma / position.quantity if position.quantity > 0 else 0
        entry_theta = position.theta / position.quantity * sign if position.quantity > 0 else 0
        entry_vega = position.vega / position.quantity * sign if position.quantity > 0 else 0

        delta_pnl = entry_delta * underlying_change * position.quantity
        gamma_pnl = 0.5 * entry_gamma * underlying_change**2 * position.quantity
        theta_pnl = entry_theta * days_held * position.quantity
        vega_pnl = entry_vega * iv_change * 100 * position.quantity

        return delta_pnl, gamma_pnl, theta_pnl, vega_pnl
