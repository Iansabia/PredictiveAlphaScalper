"""
Strategy Adapters
=================

Wraps existing live trading strategies for backtesting.

These adapters translate between the backtester's interface and the
live strategies' interfaces, allowing the same strategy logic to be
tested against historical data.

Usage:
    from src.backtest.strategy_adapter import CryptoOptionsAdapter

    adapter = CryptoOptionsAdapter()
    backtester = OptionsBacktester(strategy=adapter, ...)
    result = backtester.run()
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from loguru import logger
from abc import ABC, abstractmethod

from .options_backtester import BaseOptionsStrategy
from .options_parser import ParsedOptionTick
from .iv_surface_builder import IVSurfaceSnapshot, IVSurfaceTimeSeries
from .execution_simulator import OrderEvent, FillEvent, OrderSide, OrderType
from .position_tracker import BacktestOptionsPosition, PortfolioGreeks, ClosedTrade


@dataclass
class AdapterConfig:
    """Configuration for strategy adapters."""

    # Position sizing
    max_positions: int = 5
    position_size: float = 1.0  # Contracts per trade
    max_delta_exposure: float = 10.0  # Max portfolio delta
    max_vega_exposure: float = 50.0  # Max portfolio vega

    # Entry filters
    min_iv: float = 0.30  # 30% minimum IV to trade
    max_iv: float = 2.0  # 200% maximum IV
    min_dte: float = 1.0  # Minimum days to expiry
    max_dte: float = 30.0  # Maximum days to expiry
    min_spread_pct: float = 0.0  # Min spread % (0 = no filter)
    max_spread_pct: float = 0.15  # Max 15% spread

    # Exit rules
    profit_target_pct: float = 0.30  # 30% profit target
    stop_loss_pct: float = 0.50  # 50% stop loss
    max_hold_hours: float = 48  # Max hold time
    close_before_expiry_hours: float = 4  # Close before expiry

    # Vol regime
    iv_percentile_entry_threshold: float = 60  # IV percentile to sell
    iv_zscore_entry_threshold: float = 1.0  # IV z-score to sell


class VolatilitySellingAdapter(BaseOptionsStrategy):
    """
    Adapter for volatility selling strategies.

    Sells ATM or OTM options when IV is elevated and manages
    positions with profit targets and stop losses.

    Strategy logic:
    1. Monitor IV percentile and z-score
    2. When IV is elevated (>60th percentile or >1 std), sell premium
    3. Prefer selling OTM puts/calls or ATM straddles
    4. Close at profit target (30%) or stop loss (50%)
    5. Close before expiry to avoid gamma risk
    """

    def __init__(self, config: AdapterConfig = None):
        self.config = config or AdapterConfig()
        self.iv_series = IVSurfaceTimeSeries()
        self._order_counter = 0

        # Track positions internally
        self._position_entries: Dict[str, dict] = {}
        self._current_positions: Dict[str, BacktestOptionsPosition] = {}
        self._portfolio_greeks: PortfolioGreeks = PortfolioGreeks()

    def on_tick(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []

        # Update IV history
        self.iv_series.add_snapshot(iv_surface)

        # Check exits first
        exit_orders = self._check_exits(chain, timestamp)
        orders.extend(exit_orders)

        # Check entries
        entry_orders = self._check_entries(chain, iv_surface, underlying_price, timestamp)
        orders.extend(entry_orders)

        return orders

    def _check_exits(
        self,
        chain: Dict[str, ParsedOptionTick],
        timestamp: datetime
    ) -> List[OrderEvent]:
        """Check for exit signals on existing positions."""
        orders = []

        for symbol, position in self._current_positions.items():
            entry = self._position_entries.get(symbol)
            if not entry:
                continue

            tick = chain.get(symbol)
            if not tick:
                continue

            # Calculate P&L
            entry_price = entry['entry_price']
            current_price = tick.mid_price
            is_short = entry['side'] == 'sell'

            if is_short:
                pnl_pct = (entry_price - current_price) / entry_price if entry_price > 0 else 0
            else:
                pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0

            reason = None

            # Profit target
            if pnl_pct >= self.config.profit_target_pct:
                reason = f"TP {pnl_pct:.1%}"

            # Stop loss
            elif pnl_pct <= -self.config.stop_loss_pct:
                reason = f"SL {pnl_pct:.1%}"

            # Time-based exit
            hold_hours = (timestamp - entry['entry_time']).total_seconds() / 3600
            if hold_hours >= self.config.max_hold_hours:
                reason = f"MaxHold {hold_hours:.1f}h"

            # Close before expiry
            if tick.days_to_expiry < self.config.close_before_expiry_hours / 24:
                reason = f"PreExpiry DTE={tick.days_to_expiry:.2f}"

            if reason:
                side = OrderSide.BUY if is_short else OrderSide.SELL
                orders.append(self._create_order(symbol, side, abs(position.quantity), timestamp, reason))

        return orders

    def _check_entries(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        """Check for entry signals."""
        orders = []

        # Don't enter if at max positions
        if len(self._current_positions) >= self.config.max_positions:
            return orders

        # Check delta/vega exposure limits
        if abs(self._portfolio_greeks.delta) >= self.config.max_delta_exposure:
            return orders
        if abs(self._portfolio_greeks.vega) >= self.config.max_vega_exposure:
            return orders

        # Check IV regime
        if iv_surface.atm_iv <= 0:
            return orders

        iv_percentile = self.iv_series.calculate_iv_percentile(iv_surface.atm_iv)
        iv_zscore = self.iv_series.calculate_iv_zscore(iv_surface.atm_iv)

        # Need elevated IV to sell
        if iv_percentile < self.config.iv_percentile_entry_threshold:
            if iv_zscore < self.config.iv_zscore_entry_threshold:
                return orders

        # Find tradeable options
        candidates = self._find_candidates(chain, underlying_price)

        if candidates:
            # Select best candidate (highest IV with acceptable spread)
            best = max(candidates, key=lambda x: x.mark_iv)

            if best.symbol not in self._current_positions:
                orders.append(self._create_order(
                    best.symbol,
                    OrderSide.SELL,
                    self.config.position_size,
                    timestamp,
                    f"SellVol IV={best.mark_iv:.1%} Pct={iv_percentile:.0f}"
                ))

        return orders

    def _find_candidates(
        self,
        chain: Dict[str, ParsedOptionTick],
        underlying_price: float
    ) -> List[ParsedOptionTick]:
        """Find options that meet entry criteria."""
        candidates = []

        for tick in chain.values():
            if not tick.is_valid():
                continue

            # DTE filter
            if tick.days_to_expiry < self.config.min_dte:
                continue
            if tick.days_to_expiry > self.config.max_dte:
                continue

            # IV filter
            iv = tick.mark_iv if tick.mark_iv > 0 else tick.mid_iv
            if iv < self.config.min_iv or iv > self.config.max_iv:
                continue

            # Spread filter
            if tick.spread_pct > self.config.max_spread_pct:
                continue
            if tick.spread_pct < self.config.min_spread_pct:
                continue

            # Prefer ATM or slightly OTM
            moneyness = tick.strike / underlying_price
            if 0.9 <= moneyness <= 1.1:  # Within 10% of ATM
                candidates.append(tick)

        return candidates

    def _create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        timestamp: datetime,
        reason: str
    ) -> OrderEvent:
        self._order_counter += 1
        return OrderEvent(
            order_id=f"vol_sell_{self._order_counter}",
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=OrderType.MARKET,
            strategy_name="VolatilitySelling",
            reason=reason
        )

    def on_fill(self, fill: FillEvent):
        if fill.side == OrderSide.SELL:
            self._position_entries[fill.symbol] = {
                'entry_price': fill.price,
                'entry_time': fill.timestamp,
                'entry_iv': fill.iv,
                'side': 'sell'
            }
        elif fill.side == OrderSide.BUY:
            if fill.symbol in self._position_entries:
                del self._position_entries[fill.symbol]

    def on_position_update(
        self,
        positions: Dict[str, BacktestOptionsPosition],
        portfolio_greeks: PortfolioGreeks
    ):
        self._current_positions = positions
        self._portfolio_greeks = portfolio_greeks

    def on_trade_closed(self, trade: ClosedTrade):
        if trade.symbol in self._position_entries:
            del self._position_entries[trade.symbol]


class GammaScalpingAdapter(BaseOptionsStrategy):
    """
    Adapter for gamma scalping strategies.

    Buys options and hedges delta, profiting from gamma when the
    underlying moves significantly.

    Strategy logic:
    1. Buy ATM straddles/strangles when IV is low
    2. Delta hedge when delta exceeds threshold
    3. Exit when IV increases or on profit target
    """

    def __init__(self, config: AdapterConfig = None):
        self.config = config or AdapterConfig(
            iv_percentile_entry_threshold=30,  # Buy when IV is low
            profit_target_pct=0.50,
            stop_loss_pct=0.30,
        )
        self.iv_series = IVSurfaceTimeSeries()
        self._order_counter = 0
        self._position_entries: Dict[str, dict] = {}
        self._current_positions: Dict[str, BacktestOptionsPosition] = {}
        self._portfolio_greeks: PortfolioGreeks = PortfolioGreeks()
        self._hedge_threshold = 0.3  # Delta threshold for hedging

    def on_tick(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []

        self.iv_series.add_snapshot(iv_surface)

        # Check exits
        exit_orders = self._check_exits(chain, iv_surface, timestamp)
        orders.extend(exit_orders)

        # Check entries
        entry_orders = self._check_entries(chain, iv_surface, underlying_price, timestamp)
        orders.extend(entry_orders)

        return orders

    def _check_exits(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []

        for symbol, position in self._current_positions.items():
            entry = self._position_entries.get(symbol)
            if not entry:
                continue

            tick = chain.get(symbol)
            if not tick:
                continue

            entry_price = entry['entry_price']
            current_price = tick.mid_price
            pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0

            reason = None

            # Profit target
            if pnl_pct >= self.config.profit_target_pct:
                reason = f"TP {pnl_pct:.1%}"

            # Stop loss
            elif pnl_pct <= -self.config.stop_loss_pct:
                reason = f"SL {pnl_pct:.1%}"

            # IV expansion exit
            entry_iv = entry.get('entry_iv', 0)
            if entry_iv > 0 and tick.mark_iv > 0:
                iv_change = tick.mark_iv / entry_iv - 1
                if iv_change >= 0.20:  # 20% IV expansion
                    reason = f"IVExpand {iv_change:.1%}"

            # Max hold time
            hold_hours = (timestamp - entry['entry_time']).total_seconds() / 3600
            if hold_hours >= self.config.max_hold_hours:
                reason = f"MaxHold {hold_hours:.1f}h"

            if reason:
                orders.append(self._create_order(symbol, OrderSide.SELL, abs(position.quantity), timestamp, reason))

        return orders

    def _check_entries(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []

        if len(self._current_positions) >= self.config.max_positions:
            return orders

        if iv_surface.atm_iv <= 0:
            return orders

        iv_percentile = self.iv_series.calculate_iv_percentile(iv_surface.atm_iv)

        # Buy when IV is LOW (opposite of vol selling)
        if iv_percentile > self.config.iv_percentile_entry_threshold:
            return orders

        # Find ATM options
        candidates = []
        for tick in chain.values():
            if not tick.is_valid():
                continue
            if tick.days_to_expiry < self.config.min_dte:
                continue
            if tick.days_to_expiry > self.config.max_dte:
                continue
            if tick.spread_pct > self.config.max_spread_pct:
                continue

            moneyness = tick.strike / underlying_price
            if 0.95 <= moneyness <= 1.05:  # Near ATM
                candidates.append(tick)

        if candidates:
            # Prefer highest gamma
            best = max(candidates, key=lambda x: abs(x.gamma))
            if best.symbol not in self._current_positions:
                orders.append(self._create_order(
                    best.symbol,
                    OrderSide.BUY,
                    self.config.position_size,
                    timestamp,
                    f"BuyGamma IV={best.mark_iv:.1%} Pct={iv_percentile:.0f}"
                ))

        return orders

    def _create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        timestamp: datetime,
        reason: str
    ) -> OrderEvent:
        self._order_counter += 1
        return OrderEvent(
            order_id=f"gamma_scalp_{self._order_counter}",
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=OrderType.MARKET,
            strategy_name="GammaScalping",
            reason=reason
        )

    def on_fill(self, fill: FillEvent):
        if fill.side == OrderSide.BUY:
            self._position_entries[fill.symbol] = {
                'entry_price': fill.price,
                'entry_time': fill.timestamp,
                'entry_iv': fill.iv,
                'side': 'buy'
            }
        elif fill.side == OrderSide.SELL:
            if fill.symbol in self._position_entries:
                del self._position_entries[fill.symbol]

    def on_position_update(
        self,
        positions: Dict[str, BacktestOptionsPosition],
        portfolio_greeks: PortfolioGreeks
    ):
        self._current_positions = positions
        self._portfolio_greeks = portfolio_greeks


class IVMeanReversionAdapter(BaseOptionsStrategy):
    """
    IV mean reversion strategy adapter.

    Trades based on IV deviating from its mean and reverting.

    Strategy logic:
    1. Calculate IV z-score relative to historical mean
    2. When z-score > 2: sell options (expect IV to fall)
    3. When z-score < -2: buy options (expect IV to rise)
    4. Exit when IV normalizes (z-score crosses 0)
    """

    def __init__(self, zscore_entry: float = 2.0, zscore_exit: float = 0.5):
        self.zscore_entry = zscore_entry
        self.zscore_exit = zscore_exit
        self.config = AdapterConfig(max_positions=3, max_hold_hours=72)
        self.iv_series = IVSurfaceTimeSeries()
        self._order_counter = 0
        self._position_entries: Dict[str, dict] = {}
        self._current_positions: Dict[str, BacktestOptionsPosition] = {}
        self._portfolio_greeks: PortfolioGreeks = PortfolioGreeks()

    def on_tick(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []
        self.iv_series.add_snapshot(iv_surface)

        if iv_surface.atm_iv <= 0:
            return orders

        zscore = self.iv_series.calculate_iv_zscore(iv_surface.atm_iv)

        # Check exits first
        for symbol, position in self._current_positions.items():
            entry = self._position_entries.get(symbol)
            if not entry:
                continue

            tick = chain.get(symbol)
            if not tick:
                continue

            entry_zscore = entry.get('entry_zscore', 0)
            reason = None

            # Mean reversion exit
            if entry_zscore > 0 and zscore < self.zscore_exit:  # Sold high, IV normalized
                reason = f"MR z={zscore:.2f}"
            elif entry_zscore < 0 and zscore > -self.zscore_exit:  # Bought low, IV normalized
                reason = f"MR z={zscore:.2f}"

            # Time exit
            hold_hours = (timestamp - entry['entry_time']).total_seconds() / 3600
            if hold_hours >= self.config.max_hold_hours:
                reason = f"MaxHold {hold_hours:.1f}h"

            if reason:
                side = OrderSide.BUY if entry['side'] == 'sell' else OrderSide.SELL
                orders.append(self._create_order(symbol, side, abs(position.quantity), timestamp, reason))

        # Check entries
        if len(self._current_positions) < self.config.max_positions:
            if zscore > self.zscore_entry:  # IV very high - sell
                tick = self._find_atm_option(chain, underlying_price)
                if tick and tick.symbol not in self._current_positions:
                    orders.append(self._create_order(
                        tick.symbol, OrderSide.SELL, 1.0, timestamp,
                        f"SellHighIV z={zscore:.2f}"
                    ))
                    self._position_entries[tick.symbol] = {
                        'entry_time': timestamp,
                        'entry_zscore': zscore,
                        'side': 'sell'
                    }

            elif zscore < -self.zscore_entry:  # IV very low - buy
                tick = self._find_atm_option(chain, underlying_price)
                if tick and tick.symbol not in self._current_positions:
                    orders.append(self._create_order(
                        tick.symbol, OrderSide.BUY, 1.0, timestamp,
                        f"BuyLowIV z={zscore:.2f}"
                    ))
                    self._position_entries[tick.symbol] = {
                        'entry_time': timestamp,
                        'entry_zscore': zscore,
                        'side': 'buy'
                    }

        return orders

    def _find_atm_option(
        self,
        chain: Dict[str, ParsedOptionTick],
        underlying_price: float
    ) -> Optional[ParsedOptionTick]:
        best = None
        best_diff = float('inf')

        for tick in chain.values():
            if not tick.is_valid():
                continue
            if tick.days_to_expiry < 3 or tick.days_to_expiry > 30:
                continue
            if tick.spread_pct > 0.10:
                continue

            diff = abs(tick.strike - underlying_price)
            if diff < best_diff:
                best_diff = diff
                best = tick

        return best

    def _create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        timestamp: datetime,
        reason: str
    ) -> OrderEvent:
        self._order_counter += 1
        return OrderEvent(
            order_id=f"iv_mr_{self._order_counter}",
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=OrderType.MARKET,
            strategy_name="IVMeanReversion",
            reason=reason
        )

    def on_fill(self, fill: FillEvent):
        if fill.symbol in self._position_entries:
            self._position_entries[fill.symbol]['entry_price'] = fill.price

    def on_position_update(
        self,
        positions: Dict[str, BacktestOptionsPosition],
        portfolio_greeks: PortfolioGreeks
    ):
        self._current_positions = positions
        self._portfolio_greeks = portfolio_greeks

    def on_trade_closed(self, trade: ClosedTrade):
        if trade.symbol in self._position_entries:
            del self._position_entries[trade.symbol]


class TermStructureAdapter(BaseOptionsStrategy):
    """
    Term structure arbitrage adapter.

    Trades on contango/backwardation in the IV term structure.

    Strategy logic:
    1. Compare short-term IV to long-term IV
    2. When short >> long (inverted): sell front, buy back
    3. When long >> short (steep): sell back, buy front
    4. Exit on normalization or time
    """

    def __init__(self, spread_threshold: float = 0.05):
        self.spread_threshold = spread_threshold  # 5% IV spread to trade
        self.config = AdapterConfig(max_positions=2, max_hold_hours=168)
        self.iv_series = IVSurfaceTimeSeries()
        self._order_counter = 0
        self._position_entries: Dict[str, dict] = {}
        self._current_positions: Dict[str, BacktestOptionsPosition] = {}
        self._portfolio_greeks: PortfolioGreeks = PortfolioGreeks()

    def on_tick(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []
        self.iv_series.add_snapshot(iv_surface)

        # Get term structure spread
        term_spread = iv_surface.term_slope  # long IV - short IV

        # Check exits
        for symbol, position in self._current_positions.items():
            entry = self._position_entries.get(symbol)
            if not entry:
                continue

            tick = chain.get(symbol)
            if not tick:
                continue

            entry_spread = entry.get('entry_spread', 0)
            reason = None

            # Check normalization
            if abs(term_spread) < self.spread_threshold / 2:
                reason = f"Normalized ts={term_spread:.2%}"

            # Time exit
            hold_hours = (timestamp - entry['entry_time']).total_seconds() / 3600
            if hold_hours >= self.config.max_hold_hours:
                reason = f"MaxHold {hold_hours:.1f}h"

            if reason:
                side = OrderSide.BUY if entry['side'] == 'sell' else OrderSide.SELL
                orders.append(self._create_order(symbol, side, abs(position.quantity), timestamp, reason))

        # Entry logic would require calendar spread execution
        # For simplicity, we just trade the front-month based on term structure signal
        if len(self._current_positions) < self.config.max_positions:
            if term_spread < -self.spread_threshold:  # Inverted - sell front
                front_tick = self._find_front_option(chain, underlying_price)
                if front_tick and front_tick.symbol not in self._current_positions:
                    orders.append(self._create_order(
                        front_tick.symbol, OrderSide.SELL, 1.0, timestamp,
                        f"SellInvert ts={term_spread:.2%}"
                    ))
                    self._position_entries[front_tick.symbol] = {
                        'entry_time': timestamp,
                        'entry_spread': term_spread,
                        'side': 'sell'
                    }

            elif term_spread > self.spread_threshold:  # Steep - buy front
                front_tick = self._find_front_option(chain, underlying_price)
                if front_tick and front_tick.symbol not in self._current_positions:
                    orders.append(self._create_order(
                        front_tick.symbol, OrderSide.BUY, 1.0, timestamp,
                        f"BuySteep ts={term_spread:.2%}"
                    ))
                    self._position_entries[front_tick.symbol] = {
                        'entry_time': timestamp,
                        'entry_spread': term_spread,
                        'side': 'buy'
                    }

        return orders

    def _find_front_option(
        self,
        chain: Dict[str, ParsedOptionTick],
        underlying_price: float
    ) -> Optional[ParsedOptionTick]:
        candidates = []
        for tick in chain.values():
            if not tick.is_valid():
                continue
            if tick.days_to_expiry < 2 or tick.days_to_expiry > 14:
                continue
            if tick.spread_pct > 0.10:
                continue

            moneyness = tick.strike / underlying_price
            if 0.95 <= moneyness <= 1.05:
                candidates.append(tick)

        if candidates:
            return min(candidates, key=lambda x: x.days_to_expiry)
        return None

    def _create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        timestamp: datetime,
        reason: str
    ) -> OrderEvent:
        self._order_counter += 1
        return OrderEvent(
            order_id=f"ts_{self._order_counter}",
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=OrderType.MARKET,
            strategy_name="TermStructure",
            reason=reason
        )

    def on_fill(self, fill: FillEvent):
        if fill.symbol in self._position_entries:
            self._position_entries[fill.symbol]['entry_price'] = fill.price

    def on_position_update(
        self,
        positions: Dict[str, BacktestOptionsPosition],
        portfolio_greeks: PortfolioGreeks
    ):
        self._current_positions = positions
        self._portfolio_greeks = portfolio_greeks

    def on_trade_closed(self, trade: ClosedTrade):
        if trade.symbol in self._position_entries:
            del self._position_entries[trade.symbol]


# Factory functions for common configurations
def create_conservative_vol_seller() -> VolatilitySellingAdapter:
    """Create a conservative vol selling strategy."""
    config = AdapterConfig(
        max_positions=2,
        position_size=0.5,
        iv_percentile_entry_threshold=75,
        profit_target_pct=0.25,
        stop_loss_pct=0.30,
        max_hold_hours=24,
        max_spread_pct=0.08
    )
    return VolatilitySellingAdapter(config)


def create_aggressive_vol_seller() -> VolatilitySellingAdapter:
    """Create an aggressive vol selling strategy."""
    config = AdapterConfig(
        max_positions=5,
        position_size=1.0,
        iv_percentile_entry_threshold=60,
        profit_target_pct=0.40,
        stop_loss_pct=0.60,
        max_hold_hours=72,
        max_spread_pct=0.12
    )
    return VolatilitySellingAdapter(config)


def create_gamma_scalper() -> GammaScalpingAdapter:
    """Create a gamma scalping strategy."""
    config = AdapterConfig(
        max_positions=2,
        position_size=1.0,
        iv_percentile_entry_threshold=25,  # Buy when IV is low
        profit_target_pct=0.60,
        stop_loss_pct=0.25,
        max_hold_hours=24,
        max_spread_pct=0.08,
        min_dte=3,
        max_dte=14
    )
    return GammaScalpingAdapter(config)
