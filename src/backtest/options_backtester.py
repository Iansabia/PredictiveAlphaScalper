"""
Options Backtester
==================

Main event-driven backtesting engine for options strategies.

Features:
- Replays historical data tick-by-tick
- Feeds data to strategy adapters (existing code unchanged)
- Simulates realistic execution
- Tracks positions, P&L, and Greeks
- Generates comprehensive performance reports

Usage:
    # Create backtester
    backtester = OptionsBacktester(
        strategy=OptionsHFTAdapter(),
        data_store=data_store,
        start_date=date(2024, 1, 1),
        end_date=date(2024, 6, 30),
        initial_capital=100000
    )

    # Run backtest
    result = backtester.run()

    # Analyze results
    print(f"Total Return: {result.total_return:.2%}")
"""

import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from loguru import logger
from tqdm import tqdm

from .data_store import OptionsDataStore, ChainSnapshot
from .options_parser import ParsedOptionTick
from .greeks_calculator import BlackScholesCalculator
from .iv_surface_builder import IVSurfaceBuilder, IVSurfaceSnapshot, IVSurfaceTimeSeries
from .execution_simulator import (
    ExecutionSimulator,
    ExecutionConfig,
    OrderEvent,
    FillEvent,
    OrderSide,
    OrderType,
    create_realistic_simulator
)
from .position_tracker import (
    OptionsPositionTracker,
    BacktestOptionsPosition,
    PortfolioGreeks,
    ClosedTrade
)


@dataclass
class OptionsBacktestResult:
    """Complete backtest results."""

    # Basic metrics
    initial_capital: float = 100000
    final_capital: float = 100000
    total_return: float = 0.0
    annualized_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration_days: float = 0.0

    # Trade metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_trade_pnl: float = 0.0
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    avg_hold_time_hours: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0

    # Options-specific metrics
    avg_iv_entry: float = 0.0
    avg_iv_exit: float = 0.0
    iv_edge_captured: float = 0.0    # For short vol strategies
    theta_captured: float = 0.0       # Total theta decay captured
    gamma_pnl: float = 0.0            # P&L from gamma
    vega_pnl: float = 0.0             # P&L from IV changes
    delta_pnl: float = 0.0            # P&L from delta

    # Greeks analysis
    avg_portfolio_delta: float = 0.0
    avg_portfolio_gamma: float = 0.0
    avg_portfolio_vega: float = 0.0
    max_portfolio_delta: float = 0.0
    max_portfolio_vega: float = 0.0

    # Fee analysis
    total_fees: float = 0.0
    fees_pct_of_pnl: float = 0.0

    # Time series
    equity_curve: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)
    pnl_attribution: pd.DataFrame = field(default_factory=pd.DataFrame)
    greeks_history: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Trade log
    trades: List[ClosedTrade] = field(default_factory=list)

    # Metadata
    start_date: date = None
    end_date: date = None
    underlying: str = ""
    strategy_name: str = ""
    backtest_duration_seconds: float = 0.0


class BaseOptionsStrategy(ABC):
    """
    Abstract base class for backtestable options strategies.

    All strategies must implement this interface to work with the backtester.
    """

    @abstractmethod
    def on_tick(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        """
        Process new market data tick.

        Args:
            chain: Current options chain snapshot
            iv_surface: Current IV surface
            underlying_price: Current underlying price
            timestamp: Current time

        Returns:
            List of orders to execute (can be empty)
        """
        pass

    @abstractmethod
    def on_fill(self, fill: FillEvent):
        """
        Called when an order is filled.

        Args:
            fill: Fill event
        """
        pass

    @abstractmethod
    def on_position_update(
        self,
        positions: Dict[str, BacktestOptionsPosition],
        portfolio_greeks: PortfolioGreeks
    ):
        """
        Called when positions are updated.

        Args:
            positions: Current open positions
            portfolio_greeks: Aggregated portfolio Greeks
        """
        pass

    def on_trade_closed(self, trade: ClosedTrade):
        """Called when a trade is closed (optional override)."""
        pass

    def on_day_end(self, timestamp: datetime, portfolio_value: float):
        """Called at end of each trading day (optional override)."""
        pass


class OptionsBacktester:
    """
    Event-driven backtester for options strategies.

    Architecture:
    1. DataStore -> loads historical data
    2. Iterate through time, building chain snapshots
    3. Build IV surface at each snapshot
    4. Feed to strategy -> get orders
    5. Execute orders with realistic slippage
    6. Track positions and P&L
    7. Generate performance report
    """

    def __init__(
        self,
        strategy: BaseOptionsStrategy,
        data_store: OptionsDataStore,
        start_date: date,
        end_date: date,
        underlying: str = 'BTC',
        initial_capital: float = 100000,
        execution_config: ExecutionConfig = None,
        interval_seconds: int = 60,
        progress_bar: bool = True
    ):
        """
        Initialize the backtester.

        Args:
            strategy: Strategy to backtest
            data_store: Historical data store
            start_date: Backtest start date
            end_date: Backtest end date
            underlying: BTC or ETH
            initial_capital: Starting capital in USD
            execution_config: Execution simulation config
            interval_seconds: Seconds between snapshots
            progress_bar: Show progress bar
        """
        self.strategy = strategy
        self.data_store = data_store
        self.start_date = start_date
        self.end_date = end_date
        self.underlying = underlying
        self.initial_capital = initial_capital
        self.interval_seconds = interval_seconds
        self.progress_bar = progress_bar

        # Initialize components
        self.execution_sim = ExecutionSimulator(execution_config) if execution_config else create_realistic_simulator()
        self.position_tracker = OptionsPositionTracker()
        self.iv_builder = IVSurfaceBuilder()
        self.iv_series = IVSurfaceTimeSeries()

        # Running state
        self.current_capital = initial_capital
        self.equity_history: List[tuple] = []  # (timestamp, equity)
        self.greeks_history: List[dict] = []
        self.pnl_attribution: List[dict] = []

        logger.info(f"OptionsBacktester initialized: {underlying} {start_date} to {end_date}")

    def run(self) -> OptionsBacktestResult:
        """
        Run the backtest.

        Returns:
            OptionsBacktestResult with complete performance metrics
        """
        start_time = datetime.now()
        logger.info(f"Starting backtest: {self.underlying} from {self.start_date} to {self.end_date}")

        # Check data availability
        available_dates = self.data_store.get_available_dates(self.underlying)
        if not available_dates:
            logger.error(f"No data available for {self.underlying}")
            return OptionsBacktestResult()

        # Filter to date range
        available_dates = [d for d in available_dates if self.start_date <= d <= self.end_date]
        if not available_dates:
            logger.error(f"No data in date range {self.start_date} to {self.end_date}")
            return OptionsBacktestResult()

        logger.info(f"Processing {len(available_dates)} days of data")

        # Iterate through snapshots
        snapshot_count = 0
        order_count = 0
        fill_count = 0

        # Create progress bar
        total_snapshots = len(available_dates) * (86400 // self.interval_seconds)
        pbar = tqdm(total=total_snapshots, disable=not self.progress_bar, desc="Backtesting")

        prev_day = None

        for snapshot in self.data_store.iterate_snapshots(
            self.start_date,
            self.end_date,
            self.underlying,
            self.interval_seconds
        ):
            # Day change handling
            current_day = snapshot.timestamp.date()
            if prev_day is not None and current_day != prev_day:
                # End of day
                equity = self._calculate_equity()
                self.strategy.on_day_end(snapshot.timestamp, equity)
                self._record_daily_stats(snapshot.timestamp)
            prev_day = current_day

            # Build IV surface
            iv_surface = self.iv_builder.build_surface(
                snapshot.options,
                snapshot.underlying_price
            )
            self.iv_series.add_snapshot(iv_surface)

            # Update positions with current prices
            self.position_tracker.update(
                snapshot.options,
                snapshot.underlying_price,
                snapshot.timestamp
            )

            # Check for expirations
            expired = self.position_tracker.expire_positions(snapshot.timestamp)
            for trade in expired:
                self.strategy.on_trade_closed(trade)

            # Notify strategy of position updates
            portfolio_greeks = self.position_tracker.get_portfolio_greeks(snapshot.underlying_price)
            self.strategy.on_position_update(
                self.position_tracker.positions,
                portfolio_greeks
            )

            # Get orders from strategy
            orders = self.strategy.on_tick(
                snapshot.options,
                iv_surface,
                snapshot.underlying_price,
                snapshot.timestamp
            )

            # Execute orders
            for order in orders:
                order_count += 1
                tick = snapshot.options.get(order.symbol)
                if tick:
                    fill = self.execution_sim.execute(order, tick)
                    if fill:
                        fill_count += 1
                        self.position_tracker.add_position(
                            fill,
                            snapshot.underlying_price,
                            strategy_name=order.strategy_name,
                            entry_reason=order.reason
                        )
                        self.strategy.on_fill(fill)

            # Record equity
            equity = self._calculate_equity()
            self.equity_history.append((snapshot.timestamp, equity))

            # Record Greeks
            self.greeks_history.append({
                'timestamp': snapshot.timestamp,
                **portfolio_greeks.to_dict()
            })

            snapshot_count += 1
            pbar.update(1)

        pbar.close()

        # Final day end
        if self.equity_history:
            final_time = self.equity_history[-1][0]
            self.strategy.on_day_end(final_time, self.equity_history[-1][1])
            self._record_daily_stats(final_time)

        # Close any remaining positions at last price
        for symbol in list(self.position_tracker.positions.keys()):
            position = self.position_tracker.positions[symbol]
            trade = self.position_tracker.close_position(
                symbol,
                position.current_price,
                final_time,
                "Backtest End"
            )
            if trade:
                self.strategy.on_trade_closed(trade)

        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        logger.info(f"Backtest complete: {snapshot_count} snapshots, {order_count} orders, {fill_count} fills")
        logger.info(f"Duration: {duration:.1f}s")

        # Generate result
        return self._generate_result(duration)

    def _calculate_equity(self) -> float:
        """Calculate current portfolio equity."""
        unrealized, realized, total_pnl = self.position_tracker.get_total_pnl()
        return self.initial_capital + total_pnl

    def _record_daily_stats(self, timestamp: datetime):
        """Record end-of-day statistics."""
        portfolio_greeks = self.position_tracker.get_portfolio_greeks()

        # P&L attribution for the day
        trades_today = [t for t in self.position_tracker.closed_trades
                       if t.exit_time.date() == timestamp.date()]

        if trades_today:
            self.pnl_attribution.append({
                'date': timestamp.date(),
                'delta_pnl': sum(t.delta_pnl for t in trades_today),
                'gamma_pnl': sum(t.gamma_pnl for t in trades_today),
                'theta_pnl': sum(t.theta_pnl for t in trades_today),
                'vega_pnl': sum(t.vega_pnl for t in trades_today),
                'total_pnl': sum(t.net_pnl for t in trades_today)
            })

    def _generate_result(self, duration: float) -> OptionsBacktestResult:
        """Generate the backtest result."""
        result = OptionsBacktestResult()

        # Metadata
        result.start_date = self.start_date
        result.end_date = self.end_date
        result.underlying = self.underlying
        result.strategy_name = self.strategy.__class__.__name__
        result.backtest_duration_seconds = duration

        # Capital and returns
        result.initial_capital = self.initial_capital
        result.final_capital = self._calculate_equity()
        result.total_return = (result.final_capital - result.initial_capital) / result.initial_capital

        # Build equity curve
        if self.equity_history:
            timestamps, equities = zip(*self.equity_history)
            result.equity_curve = pd.Series(equities, index=pd.DatetimeIndex(timestamps))

            # Daily returns
            daily_equity = result.equity_curve.resample('D').last().dropna()
            result.daily_returns = daily_equity.pct_change().dropna()

            # Annualized return
            days = (self.end_date - self.start_date).days
            if days > 0:
                result.annualized_return = (1 + result.total_return) ** (365 / days) - 1

            # Sharpe ratio (assuming 0% risk-free rate for crypto)
            if len(result.daily_returns) > 1:
                daily_mean = result.daily_returns.mean()
                daily_std = result.daily_returns.std()
                if daily_std > 0:
                    result.sharpe_ratio = daily_mean / daily_std * np.sqrt(365)

            # Sortino ratio
            downside_returns = result.daily_returns[result.daily_returns < 0]
            if len(downside_returns) > 0:
                downside_std = downside_returns.std()
                if downside_std > 0:
                    result.sortino_ratio = daily_mean / downside_std * np.sqrt(365)

            # Max drawdown
            peak = result.equity_curve.cummax()
            drawdown = (result.equity_curve - peak) / peak
            result.max_drawdown = drawdown.min()

            # Max drawdown duration
            in_drawdown = drawdown < 0
            if in_drawdown.any():
                drawdown_periods = (~in_drawdown).cumsum()
                drawdown_lengths = in_drawdown.groupby(drawdown_periods).cumsum()
                result.max_drawdown_duration_days = drawdown_lengths.max() * self.interval_seconds / 86400

        # Trade metrics
        trades = self.position_tracker.closed_trades
        result.trades = trades
        result.total_trades = len(trades)

        if trades:
            winners = [t for t in trades if t.net_pnl > 0]
            losers = [t for t in trades if t.net_pnl <= 0]

            result.winning_trades = len(winners)
            result.losing_trades = len(losers)
            result.win_rate = len(winners) / len(trades)

            total_wins = sum(t.net_pnl for t in winners)
            total_losses = abs(sum(t.net_pnl for t in losers))

            if total_losses > 0:
                result.profit_factor = total_wins / total_losses

            result.avg_trade_pnl = sum(t.net_pnl for t in trades) / len(trades)
            result.avg_winner = total_wins / len(winners) if winners else 0
            result.avg_loser = -total_losses / len(losers) if losers else 0
            result.avg_hold_time_hours = sum(t.hold_time_seconds for t in trades) / len(trades) / 3600

            # Consecutive wins/losses
            streak = 0
            max_wins = 0
            max_losses = 0
            for t in trades:
                if t.net_pnl > 0:
                    if streak > 0:
                        streak += 1
                    else:
                        streak = 1
                    max_wins = max(max_wins, streak)
                else:
                    if streak < 0:
                        streak -= 1
                    else:
                        streak = -1
                    max_losses = max(max_losses, abs(streak))
            result.max_consecutive_wins = max_wins
            result.max_consecutive_losses = max_losses

            # Options-specific metrics
            result.avg_iv_entry = np.mean([t.entry_iv for t in trades])
            result.avg_iv_exit = np.mean([t.exit_iv for t in trades])
            result.iv_edge_captured = result.avg_iv_entry - result.avg_iv_exit

            result.delta_pnl = sum(t.delta_pnl for t in trades)
            result.gamma_pnl = sum(t.gamma_pnl for t in trades)
            result.theta_pnl = sum(t.theta_pnl for t in trades)
            result.vega_pnl = sum(t.vega_pnl for t in trades)
            result.theta_captured = result.theta_pnl

        # Fees
        result.total_fees = self.position_tracker.total_fees
        if result.total_return != 0:
            result.fees_pct_of_pnl = result.total_fees / abs(result.final_capital - result.initial_capital)

        # Greeks history
        if self.greeks_history:
            result.greeks_history = pd.DataFrame(self.greeks_history)
            result.avg_portfolio_delta = result.greeks_history['delta'].mean()
            result.avg_portfolio_gamma = result.greeks_history['gamma'].mean()
            result.avg_portfolio_vega = result.greeks_history['vega'].mean()
            result.max_portfolio_delta = result.greeks_history['delta'].abs().max()
            result.max_portfolio_vega = result.greeks_history['vega'].abs().max()

        # P&L attribution
        if self.pnl_attribution:
            result.pnl_attribution = pd.DataFrame(self.pnl_attribution)

        return result


# Simple test strategy for verification
class SimpleVolSellingStrategy(BaseOptionsStrategy):
    """
    Simple volatility selling strategy for testing.

    Sells ATM straddles when IV is elevated and closes on profit target or stop loss.
    """

    def __init__(
        self,
        iv_percentile_threshold: float = 70,
        profit_target_pct: float = 0.30,
        stop_loss_pct: float = 0.50,
        max_positions: int = 1
    ):
        self.iv_percentile_threshold = iv_percentile_threshold
        self.profit_target_pct = profit_target_pct
        self.stop_loss_pct = stop_loss_pct
        self.max_positions = max_positions

        self.positions = {}
        self.iv_history = []
        self._order_counter = 0

    def on_tick(
        self,
        chain: Dict[str, ParsedOptionTick],
        iv_surface: IVSurfaceSnapshot,
        underlying_price: float,
        timestamp: datetime
    ) -> List[OrderEvent]:
        orders = []

        # Track IV history
        self.iv_history.append(iv_surface.atm_iv)
        if len(self.iv_history) > 1000:
            self.iv_history = self.iv_history[-1000:]

        # Check for exit signals on existing positions
        for symbol, position in list(self.positions.items()):
            tick = chain.get(symbol)
            if tick and position.get('entry_price', 0) > 0:
                pnl_pct = (position['entry_price'] - tick.mid_price) / position['entry_price']

                if pnl_pct >= self.profit_target_pct:
                    # Take profit - buy back
                    orders.append(self._create_order(symbol, OrderSide.BUY, 1, timestamp, "TP"))
                elif pnl_pct <= -self.stop_loss_pct:
                    # Stop loss - buy back
                    orders.append(self._create_order(symbol, OrderSide.BUY, 1, timestamp, "SL"))

        # Check for entry signals
        if len(self.positions) < self.max_positions and len(self.iv_history) >= 100:
            iv_percentile = sum(1 for iv in self.iv_history if iv < iv_surface.atm_iv) / len(self.iv_history) * 100

            if iv_percentile >= self.iv_percentile_threshold:
                # IV is elevated - sell ATM straddle
                straddle = iv_surface.get_atm_straddle() if hasattr(iv_surface, 'get_atm_straddle') else None

                # Find ATM call to sell
                atm_strike = min(
                    set(t.strike for t in chain.values()),
                    key=lambda x: abs(x - underlying_price),
                    default=None
                )

                if atm_strike:
                    for tick in chain.values():
                        if tick.strike == atm_strike and tick.option_type == 'call':
                            if tick.symbol not in self.positions:
                                orders.append(self._create_order(
                                    tick.symbol, OrderSide.SELL, 1, timestamp,
                                    f"Sell vol IV={iv_surface.atm_iv:.1%}"
                                ))
                            break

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
            order_id=f"order_{self._order_counter}",
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            order_type=OrderType.MARKET,
            strategy_name="SimpleVolSelling",
            reason=reason
        )

    def on_fill(self, fill: FillEvent):
        if fill.side == OrderSide.SELL:
            self.positions[fill.symbol] = {
                'entry_price': fill.price,
                'entry_time': fill.timestamp
            }
        elif fill.side == OrderSide.BUY:
            if fill.symbol in self.positions:
                del self.positions[fill.symbol]

    def on_position_update(
        self,
        positions: Dict[str, BacktestOptionsPosition],
        portfolio_greeks: PortfolioGreeks
    ):
        pass

    def on_trade_closed(self, trade: ClosedTrade):
        if trade.symbol in self.positions:
            del self.positions[trade.symbol]
