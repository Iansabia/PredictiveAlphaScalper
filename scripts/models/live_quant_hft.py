#!/usr/bin/env python3
"""
LIVE STOCK HFT TRADING - INSTITUTIONAL ALPHA ENGINE v2.0
=========================================================
Adapting "Jane Street" style Order Flow Imbalance (OFI) strategy for stocks:

1. ADAPTIVE ORDER FLOW: Z-score based signal generation
2. VOLATILITY REGIME DETECTION: Adapts to market conditions
3. MULTI-FACTOR CONFIRMATION: OFI + Momentum + Spread analysis
4. DYNAMIC RISK MANAGEMENT: ATR-based TP/SL with trailing stops
5. POSITION SYNCHRONIZATION: Robust sync with Alpaca

Market Hours: 9:30 AM - 4:00 PM ET
Best Performance: First/last 30 minutes (high volume)

Author: PredictiveAlpha Team
"""

import sys
import os
import asyncio
import signal
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Deque
from dataclasses import dataclass
from collections import deque
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.execution import AsyncExecutor
from src.alpha_trader.stream import DataStream
from src.alpha_trader.ui import TerminalDashboard
from src.alpha_trader.adaptive_monitor import AdaptiveMonitor, StrategyType, TradeOutcome
from src.config.universe import STOCKS

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

# ============================================================================
# LOAD OPTIMIZED PARAMETERS
# ============================================================================

def load_optimized_params():
    """Load optimized parameters from JSON file"""
    import json
    params_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "optimized_params", "stock_hft_params.json"
    )
    if os.path.exists(params_path):
        with open(params_path, 'r') as f:
            data = json.load(f)
            logger.info(f"Loaded optimized parameters from {params_path}")
            return data.get('parameters', {})
    return {}

OPTIMIZED = load_optimized_params()

# ============================================================================
# CONFIGURATION - Bayesian Optimized Parameters
# ============================================================================

# NOTE: Sliced to Top 10 to avoid Alpaca Free Plan API limits (405 error).
SYMBOLS = STOCKS[:10]
MAX_POSITIONS = 5
TARGET_RISK_PER_TRADE = 50.0
MAX_POSITION_USD = 5000.0

# Signal Generation - OPTIMIZED via Bayesian Optimization
SIGNAL_THRESHOLD = OPTIMIZED.get('signal_threshold', 0.462)
OFI_WINDOW = 50
OFI_THRESHOLD = OPTIMIZED.get('ofi_threshold', 2.36)
Z_SCORE_THRESH = 2.0
MOMENTUM_WINDOW = 30
MOMENTUM_WEIGHT = OPTIMIZED.get('momentum_weight', 0.316)
MIN_SPREAD_BPS = 5

# Risk Management - OPTIMIZED
TAKE_PROFIT_PCT = OPTIMIZED.get('take_profit', 0.0069)    # 0.69% target
STOP_LOSS_PCT = OPTIMIZED.get('stop_loss', 0.0022)        # 0.22% stop
TRAILING_PCT = OPTIMIZED.get('trailing_pct', 0.003)       # 0.3% trailing

# Volatility Regime Thresholds
VOLATILITY_LOW = 0.01
VOLATILITY_HIGH = 0.025

# Logging
logger.remove()
logger.add("logs/stock_hft.log", rotation="10 MB", level="INFO")


class VolatilityRegime(Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


@dataclass
class Position:
    symbol: str
    qty: int
    entry_price: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = float('inf')

    def __post_init__(self):
        if self.highest_price == 0.0:
            self.highest_price = self.entry_price
        if self.lowest_price == float('inf'):
            self.lowest_price = self.entry_price


@dataclass
class MarketState:
    """Real-time market state for a symbol"""
    mid_price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    spread_bps: float = 0.0
    ofi: float = 0.0
    z_score: float = 0.0
    momentum: float = 0.0
    volatility_regime: VolatilityRegime = VolatilityRegime.NORMAL


class AsyncQuantHFT:
    """
    Institutional-Grade Stock HFT Engine

    Features:
    - Order flow imbalance analysis
    - Z-score signal generation
    - Volatility regime detection
    - Adaptive risk management
    - Position synchronization
    """

    def __init__(self, paper: bool = True):
        self.executor = AsyncExecutor(paper=paper)
        self.stream = DataStream(paper=paper, active_channels=['stock'])
        self.dashboard = TerminalDashboard("STOCK HFT v3.0", SYMBOLS, strategy_type="STOCK_HFT")

        self.data_client = StockHistoricalDataClient(
            os.getenv('ALPACA_API_KEY'),
            os.getenv('ALPACA_SECRET_KEY')
        )

        # State tracking
        self.positions: Dict[str, Position] = {}
        self.latest_quotes: Dict[str, dict] = {}
        self.market_state: Dict[str, MarketState] = {s: MarketState() for s in SYMBOLS}

        # History for indicators
        self.order_flow_history: Dict[str, Deque[float]] = {s: deque(maxlen=OFI_WINDOW) for s in SYMBOLS}
        self.price_history: Dict[str, Deque[float]] = {s: deque(maxlen=200) for s in SYMBOLS}
        self.spread_history: Dict[str, Deque[float]] = {s: deque(maxlen=50) for s in SYMBOLS}

        # Volatility tracking
        self.volatility_atr: Dict[str, float] = {s: 2.0 for s in SYMBOLS}
        self.volatility_regime: Dict[str, VolatilityRegime] = {s: VolatilityRegime.NORMAL for s in SYMBOLS}

        # Cooldowns
        self.last_trade_time: Dict[str, datetime] = {}
        self.min_trade_interval = timedelta(seconds=10)

        # Adaptive Monitor for self-tuning
        self.monitor = AdaptiveMonitor(
            strategy_type=StrategyType.STOCK_HFT,
            report_interval_minutes=30
        )

        # Connect monitor to dashboard
        self.dashboard.set_monitor(self.monitor)

        self.is_running = True

    # ========================================================================
    # MARKET DATA HANDLERS
    # ========================================================================

    async def handle_quote(self, quote):
        """Process incoming quote - build order flow history."""
        symbol = quote.symbol
        mid_price = (quote.bid_price + quote.ask_price) / 2
        spread_bps = ((quote.ask_price - quote.bid_price) / quote.bid_price) * 10000 if quote.bid_price > 0 else 0

        # Store quote
        self.latest_quotes[symbol] = {
            'bid': quote.bid_price,
            'ask': quote.ask_price,
            'bid_size': quote.bid_size,
            'ask_size': quote.ask_size,
            'time': quote.timestamp
        }

        # Calculate order imbalance
        total_size = quote.bid_size + quote.ask_size
        if total_size > 0:
            imbalance = (quote.bid_size - quote.ask_size) / total_size
            self.order_flow_history[symbol].append(imbalance)

        # Track spread
        self.spread_history[symbol].append(spread_bps)

        # Update market state
        state = self.market_state[symbol]
        state.mid_price = mid_price
        state.bid = quote.bid_price
        state.ask = quote.ask_price
        state.spread_bps = spread_bps

    async def handle_trade(self, trade):
        """Process trade tick - trigger signal logic."""
        symbol = trade.symbol
        price = trade.price

        # Update price history
        self.price_history[symbol].append(price)

        # Calculate metrics
        state = self.market_state[symbol]
        z_score = self._calculate_z_score(symbol)
        momentum = self._calculate_momentum(symbol)

        state.z_score = z_score
        state.momentum = momentum
        state.ofi = self.order_flow_history[symbol][-1] if self.order_flow_history[symbol] else 0
        state.volatility_regime = self.volatility_regime.get(symbol, VolatilityRegime.NORMAL)

        # Update dashboard
        status = self._get_status_string(symbol, z_score)
        self.dashboard.update(symbol, price, z_score, "Z-SCORE", status)

        # Manage existing positions
        if symbol in self.positions:
            pos = self.positions[symbol]
            pos.current_price = price

            # Update high/low for trailing
            if pos.side == 'long':
                if price > pos.highest_price:
                    pos.highest_price = price
                pos.unrealized_pnl = (price - pos.entry_price) * pos.qty
            else:
                if price < pos.lowest_price:
                    pos.lowest_price = price
                pos.unrealized_pnl = (pos.entry_price - price) * pos.qty

            self.dashboard.update_position(symbol, pos.qty, pos.entry_price, pos.current_price, pos.side.upper())
            await self._manage_position(symbol, price)
            return

        # Check for new signals
        if len(self.positions) < MAX_POSITIONS:
            await self._check_entry(symbol, price, state)

    # ========================================================================
    # SIGNAL GENERATION
    # ========================================================================

    def _calculate_z_score(self, symbol: str) -> float:
        """Calculate Z-score of order flow imbalance."""
        history = self.order_flow_history[symbol]
        if len(history) < OFI_WINDOW:
            return 0.0

        vals = np.array(history)
        mean = np.mean(vals)
        std = np.std(vals)

        if std > 0:
            return (vals[-1] - mean) / std
        return 0.0

    def _calculate_momentum(self, symbol: str) -> float:
        """Calculate price momentum."""
        history = self.price_history[symbol]
        if len(history) < MOMENTUM_WINDOW:
            return 0.0

        prices = list(history)[-MOMENTUM_WINDOW:]
        if prices[0] == 0:
            return 0.0

        return (prices[-1] - prices[0]) / prices[0] * 100

    async def _check_entry(self, symbol: str, price: float, state: MarketState):
        """Check for entry signals with multi-factor confirmation."""
        z_score = state.z_score

        if abs(z_score) < Z_SCORE_THRESH:
            return

        # Cooldown check (uses adaptive monitor)
        if symbol in self.last_trade_time:
            if datetime.now() - self.last_trade_time[symbol] < self.monitor.get_min_trade_interval():
                return

        quote = self.latest_quotes.get(symbol)
        if not quote:
            return

        # Spread check - tighter for stocks
        max_spread = self._get_max_spread_for_regime(state.volatility_regime)
        if state.spread_bps > max_spread:
            return

        # Momentum confirmation
        # For long: z_score > 0 AND momentum not strongly negative
        # For short: z_score < 0 AND momentum not strongly positive
        if z_score > Z_SCORE_THRESH:
            if state.momentum < -1.0:  # Strong negative momentum - skip long
                return
            side = OrderSide.BUY
            side_str = 'long'
        elif z_score < -Z_SCORE_THRESH:
            if state.momentum > 1.0:  # Strong positive momentum - skip short
                return
            side = OrderSide.SELL
            side_str = 'short'
        else:
            return

        qty = self._calculate_position_size(symbol, price)
        await self._enter_position(symbol, side, side_str, qty, price, z_score)

    # ========================================================================
    # POSITION MANAGEMENT
    # ========================================================================

    async def _enter_position(self, symbol: str, side: OrderSide, side_str: str, qty: int, price: float, z_score: float):
        """Execute entry order."""
        trigger_time = datetime.now()

        # Track order submission for fill time
        self.monitor.record_order_submitted(symbol)

        req = MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
        order = await self.executor.submit_order(req, trigger_time=trigger_time)

        if order:
            # Record position opened
            self.monitor.record_position_opened(symbol)
            new_pos = Position(
                symbol=symbol,
                qty=qty,
                entry_price=price,
                side=side_str,
                entry_time=datetime.now(),
                current_price=price,
                highest_price=price,
                lowest_price=price
            )
            self.positions[symbol] = new_pos
            self.last_trade_time[symbol] = datetime.now()

            self.dashboard.update_position(symbol, qty, price, price, side_str.upper())
            self.dashboard.log(f"OPEN {symbol} {side_str.upper()} @ ${price:.2f} | Z={z_score:.2f}")

    async def _manage_position(self, symbol: str, current_price: float):
        """
        Risk management with:
        - Dynamic TP/SL based on ATR
        - Trailing stops
        - Time-based exit
        """
        pos = self.positions[symbol]
        regime = self.volatility_regime.get(symbol, VolatilityRegime.NORMAL)
        atr = self.volatility_atr.get(symbol, 2.0)
        atr_pct = atr / pos.entry_price if pos.entry_price > 0 else 0.02

        # Dynamic TP/SL based on regime
        tp_mult, sl_mult, trail_mult = self._get_exit_params(regime)

        tp_pct = max(0.003, atr_pct * tp_mult)   # Min 0.3% TP
        sl_pct = max(0.0015, atr_pct * sl_mult)  # Min 0.15% SL
        trail_pct = max(0.001, atr_pct * trail_mult)

        # Calculate P&L
        if pos.side == 'long':
            pnl_pct = (current_price - pos.entry_price) / pos.entry_price
            drawdown_from_high = (pos.highest_price - current_price) / pos.highest_price
        else:
            pnl_pct = (pos.entry_price - current_price) / pos.entry_price
            drawdown_from_low = (current_price - pos.lowest_price) / pos.lowest_price if pos.lowest_price > 0 else 0

        exit_reason = None

        # 1. TAKE PROFIT
        if pnl_pct >= tp_pct:
            exit_reason = f"TP +{pnl_pct:.2%}"

        # 2. STOP LOSS
        elif pnl_pct <= -sl_pct:
            exit_reason = f"SL {pnl_pct:.2%}"

        # 3. TRAILING STOP
        elif pos.side == 'long' and pnl_pct > 0.002 and drawdown_from_high > trail_pct:
            exit_reason = f"TRAIL +{pnl_pct:.2%}"
        elif pos.side == 'short' and pnl_pct > 0.002:
            drawdown = drawdown_from_low if 'drawdown_from_low' in dir() else 0
            if drawdown > trail_pct:
                exit_reason = f"TRAIL +{pnl_pct:.2%}"

        # 4. TIME EXIT (3 min for HFT)
        elif (datetime.now() - pos.entry_time).total_seconds() > 180:
            exit_reason = f"TIMEOUT {pnl_pct:.2%}"

        if exit_reason:
            await self._close_position(symbol, exit_reason)

    async def _close_position(self, symbol: str, reason: str):
        """Close position and cleanup."""
        pos = self.positions.get(symbol)
        if not pos:
            return

        # Calculate P&L and hold time
        pnl = pos.unrealized_pnl
        pnl_pct = (pos.current_price - pos.entry_price) / pos.entry_price if pos.side == 'long' and pos.entry_price > 0 else 0
        if pos.side == 'short' and pos.entry_price > 0:
            pnl_pct = (pos.entry_price - pos.current_price) / pos.entry_price
        hold_time = (datetime.now() - pos.entry_time).total_seconds()

        # Extract exit type from reason string
        exit_type = 'TIMEOUT'
        if reason.startswith('TP'):
            exit_type = 'TP'
        elif reason.startswith('SL'):
            exit_type = 'SL'
        elif reason.startswith('TRAIL'):
            exit_type = 'TRAIL'

        # Record trade outcome for adaptive monitoring
        outcome = TradeOutcome(
            trade_id=f"{symbol}_{pos.entry_time.timestamp()}",
            symbol=symbol,
            contract_symbol=symbol,
            entry_time=pos.entry_time,
            exit_time=datetime.now(),
            entry_price=pos.entry_price,
            exit_price=pos.current_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=exit_type,
            hold_time_seconds=hold_time,
            side=pos.side
        )
        self.monitor.record_trade_outcome(outcome)

        await self.executor.close_position(symbol)
        del self.positions[symbol]
        self.dashboard.update_position(symbol, 0, 0, 0, "")
        self.dashboard.log(f"{reason} {symbol}")

    def _get_exit_params(self, regime: VolatilityRegime) -> tuple:
        """Get TP/SL multipliers based on regime."""
        if regime == VolatilityRegime.LOW:
            return (0.4, 0.25, 0.15)  # Tight
        elif regime == VolatilityRegime.HIGH:
            return (0.7, 0.4, 0.3)    # Wide
        else:
            return (0.5, 0.3, 0.2)    # Normal

    # ========================================================================
    # RISK MANAGEMENT
    # ========================================================================

    def _calculate_position_size(self, symbol: str, price: float) -> int:
        """ATR-based position sizing."""
        atr = self.volatility_atr.get(symbol, 2.0)
        stop_dist = atr * 1.5

        qty = TARGET_RISK_PER_TRADE / stop_dist

        if qty * price > MAX_POSITION_USD:
            qty = MAX_POSITION_USD / price

        return max(1, int(qty))

    def _get_max_spread_for_regime(self, regime: VolatilityRegime) -> float:
        """Get max spread in bps based on regime."""
        if regime == VolatilityRegime.LOW:
            return 3.0   # 0.03%
        elif regime == VolatilityRegime.HIGH:
            return 10.0  # 0.10%
        else:
            return 5.0   # 0.05%

    def _get_status_string(self, symbol: str, z_score: float) -> str:
        """Generate status string for dashboard."""
        if symbol in self.positions:
            return "HOLDING"
        elif abs(z_score) > Z_SCORE_THRESH:
            return "SIGNAL"
        elif abs(z_score) > Z_SCORE_THRESH * 0.8:
            return "NEAR"
        else:
            return "WATCHING"

    # ========================================================================
    # BACKGROUND TASKS
    # ========================================================================

    async def update_volatility_map(self):
        """Update ATR and volatility regime for all symbols."""
        while self.is_running:
            for symbol in SYMBOLS:
                try:
                    loop = asyncio.get_event_loop()
                    bars = await loop.run_in_executor(None, self._fetch_daily_bars, symbol)

                    if not bars.empty and len(bars) >= 14:
                        # Calculate ATR
                        high_low = bars['high'] - bars['low']
                        high_close = np.abs(bars['high'] - bars['close'].shift())
                        low_close = np.abs(bars['low'] - bars['close'].shift())
                        ranges = pd.concat([high_low, high_close, low_close], axis=1)
                        true_range = np.max(ranges, axis=1)
                        atr = true_range.rolling(14).mean().iloc[-1]
                        self.volatility_atr[symbol] = max(0.01, atr)

                        # Determine regime
                        last_price = bars['close'].iloc[-1]
                        if last_price > 0:
                            atr_pct = atr / last_price
                            if atr_pct < VOLATILITY_LOW:
                                self.volatility_regime[symbol] = VolatilityRegime.LOW
                            elif atr_pct > VOLATILITY_HIGH:
                                self.volatility_regime[symbol] = VolatilityRegime.HIGH
                            else:
                                self.volatility_regime[symbol] = VolatilityRegime.NORMAL

                except Exception as e:
                    logger.debug(f"Volatility update failed for {symbol}: {e}")

            await asyncio.sleep(3600)

    def _fetch_daily_bars(self, symbol) -> pd.DataFrame:
        """Fetch daily bars for volatility calculation."""
        try:
            end = datetime.now()
            start = end - timedelta(days=30)
            req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
            return self.data_client.get_stock_bars(req).df
        except:
            return pd.DataFrame()

    async def sync_positions_task(self):
        """Background task to sync positions with Alpaca."""
        while self.is_running:
            try:
                loop = asyncio.get_event_loop()
                alpaca_positions = await loop.run_in_executor(None, self.executor.client.get_all_positions)

                current_symbols = []
                for p in alpaca_positions:
                    symbol = p.symbol

                    # Only track our symbols
                    if symbol not in SYMBOLS:
                        continue

                    current_symbols.append(symbol)

                    qty = int(float(p.qty))
                    entry = float(p.avg_entry_price)
                    current = float(p.current_price)
                    pnl = float(p.unrealized_pl)
                    side = 'long' if qty > 0 else 'short'

                    if symbol not in self.positions:
                        self.positions[symbol] = Position(
                            symbol=symbol, qty=abs(qty), entry_price=entry, side=side,
                            entry_time=datetime.now(), current_price=current, unrealized_pnl=pnl
                        )
                        self.dashboard.log(f"SYNCED {symbol}")
                    else:
                        pos = self.positions[symbol]
                        pos.qty = abs(qty)
                        pos.entry_price = entry
                        pos.current_price = current
                        pos.unrealized_pnl = pnl
                        if current > pos.highest_price:
                            pos.highest_price = current
                        if current < pos.lowest_price:
                            pos.lowest_price = current

                    self.dashboard.update_position(symbol, abs(qty), entry, current, side.upper())

                # Cleanup closed positions
                for s in list(self.positions.keys()):
                    if s not in current_symbols:
                        del self.positions[s]
                        self.dashboard.update_position(s, 0, 0, 0, "")

            except Exception as e:
                logger.debug(f"Position sync error: {e}")

            await asyncio.sleep(2)

    async def initialize_prices(self):
        """Fetch initial prices for dashboard."""
        self.dashboard.log("Initializing Market Data...")
        try:
            req = StockSnapshotRequest(symbol_or_symbols=SYMBOLS)
            loop = asyncio.get_event_loop()
            snapshots = await loop.run_in_executor(None, self.data_client.get_stock_snapshot, req)

            for symbol, snapshot in snapshots.items():
                if snapshot.latest_trade:
                    price = snapshot.latest_trade.price
                    self.dashboard.update(symbol, price, 0.0, "Z-SCORE", "CONNECTED")
                    self.price_history[symbol].append(price)

            self.dashboard.log("Market Data Loaded - Engine Active")
        except Exception as e:
            self.dashboard.log(f"Init Warning: {e}")

    # ========================================================================
    # MAIN RUN LOOP
    # ========================================================================

    async def run(self):
        """Main entry point."""
        # Set up signal handlers for graceful shutdown
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(self.shutdown()))

        asyncio.create_task(self.update_volatility_map())
        asyncio.create_task(self.sync_positions_task())

        await self.initialize_prices()

        await self.stream.subscribe_stock_quotes(SYMBOLS, self.handle_quote)
        await self.stream.subscribe_stock_trades(SYMBOLS, self.handle_trade)

        await self.stream.start()

        # Dashboard refresh loop (Rich Live - no scrolling)
        with self.dashboard:
            while self.is_running:
                self.dashboard.display()
                await asyncio.sleep(0.5)

        # Clean shutdown - close streams properly
        await self._cleanup()

    async def shutdown(self):
        """Graceful async shutdown."""
        logger.info("Shutdown signal received...")
        self.is_running = False

    async def _cleanup(self):
        """Clean up resources before exit."""
        logger.info("Cleaning up resources...")
        try:
            # Close the websocket stream properly
            if self.stream:
                await self.stream.stop()
        except Exception as e:
            logger.debug(f"Stream cleanup: {e}")

        # Save adaptive params
        self.monitor.force_save()
        logger.info("Quant HFT shutdown complete")


def main():
    trader = AsyncQuantHFT(paper=True)
    asyncio.run(trader.run())


if __name__ == "__main__":
    main()
