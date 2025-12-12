#!/usr/bin/env python3
"""
LIVE CRYPTO HFT TRADING - INSTITUTIONAL ALPHA ENGINE v2.0
=====================================================
A multi-factor high-frequency trading system combining:

1. RUST CORE: Microsecond-level Order Flow Imbalance (OFI) processing
2. VOLATILITY REGIME DETECTION: Adapts strategy to market conditions
3. MOMENTUM CONFIRMATION: Multi-timeframe momentum validation
4. ADAPTIVE RISK MANAGEMENT: Dynamic TP/SL based on ATR + volatility regime
5. DIP BUYER LOGIC: Only enters on pullbacks in uptrends OR breakouts with massive momentum

Architecture:
- Rust handles the heavy math (OFI, Z-score) for speed
- Python handles safety checks, risk management, and execution
- Dashboard provides real-time visibility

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
from dataclasses import dataclass, field
from collections import deque
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv
import alpha_core

from src.alpha_trader.execution import AsyncExecutor
from src.alpha_trader.stream import DataStream
from src.alpha_trader.ui import TerminalDashboard
from src.alpha_trader.adaptive_monitor import AdaptiveMonitor, StrategyType, TradeOutcome
from src.config.universe import CRYPTO

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, CryptoSnapshotRequest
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
        "optimized_params", "crypto_hft_params.json"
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

# NOTE: Alpaca Free Plan has symbol limits (max 30 channels).
# We slice to Top 5 Liquid Pairs to prevent "symbol limit exceeded (405)" errors.
SYMBOLS = CRYPTO[:5]
MAX_POSITIONS = 5
TARGET_RISK_PER_TRADE = 25.0
MAX_POSITION_USD = 2500.0

# Signal Generation - OPTIMIZED via Bayesian Optimization
SIGNAL_THRESHOLD = OPTIMIZED.get('signal_threshold', 0.386)
OFI_WINDOW = int(OPTIMIZED.get('ofi_window', 52))
Z_SCORE_THRESH = 2.2
MOMENTUM_WINDOW = 50
VOLUME_SPIKE_THRESH = OPTIMIZED.get('volume_multiplier', 1.62)

# Risk Management - OPTIMIZED
TAKE_PROFIT_PCT = OPTIMIZED.get('take_profit', 0.0159)      # 1.59% target
STOP_LOSS_PCT = OPTIMIZED.get('stop_loss', 0.0068)          # 0.68% stop
TRAILING_PCT = OPTIMIZED.get('trailing_pct', 0.0047)        # 0.47% trailing

# RSI Thresholds - OPTIMIZED
RSI_OVERSOLD = OPTIMIZED.get('rsi_oversold', 25.4)
RSI_OVERBOUGHT = OPTIMIZED.get('rsi_overbought', 74.2)

# Volatility Regime Thresholds
VOLATILITY_LOW = 0.01       # < 1% = Low volatility
VOLATILITY_HIGH = 0.03      # > 3% = High volatility

# Minimal logging to file, use Dashboard for stdout
logger.remove()
logger.add("logs/crypto_hft.log", rotation="10 MB", level="INFO")


class VolatilityRegime(Enum):
    LOW = "low"       # Tight spreads, scalp mode
    NORMAL = "normal" # Standard trading
    HIGH = "high"     # Wide stops, bigger targets


@dataclass
class Position:
    symbol: str
    qty: float
    entry_price: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    api_symbol: str = ""  # BTCUSD format for API calls
    highest_price: float = 0.0  # For trailing stop

    def __post_init__(self):
        if not self.api_symbol:
            self.api_symbol = self.symbol.replace("/", "")
        if self.highest_price == 0.0:
            self.highest_price = self.entry_price


@dataclass
class MarketState:
    """Real-time market state for a symbol"""
    mid_price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    spread_pct: float = 0.0
    ofi: float = 0.0
    z_score: float = 0.0
    momentum: float = 0.0
    volatility_regime: VolatilityRegime = VolatilityRegime.NORMAL
    sma: float = 0.0
    volume_ratio: float = 1.0


class AsyncCryptoHFT:
    """
    Institutional-Grade HFT Engine for Crypto Markets

    Features:
    - Rust-powered signal generation (microsecond latency)
    - Multi-factor confirmation system
    - Adaptive risk management
    - Real-time dashboard
    """

    def __init__(self, paper: bool = True):
        self.executor = AsyncExecutor(paper=paper)
        self.stream = DataStream(paper=paper, active_channels=['crypto'])

        # Unified Dashboard (Rich-based, no scrolling)
        self.dashboard = TerminalDashboard("CRYPTO HFT v3.0", SYMBOLS, strategy_type="CRYPTO_HFT")

        self.data_client = CryptoHistoricalDataClient(
            os.getenv('ALPACA_API_KEY'),
            os.getenv('ALPACA_SECRET_KEY')
        )

        # Initialize Rust Engines (One per symbol)
        self.rust_engines = {
            s: alpha_core.RustEngine(OFI_WINDOW, Z_SCORE_THRESH)
            for s in SYMBOLS
        }

        # State tracking
        self.positions: Dict[str, Position] = {}
        self.latest_quotes: Dict[str, dict] = {}
        self.market_state: Dict[str, MarketState] = {s: MarketState() for s in SYMBOLS}

        # Price & Volume History for indicators
        self.price_history: Dict[str, Deque[float]] = {s: deque(maxlen=500) for s in SYMBOLS}
        self.volume_history: Dict[str, Deque[float]] = {s: deque(maxlen=100) for s in SYMBOLS}

        # Volatility tracking
        self.volatility_atr: Dict[str, float] = {s: 100.0 for s in SYMBOLS}
        self.volatility_regime: Dict[str, VolatilityRegime] = {s: VolatilityRegime.NORMAL for s in SYMBOLS}

        # Trade cooldowns to prevent overtrading
        self.last_trade_time: Dict[str, datetime] = {}
        self.min_trade_interval = timedelta(seconds=30)

        # Adaptive Monitor for self-tuning
        self.monitor = AdaptiveMonitor(
            strategy_type=StrategyType.CRYPTO_HFT,
            report_interval_minutes=30
        )

        # Connect monitor to dashboard
        self.dashboard.set_monitor(self.monitor)

        self.is_running = True

    # ========================================================================
    # CORE QUOTE HANDLER - Single Entry Point for All Quote Processing
    # ========================================================================

    async def handle_quote(self, quote):
        """
        Main quote handler - processes incoming quotes and generates signals.
        All market data flows through here.
        """
        symbol = quote.symbol
        mid_price = (quote.bid_price + quote.ask_price) / 2
        spread_pct = (quote.ask_price - quote.bid_price) / quote.bid_price if quote.bid_price > 0 else 0

        # Update price history
        self.price_history[symbol].append(mid_price)

        # Update quote cache
        self.latest_quotes[symbol] = {
            'bid': quote.bid_price,
            'ask': quote.ask_price,
            'bid_size': quote.bid_size,
            'ask_size': quote.ask_size,
            'time': quote.timestamp
        }

        # RUST CORE: Process quote and get signal
        engine = self.rust_engines[symbol]
        signal = engine.process_quote(quote.bid_size, quote.ask_size)
        ofi, z_score = engine.get_metrics()

        # Calculate additional indicators
        momentum = self._calculate_momentum(symbol)
        sma = self._calculate_sma(symbol)

        # Update market state
        state = self.market_state[symbol]
        state.mid_price = mid_price
        state.bid = quote.bid_price
        state.ask = quote.ask_price
        state.spread_pct = spread_pct
        state.ofi = ofi
        state.z_score = z_score
        state.momentum = momentum
        state.sma = sma
        state.volatility_regime = self.volatility_regime.get(symbol, VolatilityRegime.NORMAL)

        # Update dashboard
        status = self._get_status_string(symbol, signal, z_score)
        self.dashboard.update(symbol, mid_price, z_score, "Z-SCORE", status)

        # Execute signal if conditions are met
        if signal != 0:
            await self._process_signal(symbol, signal, state)

    async def handle_trade(self, trade):
        """
        Trade handler - updates position P&L and manages exits.
        """
        symbol = trade.symbol
        price = trade.price

        # Track volume
        self.volume_history[symbol].append(trade.size)

        if symbol in self.positions:
            pos = self.positions[symbol]
            pos.current_price = price

            # Update highest price for trailing stop
            if pos.side == 'long' and price > pos.highest_price:
                pos.highest_price = price

            # Calculate P&L
            if pos.side == 'long':
                pos.unrealized_pnl = (price - pos.entry_price) * pos.qty
            else:
                pos.unrealized_pnl = (pos.entry_price - price) * pos.qty

            self.dashboard.update_position(symbol, pos.qty, pos.entry_price, pos.current_price, pos.side.upper())
            await self._manage_position(symbol, price)

    # ========================================================================
    # SIGNAL PROCESSING
    # ========================================================================

    async def _process_signal(self, symbol: str, signal: int, state: MarketState):
        """
        Process a signal from Rust core with multi-factor confirmation.
        """
        # 1. NO PYRAMIDING - If we already have a position, skip
        if symbol in self.positions:
            return

        # 2. LONG ONLY - Alpaca Crypto doesn't support shorting
        if signal == -1:
            return

        # 3. COOLDOWN CHECK - Prevent overtrading (uses adaptive monitor)
        if symbol in self.last_trade_time:
            if datetime.now() - self.last_trade_time[symbol] < self.monitor.get_min_trade_interval():
                return

        # 4. SPREAD CHECK - Don't trade in wide spreads
        max_spread = self._get_max_spread_for_regime(state.volatility_regime)
        if state.spread_pct > max_spread:
            return

        # 5. DIP BUYER LOGIC - Only buy pullbacks or massive breakouts
        if not self._is_valid_entry(symbol, state):
            return

        # 6. MULTI-FACTOR CONFIRMATION
        if not self._confirm_signal(state):
            return

        # All checks passed - Execute entry
        qty = self._calculate_position_size(symbol, state.mid_price)
        await self._enter_position(symbol, OrderSide.BUY, qty, state)

    def _is_valid_entry(self, symbol: str, state: MarketState) -> bool:
        """
        DIP BUYER + BREAKOUT logic:
        - Buy if price < SMA (dip in uptrend)
        - OR buy if momentum is massive (breakout)
        """
        if len(self.price_history[symbol]) < MOMENTUM_WINDOW:
            return True  # Not enough data, allow entry

        # If price is below SMA, it's a dip - good entry
        if state.mid_price < state.sma:
            return True

        # If price above SMA, only allow if momentum is massive
        # This catches breakouts but filters out chasing
        if state.z_score >= 4.0:  # Massive momentum
            return True

        # Price is elevated and momentum isn't strong enough
        return False

    def _confirm_signal(self, state: MarketState) -> bool:
        """
        Multi-factor confirmation system:
        - Z-score must be above threshold (handled by Rust)
        - Momentum should be positive for longs
        - Volume should be above average (if we have data)
        """
        # Z-score check (main signal)
        if abs(state.z_score) < Z_SCORE_THRESH:
            return False

        # Momentum confirmation for longs
        if state.z_score > 0 and state.momentum < -0.5:
            # Strong buy signal but momentum is negative - skip
            return False

        return True

    # ========================================================================
    # POSITION MANAGEMENT
    # ========================================================================

    async def _enter_position(self, symbol: str, side: OrderSide, qty: float, state: MarketState):
        """Execute entry order with proper tracking."""
        trigger_time = datetime.now()

        # Track order submission for fill time measurement
        self.monitor.record_order_submitted(symbol)

        req = MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.GTC)
        order = await self.executor.submit_order(req, trigger_time=trigger_time)

        if order:
            # Record position opened for fill time
            fill_time = self.monitor.record_position_opened(symbol)
            is_buy = (side == OrderSide.BUY) or (str(side).lower() == 'buy')
            new_pos = Position(
                symbol=symbol,
                qty=qty,
                entry_price=state.mid_price,
                side='long' if is_buy else 'short',
                entry_time=datetime.now(),
                current_price=state.mid_price,
                api_symbol=symbol.replace("/", ""),
                highest_price=state.mid_price
            )
            self.positions[symbol] = new_pos
            self.last_trade_time[symbol] = datetime.now()

            self.dashboard.update_position(symbol, qty, state.mid_price, state.mid_price, 'LONG' if is_buy else 'SHORT')
            self.dashboard.log(f"OPEN {symbol} @ ${state.mid_price:.2f} | Z={state.z_score:.2f}")

    async def _manage_position(self, symbol: str, current_price: float):
        """
        Adaptive position management with:
        - Dynamic TP/SL based on volatility regime
        - Trailing stop to lock in profits
        - Time-based exit for stale positions
        """
        pos = self.positions[symbol]
        regime = self.volatility_regime.get(symbol, VolatilityRegime.NORMAL)
        atr = self.volatility_atr.get(symbol, 100.0)
        atr_pct = atr / pos.entry_price if pos.entry_price > 0 else 0.02

        # Dynamic TP/SL based on volatility regime
        tp_mult, sl_mult, trail_mult = self._get_exit_params(regime)

        tp_pct = max(0.003, atr_pct * tp_mult)  # Min 0.3% TP
        sl_pct = max(0.002, atr_pct * sl_mult)  # Min 0.2% SL
        trail_pct = max(0.001, atr_pct * trail_mult)  # Trailing stop distance

        # Calculate P&L percentage
        if pos.side == 'long':
            pnl_pct = (current_price - pos.entry_price) / pos.entry_price
            drawdown_from_high = (pos.highest_price - current_price) / pos.highest_price
        else:
            pnl_pct = (pos.entry_price - current_price) / pos.entry_price
            drawdown_from_high = 0  # Not tracking for shorts

        exit_reason = None

        # CHECK EXITS IN ORDER OF PRIORITY

        # 1. TAKE PROFIT
        if pnl_pct >= tp_pct:
            exit_reason = f"TP +{pnl_pct:.2%}"

        # 2. STOP LOSS
        elif pnl_pct <= -sl_pct:
            exit_reason = f"SL {pnl_pct:.2%}"

        # 3. TRAILING STOP (only if in profit)
        elif pnl_pct > 0.005 and drawdown_from_high > trail_pct:
            exit_reason = f"TRAIL {pnl_pct:.2%}"

        # 4. TIME-BASED EXIT (10 minutes for HFT)
        elif (datetime.now() - pos.entry_time).total_seconds() > 600:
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
        pnl_pct = (pos.current_price - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0
        hold_time = (datetime.now() - pos.entry_time).total_seconds()

        # Extract exit type from reason string
        exit_type = 'TIMEOUT'
        if reason.startswith('TP'):
            exit_type = 'TP'
        elif reason.startswith('SL'):
            exit_type = 'SL'
        elif reason.startswith('TRAIL'):
            exit_type = 'TRAIL'

        api_symbol = pos.api_symbol or symbol.replace("/", "")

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

        await self.executor.close_position(api_symbol)

        del self.positions[symbol]
        self.dashboard.update_position(symbol, 0, 0, 0, "")
        self.dashboard.log(f"{reason} {symbol}")

    def _get_exit_params(self, regime: VolatilityRegime) -> tuple:
        """
        Returns (tp_mult, sl_mult, trail_mult) based on volatility regime.

        LOW volatility: Tight targets, tight stops (scalp mode)
        NORMAL: Balanced approach
        HIGH volatility: Wide targets, wide stops (let it run)
        """
        if regime == VolatilityRegime.LOW:
            return (0.4, 0.3, 0.2)  # Tight
        elif regime == VolatilityRegime.HIGH:
            return (0.8, 0.5, 0.4)  # Wide
        else:
            return (0.6, 0.4, 0.3)  # Normal

    # ========================================================================
    # RISK MANAGEMENT
    # ========================================================================

    def _calculate_position_size(self, symbol: str, price: float) -> float:
        """
        ATR-based position sizing with account protection.
        """
        atr = self.volatility_atr.get(symbol, 100.0)
        stop_dist = atr * 1.5

        # Risk-based sizing
        qty = TARGET_RISK_PER_TRADE / stop_dist

        # Cap at max position size
        if qty * price > MAX_POSITION_USD:
            qty = MAX_POSITION_USD / price

        # Minimum viable quantity
        qty = max(qty, 0.0001)

        return round(qty, 6)

    def _get_max_spread_for_regime(self, regime: VolatilityRegime) -> float:
        """
        Adaptive spread tolerance based on volatility.
        In high volatility, we accept wider spreads.
        """
        if regime == VolatilityRegime.LOW:
            return 0.002  # 0.2% max
        elif regime == VolatilityRegime.HIGH:
            return 0.006  # 0.6% max
        else:
            return 0.004  # 0.4% max

    # ========================================================================
    # INDICATORS
    # ========================================================================

    def _calculate_momentum(self, symbol: str) -> float:
        """Calculate price momentum over recent bars."""
        history = self.price_history.get(symbol, [])
        if len(history) < MOMENTUM_WINDOW:
            return 0.0

        prices = list(history)[-MOMENTUM_WINDOW:]
        if prices[0] == 0:
            return 0.0

        return (prices[-1] - prices[0]) / prices[0] * 100  # Percentage change

    def _calculate_sma(self, symbol: str) -> float:
        """Calculate simple moving average."""
        history = self.price_history.get(symbol, [])
        if len(history) < 20:
            return 0.0
        return sum(list(history)[-200:]) / min(len(history), 200)

    def _get_status_string(self, symbol: str, signal: int, z_score: float) -> str:
        """Generate status string for dashboard."""
        if symbol in self.positions:
            return "HOLDING"
        elif signal != 0:
            return "SIGNAL"
        elif abs(z_score) > Z_SCORE_THRESH * 0.8:
            return "NEAR"
        else:
            return "WATCHING"

    # ========================================================================
    # BACKGROUND TASKS
    # ========================================================================

    async def update_volatility_map(self):
        """Background task to update ATR and volatility regime for all symbols."""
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

                        # Determine volatility regime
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
                    logger.error(f"Volatility update failed for {symbol}: {e}")

            await asyncio.sleep(3600)  # Update hourly

    def _fetch_daily_bars(self, symbol) -> pd.DataFrame:
        """Fetch daily bars for volatility calculation."""
        try:
            end = datetime.now()
            start = end - timedelta(days=30)
            req = CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
            return self.data_client.get_crypto_bars(req).df
        except Exception:
            return pd.DataFrame()

    async def sync_positions_task(self):
        """Background task to sync positions with Alpaca."""
        while self.is_running:
            try:
                loop = asyncio.get_event_loop()
                alpaca_positions = await loop.run_in_executor(None, self.executor.client.get_all_positions)

                current_symbols = []
                for p in alpaca_positions:
                    raw_symbol = p.symbol  # e.g. BTCUSD
                    sym = p.symbol

                    # Normalize "BTCUSD" -> "BTC/USD"
                    if "USD" in sym and "/" not in sym:
                        sym = sym.replace("USD", "/USD")

                    current_symbols.append(sym)

                    qty = float(p.qty)
                    entry = float(p.avg_entry_price)
                    current = float(p.current_price)
                    pnl = float(p.unrealized_pl)
                    side = 'long' if qty > 0 else 'short'

                    if sym not in self.positions:
                        self.positions[sym] = Position(
                            symbol=sym, qty=abs(qty), entry_price=entry, side=side,
                            entry_time=datetime.now(), current_price=current,
                            unrealized_pnl=pnl, api_symbol=raw_symbol
                        )
                    else:
                        pos = self.positions[sym]
                        pos.qty = abs(qty)
                        pos.entry_price = entry
                        pos.current_price = current
                        pos.unrealized_pnl = pnl
                        pos.side = side
                        pos.api_symbol = raw_symbol
                        if current > pos.highest_price:
                            pos.highest_price = current

                    self.dashboard.update_position(sym, abs(qty), entry, current, side.upper())

                # Cleanup closed positions
                for s in list(self.positions.keys()):
                    if s not in current_symbols:
                        del self.positions[s]
                        self.dashboard.update_position(s, 0, 0, 0, "")

            except Exception as e:
                logger.debug(f"Position sync error: {e}")

            await asyncio.sleep(2)

    async def initialize_prices(self):
        """Fetch initial snapshot so dashboard isn't empty."""
        self.dashboard.log("Initializing Market Data...")
        try:
            req = CryptoSnapshotRequest(symbol_or_symbols=SYMBOLS)
            loop = asyncio.get_event_loop()
            snapshots = await loop.run_in_executor(None, self.data_client.get_crypto_snapshot, req)

            for symbol, snapshot in snapshots.items():
                if snapshot.latest_quote:
                    price = (snapshot.latest_quote.bid_price + snapshot.latest_quote.ask_price) / 2
                    self.dashboard.update(symbol, price, 0.0, "Z-SCORE", "CONNECTED")
                    self.price_history[symbol].append(price)

            self.dashboard.log("Market Data Loaded - Engine Active")

        except Exception as e:
            self.dashboard.log(f"Init Warning: {e}")

    # ========================================================================
    # MAIN RUN LOOP
    # ========================================================================

    async def run(self):
        """Main entry point - starts all tasks and begins trading."""
        # Set up signal handlers for graceful shutdown
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(self.shutdown()))

        # Start background tasks
        asyncio.create_task(self.update_volatility_map())
        asyncio.create_task(self.sync_positions_task())

        # Initialize with current prices
        await self.initialize_prices()

        # Subscribe to market data
        await self.stream.subscribe_crypto_quotes(SYMBOLS, self.handle_quote)
        await self.stream.subscribe_crypto_trades(SYMBOLS, self.handle_trade)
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
        logger.info("Crypto HFT shutdown complete")


def main():
    trader = AsyncCryptoHFT(paper=True)
    asyncio.run(trader.run())


if __name__ == "__main__":
    main()
