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

# CRITICAL: Set PyTorch threading before any other imports
# Prevents segfaults on macOS with asyncio
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['PYTORCH_MPS_FALLBACK_POLICY'] = 'error'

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
from src.alpha_trader.ml_adaptive_engine import MLAdaptiveEngine, PerAssetMLManager, MarketFeatures, TradeRecord, MarketRegime, STRATEGY_DEFAULTS
from src.alpha_trader.neural_alpha_engine import create_neural_alpha_engine, NeuralSignal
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

# NOTE: Sliced to Top 5 to avoid Alpaca Free Plan API limits (429 rate limit).
# If running multiple algos simultaneously, reduce further.
SYMBOLS = STOCKS[:5]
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
    entry_z_score: float = 0.0  # Z-score at entry for mean reversion exit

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
        self.volume_history: Dict[str, Deque[float]] = {s: deque(maxlen=100) for s in SYMBOLS}

        # Volatility tracking
        self.volatility_atr: Dict[str, float] = {s: 2.0 for s in SYMBOLS}
        self.volatility_regime: Dict[str, VolatilityRegime] = {s: VolatilityRegime.NORMAL for s in SYMBOLS}

        # Cooldowns
        self.last_trade_time: Dict[str, datetime] = {}
        self.min_trade_interval = timedelta(seconds=10)

        # Adaptive Monitor for self-tuning (rule-based)
        self.monitor = AdaptiveMonitor(
            strategy_type=StrategyType.STOCK_HFT,
            report_interval_minutes=30
        )

        # ML Adaptive Engine (gradient boosting for real-time learning)
        # Per-asset ML: Each stock gets its own model for personalized adaptation
        self.ml_engine = PerAssetMLManager(
            symbols=SYMBOLS,
            strategy_name="stock_hft",
            min_samples_to_train=50,
            retrain_interval=100
        )

        # Track features at entry for ML learning
        self.entry_features: Dict[str, MarketFeatures] = {}
        self.position_ml_params: Dict[str, any] = {}

        # Neural Alpha Engine (VAR-NN, LOBTransformer, PPO, FinBERT - all enabled by default)
        # Note: Use "cpu" for stability - MPS can cause segfaults with asyncio
        self.neural_engine = create_neural_alpha_engine(
            strategy_name="stock_hft",
            device="cpu"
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

        # Track volume
        if hasattr(trade, 'size'):
            self.volume_history[symbol].append(trade.size)

        # Update virtual trades for ML learning from rejected signals
        self.ml_engine.update_virtual_trades(symbol, price)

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
        """Check for entry signals with multi-factor confirmation using UNIFIED ML DECISION."""
        z_score = state.z_score

        # Pre-filter: basic z-score threshold (safety guardrail)
        if abs(z_score) < Z_SCORE_THRESH:
            return

        # Cooldown check (uses adaptive monitor) - safety guardrail
        if symbol in self.last_trade_time:
            if datetime.now() - self.last_trade_time[symbol] < self.monitor.get_min_trade_interval():
                return

        quote = self.latest_quotes.get(symbol)
        if not quote:
            return

        # ML FEATURE CALCULATION - Build feature vector for ML models
        volume = sum(self.volume_history.get(symbol, [1])) / max(len(self.volume_history.get(symbol, [1])), 1)

        features = self.ml_engine.calculate_features(
            symbol=symbol,
            current_price=price,
            ofi=state.ofi,
            z_score=state.z_score,
            bid=state.bid,
            ask=state.ask,
            volume=volume
        )

        # Convert spread_bps to spread_pct for unified method (bps / 10000 = pct)
        spread_pct = state.spread_bps / 10000.0

        # Calculate SMA from price history if available
        sma = 0.0
        price_hist = self.price_history.get(symbol, [])
        if len(price_hist) >= 20:
            sma = sum(list(price_hist)[-20:]) / 20

        # ============================================================
        # UNIFIED ML DECISION - consolidates ALL filters
        # ============================================================
        should_trade, filter_reason, ml_params = self.ml_engine.should_trade(
            features=features,
            mid_price=state.mid_price,
            spread_pct=spread_pct,
            z_score=state.z_score,
            momentum=state.momentum,
            sma=sma,
            apply_hft_filters=True  # HFT mode - apply all filters
        )

        # Store entry features for later trade recording
        self.entry_features[symbol] = features
        self.position_ml_params[symbol] = ml_params

        # Update dashboard with ML adaptation in real-time
        # Pass filter_reason so stats track the UNIFIED decision
        defaults = STRATEGY_DEFAULTS.get('stock_hft', {})
        self.dashboard.update_ml_adaptation(
            symbol,
            adapted_params=ml_params,
            base_tp=defaults.get('take_profit', 0.0010),
            base_sl=defaults.get('stop_loss', 0.0015),
            final_decision=filter_reason  # 'passed', 'ml_skip', 'spread_filter', etc.
        )

        # CHECK UNIFIED ML DECISION
        if not should_trade:
            logger.info(f"{symbol}: ML FILTER - {filter_reason}")
            return

        # Neural signal enhancement - use OFI history for prediction
        neural_boost = 0.0
        neural_signal = None
        try:
            ofi_data = list(self.order_flow_history[symbol])
            if len(ofi_data) >= 10:
                # Create a DataFrame with OFI and bid/ask for LOB features
                ofi_slice = ofi_data[-20:] if len(ofi_data) >= 20 else ofi_data
                df = pd.DataFrame({
                    'ofi': ofi_slice,
                    'bid': [state.bid] * len(ofi_slice),
                    'ask': [state.ask] * len(ofi_slice),
                    'close': [state.mid_price] * len(ofi_slice)
                })
                neural_signal = self.neural_engine.generate_signal(symbol, df)

                # Update dashboard with neural signal for visualization
                if neural_signal:
                    self.dashboard.update_neural_signal(
                        symbol,
                        neural_signal=neural_signal,
                        lob_imbalance=(state.bid - state.ask) / (state.bid + state.ask + 0.001) if state.bid and state.ask else 0,
                        drift_detected=neural_signal.drift_severity.value in ['moderate', 'severe'] if hasattr(neural_signal.drift_severity, 'value') else False,
                        drift_severity=0.7 if hasattr(neural_signal.drift_severity, 'value') and neural_signal.drift_severity.value == 'severe' else 0.3
                    )

                if neural_signal and neural_signal.confidence > 0.6:
                    # Neural agrees with direction - boost confidence
                    if neural_signal.direction > 0 and z_score > 0:
                        neural_boost = 0.15 * neural_signal.confidence
                    elif neural_signal.direction < 0 and z_score < 0:
                        neural_boost = 0.15 * neural_signal.confidence
                    # Neural strongly disagrees - skip the trade
                    elif neural_signal.confidence > 0.75:
                        if (neural_signal.direction < 0 and z_score > 0) or \
                           (neural_signal.direction > 0 and z_score < 0):
                            logger.info(f"{symbol}: NEURAL VETO - direction mismatch")
                            return  # Neural veto
        except Exception:
            pass  # Neural enhancement is optional

        # Determine side based on z-score direction (ML already validated thresholds)
        if z_score > 0:
            side = OrderSide.BUY
            side_str = 'long'
        else:
            side = OrderSide.SELL
            side_str = 'short'

        # Apply neural boost to position sizing
        qty = self._calculate_position_size(symbol, price)
        if neural_boost > 0:
            qty = int(qty * (1 + neural_boost))  # Increase size when neural confirms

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

            # Use actual fill price from order, fallback to stream price if not available
            actual_entry_price = price
            if hasattr(order, 'filled_avg_price') and order.filled_avg_price:
                actual_entry_price = float(order.filled_avg_price)

            new_pos = Position(
                symbol=symbol,
                qty=qty,
                entry_price=actual_entry_price,
                side=side_str,
                entry_time=datetime.now(),
                current_price=actual_entry_price,
                highest_price=actual_entry_price,
                lowest_price=actual_entry_price,
                entry_z_score=z_score  # Store for mean reversion exit
            )
            self.positions[symbol] = new_pos
            self.last_trade_time[symbol] = datetime.now()

            self.dashboard.update_position(symbol, qty, actual_entry_price, actual_entry_price, side_str.upper())
            self.dashboard.log(f"OPEN {symbol} {side_str.upper()} @ ${actual_entry_price:.2f} | Z={z_score:.2f}")

    async def _manage_position(self, symbol: str, current_price: float):
        """
        HFT-Optimized Position Management System

        Exit Strategy Hierarchy (in order of priority):
        1. TAKE PROFIT - Micro targets (0.10% for stock HFT)
        2. STOP LOSS - Tight stops (0.15%)
        3. TRAILING STOP - Lock in profits early
        4. SCRATCH EXIT - Exit at tiny profit after time decay starts
        5. MEAN REVERSION - Exit if entry signal reverses
        6. TIMEOUT - Hard exit after max hold time (120s for stocks)
        7. BREAKEVEN - Exit at breakeven after 75% timeout

        The key insight from HFT research: capture micro moves quickly,
        don't wait for big moves that may never come.
        """
        pos = self.positions[symbol]
        hold_time = (datetime.now() - pos.entry_time).total_seconds()

        # Get ML-adapted parameters (HFT-specific from STRATEGY_DEFAULTS)
        ml_params = self.position_ml_params.get(symbol)

        if ml_params:
            # USE ML-PREDICTED PARAMETERS (gradient boosting optimized)
            tp_pct = ml_params.take_profit           # ~0.10% for stock HFT
            sl_pct = ml_params.stop_loss             # ~0.15%
            trail_pct = ml_params.trailing_pct       # ~0.05%
            trail_activation = ml_params.trailing_activation  # ~0.06%
            timeout_seconds = ml_params.timeout_seconds       # ~120s
            scratch_threshold = ml_params.scratch_threshold   # ~0.03%
            time_decay_start = ml_params.time_decay_start     # ~60s
        else:
            # FALLBACK: Use STRATEGY_DEFAULTS from ML engine (single source of truth)
            defaults = STRATEGY_DEFAULTS.get('stock_hft', {})
            tp_pct = defaults.get('take_profit', 0.0010)
            sl_pct = defaults.get('stop_loss', 0.0015)
            trail_pct = defaults.get('trailing_pct', 0.0005)
            trail_activation = defaults.get('trailing_activation', 0.0006)
            timeout_seconds = defaults.get('timeout_seconds', 120)
            scratch_threshold = defaults.get('scratch_threshold', 0.0003)
            time_decay_start = timeout_seconds * 0.5

        # Calculate P&L percentage based on position side
        if pos.side == 'long':
            pnl_pct = (current_price - pos.entry_price) / pos.entry_price
            drawdown_from_high = (pos.highest_price - current_price) / pos.highest_price if pos.highest_price > 0 else 0
        else:
            pnl_pct = (pos.entry_price - current_price) / pos.entry_price
            drawdown_from_high = (current_price - pos.lowest_price) / pos.lowest_price if pos.lowest_price > 0 else 0

        # Get current market state for mean reversion check
        state = self.market_state.get(symbol)

        exit_reason = None

        # =================================================================
        # HFT EXIT HIERARCHY (order matters!)
        # =================================================================

        # 1. TAKE PROFIT - Hit micro target (0.10% for stocks)
        if pnl_pct >= tp_pct:
            exit_reason = f"TP +{pnl_pct:.3%}"

        # 2. STOP LOSS - Hard stop (0.15%)
        elif pnl_pct <= -sl_pct:
            exit_reason = f"SL {pnl_pct:.3%}"

        # 3. TRAILING STOP - Lock in profits early (activate at 0.06%)
        elif pnl_pct >= trail_activation:
            if drawdown_from_high >= trail_pct:
                exit_reason = f"TRAIL +{pnl_pct:.3%}"

        # 4. SCRATCH EXIT - After time decay, take any tiny profit
        # "If can't get the win, scratch out to avoid losses"
        elif hold_time > time_decay_start and pnl_pct >= scratch_threshold:
            exit_reason = f"SCRATCH +{pnl_pct:.3%}"

        # 5. MEAN REVERSION EXIT - Entry signal reversed, edge is gone
        # If we entered on a positive z-score but it's now negative, exit
        elif state and hold_time > 10:  # Give at least 10s before checking
            entry_z = pos.entry_z_score
            if pos.side == 'long' and entry_z > 0 and state.z_score < -0.5:
                # Signal flipped bearish on long position - exit regardless of P&L
                exit_reason = f"REVERT {pnl_pct:.3%}"
            elif pos.side == 'short' and entry_z < 0 and state.z_score > 0.5:
                # Signal flipped bullish on short position
                exit_reason = f"REVERT {pnl_pct:.3%}"

        # 6. TIMEOUT - Hard exit after max hold (120s for stock HFT)
        # Better to scratch/small loss than hold indefinitely
        elif hold_time > timeout_seconds:
            exit_reason = f"TIMEOUT {pnl_pct:.3%}"

        # 7. BREAKEVEN EXIT - After 75% of timeout, exit at breakeven or better
        elif hold_time > timeout_seconds * 0.75 and pnl_pct >= 0:
            exit_reason = f"BREAKEVEN +{pnl_pct:.3%}"

        if exit_reason:
            await self._close_position(symbol, exit_reason)

    async def _close_position(self, symbol: str, reason: str):
        """Close position and cleanup."""
        pos = self.positions.get(symbol)
        if not pos:
            return

        # Calculate hold time
        hold_time = (datetime.now() - pos.entry_time).total_seconds()

        # Extract exit type from reason string
        exit_type = 'TIMEOUT'
        if reason.startswith('TP'):
            exit_type = 'TP'
        elif reason.startswith('SL'):
            exit_type = 'SL'
        elif reason.startswith('TRAIL'):
            exit_type = 'TRAIL'

        # Log estimated P&L BEFORE close
        est_pnl = pos.unrealized_pnl
        logger.info(f"CLOSING {symbol}: Est P&L ${est_pnl:.2f} | Reason: {reason}")

        # CLOSE FIRST to get actual fill price
        close_result = await self.executor.close_position(symbol)

        # Use ACTUAL fill price if available
        actual_exit_price = pos.current_price  # fallback
        if close_result and close_result.get('success') and close_result.get('filled_avg_price'):
            actual_exit_price = close_result['filled_avg_price']
            logger.info(f"ACTUAL FILL: {symbol} @ ${actual_exit_price:.4f} (Est: ${pos.current_price:.4f})")

        # Recalculate P&L with ACTUAL fill price
        if pos.side == 'long':
            pnl = (actual_exit_price - pos.entry_price) * pos.qty
            pnl_pct = (actual_exit_price - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0
        else:
            pnl = (pos.entry_price - actual_exit_price) * pos.qty
            pnl_pct = (pos.entry_price - actual_exit_price) / pos.entry_price if pos.entry_price > 0 else 0

        # Update position with actual values
        pos.current_price = actual_exit_price
        pos.unrealized_pnl = pnl

        # Record trade outcome for adaptive monitoring
        outcome = TradeOutcome(
            trade_id=f"{symbol}_{pos.entry_time.timestamp()}",
            symbol=symbol,
            contract_symbol=symbol,
            entry_time=pos.entry_time,
            exit_time=datetime.now(),
            entry_price=pos.entry_price,
            exit_price=actual_exit_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=exit_type,
            hold_time_seconds=hold_time,
            side=pos.side
        )
        self.monitor.record_trade_outcome(outcome)

        # Record trade for ML learning (gradient boosting)
        entry_features = self.entry_features.get(symbol)
        ml_params = self.position_ml_params.get(symbol)
        ml_trade = TradeRecord(
            trade_id=f"{symbol}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            symbol=symbol,
            entry_time=pos.entry_time,
            exit_time=datetime.now(),
            entry_price=pos.entry_price,
            exit_price=actual_exit_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason=exit_type,
            hold_time_seconds=hold_time,
            features_at_entry=entry_features,
            take_profit_used=ml_params.take_profit if ml_params else STRATEGY_DEFAULTS.get('stock_hft', {}).get('take_profit', 0.0010),
            stop_loss_used=ml_params.stop_loss if ml_params else STRATEGY_DEFAULTS.get('stock_hft', {}).get('stop_loss', 0.0015),
            z_score_at_entry=entry_features.ofi_zscore if entry_features and hasattr(entry_features, 'ofi_zscore') else 0.0
        )
        self.ml_engine.record_trade(ml_trade)

        # Update dashboard with per-asset ML stats
        all_summaries = self.ml_engine.get_asset_summary()
        asset_data = all_summaries.get('assets', {}).get(symbol, {})
        self.dashboard.update_per_asset_ml(symbol, {
            'asset_win_rate': asset_data.get('win_rate', 0),
            'asset_trades': asset_data.get('trades', 0),
            'asset_model_trained': asset_data.get('is_trained', False)
        })

        # Clean up entry tracking
        if symbol in self.entry_features:
            del self.entry_features[symbol]
        if symbol in self.position_ml_params:
            del self.position_ml_params[symbol]

        del self.positions[symbol]
        self.dashboard.update_position(symbol, 0, 0, 0, "")
        self.dashboard.log(f"{reason} {symbol} | P&L: ${pnl:.2f}")

        # Record trade for dashboard P&L and performance metrics
        self.dashboard.record_trade(symbol, pnl, exit_type)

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
        """Background task to sync positions and account data with Alpaca."""
        while self.is_running:
            try:
                loop = asyncio.get_event_loop()

                # Sync account data for dashboard P&L display
                account_data = await self.executor.get_account()
                if account_data:
                    self.dashboard.sync_account(
                        equity=account_data['equity'],
                        daily_pnl=account_data['daily_pnl'],
                        daily_pnl_pct=account_data['daily_pnl_pct']
                    )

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

            await asyncio.sleep(5)  # Reduced from 2s to avoid Alpaca rate limits (429)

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
