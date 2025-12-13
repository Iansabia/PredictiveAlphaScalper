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
from src.alpha_trader.ml_adaptive_engine import MLAdaptiveEngine, PerAssetMLManager, MarketFeatures, TradeRecord, MarketRegime, STRATEGY_DEFAULTS
from src.alpha_trader.neural_alpha_engine import create_neural_alpha_engine, NeuralSignal
from src.alpha_trader.dvol_tracker import DVOLTracker, DVOLRegime
from src.alpha_trader.hot_reload import HotReloader, create_hot_reload_task
from src.config.universe import CRYPTO_HFT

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
# CRYPTO_HFT contains the 10 most liquid pairs optimized for HFT
SYMBOLS = CRYPTO_HFT
MAX_POSITIONS = 5
TARGET_RISK_PER_TRADE = 25.0
MAX_POSITION_USD = 2500.0

# Signal Generation - ALPACA OPTIMIZED (more permissive for more trades)
SIGNAL_THRESHOLD = OPTIMIZED.get('signal_threshold', 0.30)   # More permissive
OFI_WINDOW = int(OPTIMIZED.get('ofi_window', 40))
Z_SCORE_THRESH = OPTIMIZED.get('z_score_thresh', 1.5)        # Lower = more signals
MOMENTUM_WINDOW = int(OPTIMIZED.get('momentum_window', 40))
VOLUME_SPIKE_THRESH = OPTIMIZED.get('volume_multiplier', 1.3)

# Risk Management - ALPACA OPTIMIZED (wider targets for retail latency)
TAKE_PROFIT_PCT = OPTIMIZED.get('take_profit', 0.0025)      # 0.25% - realistic for Alpaca
STOP_LOSS_PCT = OPTIMIZED.get('stop_loss', 0.0015)          # 0.15% stop (1.67:1 R/R)
TRAILING_PCT = OPTIMIZED.get('trailing_pct', 0.001)         # 0.1% trailing
TRAILING_ACTIVATION = OPTIMIZED.get('trailing_activation', 0.0015)  # Activate at 0.15%

# RSI Thresholds - OPTIMIZED via ML
RSI_OVERSOLD = OPTIMIZED.get('rsi_oversold', 25.4)
RSI_OVERBOUGHT = OPTIMIZED.get('rsi_overbought', 74.2)

# Spread Thresholds - OPTIMIZED via ML
MAX_SPREAD_NORMAL = OPTIMIZED.get('max_spread_normal', 0.003)  # 0.3% max spread (normal vol)
MAX_SPREAD_HIGH = OPTIMIZED.get('max_spread_high', 0.006)      # 0.6% max spread (high vol)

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
    entry_z_score: float = 0.0  # Z-score at entry for mean reversion exit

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

        # Debug: Quote counting
        self.quote_count: Dict[str, int] = {s: 0 for s in SYMBOLS}
        self.last_quote_log = datetime.now()

        # Adaptive Monitor for self-tuning (rule-based)
        self.monitor = AdaptiveMonitor(
            strategy_type=StrategyType.CRYPTO_HFT,
            report_interval_minutes=30
        )

        # ML Adaptive Engine (gradient boosting for real-time learning)
        # Per-asset ML: Each symbol gets its own model for personalized adaptation
        self.ml_engine = PerAssetMLManager(
            symbols=SYMBOLS,
            strategy_name="crypto_hft",
            min_samples_to_train=30,
            retrain_interval=50
        )

        # Neural Alpha Engine (deep learning ensemble - VAR-NN, LOB Transformer, ADDM)
        # Note: Use "cpu" for stability - MPS can cause segfaults with asyncio
        self.neural_engine = create_neural_alpha_engine(
            strategy_name="crypto_hft",
            device="cpu"
        )

        # DVOL Tracker (Crypto VIX) - Real-time volatility regime monitoring
        # Used for position sizing and safety checks in extreme volatility
        self.dvol_tracker = DVOLTracker()

        # OFI feature buffer for Neural Alpha Engine
        self.ofi_feature_buffer: Dict[str, Deque[np.ndarray]] = {s: deque(maxlen=100) for s in SYMBOLS}

        # Connect monitor to dashboard
        self.dashboard.set_monitor(self.monitor)

        # Track features at entry for ML learning
        self.entry_features: Dict[str, MarketFeatures] = {}

        # Store ML-adapted parameters per position for exit management
        self.position_ml_params: Dict[str, any] = {}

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

        # Debug: Count quotes and log every 30 seconds
        self.quote_count[symbol] = self.quote_count.get(symbol, 0) + 1
        if (datetime.now() - self.last_quote_log).seconds >= 30:
            total_quotes = sum(self.quote_count.values())
            logger.info(f"Quote stats (30s): Total={total_quotes}, BTC={self.quote_count.get('BTC/USD', 0)}, ETH={self.quote_count.get('ETH/USD', 0)}")
            self.quote_count = {s: 0 for s in SYMBOLS}
            self.last_quote_log = datetime.now()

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

        # Update virtual trades for ML learning from rejected signals
        self.ml_engine.update_virtual_trades(symbol, price)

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
        Process a signal from Rust core with ML-powered multi-factor confirmation.
        Uses gradient boosting to predict signal quality and optimal parameters.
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

        # 3.5 DVOL SAFETY CHECK - Block new trades in extreme volatility
        dvol_state = self.dvol_tracker.get_state()
        is_safe, safety_reason = self.dvol_tracker.is_safe_for_trading()
        if not is_safe:
            logger.info(f"{symbol}: DVOL BLOCK - {safety_reason}")
            return

        # 4. ML FEATURE CALCULATION - Build feature vector for ML models
        quote = self.latest_quotes.get(symbol, {})
        volume = sum(self.volume_history.get(symbol, [1])) / max(len(self.volume_history.get(symbol, [1])), 1)

        features = self.ml_engine.calculate_features(
            symbol=symbol,
            current_price=state.mid_price,
            ofi=state.ofi,
            z_score=state.z_score,
            bid=state.bid,
            ask=state.ask,
            volume=volume
        )

        # 5. UNIFIED ML DECISION - Single entry point for ALL filter decisions
        # This consolidates: spread check, entry validation, signal confirmation
        # into a single ML-controlled decision with proper learning feedback
        should_trade, filter_reason, ml_params = self.ml_engine.should_trade(
            features=features,
            mid_price=state.mid_price,
            spread_pct=state.spread_pct,
            z_score=state.z_score,
            momentum=state.momentum,
            sma=state.sma
        )

        # Update dashboard with ML adaptation in real-time
        # Pass the filter_reason so stats track the UNIFIED decision, not just recommended_action
        defaults = STRATEGY_DEFAULTS.get('crypto_hft', {})
        self.dashboard.update_ml_adaptation(
            symbol,
            adapted_params=ml_params,
            base_tp=defaults.get('take_profit', 0.0008),
            base_sl=defaults.get('stop_loss', 0.0012),
            final_decision=filter_reason  # 'passed', 'ml_skip', 'spread_filter', etc.
        )

        # 5.5 NEURAL ALPHA ENGINE - Deep learning ensemble prediction
        # Build OFI feature array from recent data
        ofi_features = np.array([[state.ofi, state.z_score, state.momentum, state.spread_pct, volume]])
        self.ofi_feature_buffer[symbol].append(ofi_features.flatten())

        # Get neural prediction if we have enough data
        neural_signal = None
        if len(self.ofi_feature_buffer[symbol]) >= 10:
            ofi_history = np.array(list(self.ofi_feature_buffer[symbol]))
            lob_features = np.array([state.bid, state.ask, state.spread_pct, volume])
            neural_signal = self.neural_engine.predict(
                symbol=symbol,
                ofi_features=ofi_history,
                lob_features=lob_features,
                current_price=state.mid_price
            )

            # Update dashboard with neural signal for visualization
            self.dashboard.update_neural_signal(
                symbol,
                neural_signal=neural_signal,
                lob_imbalance=(state.bid - state.ask) / (state.bid + state.ask + 0.001) if state.bid and state.ask else 0,
                drift_detected=neural_signal.drift_severity.value in ['moderate', 'severe'],
                drift_severity=0.7 if neural_signal.drift_severity.value == 'severe' else 0.3 if neural_signal.drift_severity.value == 'moderate' else 0.0
            )

            # Record pattern if signal is strong
            if abs(neural_signal.direction) > 0.5:
                pattern_name = "OFI Surge" if neural_signal.ofi_signal > 0.5 else "LOB Pressure" if abs(neural_signal.lob_signal) > 0.5 else "Sentiment Shift" if abs(neural_signal.sentiment_signal) > 0.5 else "RL Signal"
                self.dashboard.record_pattern(pattern_name, symbol, abs(neural_signal.direction))

            # Neural Alpha can veto a trade if drift is detected or confidence is low
            if neural_signal.recommended_action == 'skip':
                logger.debug(f"{symbol}: Neural Alpha SKIP (conf={neural_signal.confidence:.2f}, drift={neural_signal.drift_severity.value})")
                return

            # Log neural signal for analysis
            if neural_signal.confidence > 0.6:
                logger.info(f"{symbol}: Neural Alpha STRONG (dir={neural_signal.direction}, conf={neural_signal.confidence:.2f}, agree={neural_signal.model_agreement:.2%})")

        # 6. CHECK UNIFIED ML DECISION
        # ML now controls ALL filter decisions and records for learning
        # Stats already tracked via update_ml_adaptation() with final_decision
        if not should_trade:
            logger.info(f"{symbol}: ML FILTER - {filter_reason} (z={state.z_score:.2f}, spread={state.spread_pct:.4f}, regime={ml_params.regime.value})")
            return

        # All checks passed - Execute entry with ML-adapted sizing
        logger.info(f"{symbol}: ML PASSED ALL FILTERS - Executing entry (z={state.z_score:.2f}, momentum={state.momentum:.2f}, quality={ml_params.signal_quality_score:.2f})")
        qty = self._calculate_position_size(symbol, state.mid_price)

        # DVOL-BASED SIZE ADJUSTMENT - Reduce exposure in elevated volatility
        dvol_multiplier = dvol_state.confidence_multiplier
        if dvol_multiplier < 1.0:
            qty = qty * dvol_multiplier
            logger.debug(f"{symbol}: DVOL size adjustment: {dvol_multiplier:.2f}x (BTC_DVOL={dvol_state.btc_dvol:.1f})")

        # Reduce size if ML confidence is low
        if ml_params.recommended_action == 'reduce_size':
            qty = qty * 0.5
            logger.debug(f"{symbol}: ML reducing size (quality={ml_params.signal_quality_score:.2f})")

        # Use Neural Alpha position sizing if confidence is high
        if neural_signal is not None and neural_signal.confidence > 0.7:
            neural_size_multiplier = neural_signal.position_size_pct
            qty = qty * max(0.3, neural_size_multiplier)  # At least 30% of calculated size
            logger.debug(f"{symbol}: Neural size adjustment: {neural_size_multiplier:.2%}")

        # Store features for learning and ML-adapted params for exit management
        self.entry_features[symbol] = features

        await self._enter_position(symbol, OrderSide.BUY, qty, state, ml_params, neural_signal)

    def _is_valid_entry(self, symbol: str, state: MarketState, ml_params=None) -> bool:
        """
        ML-ADAPTIVE DIP BUYER + BREAKOUT logic:
        - Buy if price < SMA (dip in uptrend)
        - OR buy if z-score exceeds ML-adaptive breakout threshold
        """
        if len(self.price_history[symbol]) < MOMENTUM_WINDOW:
            return True  # Not enough data, allow entry

        # If price is below SMA, it's a dip - good entry
        if state.mid_price < state.sma:
            return True

        # If price above SMA, only allow if momentum exceeds ML-adaptive breakout threshold
        # ML adapts this threshold based on regime, signal quality, and recent performance
        breakout_threshold = ml_params.breakout_z_threshold if ml_params else 4.0
        if state.z_score >= breakout_threshold:
            return True

        # Price is elevated and momentum isn't strong enough
        return False

    def _confirm_signal(self, state: MarketState, ml_params=None) -> bool:
        """
        ML-ADAPTIVE multi-factor confirmation system:
        - Z-score must exceed ML-adaptive threshold
        - Momentum must be above ML-adaptive minimum
        """
        # Use ML-adapted thresholds
        z_threshold = ml_params.z_score_threshold if ml_params else Z_SCORE_THRESH
        min_momentum = ml_params.min_momentum if ml_params else -1.5

        # Z-score check (main signal)
        if abs(state.z_score) < z_threshold:
            return False

        # Momentum confirmation - ML-adaptive threshold
        # Allows the ML to learn optimal momentum filters for different regimes
        if state.z_score > 0 and state.momentum < min_momentum:
            # Strong buy signal but momentum below ML-adapted minimum - skip
            return False

        return True

    # ========================================================================
    # POSITION MANAGEMENT
    # ========================================================================

    async def _enter_position(self, symbol: str, side: OrderSide, qty: float, state: MarketState, ml_params=None, neural_signal: NeuralSignal = None):
        """Execute entry order with market orders for guaranteed fills.

        For crypto HFT, we use market orders because:
        1. Crypto spreads are typically tight (0.05-0.1%)
        2. IOC limit orders at mid-price often miss and the async status check is unreliable
        3. Guaranteed fills are more important than small spread savings for position tracking

        The previous IOC approach had a bug where orders appeared submitted but never filled,
        causing phantom positions that couldn't be closed.
        """
        trigger_time = datetime.now()

        # Track order submission for fill time measurement
        self.monitor.record_order_submitted(symbol)

        is_buy = (side == OrderSide.BUY) or (str(side).lower() == 'buy')

        # Use market order for guaranteed fill
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.GTC)
        order = await self.executor.submit_order(req, trigger_time=trigger_time)

        if order:
            # Record position opened for fill time
            fill_time = self.monitor.record_position_opened(symbol)
            is_buy = (side == OrderSide.BUY) or (str(side).lower() == 'buy')

            # Record that trade was actually executed (for dashboard stats)
            self.dashboard.record_trade_executed()

            # Use actual fill price from order, fallback to mid price if not available
            actual_entry_price = state.mid_price
            if hasattr(order, 'filled_avg_price') and order.filled_avg_price:
                actual_entry_price = float(order.filled_avg_price)

            new_pos = Position(
                symbol=symbol,
                qty=qty,
                entry_price=actual_entry_price,
                side='long' if is_buy else 'short',
                entry_time=datetime.now(),
                current_price=actual_entry_price,
                api_symbol=symbol.replace("/", ""),
                highest_price=actual_entry_price,
                entry_z_score=state.z_score  # Store for mean reversion exit
            )
            self.positions[symbol] = new_pos
            self.last_trade_time[symbol] = datetime.now()

            # Store ML-adapted parameters for exit management
            if ml_params:
                self.position_ml_params[symbol] = ml_params

            # Store Neural Alpha signal for enhanced exit management
            if neural_signal and neural_signal.confidence > 0.6:
                # Use neural risk params if confidence is high
                self.position_ml_params[symbol] = self.position_ml_params.get(symbol, ml_params)
                if self.position_ml_params[symbol]:
                    # Blend neural risk params with ML params
                    self.position_ml_params[symbol].take_profit = min(
                        self.position_ml_params[symbol].take_profit,
                        neural_signal.take_profit
                    )
                    self.position_ml_params[symbol].stop_loss = min(
                        self.position_ml_params[symbol].stop_loss,
                        neural_signal.stop_loss
                    )

            self.dashboard.update_position(symbol, qty, actual_entry_price, actual_entry_price, 'LONG' if is_buy else 'SHORT')

            # Log with ML info if available
            regime_str = f" | Regime={ml_params.regime.value}" if ml_params else ""
            quality_str = f" | Quality={ml_params.signal_quality_score:.2f}" if ml_params else ""
            self.dashboard.log(f"OPEN {symbol} @ ${actual_entry_price:.2f} | Z={state.z_score:.2f}{regime_str}{quality_str}")

    async def _manage_position(self, symbol: str, current_price: float):
        """
        HFT-Optimized Position Management System

        Exit Strategy Hierarchy (in order of priority):
        1. TAKE PROFIT - Micro targets (0.08% for crypto HFT)
        2. STOP LOSS - Tight stops (0.12%)
        3. TRAILING STOP - Lock in profits early
        4. SCRATCH EXIT - Exit at tiny profit after time decay starts
        5. MEAN REVERSION - Exit if entry signal reverses
        6. TIMEOUT - Hard exit after max hold time

        The key insight from HFT research: capture micro moves quickly,
        don't wait for big moves that may never come.
        """
        pos = self.positions[symbol]
        hold_time = (datetime.now() - pos.entry_time).total_seconds()

        # Get ML-adapted parameters (HFT-specific from STRATEGY_DEFAULTS)
        ml_params = self.position_ml_params.get(symbol)

        if ml_params:
            # USE ML-PREDICTED PARAMETERS
            tp_pct = ml_params.take_profit           # ~0.08% for crypto HFT
            sl_pct = ml_params.stop_loss             # ~0.12%
            trail_pct = ml_params.trailing_pct       # ~0.04%
            trail_activation = ml_params.trailing_activation  # ~0.05%
            timeout_seconds = ml_params.timeout_seconds       # ~90s
            scratch_threshold = ml_params.scratch_threshold   # ~0.02%
            time_decay_start = ml_params.time_decay_start     # ~45s
        else:
            # FALLBACK: Use STRATEGY_DEFAULTS from ML engine (single source of truth)
            defaults = STRATEGY_DEFAULTS.get('crypto_hft', {})
            tp_pct = defaults.get('take_profit', 0.0008)
            sl_pct = defaults.get('stop_loss', 0.0012)
            trail_pct = defaults.get('trailing_pct', 0.0004)
            trail_activation = defaults.get('trailing_activation', 0.0005)
            timeout_seconds = defaults.get('timeout_seconds', 90)
            scratch_threshold = defaults.get('scratch_threshold', 0.0002)
            time_decay_start = timeout_seconds * 0.5

        # Calculate P&L percentage (crypto is always long)
        pnl_pct = (current_price - pos.entry_price) / pos.entry_price
        drawdown_from_high = (pos.highest_price - current_price) / pos.highest_price if pos.highest_price > 0 else 0

        # Get current market state for mean reversion check
        state = self.market_state.get(symbol)

        exit_reason = None

        # =================================================================
        # HFT EXIT HIERARCHY - FIXED LOGIC
        # =================================================================
        # CRITICAL: TIMEOUT must be checked FIRST as a hard limit,
        # not as an elif that can be skipped!

        # 0. HARD TIMEOUT - Unconditional exit after max hold time
        # This is the #1 rule for HFT: NEVER hold longer than timeout
        if hold_time > timeout_seconds:
            exit_reason = f"TIMEOUT {pnl_pct:.3%}"

        # 1. TAKE PROFIT - Hit micro target (0.08%)
        elif pnl_pct >= tp_pct:
            exit_reason = f"TP +{pnl_pct:.3%}"

        # 2. STOP LOSS - Hard stop (0.12%)
        elif pnl_pct <= -sl_pct:
            exit_reason = f"SL {pnl_pct:.3%}"

        # 3. TRAILING STOP - Lock in profits early (activate at 0.05%)
        elif pnl_pct >= trail_activation and drawdown_from_high >= trail_pct:
            exit_reason = f"TRAIL +{pnl_pct:.3%}"

        # 4. BREAKEVEN EXIT - After 75% of timeout, exit at breakeven or better
        # Check this BEFORE mean reversion so profitable exits happen
        elif hold_time > timeout_seconds * 0.75 and pnl_pct >= 0:
            exit_reason = f"BREAKEVEN +{pnl_pct:.3%}"

        # 5. SCRATCH EXIT - After time decay, take any tiny profit
        # "If can't get the win, scratch out to avoid losses"
        elif hold_time > time_decay_start and pnl_pct >= scratch_threshold:
            exit_reason = f"SCRATCH +{pnl_pct:.3%}"

        # 6. MEAN REVERSION EXIT - Entry signal reversed, edge is gone
        # If we entered on a positive z-score but it's now negative, exit
        elif state and hold_time > 10:
            entry_z = pos.entry_z_score
            if entry_z > 0 and state.z_score < -0.5:
                exit_reason = f"REVERT {pnl_pct:.3%}"
            elif entry_z < 0 and state.z_score > 0.5:
                exit_reason = f"REVERT {pnl_pct:.3%}"

        if exit_reason:
            await self._close_position(symbol, exit_reason)

    async def _close_position(self, symbol: str, reason: str):
        """Close position, cleanup, and record for ML learning."""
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

        api_symbol = pos.api_symbol or symbol.replace("/", "")

        # Get Alpaca's ACTUAL unrealized P&L BEFORE closing (includes entry spread/slippage)
        alpaca_position = await self.executor.get_position_details(api_symbol)
        alpaca_pnl = None
        alpaca_entry_price = pos.entry_price  # Our tracked entry
        if alpaca_position:
            alpaca_pnl = alpaca_position.get('unrealized_pl')
            alpaca_entry_price = alpaca_position.get('avg_entry_price', pos.entry_price)

        # Log estimated P&L BEFORE close
        est_pnl = pos.unrealized_pnl
        logger.info(f"CLOSING {symbol}: Est P&L ${est_pnl:.2f} | Alpaca P&L: ${alpaca_pnl:.2f if alpaca_pnl else 'N/A'} | Reason: {reason}")

        # CLOSE FIRST to get actual fill price
        close_result = await self.executor.close_position(api_symbol)

        # Use ACTUAL fill price if available
        actual_exit_price = pos.current_price  # fallback
        if close_result and close_result.get('success') and close_result.get('filled_avg_price'):
            actual_exit_price = close_result['filled_avg_price']
            logger.info(f"ACTUAL FILL: {symbol} @ ${actual_exit_price:.4f} (Est: ${pos.current_price:.4f})")

        # Use Alpaca's actual P&L if available (includes spread/slippage), otherwise calculate
        if alpaca_pnl is not None:
            # Alpaca tracks the TRUE entry price including spread
            pnl = alpaca_pnl
            pnl_pct = (actual_exit_price - alpaca_entry_price) / alpaca_entry_price if alpaca_entry_price > 0 else 0
        else:
            # Fallback to calculated P&L
            pnl = (actual_exit_price - pos.entry_price) * pos.qty
            pnl_pct = (actual_exit_price - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0

        # Update position with actual values
        pos.current_price = actual_exit_price
        pos.unrealized_pnl = pnl

        # Record trade outcome for adaptive monitoring (rule-based)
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
        ml_params = self.position_ml_params.get(symbol)
        entry_features = self.entry_features.get(symbol)

        ml_trade = TradeRecord(
            trade_id=f"{symbol}_{pos.entry_time.timestamp()}",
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
            take_profit_used=ml_params.take_profit if ml_params else STRATEGY_DEFAULTS.get('crypto_hft', {}).get('take_profit', 0.0008),
            stop_loss_used=ml_params.stop_loss if ml_params else STRATEGY_DEFAULTS.get('crypto_hft', {}).get('stop_loss', 0.0012),
            trailing_pct_used=ml_params.trailing_pct if ml_params else STRATEGY_DEFAULTS.get('crypto_hft', {}).get('trailing_pct', 0.0004),
            z_score_at_entry=entry_features.ofi_zscore if entry_features else 0.0
        )
        self.ml_engine.record_trade(ml_trade)

        # Update dashboard with per-asset ML stats
        all_summaries = self.ml_engine.get_asset_summary()
        asset_data = all_summaries.get('assets', {}).get(symbol, {})
        self.dashboard.update_per_asset_ml(symbol, {
            'trades': asset_data.get('trades', 0),
            'win_rate': asset_data.get('win_rate', 0.0) * 100,
            'pnl': asset_data.get('pnl', 0.0),
            'model_trained': asset_data.get('trained', False),
            'confidence': 0.0  # Could add confidence tracking later
        })

        # Cleanup
        del self.positions[symbol]
        if symbol in self.position_ml_params:
            del self.position_ml_params[symbol]
        if symbol in self.entry_features:
            del self.entry_features[symbol]

        self.dashboard.update_position(symbol, 0, 0, 0, "")
        self.dashboard.log(f"{reason} {symbol} | P&L: ${pnl:.2f}")

        # Record trade for dashboard P&L and performance metrics
        self.dashboard.record_trade(symbol, pnl, exit_type)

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
        Uses ML-optimized thresholds.
        """
        if regime == VolatilityRegime.LOW:
            return MAX_SPREAD_NORMAL * 0.7  # Tighter in low vol
        elif regime == VolatilityRegime.HIGH:
            return MAX_SPREAD_HIGH  # Wider in high vol
        else:
            return MAX_SPREAD_NORMAL  # Normal vol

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

    async def update_dvol_task(self):
        """Background task to update DVOL (Crypto VIX) and sync with dashboard."""
        while self.is_running:
            try:
                # Update DVOL from tracker (uses Deribit API internally)
                await self.dvol_tracker.update()

                # Get current state
                dvol_state = self.dvol_tracker.get_state()
                is_safe, safety_reason = self.dvol_tracker.is_safe_for_trading()

                # Update dashboard with crypto alpha data
                self.dashboard.update_crypto_alpha(
                    btc_dvol=dvol_state.btc_dvol,
                    eth_dvol=dvol_state.eth_dvol,
                    dvol_regime=dvol_state.regime.value,
                    dvol_change_1h=dvol_state.change_1h,
                    dvol_change_24h=dvol_state.change_24h,
                    dvol_is_spiking=dvol_state.is_spiking,
                    dvol_size_multiplier=dvol_state.confidence_multiplier,
                    is_safe_to_trade=is_safe,
                    safety_reason=safety_reason
                )

                # Log significant changes
                if dvol_state.is_spiking:
                    self.dashboard.log(f"⚠️ DVOL SPIKE: BTC={dvol_state.btc_dvol:.1f} ({dvol_state.regime.value})")

            except Exception as e:
                logger.debug(f"DVOL update error: {e}")

            await asyncio.sleep(30)  # Update every 30 seconds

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

            await asyncio.sleep(5)  # Reduced from 2s to avoid Alpaca rate limits (429)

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
        asyncio.create_task(self.update_dvol_task())  # DVOL (Crypto VIX) monitoring
        asyncio.create_task(create_hot_reload_task(self.ml_engine, check_interval=60.0))  # Hot-reload params every 60s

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
