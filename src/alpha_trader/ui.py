"""
RICH-BASED TERMINAL DASHBOARD v5.0 - NEURAL ALPHA EDITION
==========================================================
Professional trading dashboard with in-place updates (no scrolling).
Uses Rich library's Live display for flicker-free rendering.

Features:
- In-place terminal updates (no screen clearing)
- Neural Alpha Engine visualization (VAR-NN, LOB, Sentiment, RL)
- Pattern recognition metrics (signal bars, proximity gauges)
- Strategy-specific layouts (HFT vs Swing)
- Win/loss streak tracking
- AdaptiveMonitor integration
- Real-time neural signal breakdown
"""

import os
import sys
import shutil
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import deque
from enum import Enum
from dataclasses import dataclass, field

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.console import Console, Group
from rich.style import Style
from rich.progress import BarColumn, Progress, TextColumn
from rich import box


@dataclass
class DTEDisplayData:
    """Container for DTE prediction display data"""
    recommended_dte: int = 7  # 0, 7, 14, or 21
    confidence: float = 0.0  # ML confidence
    is_0dte_allowed: bool = False  # Safety check result
    safety_reason: str = ""  # Why 0 DTE blocked/allowed
    vix_level: float = 15.0  # Current VIX
    vix_status: str = "normal"  # normal, elevated, extreme
    using_rules: bool = False  # True if using rules fallback
    # Performance by DTE
    dte_0_win_rate: float = 0.0
    dte_7_win_rate: float = 0.0
    dte_14_win_rate: float = 0.0
    dte_21_win_rate: float = 0.0
    dte_0_trades: int = 0
    dte_7_trades: int = 0
    dte_14_trades: int = 0
    dte_21_trades: int = 0
    last_update: datetime = field(default_factory=datetime.now)


@dataclass
class CryptoAlphaDisplayData:
    """Container for crypto alpha strategy display data"""
    # DVOL (Crypto VIX)
    btc_dvol: float = 50.0
    eth_dvol: float = 50.0
    dvol_regime: str = "normal"  # low, normal, elevated, high, extreme
    dvol_change_1h: float = 0.0
    dvol_change_24h: float = 0.0
    dvol_is_spiking: bool = False

    # Funding Rate Arbitrage
    btc_funding_rate: float = 0.0  # 8h funding rate
    eth_funding_rate: float = 0.0
    btc_funding_apy: float = 0.0  # Annualized
    eth_funding_apy: float = 0.0
    arb_positions: int = 0
    arb_total_capital: float = 0.0
    arb_total_funding: float = 0.0
    arb_current_apy: float = 0.0

    # Volatility Surface
    btc_atm_iv: float = 50.0
    btc_garch_iv: float = 50.0
    btc_iv_spread: float = 0.0
    btc_iv_signal: str = "neutral"  # rich, cheap, neutral
    btc_skew_25d: float = 0.0

    # Position sizing multiplier from DVOL
    dvol_size_multiplier: float = 1.0

    # Safety status
    is_safe_to_trade: bool = True
    safety_reason: str = "OK"

    last_update: datetime = field(default_factory=datetime.now)


@dataclass
class OptionsDisplayData:
    """Container for options trading display data"""
    # Capital and P&L
    capital: float = 100000.0
    total_exposure: float = 0.0
    exposure_pct: float = 0.0
    daily_pnl: float = 0.0
    total_pnl: float = 0.0
    expected_daily_return: float = 0.0

    # Position summary
    num_positions: int = 0
    positions: Dict[str, Any] = field(default_factory=dict)

    # Greeks (aggregate)
    total_delta: float = 0.0
    total_gamma: float = 0.0
    total_theta: float = 0.0
    total_vega: float = 0.0

    # IV data
    btc_iv: float = 50.0
    eth_iv: float = 50.0
    iv_percentile: float = 50.0
    iv_regime: str = "normal"  # low, normal, high

    # Strategy breakdown
    vol_selling_pnl: float = 0.0
    funding_pnl: float = 0.0
    arb_pnl: float = 0.0

    # Trade stats
    total_trades: int = 0
    winning_trades: int = 0
    win_rate: float = 0.0

    # Status
    mode: str = "PAPER"  # PAPER or LIVE
    last_scan: datetime = field(default_factory=datetime.now)
    next_scan: datetime = field(default_factory=datetime.now)

    last_update: datetime = field(default_factory=datetime.now)


@dataclass
class NeuralSignalData:
    """Container for neural engine signal data"""
    # VAR-NN OFI Predictor
    ofi_prediction: float = 0.0  # -1 to 1 predicted order flow
    ofi_confidence: float = 0.0  # 0 to 1 confidence

    # LOB Transformer
    lob_signal: float = 0.0  # -1 to 1 microstructure signal
    lob_imbalance: float = 0.0  # bid/ask imbalance

    # FinBERT Sentiment
    sentiment_score: float = 0.0  # -1 to 1 news sentiment
    sentiment_articles: int = 0  # number of articles analyzed

    # PPO RL Agent
    rl_action: str = "HOLD"  # BUY, SELL, HOLD
    rl_confidence: float = 0.0  # 0 to 1

    # ADDM Drift Detection
    drift_detected: bool = False
    drift_severity: float = 0.0  # 0 to 1

    # Combined ensemble signal
    ensemble_signal: float = 0.0  # -1 to 1 final weighted signal
    ensemble_confidence: float = 0.0  # 0 to 1


class StrategyType(Enum):
    """Strategy types for dashboard layout customization"""
    OPTIONS_SCALPER = "OPTIONS"
    CRYPTO_HFT = "CRYPTO_HFT"
    STOCK_HFT = "STOCK_HFT"
    CRYPTO_SWING = "CRYPTO_SWING"
    STOCK_SWING = "STOCK_SWING"


class TerminalDashboard:
    """
    Rich-based terminal dashboard with in-place updates.
    No more screen clearing or scrolling!
    """

    def __init__(self, title: str, symbols: List[str], strategy_type: str = "HFT"):
        self.title = title
        self.symbols = symbols
        self.strategy_type = strategy_type

        # Determine if HFT or Swing based on strategy_type string
        self.is_hft = "HFT" in strategy_type.upper() or "SCALP" in strategy_type.upper() or "OPTIONS" in strategy_type.upper()

        # Market data tracking
        self.metrics: Dict[str, Dict[str, Any]] = {
            s: {
                'price': 0.0,
                'metric': 0.0,
                'metric_name': 'METRIC',
                'status': 'WAITING',
                'volume_ratio': 1.0,
                'momentum': 0.0,
                'signal_strength': 0.0,
                'entry_proximity': 0.0,
            }
            for s in symbols
        }

        # Neural signal tracking per symbol
        self.neural_signals: Dict[str, NeuralSignalData] = {
            s: NeuralSignalData() for s in symbols
        }

        # Global neural engine state (for panel display)
        self.global_neural = NeuralSignalData()
        self.neural_history: deque = deque(maxlen=50)  # Track signal history

        # Pattern recognition tracking
        self.patterns_detected: deque = deque(maxlen=10)  # Recent patterns

        # Position tracking
        self.positions: Dict[str, Dict[str, Any]] = {}

        # Activity log
        self.logs: deque = deque(maxlen=10)

        # Performance tracking
        self.start_time = datetime.now()
        self.total_pnl = 0.0
        self.daily_pnl = 0.0
        self.winning_trades = 0
        self.losing_trades = 0
        self.largest_win = 0.0
        self.largest_loss = 0.0
        self.trade_history = deque(maxlen=100)
        self.equity_curve = deque(maxlen=1000)

        # Alpaca Account Sync (real account data)
        self.account_equity = 0.0  # Current total equity from Alpaca
        self.account_starting_equity = 0.0  # Starting equity for session
        self.account_daily_pnl = 0.0  # Actual P&L from Alpaca
        self.account_daily_pnl_pct = 0.0  # P&L percentage
        self.account_last_sync = None  # Last time we synced

        # Streak tracking
        self.current_streak = 0  # Positive = wins, negative = losses
        self.max_win_streak = 0
        self.max_loss_streak = 0
        self.last_trade_time: Optional[datetime] = None

        # Risk metrics
        self.peak_equity = 0.0
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

        # ML params display
        self.ml_params = {
            'profit_target': 17.1,
            'stop_loss': 9.5,
            'hold_time': 19,
            'profit_factor': 1.19,
            'sharpe_target': 21.36,
            'win_rate_target': 50.0
        }

        # Per-asset ML stats tracking
        self.per_asset_ml_stats: Dict[str, Dict[str, Any]] = {
            s: {
                'trades': 0,
                'win_rate': 0.0,
                'pnl': 0.0,
                'model_trained': False,
                'last_prediction': None,
                'confidence': 0.0
            }
            for s in symbols
        }

        # ML Adaptation real-time tracking (shows what the ML engine is doing)
        self.ml_adaptations: Dict[str, Dict[str, Any]] = {
            s: {
                'regime': 'unknown',
                'base_tp': 0.0,
                'adapted_tp': 0.0,
                'base_sl': 0.0,
                'adapted_sl': 0.0,
                'signal_quality': 0.0,
                'confidence': 0.0,
                'action': 'wait',
                'last_update': None,
                'adaptations_count': 0,
                'skips_count': 0,
                'size_reductions': 0
            }
            for s in symbols
        }

        # Global ML engine stats
        self.ml_engine_stats = {
            'total_adaptations': 0,
            'trades_taken': 0,          # ML recommended "trade"
            'trades_skipped': 0,        # ML recommended "skip"
            'trades_filtered': 0,       # ML approved but blocked by other filters
            'trades_executed': 0,       # Actually executed trades
            'size_reductions': 0,
            'model_retrains': 0,
            'avg_confidence': 0.0,
            'regime_changes': 0,
            'last_regime': 'unknown'
        }

        # History of ML decisions for the activity panel
        self.ml_decision_history: deque = deque(maxlen=5)

        # Adaptive monitor reference
        self.monitor = None

        # DTE prediction display data
        self.dte_display = DTEDisplayData()

        # Crypto Alpha display data (DVOL, funding arb, vol surface)
        self.crypto_alpha_display = CryptoAlphaDisplayData()
        self.dte_history: deque = deque(maxlen=20)  # Recent DTE predictions

        # Options display data
        self.options_display = OptionsDisplayData()

        # Rich console and live display
        self.console = Console()
        self.live: Optional[Live] = None
        self.active = True

    def __enter__(self):
        """Context manager start - begins Live display"""
        self.live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=2,
            screen=True,  # Use alternate screen (like vim/htop) - prevents glitching
            transient=True  # Don't keep frame history
        )
        self.live.start()
        return self

    def __exit__(self, *args):
        """Context manager end - stops Live display"""
        if self.live:
            self.live.stop()

    def start(self):
        """Start the live display (alternative to context manager)"""
        self.live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=2,
            screen=True,  # Use alternate screen (like vim/htop) - prevents glitching
            transient=True  # Don't keep frame history
        )
        self.live.start()

    def stop(self):
        """Stop the live display"""
        if self.live:
            self.live.stop()

    def set_monitor(self, monitor):
        """Attach adaptive monitor for metrics display"""
        self.monitor = monitor

    def sync_account(self, equity: float, daily_pnl: float = None, daily_pnl_pct: float = None):
        """
        Sync account data from Alpaca for accurate P&L display.

        Args:
            equity: Current account equity from Alpaca
            daily_pnl: Today's P&L in dollars (optional, calculated if not provided)
            daily_pnl_pct: Today's P&L percentage (optional)
        """
        # Set starting equity on first sync
        if self.account_starting_equity == 0.0:
            self.account_starting_equity = equity

        self.account_equity = equity
        self.account_last_sync = datetime.now()

        # Calculate daily P&L if not provided
        if daily_pnl is not None:
            self.account_daily_pnl = daily_pnl
        else:
            self.account_daily_pnl = equity - self.account_starting_equity

        if daily_pnl_pct is not None:
            self.account_daily_pnl_pct = daily_pnl_pct
        elif self.account_starting_equity > 0:
            self.account_daily_pnl_pct = (self.account_daily_pnl / self.account_starting_equity) * 100

    def update_per_asset_ml(self, symbol: str, stats: Dict[str, Any]):
        """
        Update per-asset ML statistics for dashboard display.

        Args:
            symbol: Trading symbol
            stats: Dict with keys: trades, win_rate, pnl, model_trained, confidence
        """
        if symbol in self.per_asset_ml_stats:
            self.per_asset_ml_stats[symbol].update(stats)
        else:
            self.per_asset_ml_stats[symbol] = stats

    def update_ml_adaptation(self, symbol: str, adapted_params, base_tp: float = 0.0,
                             base_sl: float = 0.0, final_decision: str = None):
        """
        Update ML adaptation visualization in real-time.

        Args:
            symbol: Trading symbol
            adapted_params: AdaptedParameters object from ML engine
            base_tp: Base take profit before ML adaptation
            base_sl: Base stop loss before ML adaptation
            final_decision: The UNIFIED ML decision ('pass', 'skip', or filter reason like 'spread_filter')
                           If None, uses adapted_params.recommended_action for backwards compatibility
        """
        if symbol not in self.ml_adaptations:
            self.ml_adaptations[symbol] = {
                'regime': 'unknown', 'base_tp': 0.0, 'adapted_tp': 0.0,
                'base_sl': 0.0, 'adapted_sl': 0.0, 'signal_quality': 0.0,
                'confidence': 0.0, 'action': 'wait', 'last_update': None,
                'adaptations_count': 0, 'skips_count': 0, 'size_reductions': 0
            }

        adapt = self.ml_adaptations[symbol]

        # Extract values from AdaptedParameters
        if adapted_params is not None:
            regime_str = adapted_params.regime.value if hasattr(adapted_params.regime, 'value') else str(adapted_params.regime)
            adapt['regime'] = regime_str
            adapt['base_tp'] = base_tp * 100  # Convert to percentage
            adapt['adapted_tp'] = adapted_params.take_profit * 100
            adapt['base_sl'] = base_sl * 100
            adapt['adapted_sl'] = adapted_params.stop_loss * 100
            adapt['signal_quality'] = adapted_params.signal_quality_score
            adapt['confidence'] = adapted_params.confidence
            adapt['last_update'] = datetime.now()
            adapt['adaptations_count'] += 1

            # Determine the effective action for stats tracking
            # Use final_decision if provided (from unified should_trade()), otherwise fall back to recommended_action
            effective_action = final_decision if final_decision else adapted_params.recommended_action
            adapt['action'] = effective_action

            # Track action stats based on UNIFIED decision
            if effective_action == 'passed':
                # ML approved and all filters passed - this signal will trade
                self.ml_engine_stats['trades_taken'] += 1
            elif effective_action == 'skip' or effective_action == 'ml_skip':
                # ML quality filter rejected
                adapt['skips_count'] += 1
                self.ml_engine_stats['trades_skipped'] += 1
            elif effective_action == 'reduce_size':
                # ML approved but wants reduced size
                adapt['size_reductions'] += 1
                self.ml_engine_stats['size_reductions'] += 1
                self.ml_engine_stats['trades_taken'] += 1  # Still counts as approved
            elif effective_action in ('spread_filter', 'entry_filter', 'confirmation_filter'):
                # ML filter blocked the trade
                self.ml_engine_stats['trades_filtered'] += 1
            else:
                # Legacy: 'trade' from old callers without unified decision
                self.ml_engine_stats['trades_taken'] += 1

            # Update global stats
            self.ml_engine_stats['total_adaptations'] += 1

            # Track regime changes
            if regime_str != self.ml_engine_stats['last_regime']:
                self.ml_engine_stats['regime_changes'] += 1
                self.ml_engine_stats['last_regime'] = regime_str

            # Update average confidence (rolling average)
            n = self.ml_engine_stats['total_adaptations']
            old_avg = self.ml_engine_stats['avg_confidence']
            self.ml_engine_stats['avg_confidence'] = old_avg + (adapted_params.confidence - old_avg) / n

            # Add to decision history for activity log
            tp_change = adapt['adapted_tp'] - adapt['base_tp']
            tp_change_str = f"+{tp_change:.2f}%" if tp_change >= 0 else f"{tp_change:.2f}%"
            decision_str = f"ML {symbol}: {regime_str} | TP {tp_change_str} | Q={adapt['signal_quality']:.0%} | {adapt['action'].upper()}"
            self.ml_decision_history.append({
                'time': datetime.now(),
                'symbol': symbol,
                'message': decision_str
            })

        # Rich Live auto-refreshes, no manual refresh needed

    def record_trade_filtered(self, reason: str = ""):
        """Record when an ML-approved signal was blocked by other filters (spread, entry, confirm)."""
        self.ml_engine_stats['trades_filtered'] += 1

    def record_trade_executed(self):
        """Record when a trade was actually executed (order submitted to broker)."""
        self.ml_engine_stats['trades_executed'] += 1

    def update_dte_prediction(
        self,
        recommended_dte: int,
        confidence: float,
        is_0dte_allowed: bool,
        safety_reason: str,
        vix_level: float,
        using_rules: bool = False,
        dte_performance: Optional[Dict[int, Dict[str, Any]]] = None
    ):
        """
        Update DTE prediction display data.

        Args:
            recommended_dte: ML-recommended DTE (0, 7, 14, 21)
            confidence: ML confidence (0-1)
            is_0dte_allowed: Whether 0 DTE passes safety checks
            safety_reason: Explanation of 0 DTE safety status
            vix_level: Current VIX level
            using_rules: True if using rules fallback instead of ML
            dte_performance: Dict with DTE -> {win_rate, trades} performance data
        """
        # Determine VIX status
        if vix_level >= 25:
            vix_status = "extreme"
        elif vix_level >= 20:
            vix_status = "elevated"
        else:
            vix_status = "normal"

        self.dte_display.recommended_dte = recommended_dte
        self.dte_display.confidence = confidence
        self.dte_display.is_0dte_allowed = is_0dte_allowed
        self.dte_display.safety_reason = safety_reason
        self.dte_display.vix_level = vix_level
        self.dte_display.vix_status = vix_status
        self.dte_display.using_rules = using_rules
        self.dte_display.last_update = datetime.now()

        # Update DTE performance if provided
        if dte_performance:
            for dte_val, perf in dte_performance.items():
                if dte_val == 0:
                    self.dte_display.dte_0_win_rate = perf.get('win_rate', 0.0)
                    self.dte_display.dte_0_trades = perf.get('trades', 0)
                elif dte_val == 7:
                    self.dte_display.dte_7_win_rate = perf.get('win_rate', 0.0)
                    self.dte_display.dte_7_trades = perf.get('trades', 0)
                elif dte_val == 14:
                    self.dte_display.dte_14_win_rate = perf.get('win_rate', 0.0)
                    self.dte_display.dte_14_trades = perf.get('trades', 0)
                elif dte_val == 21:
                    self.dte_display.dte_21_win_rate = perf.get('win_rate', 0.0)
                    self.dte_display.dte_21_trades = perf.get('trades', 0)

        # Track history for sparkline
        self.dte_history.append({
            'time': datetime.now(),
            'dte': recommended_dte,
            'confidence': confidence,
            'vix': vix_level
        })

    def update_neural_signal(self, symbol: str, neural_signal: Optional['NeuralSignal'] = None, **kwargs):
        """
        Update neural engine signals for a symbol.

        Can be called with:
        1. A NeuralSignal object from the neural engine
        2. Individual kwargs for manual updates

        Args:
            symbol: Trading symbol
            neural_signal: Optional NeuralSignal object from neural_alpha_engine
            **kwargs: Individual signal components to update
        """
        if symbol not in self.neural_signals:
            self.neural_signals[symbol] = NeuralSignalData()

        ns = self.neural_signals[symbol]

        # If passed a NeuralSignal object, extract values
        if neural_signal is not None:
            ns.ensemble_signal = getattr(neural_signal, 'direction', 0.0)
            ns.ensemble_confidence = getattr(neural_signal, 'confidence', 0.0)
            ns.ofi_prediction = getattr(neural_signal, 'ofi_prediction', 0.0)
            ns.lob_signal = getattr(neural_signal, 'lob_score', 0.0)
            ns.sentiment_score = getattr(neural_signal, 'sentiment_score', 0.0)
            ns.rl_confidence = getattr(neural_signal, 'position_size_pct', 0.0)

            # Determine RL action from signal
            if ns.rl_confidence > 0.3:
                ns.rl_action = "BUY"
            elif ns.rl_confidence < -0.3:
                ns.rl_action = "SELL"
            else:
                ns.rl_action = "HOLD"

        # Override with any explicit kwargs
        for key, value in kwargs.items():
            if hasattr(ns, key):
                setattr(ns, key, value)

        # Update global neural state (use strongest signal)
        if abs(ns.ensemble_signal) > abs(self.global_neural.ensemble_signal):
            self.global_neural = NeuralSignalData(
                ofi_prediction=ns.ofi_prediction,
                ofi_confidence=ns.ofi_confidence,
                lob_signal=ns.lob_signal,
                lob_imbalance=ns.lob_imbalance,
                sentiment_score=ns.sentiment_score,
                sentiment_articles=ns.sentiment_articles,
                rl_action=ns.rl_action,
                rl_confidence=ns.rl_confidence,
                drift_detected=ns.drift_detected,
                drift_severity=ns.drift_severity,
                ensemble_signal=ns.ensemble_signal,
                ensemble_confidence=ns.ensemble_confidence,
            )

        # Track history
        self.neural_history.append({
            'time': datetime.now(),
            'symbol': symbol,
            'signal': ns.ensemble_signal,
            'confidence': ns.ensemble_confidence,
        })

    def record_pattern(self, pattern_name: str, symbol: str, strength: float = 1.0):
        """
        Record a detected pattern for display.

        Args:
            pattern_name: Name of the pattern (e.g., "OFI Spike", "LOB Imbalance")
            symbol: Symbol where pattern was detected
            strength: Pattern strength 0-1
        """
        self.patterns_detected.append({
            'time': datetime.now(),
            'pattern': pattern_name,
            'symbol': symbol,
            'strength': strength,
        })

    def update(self, symbol: str, price: float, metric: float, metric_name: str = "METRIC", status: str = "WAITING"):
        """Update market data for a symbol"""
        if symbol in self.metrics:
            self.metrics[symbol]['price'] = price
            self.metrics[symbol]['metric'] = metric
            self.metrics[symbol]['metric_name'] = metric_name
            self.metrics[symbol]['status'] = status

    def update_extended(self, symbol: str, **kwargs):
        """Update extended metrics for pattern recognition"""
        if symbol in self.metrics:
            for key, value in kwargs.items():
                if key in self.metrics[symbol]:
                    self.metrics[symbol][key] = value

    def update_position(self, symbol: str, qty: float, entry_price: float, current_price: float, side: str, actual_pnl: float = None, actual_pnl_pct: float = None):
        """
        Update or add a position.

        Args:
            actual_pnl: If provided, use this as the total P&L (from Alpaca)
            actual_pnl_pct: If provided, use this as the P&L percentage (from Alpaca)
        """
        if qty == 0:
            if symbol in self.positions:
                del self.positions[symbol]
        else:
            # Use actual P&L from Alpaca if provided, otherwise calculate
            if actual_pnl is not None:
                pnl = actual_pnl
            else:
                # For options (CALL/PUT), multiply by 100 (contract multiplier)
                # For crypto/stocks (LONG/SHORT), no multiplier needed
                is_option = side.lower() in ['call', 'put']
                multiplier = 100 if is_option else 1
                pnl = (current_price - entry_price) * qty * multiplier if side.lower() in ['long', 'call'] else (entry_price - current_price) * qty * multiplier

            if actual_pnl_pct is not None:
                # actual_pnl_pct comes as decimal (0.0135 = 1.35%), convert to display %
                pnl_pct = actual_pnl_pct * 100
            else:
                pnl_pct = ((current_price / entry_price) - 1) * 100 if entry_price > 0 else 0

            self.positions[symbol] = {
                'qty': qty,
                'entry': entry_price,
                'current': current_price,
                'side': side.upper(),
                'pnl': pnl,
                'pnl_pct': pnl_pct,
                'entry_time': self.positions.get(symbol, {}).get('entry_time', datetime.now()),
                'tp_proximity': 0.0,
                'sl_proximity': 0.0,
            }

    def update_position_proximity(self, symbol: str, tp_proximity: float, sl_proximity: float):
        """Update position exit proximity gauges"""
        if symbol in self.positions:
            self.positions[symbol]['tp_proximity'] = tp_proximity
            self.positions[symbol]['sl_proximity'] = sl_proximity

    def log(self, message: str):
        """Add a log message to the rolling window"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"{timestamp} | {message}")

    def record_trade(self, symbol: str, pnl: float, exit_reason: str):
        """Record a completed trade for performance metrics"""
        self.trade_history.append(pnl)
        self.total_pnl += pnl
        self.daily_pnl += pnl
        self.last_trade_time = datetime.now()

        if pnl > 0:
            self.winning_trades += 1
            if pnl > self.largest_win:
                self.largest_win = pnl
            # Update streak
            if self.current_streak >= 0:
                self.current_streak += 1
            else:
                self.current_streak = 1
            self.max_win_streak = max(self.max_win_streak, self.current_streak)
        else:
            self.losing_trades += 1
            if pnl < self.largest_loss:
                self.largest_loss = pnl
            # Update streak
            if self.current_streak <= 0:
                self.current_streak -= 1
            else:
                self.current_streak = -1
            self.max_loss_streak = max(self.max_loss_streak, abs(self.current_streak))

        # Update equity curve
        self.equity_curve.append(self.total_pnl)

        # Update drawdown
        if self.total_pnl > self.peak_equity:
            self.peak_equity = self.total_pnl

        self.current_drawdown = (self.peak_equity - self.total_pnl) / max(abs(self.peak_equity), 1.0)
        if self.current_drawdown > self.max_drawdown:
            self.max_drawdown = self.current_drawdown

    def get_win_rate(self) -> float:
        """Calculate current win rate"""
        total = self.winning_trades + self.losing_trades
        return (self.winning_trades / total * 100) if total > 0 else 0.0

    def get_profit_factor(self) -> float:
        """Calculate profit factor"""
        wins = sum(t for t in self.trade_history if t > 0)
        losses = abs(sum(t for t in self.trade_history if t < 0))
        return wins / losses if losses > 0 else float('inf')

    def get_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio from recent trades"""
        if len(self.trade_history) < 10:
            return 0.0

        returns = list(self.trade_history)

        if HAS_NUMPY:
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            sqrt_factor = np.sqrt(252 * 20)
        else:
            mean_return = sum(returns) / len(returns)
            variance = sum((x - mean_return) ** 2 for x in returns) / len(returns)
            std_return = variance ** 0.5
            sqrt_factor = (252 * 20) ** 0.5

        if std_return == 0:
            return 0.0

        sharpe = (mean_return / std_return) * sqrt_factor
        return sharpe

    def get_trades_per_hour(self) -> float:
        """Calculate current trading frequency"""
        elapsed_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        total_trades = self.winning_trades + self.losing_trades
        return total_trades / elapsed_hours if elapsed_hours > 0 else 0.0

    def display(self):
        """Update the live display"""
        if self.live:
            self.live.update(self._render())

    def _render(self) -> Layout:
        """Render the complete dashboard layout"""
        layout = Layout()

        # Main structure: header, AI panels row 1, AI panels row 2, body, footer
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="ai_panels_row1", size=7),  # Neural + ML Adaptive panels
            Layout(name="ai_panels_row2", size=6),  # DTE panel (only for options)
            Layout(name="body"),
            Layout(name="footer", size=8)
        )

        # AI panels row 1: Neural Alpha (left) | ML Adaptive Engine (right)
        layout["ai_panels_row1"].split_row(
            Layout(name="neural_bar", ratio=1),
            Layout(name="ml_adaptive", ratio=1)
        )

        # AI panels row 2: DTE Selection panel for options, Crypto Alpha for crypto
        if "OPTIONS" in self.strategy_type.upper() or "SCALP" in self.strategy_type.upper():
            layout["ai_panels_row2"].update(self._render_dte_panel())
        elif "CRYPTO" in self.strategy_type.upper():
            # Show Crypto Alpha panel for crypto strategies
            layout["ai_panels_row2"].update(self._render_crypto_alpha_panel())
        else:
            # Hide for other strategies
            layout["ai_panels_row2"].visible = False

        # Body split: watchlist | positions + performance
        layout["body"].split_row(
            Layout(name="watchlist", ratio=3),
            Layout(name="right_panel", ratio=2)
        )

        layout["right_panel"].split_column(
            Layout(name="positions", ratio=1),
            Layout(name="performance", ratio=1)
        )

        # Render each section
        layout["header"].update(self._render_header())
        layout["neural_bar"].update(self._render_neural_signals())  # Neural Alpha panel
        layout["ml_adaptive"].update(self._render_ml_adaptive())    # ML Adaptive panel
        layout["watchlist"].update(self._render_watchlist())
        layout["positions"].update(self._render_positions())
        layout["performance"].update(self._render_performance())
        layout["footer"].update(self._render_activity())

        return layout

    def _render_header(self) -> Panel:
        """Render dashboard header with Alpaca account sync"""
        now = datetime.now()
        uptime = now - self.start_time
        uptime_str = str(uptime).split('.')[0]

        header = Text()
        header.append(f" {self.title} ", style="bold white on blue")
        header.append(f" | ")
        header.append(f"{now.strftime('%H:%M:%S')}", style="cyan")

        # Use Alpaca account data if available, otherwise fall back to internal tracking
        if self.account_equity > 0:
            # Show actual Alpaca P&L
            header.append(f" | Equity: ")
            header.append(f"${self.account_equity:,.2f}", style="bold cyan")
            header.append(f" | Day P&L: ")
            pnl_style = "bold green" if self.account_daily_pnl >= 0 else "bold red"
            header.append(f"${self.account_daily_pnl:+.2f}", style=pnl_style)
            header.append(f" (")
            header.append(f"{self.account_daily_pnl_pct:+.2f}%", style=pnl_style)
            header.append(f")")
        else:
            # Fall back to internal P&L tracking
            header.append(f" | P&L: ")
            pnl_style = "bold green" if self.total_pnl >= 0 else "bold red"
            header.append(f"${self.total_pnl:+.2f}", style=pnl_style)

        header.append(f" | Trades: {self.winning_trades + self.losing_trades}")
        header.append(f" ({self.winning_trades}W/{self.losing_trades}L)")

        header.append(f" | WR: ")
        wr = self.get_win_rate()
        wr_style = "green" if wr >= 50 else "red"
        header.append(f"{wr:.1f}%", style=wr_style)

        # Streak indicator
        if self.current_streak > 0:
            header.append(f" | ")
            header.append(f"W{self.current_streak}", style="bold green")
        elif self.current_streak < 0:
            header.append(f" | ")
            header.append(f"L{abs(self.current_streak)}", style="bold red")

        # Time since last trade
        if self.last_trade_time:
            since_trade = (now - self.last_trade_time).total_seconds()
            if since_trade < 60:
                header.append(f" | Last: {since_trade:.0f}s ago")
            elif since_trade < 3600:
                header.append(f" | Last: {since_trade/60:.1f}m ago")
            else:
                header.append(f" | Last: {since_trade/3600:.1f}h ago")

        header.append(f" | Up: {uptime_str}")

        return Panel(header, box=box.MINIMAL, style="white")

    def _render_watchlist(self) -> Panel:
        """Render market watchlist with pattern recognition metrics"""
        table = Table(
            box=box.ROUNDED,
            expand=True,
            header_style="bold cyan",
            border_style="blue"
        )

        # Columns based on strategy type
        table.add_column("Symbol", width=8, style="bold")
        table.add_column("Price", width=10, justify="right")
        table.add_column("Signal", width=7, justify="center")

        if self.is_hft:
            table.add_column("Z/Mom", width=8, justify="right")
        else:
            table.add_column("RSI", width=6, justify="right")

        table.add_column("Vol", width=5, justify="right")
        table.add_column("Mom", width=8, justify="right")
        table.add_column("ML", width=9, justify="center")  # Per-asset ML stats
        table.add_column("Status", width=10)

        # Sort: positions first, then by signal strength
        sorted_symbols = sorted(
            self.symbols,
            key=lambda s: (
                s not in self.positions,
                -abs(self.metrics.get(s, {}).get('signal_strength', 0))
            )
        )

        for symbol in sorted_symbols[:15]:
            if symbol not in self.metrics:
                continue
            m = self.metrics[symbol]

            # Price with styling
            price_str = f"${m['price']:.2f}" if m['price'] < 1000 else f"${m['price']:.0f}"

            # Signal strength bar
            signal_bar = self._signal_bar(m.get('signal_strength', 0))

            # Primary indicator (Z-score or RSI)
            metric_val = m['metric']
            if self.is_hft:
                # Z-score coloring
                if metric_val > 2:
                    metric_style = "bold green"
                elif metric_val > 1.5:
                    metric_style = "green"
                elif metric_val < -2:
                    metric_style = "bold red"
                elif metric_val < -1.5:
                    metric_style = "red"
                else:
                    metric_style = "white"
                metric_str = f"[{metric_style}]{metric_val:+.2f}[/]"
            else:
                # RSI coloring
                if metric_val < 30:
                    metric_style = "bold green"
                elif metric_val < 40:
                    metric_style = "green"
                elif metric_val > 70:
                    metric_style = "bold red"
                elif metric_val > 60:
                    metric_style = "red"
                else:
                    metric_style = "white"
                metric_str = f"[{metric_style}]{metric_val:.0f}[/]"

            # Volume ratio
            vol_ratio = m.get('volume_ratio', 1.0)
            vol_style = "yellow" if vol_ratio > 1.5 else "white"
            vol_str = f"[{vol_style}]{vol_ratio:.1f}x[/]"

            # Momentum with arrow
            mom = m.get('momentum', 0)
            if mom > 0:
                mom_str = f"[green]^{mom:+.2f}%[/]"
            elif mom < 0:
                mom_str = f"[red]v{mom:+.2f}%[/]"
            else:
                mom_str = f"[dim]{mom:+.2f}%[/]"

            # Per-asset ML stats
            ml_stats = self.per_asset_ml_stats.get(symbol, {})
            ml_trades = ml_stats.get('trades', 0)
            ml_wr = ml_stats.get('win_rate', 0.0)
            ml_trained = ml_stats.get('model_trained', False)
            if ml_trained:
                wr_style = "green" if ml_wr >= 50 else "yellow" if ml_wr >= 40 else "red"
                ml_str = f"[{wr_style}]{ml_wr:.0f}%[/][dim]/{ml_trades}[/]"
            else:
                ml_str = f"[dim]{ml_trades}/30[/]"  # Show progress to training

            # Status styling
            status = m['status']
            status_text = self._style_status(status)

            # Highlight if has position
            sym_style = "bold cyan" if symbol in self.positions else ""

            table.add_row(
                f"[{sym_style}]{symbol}[/]" if sym_style else symbol,
                price_str,
                signal_bar,
                metric_str,
                vol_str,
                mom_str,
                ml_str,
                status_text
            )

        return Panel(table, title="Market Watchlist", box=box.ROUNDED, border_style="blue")

    def _render_positions(self) -> Panel:
        """Render active positions with exit proximity"""
        if not self.positions:
            return Panel(
                Text("No active positions", style="dim", justify="center"),
                title="Positions",
                box=box.ROUNDED,
                border_style="cyan"
            )

        table = Table(box=box.SIMPLE, expand=True, header_style="bold")
        table.add_column("Sym", width=6)
        table.add_column("Side", width=5)
        table.add_column("P&L", width=14, justify="right")
        table.add_column("Hold", width=6, justify="right")
        table.add_column("TP", width=5)
        table.add_column("SL", width=5)

        for symbol, pos in self.positions.items():
            pnl_style = "green" if pos['pnl'] >= 0 else "red"
            pnl_str = f"[{pnl_style}]${pos['pnl']:+.2f} ({pos['pnl_pct']:+.1f}%)[/]"

            # Hold time
            entry_time = pos.get('entry_time', datetime.now())
            hold_secs = (datetime.now() - entry_time).total_seconds()
            if hold_secs < 60:
                hold_str = f"{hold_secs:.0f}s"
            elif hold_secs < 3600:
                hold_str = f"{hold_secs/60:.1f}m"
            else:
                hold_str = f"{hold_secs/3600:.1f}h"

            # TP/SL proximity bars
            tp_bar = self._exit_bar(pos.get('tp_proximity', 0), "green")
            sl_bar = self._exit_bar(pos.get('sl_proximity', 0), "red")

            side_style = "green" if pos['side'] == 'LONG' else "red"

            table.add_row(
                f"[bold]{symbol}[/]",
                f"[{side_style}]{pos['side'][:4]}[/]",
                pnl_str,
                hold_str,
                tp_bar,
                sl_bar
            )

        return Panel(table, title="Positions", box=box.ROUNDED, border_style="cyan")

    def _render_performance(self) -> Panel:
        """Render performance metrics and adaptive monitor"""
        lines = []

        # Performance metrics
        pf = self.get_profit_factor()
        sharpe = self.get_sharpe_ratio()
        tph = self.get_trades_per_hour()

        # Row 1: Key metrics
        line1 = Text()
        line1.append("PF: ")
        pf_style = "green" if pf >= 1.0 else "red"
        line1.append(f"{pf:.2f}", style=pf_style)
        line1.append(" | Sharpe: ")
        sharpe_style = "green" if sharpe >= 1.0 else "yellow" if sharpe >= 0 else "red"
        line1.append(f"{sharpe:.1f}", style=sharpe_style)
        line1.append(f" | {tph:.1f}/hr")
        lines.append(line1)

        # Row 2: Drawdown
        line2 = Text()
        dd_style = "green" if self.current_drawdown < 0.03 else "yellow" if self.current_drawdown < 0.05 else "red"
        line2.append("DD: ")
        line2.append(f"{self.current_drawdown*100:.1f}%", style=dd_style)
        line2.append(f" (max: {self.max_drawdown*100:.1f}%)")
        lines.append(line2)

        # Row 3: Streaks
        line3 = Text()
        line3.append(f"Best W: {self.max_win_streak} | Worst L: {self.max_loss_streak}")
        lines.append(line3)

        # Adaptive monitor metrics if available
        if self.monitor:
            lines.append(Text(""))
            lines.append(Text("--- Adaptive ---", style="dim"))

            try:
                stats = self.monitor.stats

                err_line = Text()
                err_rate = stats.error_rate if hasattr(stats, 'error_rate') else 0
                err_style = "green" if err_rate < 0.03 else "red"
                err_line.append("Err: ")
                err_line.append(f"{err_rate*100:.1f}%", style=err_style)

                timeout_rate = stats.timeout_rate if hasattr(stats, 'timeout_rate') else 0
                timeout_style = "green" if timeout_rate < 0.30 else "yellow"
                err_line.append(" | TO: ")
                err_line.append(f"{timeout_rate*100:.0f}%", style=timeout_style)
                lines.append(err_line)

                hold_line = Text()
                min_hold = self.monitor.get_current_min_hold_seconds() if hasattr(self.monitor, 'get_current_min_hold_seconds') else 15
                hold_line.append(f"MinHold: {min_hold}s")
                lines.append(hold_line)
            except Exception:
                pass

        content = Group(*lines)
        return Panel(content, title="Performance", box=box.ROUNDED, border_style="green")

    def _render_activity(self) -> Panel:
        """Render activity log"""
        log_text = Text()
        for entry in list(self.logs)[-6:]:
            log_text.append(entry + "\n", style="dim")

        if not self.logs:
            log_text.append("No activity yet...", style="dim")

        return Panel(log_text, title="Activity Log", box=box.ROUNDED, border_style="dim")

    def _render_neural_signals(self) -> Panel:
        """Render neural alpha engine signals panel with visual bars"""
        ns = self.global_neural

        # Create a table for the neural signals
        table = Table(box=box.SIMPLE, expand=True, show_header=False, padding=(0, 1))
        table.add_column("Component", width=12)
        table.add_column("Signal", width=25)
        table.add_column("Value", width=8, justify="right")
        table.add_column("Pattern", width=30)

        # Row 1: OFI (Order Flow Imbalance) Predictor
        ofi_bar = self._neural_bar(ns.ofi_prediction, "cyan")
        ofi_val = f"{ns.ofi_prediction:+.2f}"
        ofi_pattern = self._get_ofi_pattern(ns.ofi_prediction)
        table.add_row(
            Text("OFI-NN", style="bold cyan"),
            ofi_bar,
            Text(ofi_val, style="cyan"),
            ofi_pattern
        )

        # Row 2: LOB (Limit Order Book) Transformer
        lob_bar = self._neural_bar(ns.lob_signal, "magenta")
        lob_val = f"{ns.lob_signal:+.2f}"
        lob_pattern = self._get_lob_pattern(ns.lob_signal, ns.lob_imbalance)
        table.add_row(
            Text("LOB-LiT", style="bold magenta"),
            lob_bar,
            Text(lob_val, style="magenta"),
            lob_pattern
        )

        # Row 3: FinBERT Sentiment
        sent_bar = self._neural_bar(ns.sentiment_score, "yellow")
        sent_val = f"{ns.sentiment_score:+.2f}"
        sent_pattern = self._get_sentiment_pattern(ns.sentiment_score, ns.sentiment_articles)
        table.add_row(
            Text("FinBERT", style="bold yellow"),
            sent_bar,
            Text(sent_val, style="yellow"),
            sent_pattern
        )

        # Row 4: RL Agent + Ensemble
        rl_style = "green" if ns.rl_action == "BUY" else "red" if ns.rl_action == "SELL" else "white"
        rl_bar = self._neural_bar(ns.rl_confidence if ns.rl_action == "BUY" else -ns.rl_confidence if ns.rl_action == "SELL" else 0, "blue")
        rl_val = f"{ns.rl_action}"

        # Ensemble signal
        ensemble_bar = self._neural_bar(ns.ensemble_signal, "white")
        conf_pct = int(ns.ensemble_confidence * 100)

        # Build ensemble display
        ens_text = Text()
        ens_text.append("ENSEMBLE: ")
        if ns.ensemble_signal > 0.3:
            ens_text.append(f"BULLISH ", style="bold green")
        elif ns.ensemble_signal < -0.3:
            ens_text.append(f"BEARISH ", style="bold red")
        else:
            ens_text.append(f"NEUTRAL ", style="dim")
        ens_text.append(f"({conf_pct}% conf)", style="dim")

        table.add_row(
            Text("PPO-RL", style=f"bold {rl_style}"),
            rl_bar,
            Text(rl_val, style=rl_style),
            ens_text
        )

        # Add drift warning if detected
        if ns.drift_detected:
            drift_text = Text()
            drift_text.append(" DRIFT DETECTED ", style="bold white on red")
            drift_text.append(f" Severity: {ns.drift_severity*100:.0f}%", style="red")
            table.add_row(Text(""), drift_text, Text(""), Text(""))

        # Recent patterns section
        pattern_text = Text()
        if self.patterns_detected:
            recent = list(self.patterns_detected)[-3:]
            for p in recent:
                age = (datetime.now() - p['time']).total_seconds()
                if age < 60:
                    strength_char = "!" * max(1, int(p['strength'] * 3))
                    pattern_text.append(f"{p['symbol']}: ", style="cyan")
                    pattern_text.append(f"{p['pattern']}{strength_char} ", style="bold yellow")

        # Title with signal history sparkline
        title = "Neural Alpha Engine"
        if self.neural_history:
            history_vals = [h['signal'] for h in list(self.neural_history)[-20:]]
            sparkline = self._mini_sparkline(history_vals)
            title = f"Neural Alpha Engine {sparkline}"

        return Panel(table, title=title, box=box.ROUNDED, border_style="bright_blue")

    def _neural_bar(self, value: float, color: str, width: int = 20) -> Text:
        """Create a visual bar for neural signal (-1 to +1)"""
        text = Text()
        half_width = width // 2

        # Clamp value
        value = max(-1.0, min(1.0, value))

        # Calculate fill positions
        if value >= 0:
            left_fill = 0
            right_fill = int(value * half_width)
        else:
            left_fill = int(abs(value) * half_width)
            right_fill = 0

        # Build the bar: [-------|-------]
        # Left side (negative)
        for i in range(half_width):
            pos = half_width - i - 1
            if pos < left_fill:
                text.append("█", style=f"bold red")
            else:
                text.append("░", style="dim")

        # Center marker
        text.append("│", style="white")

        # Right side (positive)
        for i in range(half_width):
            if i < right_fill:
                text.append("█", style=f"bold green")
            else:
                text.append("░", style="dim")

        return text

    def _get_ofi_pattern(self, ofi: float) -> Text:
        """Interpret OFI signal as pattern"""
        text = Text()
        if ofi > 0.7:
            text.append("STRONG BUY PRESSURE ", style="bold green")
            text.append("▲▲▲", style="green")
        elif ofi > 0.4:
            text.append("Buy Pressure ", style="green")
            text.append("▲▲", style="green")
        elif ofi > 0.1:
            text.append("Mild Buying ", style="dim green")
            text.append("▲", style="dim green")
        elif ofi < -0.7:
            text.append("STRONG SELL PRESSURE ", style="bold red")
            text.append("▼▼▼", style="red")
        elif ofi < -0.4:
            text.append("Sell Pressure ", style="red")
            text.append("▼▼", style="red")
        elif ofi < -0.1:
            text.append("Mild Selling ", style="dim red")
            text.append("▼", style="dim red")
        else:
            text.append("Balanced Flow", style="dim")
        return text

    def _get_lob_pattern(self, lob: float, imbalance: float) -> Text:
        """Interpret LOB signal as pattern"""
        text = Text()

        if abs(lob) > 0.6:
            if lob > 0:
                text.append("BID WALL ", style="bold green")
                text.append("████", style="green")
            else:
                text.append("ASK WALL ", style="bold red")
                text.append("████", style="red")
        elif abs(lob) > 0.3:
            if lob > 0:
                text.append("Bid Support ", style="green")
                text.append("██", style="green")
            else:
                text.append("Ask Resistance ", style="red")
                text.append("██", style="red")
        elif abs(imbalance) > 0.5:
            text.append("Imbalanced Book ", style="yellow")
        else:
            text.append("Balanced Book", style="dim")

        return text

    def _get_sentiment_pattern(self, sent: float, articles: int) -> Text:
        """Interpret sentiment signal as pattern"""
        text = Text()

        if articles == 0:
            text.append("No Recent News", style="dim")
        elif sent > 0.5:
            text.append("BULLISH NEWS ", style="bold green")
            text.append(f"({articles} articles)", style="dim")
        elif sent > 0.2:
            text.append("Positive News ", style="green")
            text.append(f"({articles})", style="dim")
        elif sent < -0.5:
            text.append("BEARISH NEWS ", style="bold red")
            text.append(f"({articles} articles)", style="dim")
        elif sent < -0.2:
            text.append("Negative News ", style="red")
            text.append(f"({articles})", style="dim")
        else:
            text.append("Neutral News ", style="dim")
            if articles > 0:
                text.append(f"({articles})", style="dim")

        return text

    def _mini_sparkline(self, values: List[float], width: int = 10) -> str:
        """Create a mini sparkline from values"""
        if not values:
            return ""

        # Resample to width
        if len(values) > width:
            step = len(values) / width
            values = [values[int(i * step)] for i in range(width)]

        chars = "▁▂▃▄▅▆▇█"
        min_val = min(values) if values else 0
        max_val = max(values) if values else 1
        range_val = max_val - min_val if max_val != min_val else 1

        sparkline = ""
        for v in values:
            normalized = (v - min_val) / range_val
            idx = int(normalized * (len(chars) - 1))
            idx = max(0, min(len(chars) - 1, idx))
            sparkline += chars[idx]

        return f"[{sparkline}]"

    def _signal_bar(self, strength: float) -> Text:
        """Create visual signal strength bar (-1 to +1)"""
        text = Text()

        # Normalize to 0-5 range
        normalized = int((strength + 1) / 2 * 5)
        normalized = max(0, min(5, normalized))

        if strength > 0.5:
            style = "bold green"
            char = ">"
        elif strength > 0:
            style = "green"
            char = ">"
        elif strength > -0.5:
            style = "yellow"
            char = "-"
        else:
            style = "red"
            char = "<"

        text.append(char * normalized, style=style)
        text.append("-" * (5 - normalized), style="dim")
        return text

    def _render_ml_adaptive(self) -> Panel:
        """Render ML Adaptive Engine panel showing real-time adaptations"""
        table = Table(box=box.SIMPLE, expand=True, show_header=False, padding=(0, 1))
        table.add_column("Label", width=12)
        table.add_column("Value", width=35)
        table.add_column("Stats", width=20)

        stats = self.ml_engine_stats

        # Row 1: Global stats header
        # Unified ML Decision: evals | pass | skip (no separate "filt" - ML controls all filters)
        row1_label = Text("ML", style="bold cyan")
        row1_val = Text()
        row1_val.append(f"{stats['total_adaptations']}", style="bold white")
        row1_val.append(f" evals | ", style="dim")
        # "pass" = ML approved the trade (all filters passed)
        ml_passed = stats['trades_taken']
        row1_val.append(f"{ml_passed}", style="green")
        row1_val.append(f" pass | ", style="dim")
        # "skip" = ML rejected (quality, spread, entry, or confirmation filter)
        ml_skipped = stats['trades_skipped'] + stats['trades_filtered']
        row1_val.append(f"{ml_skipped}", style="red")
        row1_val.append(f" skip | ", style="dim")
        # "exec" = actually executed to broker
        row1_val.append(f"{stats['trades_executed']}", style="cyan")
        row1_val.append(f" exec", style="dim")

        # Confidence bar
        conf_pct = int(stats['avg_confidence'] * 100)
        conf_bar = self._confidence_bar(stats['avg_confidence'])
        row1_stats = Text()
        row1_stats.append(f"Conf: {conf_pct}% ")
        row1_stats.append(conf_bar)

        table.add_row(row1_label, row1_val, row1_stats)

        # Row 2: Current regime and changes
        row2_label = Text("REGIME", style="bold magenta")
        regime = stats['last_regime'].upper() if stats['last_regime'] != 'unknown' else 'DETECTING...'
        regime_style = self._regime_style(stats['last_regime'])
        row2_val = Text()
        row2_val.append(f"{regime}", style=regime_style)
        row2_val.append(f" | Changes: {stats['regime_changes']}", style="dim")

        row2_stats = Text()
        row2_stats.append(f"Retrains: {stats['model_retrains']}", style="dim")

        table.add_row(row2_label, row2_val, row2_stats)

        # Row 3: Recent ML decision
        row3_label = Text("LAST", style="bold yellow")
        if self.ml_decision_history:
            last_decision = list(self.ml_decision_history)[-1]
            age = (datetime.now() - last_decision['time']).total_seconds()
            age_str = f"{age:.0f}s" if age < 60 else f"{age/60:.1f}m"
            row3_val = Text()
            row3_val.append(f"{last_decision['message']}", style="white")
            row3_stats = Text(f"{age_str} ago", style="dim")
        else:
            row3_val = Text("Waiting for signals...", style="dim")
            row3_stats = Text("")

        table.add_row(row3_label, row3_val, row3_stats)

        # Row 4: Show top 2 most active symbols' adaptations
        active_symbols = sorted(
            self.ml_adaptations.items(),
            key=lambda x: x[1].get('adaptations_count', 0),
            reverse=True
        )[:2]

        for symbol, adapt in active_symbols:
            if adapt.get('adaptations_count', 0) > 0:
                sym_label = Text(symbol[:8], style="bold")

                # Show TP adaptation
                base_tp = adapt.get('base_tp', 0)
                adapted_tp = adapt.get('adapted_tp', 0)
                tp_diff = adapted_tp - base_tp

                sym_val = Text()
                sym_val.append(f"TP: {adapted_tp:.2f}% ")
                if tp_diff != 0:
                    tp_style = "green" if tp_diff > 0 else "red"
                    sym_val.append(f"({tp_diff:+.2f}%) ", style=tp_style)

                # Quality and action
                quality = adapt.get('signal_quality', 0)
                action = adapt.get('action', 'wait').upper()
                action_style = "green" if action == "TRADE" else "red" if action == "SKIP" else "yellow"

                sym_val.append(f"| Q={quality:.0%} | ", style="dim")
                sym_val.append(f"{action}", style=action_style)

                sym_stats = Text(f"{adapt.get('regime', 'unknown')}", style="dim")

                table.add_row(sym_label, sym_val, sym_stats)

        # Title with sparkline of confidence history
        title = "ML Adaptive Engine"

        return Panel(table, title=title, box=box.ROUNDED, border_style="bright_magenta")

    def _render_dte_panel(self) -> Panel:
        """Render DTE (Days To Expiration) selection panel for options"""
        d = self.dte_display

        table = Table(box=box.SIMPLE, expand=True, show_header=False, padding=(0, 1))
        table.add_column("Section", width=20)
        table.add_column("Content", width=50)
        table.add_column("Status", width=25)

        # Row 1: VIX Status and 0 DTE Safety
        vix_label = Text("VIX STATUS", style="bold cyan")

        # VIX gauge visualization
        vix_content = Text()
        vix_content.append(f"VIX: {d.vix_level:.1f} ", style="bold white")

        # VIX status with color
        if d.vix_status == "extreme":
            vix_content.append("EXTREME", style="bold white on red")
            vix_content.append(" >25 ", style="dim")
        elif d.vix_status == "elevated":
            vix_content.append("ELEVATED", style="bold black on yellow")
            vix_content.append(" 20-25 ", style="dim")
        else:
            vix_content.append("NORMAL", style="bold white on green")
            vix_content.append(" <20 ", style="dim")

        # VIX bar gauge
        vix_content.append(" ")
        vix_bar = self._vix_gauge(d.vix_level)
        vix_content.append_text(vix_bar)

        # 0 DTE Safety status
        safety_status = Text()
        if d.is_0dte_allowed:
            safety_status.append("0 DTE: ", style="bold")
            safety_status.append("ALLOWED ", style="bold green")
            safety_status.append(d.safety_reason, style="dim")
        else:
            safety_status.append("0 DTE: ", style="bold")
            safety_status.append("BLOCKED ", style="bold red")
            safety_status.append(d.safety_reason, style="dim red")

        table.add_row(vix_label, vix_content, safety_status)

        # Row 2: ML Recommendation
        rec_label = Text("RECOMMENDATION", style="bold magenta")

        rec_content = Text()
        dte_style = "bold green" if d.recommended_dte == 0 else "bold cyan" if d.recommended_dte == 7 else "bold yellow"
        rec_content.append(f"{d.recommended_dte} DTE", style=dte_style)

        # Confidence bar
        rec_content.append(" | Conf: ")
        conf_pct = int(d.confidence * 100)
        rec_content.append(f"{conf_pct}% ", style="bold white")
        rec_content.append_text(self._confidence_bar(d.confidence, width=10))

        # ML vs Rules indicator
        rec_content.append(" | ")
        if d.using_rules:
            rec_content.append("RULES", style="yellow")
        else:
            rec_content.append("ML", style="bold cyan")

        # Last update age
        rec_status = Text()
        if d.last_update:
            age = (datetime.now() - d.last_update).total_seconds()
            if age < 60:
                rec_status.append(f"Updated: {age:.0f}s ago", style="dim")
            else:
                rec_status.append(f"Updated: {age/60:.1f}m ago", style="dim yellow")

        table.add_row(rec_label, rec_content, rec_status)

        # Row 3: DTE Performance comparison
        perf_label = Text("DTE PERFORMANCE", style="bold yellow")

        perf_content = Text()
        # 0 DTE
        perf_content.append("0D: ")
        wr_0 = d.dte_0_win_rate
        wr_0_style = "bold green" if wr_0 >= 50 else "red" if wr_0 > 0 else "dim"
        perf_content.append(f"{wr_0:.0f}%", style=wr_0_style)
        perf_content.append(f"/{d.dte_0_trades} ", style="dim")

        # 7 DTE
        perf_content.append("| 7D: ")
        wr_7 = d.dte_7_win_rate
        wr_7_style = "bold green" if wr_7 >= 50 else "red" if wr_7 > 0 else "dim"
        perf_content.append(f"{wr_7:.0f}%", style=wr_7_style)
        perf_content.append(f"/{d.dte_7_trades} ", style="dim")

        # 14 DTE
        perf_content.append("| 14D: ")
        wr_14 = d.dte_14_win_rate
        wr_14_style = "bold green" if wr_14 >= 50 else "red" if wr_14 > 0 else "dim"
        perf_content.append(f"{wr_14:.0f}%", style=wr_14_style)
        perf_content.append(f"/{d.dte_14_trades} ", style="dim")

        # 21 DTE
        perf_content.append("| 21D: ")
        wr_21 = d.dte_21_win_rate
        wr_21_style = "bold green" if wr_21 >= 50 else "red" if wr_21 > 0 else "dim"
        perf_content.append(f"{wr_21:.0f}%", style=wr_21_style)
        perf_content.append(f"/{d.dte_21_trades}", style="dim")

        # Find best performing DTE
        perf_status = Text()
        dte_perfs = [(0, wr_0, d.dte_0_trades), (7, wr_7, d.dte_7_trades),
                     (14, wr_14, d.dte_14_trades), (21, wr_21, d.dte_21_trades)]
        # Only consider DTEs with at least 5 trades
        valid_perfs = [(dte, wr, trades) for dte, wr, trades in dte_perfs if trades >= 5]
        if valid_perfs:
            best = max(valid_perfs, key=lambda x: x[1])
            perf_status.append(f"Best: {best[0]} DTE ({best[1]:.0f}%)", style="bold green")

        table.add_row(perf_label, perf_content, perf_status)

        # Build title with VIX sparkline
        title = "DTE Selection Engine"
        if self.dte_history:
            vix_vals = [h['vix'] for h in list(self.dte_history)[-15:]]
            sparkline = self._mini_sparkline(vix_vals)
            title = f"DTE Selection Engine (VIX {sparkline})"

        return Panel(table, title=title, box=box.ROUNDED, border_style="bright_cyan")

    def _vix_gauge(self, vix_level: float, width: int = 15) -> Text:
        """Create a VIX level gauge (0-35 range)"""
        text = Text()

        # Normalize VIX to 0-1 (assuming max VIX of 35 for display)
        normalized = min(vix_level / 35.0, 1.0)
        filled = int(normalized * width)
        filled = max(0, min(width, filled))

        # Color based on zones
        for i in range(width):
            pos_vix = (i / width) * 35  # What VIX level this position represents

            if i < filled:
                if pos_vix < 15:
                    text.append("█", style="green")
                elif pos_vix < 20:
                    text.append("█", style="yellow")
                elif pos_vix < 25:
                    text.append("█", style="bright_yellow")
                else:
                    text.append("█", style="red")
            else:
                if pos_vix < 15:
                    text.append("░", style="dim green")
                elif pos_vix < 20:
                    text.append("░", style="dim yellow")
                elif pos_vix < 25:
                    text.append("░", style="dim")
                else:
                    text.append("░", style="dim red")

        return text

    def _confidence_bar(self, confidence: float, width: int = 8) -> Text:
        """Create a confidence bar (0 to 1)"""
        text = Text()
        filled = int(confidence * width)
        filled = max(0, min(width, filled))

        for i in range(width):
            if i < filled:
                if confidence > 0.7:
                    text.append("█", style="bold green")
                elif confidence > 0.4:
                    text.append("█", style="yellow")
                else:
                    text.append("█", style="red")
            else:
                text.append("░", style="dim")
        return text

    def _regime_style(self, regime: str) -> str:
        """Get style for market regime"""
        regime_lower = regime.lower()
        if 'up' in regime_lower or 'bullish' in regime_lower or 'breakout' in regime_lower:
            return "bold green"
        elif 'down' in regime_lower or 'bearish' in regime_lower:
            return "bold red"
        elif 'high' in regime_lower:
            return "bold yellow"
        elif 'low' in regime_lower:
            return "dim cyan"
        elif 'rang' in regime_lower:
            return "cyan"
        else:
            return "dim"

    def _proximity_bar(self, proximity: float) -> Text:
        """Create entry proximity bar (0 to 1)"""
        text = Text()
        filled = int(proximity * 4)
        filled = max(0, min(4, filled))

        if proximity >= 0.8:
            style = "bold yellow"
        elif proximity >= 0.5:
            style = "yellow"
        else:
            style = "dim"

        text.append("*" * filled, style=style)
        text.append("." * (4 - filled), style="dim")
        return text

    def _exit_bar(self, proximity: float, color: str) -> Text:
        """Create exit proximity bar for TP/SL"""
        text = Text()
        filled = int(proximity * 4)
        filled = max(0, min(4, filled))

        text.append("|" * filled, style=f"bold {color}")
        text.append("." * (4 - filled), style="dim")
        return text

    def _style_status(self, status: str) -> Text:
        """Style status text with appropriate colors"""
        text = Text()
        status_upper = status.upper()

        if "SIGNAL" in status_upper:
            text.append(status, style="bold green reverse")
        elif "NEAR" in status_upper:
            text.append(status, style="yellow")
        elif "HOLD" in status_upper:
            text.append(status, style="cyan")
        elif "OVER" in status_upper and "SOLD" in status_upper:
            text.append(status, style="bold green")
        elif "OVER" in status_upper and "BOUGHT" in status_upper:
            text.append(status, style="bold red")
        else:
            text.append(status, style="dim")

        return text

    # =========================================================================
    # CRYPTO ALPHA PANEL METHODS
    # =========================================================================

    def update_crypto_alpha(
        self,
        btc_dvol: float = None,
        eth_dvol: float = None,
        dvol_regime: str = None,
        btc_funding_rate: float = None,
        eth_funding_rate: float = None,
        arb_positions: int = None,
        arb_total_funding: float = None,
        arb_current_apy: float = None,
        btc_atm_iv: float = None,
        btc_garch_iv: float = None,
        btc_iv_signal: str = None,
        is_safe_to_trade: bool = None,
        safety_reason: str = None,
        **kwargs
    ):
        """
        Update crypto alpha display data.

        Args:
            btc_dvol: BTC DVOL (crypto VIX)
            eth_dvol: ETH DVOL
            dvol_regime: Current regime (low, normal, elevated, high, extreme)
            btc_funding_rate: BTC 8h funding rate
            eth_funding_rate: ETH 8h funding rate
            arb_positions: Number of active arb positions
            arb_total_funding: Total funding collected
            arb_current_apy: Current realized APY
            btc_atm_iv: BTC ATM implied volatility
            btc_garch_iv: BTC GARCH forecasted vol
            btc_iv_signal: IV signal (rich, cheap, neutral)
            is_safe_to_trade: Whether DVOL allows trading
            safety_reason: Reason for safety status
        """
        d = self.crypto_alpha_display

        if btc_dvol is not None:
            d.btc_dvol = btc_dvol
        if eth_dvol is not None:
            d.eth_dvol = eth_dvol
        if dvol_regime is not None:
            d.dvol_regime = dvol_regime
        if btc_funding_rate is not None:
            d.btc_funding_rate = btc_funding_rate
            d.btc_funding_apy = btc_funding_rate * 3 * 365 * 100  # Annualize
        if eth_funding_rate is not None:
            d.eth_funding_rate = eth_funding_rate
            d.eth_funding_apy = eth_funding_rate * 3 * 365 * 100
        if arb_positions is not None:
            d.arb_positions = arb_positions
        if arb_total_funding is not None:
            d.arb_total_funding = arb_total_funding
        if arb_current_apy is not None:
            d.arb_current_apy = arb_current_apy
        if btc_atm_iv is not None:
            d.btc_atm_iv = btc_atm_iv
        if btc_garch_iv is not None:
            d.btc_garch_iv = btc_garch_iv
            d.btc_iv_spread = d.btc_atm_iv - btc_garch_iv
        if btc_iv_signal is not None:
            d.btc_iv_signal = btc_iv_signal
        if is_safe_to_trade is not None:
            d.is_safe_to_trade = is_safe_to_trade
        if safety_reason is not None:
            d.safety_reason = safety_reason

        # Update size multiplier based on DVOL
        if d.dvol_regime == "extreme":
            d.dvol_size_multiplier = 0.0
        elif d.dvol_regime == "high":
            d.dvol_size_multiplier = 0.25
        elif d.dvol_regime == "elevated":
            d.dvol_size_multiplier = 0.5
        else:
            d.dvol_size_multiplier = 1.0

        d.last_update = datetime.now()

        # Handle additional kwargs
        for key, value in kwargs.items():
            if hasattr(d, key):
                setattr(d, key, value)

    def _render_crypto_alpha_panel(self) -> Panel:
        """Render crypto alpha panel (DVOL, funding arb, vol surface)"""
        d = self.crypto_alpha_display

        table = Table(box=box.SIMPLE, expand=True, show_header=False, padding=(0, 1))
        table.add_column("Section", width=18)
        table.add_column("Content", width=48)
        table.add_column("Status", width=22)

        # Row 1: DVOL Status (Crypto VIX)
        dvol_label = Text("DVOL (CRYPTO VIX)", style="bold cyan")

        dvol_content = Text()
        dvol_content.append(f"BTC: {d.btc_dvol:.1f}% ", style="bold white")
        dvol_content.append(f"ETH: {d.eth_dvol:.1f}% ", style="white")

        # DVOL regime indicator
        regime = d.dvol_regime.upper()
        if regime == "EXTREME":
            dvol_content.append("EXTREME", style="bold white on red")
        elif regime == "HIGH":
            dvol_content.append("HIGH", style="bold black on yellow")
        elif regime == "ELEVATED":
            dvol_content.append("ELEVATED", style="yellow")
        elif regime == "LOW":
            dvol_content.append("LOW", style="bold green")
        else:
            dvol_content.append("NORMAL", style="green")

        # DVOL gauge
        dvol_content.append(" ")
        dvol_content.append_text(self._dvol_gauge(d.btc_dvol))

        # Safety status
        dvol_status = Text()
        if d.is_safe_to_trade:
            dvol_status.append("SAFE ", style="bold green")
            dvol_status.append(f"({d.dvol_size_multiplier:.0%} size)", style="dim")
        else:
            dvol_status.append("BLOCKED ", style="bold red")
            dvol_status.append(d.safety_reason[:15], style="dim red")

        table.add_row(dvol_label, dvol_content, dvol_status)

        # Row 2: Funding Rate Arbitrage
        arb_label = Text("FUNDING ARB", style="bold yellow")

        arb_content = Text()
        arb_content.append(f"BTC: {d.btc_funding_rate*100:.4f}%/8h ", style="bold white")
        arb_content.append(f"({d.btc_funding_apy:.1f}% APY) ", style="cyan")
        arb_content.append(f"| ETH: {d.eth_funding_rate*100:.4f}%/8h", style="white")

        arb_status = Text()
        if d.arb_positions > 0:
            arb_status.append(f"{d.arb_positions} pos ", style="bold cyan")
            arb_status.append(f"${d.arb_total_funding:.2f} ", style="green")
            arb_status.append(f"({d.arb_current_apy:.1f}% APY)", style="bold green")
        else:
            # Show opportunity strength
            if d.btc_funding_apy > 30:
                arb_status.append("STRONG OPP ", style="bold green")
            elif d.btc_funding_apy > 15:
                arb_status.append("MODERATE OPP ", style="yellow")
            else:
                arb_status.append("WEAK ", style="dim")

        table.add_row(arb_label, arb_content, arb_status)

        # Row 3: Volatility Surface (IV vs GARCH)
        vol_label = Text("VOL SURFACE", style="bold magenta")

        vol_content = Text()
        vol_content.append(f"ATM IV: {d.btc_atm_iv:.1f}% ", style="bold white")
        vol_content.append(f"GARCH: {d.btc_garch_iv:.1f}% ", style="cyan")
        vol_content.append(f"Spread: ", style="dim")

        # Spread with color
        spread = d.btc_iv_spread
        if spread > 5:
            vol_content.append(f"{spread:+.1f}%", style="bold red")
        elif spread < -5:
            vol_content.append(f"{spread:+.1f}%", style="bold green")
        else:
            vol_content.append(f"{spread:+.1f}%", style="white")

        # IV signal
        vol_status = Text()
        signal = d.btc_iv_signal.upper()
        if signal == "RICH":
            vol_status.append("IV RICH ", style="bold red")
            vol_status.append("(Sell Vol)", style="dim")
        elif signal == "CHEAP":
            vol_status.append("IV CHEAP ", style="bold green")
            vol_status.append("(Buy Vol)", style="dim")
        else:
            vol_status.append("NEUTRAL", style="dim")

        table.add_row(vol_label, vol_content, vol_status)

        # Build title
        title = "Crypto Alpha Engine"

        return Panel(table, title=title, box=box.ROUNDED, border_style="bright_yellow")

    def _dvol_gauge(self, dvol_level: float, width: int = 12) -> Text:
        """Create a DVOL level gauge (0-150 range for crypto)"""
        text = Text()

        # Normalize DVOL to 0-1 (assuming max DVOL of 150)
        normalized = min(dvol_level / 150.0, 1.0)
        filled = int(normalized * width)
        filled = max(0, min(width, filled))

        # Color based on zones
        for i in range(width):
            pos_dvol = (i / width) * 150  # What DVOL level this position represents
            if i < filled:
                if pos_dvol < 30:
                    text.append("█", style="green")
                elif pos_dvol < 50:
                    text.append("█", style="cyan")
                elif pos_dvol < 80:
                    text.append("█", style="yellow")
                elif pos_dvol < 100:
                    text.append("█", style="bold yellow")
                else:
                    text.append("█", style="bold red")
            else:
                text.append("░", style="dim")

        return text

    # =========================================================================
    # OPTIONS TRADING PANEL METHODS
    # =========================================================================

    def update_options(
        self,
        capital: float = None,
        total_exposure: float = None,
        daily_pnl: float = None,
        total_pnl: float = None,
        expected_daily_return: float = None,
        num_positions: int = None,
        positions: Dict = None,
        total_delta: float = None,
        total_theta: float = None,
        btc_iv: float = None,
        eth_iv: float = None,
        iv_percentile: float = None,
        total_trades: int = None,
        winning_trades: int = None,
        mode: str = None,
        last_scan: datetime = None,
        next_scan: datetime = None,
        **kwargs
    ):
        """Update options display data"""
        d = self.options_display

        if capital is not None:
            d.capital = capital
        if total_exposure is not None:
            d.total_exposure = total_exposure
            d.exposure_pct = (total_exposure / d.capital * 100) if d.capital > 0 else 0
        if daily_pnl is not None:
            d.daily_pnl = daily_pnl
        if total_pnl is not None:
            d.total_pnl = total_pnl
        if expected_daily_return is not None:
            d.expected_daily_return = expected_daily_return
        if num_positions is not None:
            d.num_positions = num_positions
        if positions is not None:
            d.positions = positions
        if total_delta is not None:
            d.total_delta = total_delta
        if total_theta is not None:
            d.total_theta = total_theta
        if btc_iv is not None:
            d.btc_iv = btc_iv
        if eth_iv is not None:
            d.eth_iv = eth_iv
        if iv_percentile is not None:
            d.iv_percentile = iv_percentile
        if total_trades is not None:
            d.total_trades = total_trades
        if winning_trades is not None:
            d.winning_trades = winning_trades
            d.win_rate = (winning_trades / total_trades * 100) if total_trades and total_trades > 0 else 0
        if mode is not None:
            d.mode = mode
        if last_scan is not None:
            d.last_scan = last_scan
        if next_scan is not None:
            d.next_scan = next_scan

        d.last_update = datetime.now()

        # Handle additional kwargs
        for key, value in kwargs.items():
            if hasattr(d, key):
                setattr(d, key, value)

    def _render_options_panel(self) -> Panel:
        """Render the options trading panel"""
        d = self.options_display

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Label", style="dim", width=14)
        table.add_column("Value", width=18)
        table.add_column("Extra", width=20)

        # Mode indicator
        mode_style = "bold yellow" if d.mode == "PAPER" else "bold red"
        table.add_row(
            Text("Mode", style="dim"),
            Text(d.mode, style=mode_style),
            Text(f"Target: 0.5%/day", style="cyan")
        )

        # Capital & Exposure
        exp_style = "green" if d.exposure_pct < 50 else "yellow" if d.exposure_pct < 80 else "red"
        table.add_row(
            Text("Capital", style="dim"),
            Text(f"${d.capital:,.0f}", style="bold white"),
            Text(f"Exp: {d.exposure_pct:.0f}%", style=exp_style)
        )

        # P&L
        pnl_style = "bold green" if d.daily_pnl >= 0 else "bold red"
        pnl_pct = d.daily_pnl / d.capital * 100 if d.capital > 0 else 0
        table.add_row(
            Text("Daily P&L", style="dim"),
            Text(f"${d.daily_pnl:+,.2f}", style=pnl_style),
            Text(f"({pnl_pct:+.2f}%)", style=pnl_style)
        )

        # Expected return
        exp_daily_dollars = d.capital * d.expected_daily_return / 100
        table.add_row(
            Text("Expected", style="dim"),
            Text(f"{d.expected_daily_return:.2f}%/day", style="cyan"),
            Text(f"(${exp_daily_dollars:,.0f}/day)", style="dim")
        )

        # Positions
        table.add_row(
            Text("Positions", style="dim"),
            Text(f"{d.num_positions}", style="white"),
            Text(f"${d.total_exposure:,.0f} deployed", style="dim")
        )

        # Greeks
        delta_style = "green" if abs(d.total_delta) < 0.1 else "yellow" if abs(d.total_delta) < 0.3 else "red"
        table.add_row(
            Text("Delta/Theta", style="dim"),
            Text(f"Δ {d.total_delta:+.2f}", style=delta_style),
            Text(f"Θ ${d.total_theta:+.0f}/day", style="cyan")
        )

        # IV
        iv_style = "green" if d.iv_percentile < 30 else "yellow" if d.iv_percentile < 70 else "red"
        table.add_row(
            Text("IV %ile", style="dim"),
            Text(f"{d.iv_percentile:.0f}%", style=iv_style),
            Text(f"BTC:{d.btc_iv:.0f} ETH:{d.eth_iv:.0f}", style="dim")
        )

        # Trade stats
        win_style = "green" if d.win_rate >= 50 else "yellow" if d.win_rate >= 40 else "red"
        table.add_row(
            Text("Trades", style="dim"),
            Text(f"{d.total_trades}", style="white"),
            Text(f"Win: {d.win_rate:.0f}%", style=win_style)
        )

        # Timing
        if d.next_scan:
            time_to_scan = (d.next_scan - datetime.now()).total_seconds()
            if time_to_scan > 0:
                mins = int(time_to_scan // 60)
                secs = int(time_to_scan % 60)
                scan_text = f"Next: {mins}m {secs}s"
            else:
                scan_text = "Scanning..."
        else:
            scan_text = ""

        table.add_row(
            Text("Scan", style="dim"),
            Text(scan_text, style="cyan"),
            Text(d.last_scan.strftime("%H:%M:%S") if d.last_scan else "", style="dim")
        )

        return Panel(
            table,
            title="[bold cyan]Options Engine[/bold cyan]",
            box=box.ROUNDED,
            border_style="cyan"
        )

    def _render_options_positions_panel(self) -> Panel:
        """Render options positions table"""
        d = self.options_display

        table = Table(box=box.SIMPLE, padding=(0, 1))
        table.add_column("Strategy", style="cyan", width=15)
        table.add_column("Symbol", style="white", width=6)
        table.add_column("Size", justify="right", width=10)
        table.add_column("P&L", justify="right", width=10)
        table.add_column("Exp/Day", justify="right", width=8)

        if d.positions:
            for key, pos in d.positions.items():
                strategy = pos.get('strategy', 'unknown')[:15]
                symbol = pos.get('symbol', '?')[:6]
                size = pos.get('size_usd', 0)
                pnl = pos.get('current_pnl', 0)
                exp_daily = pos.get('expected_daily', 0)

                pnl_style = "green" if pnl >= 0 else "red"

                table.add_row(
                    strategy,
                    symbol,
                    f"${size:,.0f}",
                    Text(f"${pnl:+,.0f}", style=pnl_style),
                    f"{exp_daily:.2f}%"
                )
        else:
            table.add_row(
                Text("No positions", style="dim"),
                "", "", "", ""
            )

        return Panel(
            table,
            title="[bold white]Positions[/bold white]",
            box=box.ROUNDED,
            border_style="white"
        )


class OptionsDashboard:
    """
    Dedicated dashboard for Deribit options trading.
    Shows only options-relevant information: Greeks, IV, positions, P&L.
    """

    def __init__(self, title: str = "DERIBIT OPTIONS TRADER"):
        self.title = title
        self.console = Console()
        self.live = None
        self.start_time = datetime.now()

        # Options-specific data
        self.mode = "PAPER"
        self.network = "TESTNET"
        self.capital = 100000.0
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        self.total_exposure = 0.0
        self.expected_daily_return = 0.0

        # Account balances
        self.btc_equity = 0.0
        self.eth_equity = 0.0
        self.btc_price = 100000.0
        self.eth_price = 4000.0

        # Positions
        self.positions: Dict[str, Dict] = {}
        self.num_positions = 0

        # Greeks (aggregate)
        self.total_delta = 0.0
        self.total_gamma = 0.0
        self.total_theta = 0.0
        self.total_vega = 0.0

        # IV data
        self.btc_iv = 50.0
        self.eth_iv = 50.0
        self.btc_dvol = 50.0
        self.eth_dvol = 50.0

        # Scan timing
        self.last_scan: Optional[datetime] = None
        self.next_scan: Optional[datetime] = None
        self.scan_interval = 60  # seconds

        # Activity log
        self.activity_log: deque = deque(maxlen=15)

        # Trade stats
        self.total_trades = 0
        self.winning_trades = 0

    def start(self):
        """Start the live dashboard"""
        self.live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=2,
            screen=True
        )
        self.live.start()

    def stop(self):
        """Stop the live dashboard"""
        if self.live:
            self.live.stop()
            self.live = None

    def log(self, message: str):
        """Add message to activity log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.activity_log.append(f"[{timestamp}] {message}")
        if self.live:
            self.live.update(self._render())

    def update(self, **kwargs):
        """Update dashboard data"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        if self.live:
            self.live.update(self._render())

    def _render(self) -> Layout:
        """Render the options-focused dashboard"""
        layout = Layout()

        # Simple layout: header, main body, footer
        layout.split_column(
            Layout(name="header", size=4),
            Layout(name="body"),
            Layout(name="footer", size=10)
        )

        # Body: left (account + greeks) | right (positions)
        layout["body"].split_row(
            Layout(name="left", ratio=2),
            Layout(name="right", ratio=3)
        )

        # Left panel: account info stacked on greeks
        layout["left"].split_column(
            Layout(name="account", ratio=1),
            Layout(name="greeks", ratio=1)
        )

        # Render sections
        layout["header"].update(self._render_header())
        layout["account"].update(self._render_account())
        layout["greeks"].update(self._render_greeks())
        layout["right"].update(self._render_positions())
        layout["footer"].update(self._render_activity())

        return layout

    def _render_header(self) -> Panel:
        """Render header with title and status"""
        now = datetime.now()
        uptime = now - self.start_time
        uptime_str = str(uptime).split('.')[0]

        header = Text()
        header.append(f" {self.title} ", style="bold white on blue")
        header.append(" | ")

        # Mode
        mode_style = "bold yellow" if self.mode == "PAPER" else "bold green"
        header.append(f"{self.mode} ", style=mode_style)
        header.append(f"({self.network}) ", style="dim")
        header.append(" | ")

        # Uptime
        header.append(f"Up: {uptime_str} ", style="dim")
        header.append(" | ")

        # Next scan countdown
        if self.next_scan:
            time_to_scan = (self.next_scan - now).total_seconds()
            if time_to_scan > 0:
                mins = int(time_to_scan // 60)
                secs = int(time_to_scan % 60)
                header.append(f"Next scan: {mins}m {secs}s", style="cyan")
            else:
                header.append("Scanning...", style="yellow")
        else:
            header.append(now.strftime("%H:%M:%S"), style="dim")

        return Panel(header, box=box.ROUNDED, style="blue")

    def _render_account(self) -> Panel:
        """Render account summary panel"""
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Label", style="dim", width=12)
        table.add_column("Value", width=15)
        table.add_column("Extra", width=15)

        # Capital
        table.add_row(
            "Capital",
            Text(f"${self.capital:,.0f}", style="bold white"),
            ""
        )

        # Daily P&L
        pnl_style = "bold green" if self.daily_pnl >= 0 else "bold red"
        pnl_pct = self.daily_pnl / self.capital * 100 if self.capital > 0 else 0
        table.add_row(
            "Daily P&L",
            Text(f"${self.daily_pnl:+,.2f}", style=pnl_style),
            Text(f"({pnl_pct:+.2f}%)", style=pnl_style)
        )

        # Expected return
        exp_dollars = self.capital * self.expected_daily_return / 100
        table.add_row(
            "Expected",
            Text(f"{self.expected_daily_return:.2f}%/day", style="cyan"),
            Text(f"(${exp_dollars:,.0f})", style="dim")
        )

        # Exposure
        exp_pct = self.total_exposure / self.capital * 100 if self.capital > 0 else 0
        exp_style = "green" if exp_pct < 50 else "yellow" if exp_pct < 80 else "red"
        table.add_row(
            "Exposure",
            Text(f"${self.total_exposure:,.0f}", style="white"),
            Text(f"({exp_pct:.0f}%)", style=exp_style)
        )

        # Deribit balances
        btc_usd = self.btc_equity * self.btc_price
        eth_usd = self.eth_equity * self.eth_price
        table.add_row(
            "BTC",
            Text(f"{self.btc_equity:.4f}", style="orange1"),
            Text(f"(${btc_usd:,.0f})", style="dim")
        )
        table.add_row(
            "ETH",
            Text(f"{self.eth_equity:.4f}", style="cyan"),
            Text(f"(${eth_usd:,.0f})", style="dim")
        )

        return Panel(
            table,
            title="[bold cyan]Account[/bold cyan]",
            box=box.ROUNDED,
            border_style="cyan"
        )

    def _render_greeks(self) -> Panel:
        """Render Greeks and IV panel"""
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Label", style="dim", width=12)
        table.add_column("Value", width=12)
        table.add_column("Extra", width=18)

        # Delta
        delta_style = "green" if abs(self.total_delta) < 0.1 else "yellow" if abs(self.total_delta) < 0.3 else "red"
        table.add_row(
            "Delta (Δ)",
            Text(f"{self.total_delta:+.3f}", style=delta_style),
            Text("< 0.1 = hedged", style="dim") if abs(self.total_delta) < 0.1 else ""
        )

        # Theta
        theta_daily = self.total_theta * 24  # Rough daily estimate
        theta_style = "green" if self.total_theta > 0 else "red"
        table.add_row(
            "Theta (Θ)",
            Text(f"${self.total_theta:+.2f}/hr", style=theta_style),
            Text(f"(${theta_daily:+.0f}/day)", style="dim")
        )

        # Gamma
        table.add_row(
            "Gamma (Γ)",
            Text(f"{self.total_gamma:.4f}", style="white"),
            ""
        )

        # Vega
        table.add_row(
            "Vega (ν)",
            Text(f"${self.total_vega:.2f}", style="white"),
            Text("per 1% IV move", style="dim")
        )

        # IV info
        table.add_row(
            "BTC IV",
            Text(f"{self.btc_iv:.1f}%", style="orange1"),
            Text(f"DVOL: {self.btc_dvol:.1f}", style="dim")
        )
        table.add_row(
            "ETH IV",
            Text(f"{self.eth_iv:.1f}%", style="cyan"),
            Text(f"DVOL: {self.eth_dvol:.1f}", style="dim")
        )

        return Panel(
            table,
            title="[bold magenta]Greeks & IV[/bold magenta]",
            box=box.ROUNDED,
            border_style="magenta"
        )

    def _render_positions(self) -> Panel:
        """Render positions table"""
        table = Table(box=box.SIMPLE, padding=(0, 1), expand=True)
        table.add_column("Position", style="cyan", width=25)
        table.add_column("Size", justify="right", width=10)
        table.add_column("Entry", justify="right", width=10)
        table.add_column("P&L", justify="right", width=12)
        table.add_column("Δ", justify="right", width=8)
        table.add_column("Θ/day", justify="right", width=10)

        if self.positions:
            for key, pos in self.positions.items():
                # Position name
                strategy = pos.get('strategy', 'unknown')
                symbol = pos.get('symbol', '?')
                direction = pos.get('direction', '')
                if 'straddle' in direction.lower():
                    pos_name = f"{symbol} Straddle"
                elif 'strangle' in direction.lower():
                    pos_name = f"{symbol} Strangle"
                else:
                    pos_name = f"{strategy[:10]} {symbol}"

                # Values
                size = pos.get('size_usd', 0)
                entry = pos.get('entry_price', 0)
                pnl = pos.get('current_pnl', 0)
                delta = pos.get('delta', 0)
                theta = pos.get('theta', 0)
                exp_daily = pos.get('expected_daily', 0)

                pnl_style = "green" if pnl >= 0 else "red"

                # Calculate expected theta in dollars
                theta_daily = theta * 24 if theta else exp_daily * size / 100

                table.add_row(
                    pos_name[:25],
                    f"${size:,.0f}",
                    f"${entry:,.0f}" if entry > 100 else f"{entry:.4f}",
                    Text(f"${pnl:+,.2f}", style=pnl_style),
                    f"{delta:+.2f}" if delta else "-",
                    f"${theta_daily:+.0f}"
                )
        else:
            table.add_row(
                Text("No open positions", style="dim"),
                "", "", "", "", ""
            )
            table.add_row(
                Text("Waiting for signals...", style="dim italic"),
                "", "", "", "", ""
            )

        # Summary row
        if self.positions:
            total_pnl = sum(p.get('current_pnl', 0) for p in self.positions.values())
            total_pnl_style = "bold green" if total_pnl >= 0 else "bold red"
            table.add_row("", "", "", "", "", "")
            table.add_row(
                Text(f"TOTAL ({len(self.positions)} pos)", style="bold"),
                f"${self.total_exposure:,.0f}",
                "",
                Text(f"${total_pnl:+,.2f}", style=total_pnl_style),
                f"{self.total_delta:+.2f}",
                f"${self.total_theta * 24:+.0f}"
            )

        return Panel(
            table,
            title=f"[bold white]Positions ({self.num_positions})[/bold white]",
            box=box.ROUNDED,
            border_style="white"
        )

    def _render_activity(self) -> Panel:
        """Render activity log"""
        lines = []
        for entry in list(self.activity_log)[-8:]:
            lines.append(Text(entry, style="dim"))

        if not lines:
            lines.append(Text("Waiting for activity...", style="dim italic"))

        return Panel(
            Group(*lines),
            title="[bold yellow]Activity Log[/bold yellow]",
            box=box.ROUNDED,
            border_style="yellow"
        )
