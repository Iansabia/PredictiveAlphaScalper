#!/usr/bin/env python3
"""
LIVE CRYPTO SWING TRADER - INSTITUTIONAL ALPHA ENGINE v2.0
==========================================================
A multi-timeframe swing trading system combining:

1. MULTI-TIMEFRAME ANALYSIS: 1H + 4H + Daily confluence
2. RSI REVERSAL DETECTION: Oversold bounces in uptrends
3. MACD CONFIRMATION: Histogram divergence and crossovers
4. VOLUME ANALYSIS: Only trade on above-average volume
5. ADAPTIVE RISK MANAGEMENT: Trailing stops + dynamic TP/SL
6. POSITION SYNCHRONIZATION: Robust sync with Alpaca

Strategy Logic:
- Find oversold conditions (RSI < 30) in established uptrends
- Confirm with MACD histogram turning positive
- Require volume spike for conviction
- Trail stops to lock in profits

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
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.ui import TerminalDashboard
from src.alpha_trader.adaptive_monitor import AdaptiveMonitor, StrategyType, TradeOutcome
from src.alpha_trader.ml_adaptive_engine import MLAdaptiveEngine, PerAssetMLManager, MarketFeatures, TradeRecord, MarketRegime
from src.alpha_trader.neural_alpha_engine import create_neural_alpha_engine, NeuralSignal
from src.alpha_trader.news_client import AlpacaNewsClient
from src.config.universe import CRYPTO, CRYPTO_SWING

import pandas as pd
import numpy as np

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, CryptoLatestQuoteRequest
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
        "optimized_params", "crypto_swing_params.json"
    )
    if os.path.exists(params_path):
        with open(params_path, 'r') as f:
            data = json.load(f)
            logger.info(f"Loaded optimized parameters from {params_path}")
            return data.get('parameters', {})
    return {}

OPTIMIZED = load_optimized_params()

# ============================================================================
# CONFIGURATION - Bayesian Optimized for Swing Trading
# ============================================================================

# Use the optimized CRYPTO_SWING universe
SYMBOLS = CRYPTO_SWING

CONFIG = {
    # Exit Parameters - OPTIMIZED via Differential Evolution (PF: 2.99, WR: 79.3%)
    'base_target': OPTIMIZED.get('take_profit', 0.06),        # 6.0% target (optimized: 5.997%)
    'base_stop': OPTIMIZED.get('stop_loss', 0.045),           # 4.5% stop (optimized: 4.49%)
    'trail_activation': 0.02,                                  # Activate trailing at 2%
    'trail_distance': OPTIMIZED.get('trailing_pct', 0.014),   # 1.4% trailing (optimized: 1.36%)
    'max_hours': 72,                                           # Max hold time: 3 days

    # Entry Filters - OPTIMIZED via Differential Evolution
    'signal_threshold': OPTIMIZED.get('signal_threshold', 0.378),  # Optimized: 0.378
    'rsi_oversold': OPTIMIZED.get('rsi_oversold', 26.6),           # Optimized: 26.56
    'rsi_overbought': OPTIMIZED.get('rsi_overbought', 70.7),       # Optimized: 70.74
    'min_volume_ratio': 1.3,
    'min_macd_hist': 0.0,
    'macd_weight': OPTIMIZED.get('macd_weight', 0.215),            # Optimized: 0.2145
    'bb_weight': OPTIMIZED.get('bb_weight', 0.256),                # Optimized: 0.2559

    # Risk Management
    'max_positions': 5,
    'position_size_usd': 500,
    'cooldown_hours': 4,
}

# Logging
logger.remove()
logger.add("logs/crypto_swing.log", rotation="10 MB", level="INFO")


class TrendDirection(Enum):
    UP = "up"
    DOWN = "down"
    SIDEWAYS = "sideways"


class SignalStrength(Enum):
    STRONG = "strong"      # Multiple timeframe confluence
    MODERATE = "moderate"  # Single timeframe signal
    WEAK = "weak"          # Filtered out


@dataclass
class MultiTimeframeData:
    """Aggregated analysis across timeframes"""
    symbol: str
    # 1H Data
    rsi_1h: float = 0.0
    macd_1h: float = 0.0
    macd_signal_1h: float = 0.0
    macd_hist_1h: float = 0.0
    trend_1h: TrendDirection = TrendDirection.SIDEWAYS
    volume_ratio_1h: float = 1.0

    # 4H Data
    rsi_4h: float = 0.0
    trend_4h: TrendDirection = TrendDirection.SIDEWAYS

    # Daily Data
    trend_daily: TrendDirection = TrendDirection.SIDEWAYS
    ema200: float = 0.0

    # Current Price
    price: float = 0.0


@dataclass
class SwingSignal:
    symbol: str
    strength: SignalStrength
    entry_reason: str
    price: float
    side: str
    target_pct: float
    stop_pct: float
    mtf_data: MultiTimeframeData


@dataclass
class Position:
    symbol: str
    entry_price: float
    quantity: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    pnl: float = 0.0
    highest_price: float = 0.0  # For trailing stop
    api_symbol: str = ""        # BTCUSD format

    def __post_init__(self):
        if not self.api_symbol:
            self.api_symbol = self.symbol.replace("/", "")
        if self.highest_price == 0.0:
            self.highest_price = self.entry_price


class LiveCryptoSwingTrader:
    """
    Institutional-Grade Swing Trading Engine

    Features:
    - Multi-timeframe analysis (1H, 4H, Daily)
    - RSI + MACD + Volume confirmation
    - Adaptive trailing stops
    - Position synchronization with Alpaca
    """

    def __init__(self, paper: bool = True):
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper = paper

        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=paper)
        self.data_client = CryptoHistoricalDataClient(self.api_key, self.secret_key)

        self.dashboard = TerminalDashboard("CRYPTO SWING v3.0", SYMBOLS, strategy_type="CRYPTO_SWING")
        self.positions: Dict[str, Position] = {}
        self.cooldowns: Dict[str, datetime] = {}
        self.is_running = True

        # Adaptive Monitor for self-tuning (rule-based)
        self.monitor = AdaptiveMonitor(
            strategy_type=StrategyType.CRYPTO_SWING,
            report_interval_minutes=30
        )

        # ML Adaptive Engine (gradient boosting for real-time learning)
        # Per-asset ML: Each crypto gets its own model for personalized adaptation
        self.ml_engine = PerAssetMLManager(
            symbols=SYMBOLS,
            strategy_name="crypto_swing",
            min_samples_to_train=30,
            retrain_interval=50
        )

        # Neural Alpha Engine (deep learning ensemble - VAR-NN, LOB Transformer, ADDM)
        # Note: Use "cpu" for stability - MPS can cause segfaults with asyncio
        self.neural_engine = create_neural_alpha_engine(
            strategy_name="crypto_swing",
            device="cpu"
        )

        # News Client for FinBERT sentiment (Alpaca News API)
        self.news_client = AlpacaNewsClient(cache_ttl_seconds=300)  # 5 min cache for crypto

        # OFI feature buffer for Neural Alpha Engine
        self.ofi_feature_buffer: Dict[str, list] = {s: [] for s in SYMBOLS}

        # Track features at entry for ML learning
        self.entry_features: Dict[str, MarketFeatures] = {}
        self.position_ml_params: Dict[str, any] = {}

        # Connect monitor to dashboard
        self.dashboard.set_monitor(self.monitor)

        # Cache for MTF data
        self.mtf_cache: Dict[str, MultiTimeframeData] = {}

    # ========================================================================
    # DATA FETCHING
    # ========================================================================

    def fetch_bars(self, symbol: str, timeframe: TimeFrame, bars: int = 250) -> pd.DataFrame:
        """Fetch historical bars for a given timeframe."""
        try:
            end = datetime.now()

            # Calculate start based on timeframe
            if timeframe == TimeFrame.Hour:
                start = end - timedelta(hours=bars)
            elif timeframe == TimeFrame.Day:
                start = end - timedelta(days=bars)
            else:
                start = end - timedelta(hours=bars * 4)  # 4H approximation

            req = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=timeframe,
                start=start,
                end=end
            )
            df = self.data_client.get_crypto_bars(req).df

            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level='symbol')

            return df.reset_index()

        except Exception as e:
            logger.error(f"Failed to fetch {symbol} {timeframe}: {e}")
            return pd.DataFrame()

    # ========================================================================
    # TECHNICAL INDICATORS
    # ========================================================================

    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
        """Calculate MACD, Signal, and Histogram."""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_hist = macd - macd_signal
        return macd, macd_signal, macd_hist

    def calculate_ema(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate EMA."""
        return prices.ewm(span=period, adjust=False).mean()

    def calculate_volume_ratio(self, volumes: pd.Series, period: int = 20) -> float:
        """Calculate current volume vs average."""
        if len(volumes) < period + 1:
            return 1.0
        avg_vol = volumes.iloc[-(period+1):-1].mean()
        current_vol = volumes.iloc[-1]
        return current_vol / avg_vol if avg_vol > 0 else 1.0

    def determine_trend(self, prices: pd.Series, ema_short: int = 20, ema_long: int = 50) -> TrendDirection:
        """Determine trend direction using EMAs."""
        if len(prices) < ema_long:
            return TrendDirection.SIDEWAYS

        ema_s = self.calculate_ema(prices, ema_short).iloc[-1]
        ema_l = self.calculate_ema(prices, ema_long).iloc[-1]
        current = prices.iloc[-1]

        if current > ema_s > ema_l:
            return TrendDirection.UP
        elif current < ema_s < ema_l:
            return TrendDirection.DOWN
        else:
            return TrendDirection.SIDEWAYS

    # ========================================================================
    # MULTI-TIMEFRAME ANALYSIS
    # ========================================================================

    def analyze_symbol(self, symbol: str) -> Optional[MultiTimeframeData]:
        """
        Perform comprehensive multi-timeframe analysis.
        Returns aggregated data from 1H, 4H, and Daily timeframes.
        """
        mtf = MultiTimeframeData(symbol=symbol)

        # 1H Analysis (Primary signal timeframe)
        df_1h = self.fetch_bars(symbol, TimeFrame.Hour, bars=200)
        if df_1h.empty or len(df_1h) < 50:
            return None

        close_1h = df_1h['close']
        volume_1h = df_1h['volume']

        mtf.price = close_1h.iloc[-1]
        mtf.rsi_1h = self.calculate_rsi(close_1h).iloc[-1]

        macd, signal, hist = self.calculate_macd(close_1h)
        mtf.macd_1h = macd.iloc[-1]
        mtf.macd_signal_1h = signal.iloc[-1]
        mtf.macd_hist_1h = hist.iloc[-1]

        mtf.trend_1h = self.determine_trend(close_1h)
        mtf.volume_ratio_1h = self.calculate_volume_ratio(volume_1h)

        # Daily Analysis (Trend confirmation)
        df_daily = self.fetch_bars(symbol, TimeFrame.Day, bars=250)
        if not df_daily.empty and len(df_daily) >= 200:
            close_daily = df_daily['close']
            mtf.trend_daily = self.determine_trend(close_daily)
            mtf.ema200 = self.calculate_ema(close_daily, 200).iloc[-1]

            # 4H approximation from daily
            mtf.trend_4h = mtf.trend_daily  # Simplified

            # More accurate RSI from 4H if we had it
            df_4h = self.fetch_bars(symbol, TimeFrame.Hour, bars=200)
            if not df_4h.empty and len(df_4h) >= 56:
                # Resample 1H to 4H
                df_4h_resampled = df_4h.set_index('timestamp').resample('4H').agg({
                    'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
                }).dropna()
                if len(df_4h_resampled) >= 14:
                    mtf.rsi_4h = self.calculate_rsi(df_4h_resampled['close']).iloc[-1]

        self.mtf_cache[symbol] = mtf
        return mtf

    # ========================================================================
    # SIGNAL GENERATION
    # ========================================================================

    def generate_signal(self, mtf: MultiTimeframeData) -> Optional[SwingSignal]:
        """
        Generate trading signal from multi-timeframe data.

        Entry Conditions (Long):
        1. RSI_1H < 30 (Oversold)
        2. Price > EMA200 (Uptrend)
        3. MACD Histogram turning positive or positive
        4. Volume > 1.3x average
        5. Trend_Daily is UP or SIDEWAYS (not DOWN)
        """
        symbol = mtf.symbol
        reasons = []
        strength = SignalStrength.WEAK

        # Update Dashboard
        trend_str = "UP" if mtf.trend_daily == TrendDirection.UP else ("DOWN" if mtf.trend_daily == TrendDirection.DOWN else "SIDE")
        status = self._get_status(mtf)
        self.dashboard.update(symbol, mtf.price, mtf.rsi_1h, f"RSI|{trend_str}", status)

        # ========================
        # LONG ENTRY CONDITIONS
        # ========================

        # Condition 1: RSI Oversold
        if mtf.rsi_1h >= CONFIG['rsi_oversold']:
            return None  # Not oversold
        reasons.append(f"RSI={mtf.rsi_1h:.0f}")

        # Condition 2: Uptrend (Price > EMA200)
        if mtf.ema200 > 0 and mtf.price <= mtf.ema200:
            return None  # Not in uptrend
        reasons.append("Uptrend")

        # Condition 3: Daily trend not bearish
        if mtf.trend_daily == TrendDirection.DOWN:
            return None  # Daily downtrend - skip
        reasons.append(f"Daily:{trend_str}")

        # Condition 4: MACD histogram positive or turning
        # Allow entry if histogram is turning (prev negative, now less negative or positive)
        if mtf.macd_hist_1h < CONFIG['min_macd_hist'] * 2:  # Allow slightly negative if turning
            # Check if MACD is at least turning (not deeply negative)
            if mtf.macd_hist_1h < -abs(mtf.macd_1h * 0.1):
                return None  # MACD too bearish
        reasons.append(f"MACD+")

        # Condition 5: Volume confirmation
        if mtf.volume_ratio_1h < CONFIG['min_volume_ratio']:
            return None  # Volume too low
        reasons.append(f"Vol={mtf.volume_ratio_1h:.1f}x")

        # ======== UNIFIED ML DECISION ========
        # ML FEATURE CALCULATION - Build feature vector for ML models
        features = self.ml_engine.calculate_features(
            symbol=symbol,
            current_price=mtf.price,
            ofi=0.0,  # Swing trading doesn't use real-time OFI
            z_score=0.0,  # Not applicable for swing
            bid=mtf.price * 0.999,  # Approximate bid
            ask=mtf.price * 1.001,  # Approximate ask
            volume=float(mtf.volume_ratio_1h * 1000000)  # Volume estimate
        )

        # UNIFIED ML DECISION - swing mode (only ML quality filter, not HFT filters)
        should_trade, filter_reason, ml_params = self.ml_engine.should_trade(
            features=features,
            mid_price=mtf.price,
            apply_hft_filters=False  # Swing mode - only ML quality filter
        )

        # Store entry features for later trade recording
        self.entry_features[symbol] = features
        self.position_ml_params[symbol] = ml_params

        # Update dashboard with ML adaptation in real-time
        # Pass filter_reason so stats track the UNIFIED decision
        self.dashboard.update_ml_adaptation(
            symbol,
            adapted_params=ml_params,
            base_tp=CONFIG['base_target'],
            base_sl=CONFIG['base_stop'],
            final_decision=filter_reason  # 'passed', 'ml_skip', etc.
        )

        # CHECK UNIFIED ML DECISION
        if not should_trade:
            logger.info(f"{symbol}: ML FILTER - {filter_reason}")
            return None

        # Determine signal strength
        if mtf.rsi_4h < 35 and mtf.trend_daily == TrendDirection.UP:
            strength = SignalStrength.STRONG
        else:
            strength = SignalStrength.MODERATE

        # ======== NEURAL ALPHA ENGINE INTEGRATION ========
        # Build OFI features from multi-timeframe data
        ofi_features = np.array([[
            mtf.rsi_1h / 100.0,  # Normalized RSI
            mtf.macd_hist_1h,
            mtf.volume_ratio_1h,
            1.0 if mtf.trend_daily == TrendDirection.UP else (-1.0 if mtf.trend_daily == TrendDirection.DOWN else 0.0),
            mtf.rsi_4h / 100.0 if mtf.rsi_4h else 0.5
        ]])

        # Add to buffer
        if symbol not in self.ofi_feature_buffer:
            self.ofi_feature_buffer[symbol] = []
        self.ofi_feature_buffer[symbol].append(ofi_features.flatten())
        if len(self.ofi_feature_buffer[symbol]) > 50:
            self.ofi_feature_buffer[symbol] = self.ofi_feature_buffer[symbol][-50:]

        # Get neural prediction if we have enough data
        neural_signal = None
        if len(self.ofi_feature_buffer[symbol]) >= 10:
            ofi_history = np.array(self.ofi_feature_buffer[symbol])

            # Fetch crypto news headlines for FinBERT sentiment
            headlines = self.news_client.get_headlines([symbol], limit=5, hours_back=12)

            neural_signal = self.neural_engine.predict(
                symbol=symbol,
                ofi_features=ofi_history,
                sentiment_headlines=headlines,
                current_price=mtf.price
            )

            # Update dashboard with neural signal for visualization
            if neural_signal:
                self.dashboard.update_neural_signal(
                    symbol,
                    neural_signal=neural_signal,
                    lob_imbalance=0.0,  # Swing uses OFI, not raw LOB
                    drift_detected=neural_signal.drift_severity.value in ['moderate', 'severe'] if hasattr(neural_signal.drift_severity, 'value') else False,
                    drift_severity=0.7 if hasattr(neural_signal.drift_severity, 'value') and neural_signal.drift_severity.value == 'severe' else 0.3
                )

            # Neural Alpha can veto trade if drift detected or low confidence
            if neural_signal.recommended_action == 'skip':
                logger.debug(f"{symbol}: Neural Alpha SKIP (conf={neural_signal.confidence:.2f}, drift={neural_signal.drift_severity.value})")
                return None

            # Log strong neural signals
            if neural_signal.confidence > 0.6:
                logger.info(f"{symbol}: Neural Alpha confirms (conf={neural_signal.confidence:.2f}, agree={neural_signal.model_agreement:.2%})")
                reasons.append(f"NeuralConf={neural_signal.confidence:.0%}")

        # Calculate dynamic TP/SL based on conditions
        target_pct = CONFIG['base_target']
        stop_pct = CONFIG['base_stop']

        # Adjust for signal strength
        if strength == SignalStrength.STRONG:
            target_pct *= 1.2  # Bigger target for strong signals
        elif mtf.trend_daily == TrendDirection.SIDEWAYS:
            target_pct *= 0.8  # Smaller target in sideways markets

        # Use Neural Alpha risk params if high confidence
        if neural_signal and neural_signal.confidence > 0.7:
            target_pct = min(target_pct, neural_signal.take_profit)
            stop_pct = min(stop_pct, neural_signal.stop_loss)

        return SwingSignal(
            symbol=symbol,
            strength=strength,
            entry_reason=" | ".join(reasons),
            price=mtf.price,
            side='long',
            target_pct=target_pct,
            stop_pct=stop_pct,
            mtf_data=mtf
        )

    def _get_status(self, mtf: MultiTimeframeData) -> str:
        """Generate status string for dashboard."""
        if mtf.rsi_1h < 30:
            return "OVERSOLD"
        elif mtf.rsi_1h > 70:
            return "OVERBOUGHT"
        elif 30 <= mtf.rsi_1h < 40:
            return "NEAR OVERSOLD"
        else:
            return "NEUTRAL"

    # ========================================================================
    # POSITION MANAGEMENT
    # ========================================================================

    def enter_position(self, signal: SwingSignal) -> bool:
        """Execute entry order with smart limit orders for better fills.

        Uses limit orders at mid-price to save on spread costs. For crypto swing
        trading with 6%+ targets, waiting for a limit fill is acceptable and
        saves ~0.1-0.2% per trade on spread costs.
        """
        qty = CONFIG['position_size_usd'] / signal.price
        qty = round(qty, 6)

        # Use raw symbol for API (BTCUSD not BTC/USD)
        api_symbol = signal.symbol.replace("/", "")

        # Track order submission for fill time
        self.monitor.record_order_submitted(signal.symbol)

        try:
            # SMART LIMIT ORDER: Fetch current bid/ask and place at mid-price
            # This saves ~0.1-0.2% on spread costs per trade
            try:
                quote_req = CryptoLatestQuoteRequest(symbol_or_symbols=signal.symbol)
                quote = self.data_client.get_crypto_latest_quote(quote_req)
                q = quote[signal.symbol]
                mid_price = (q.bid_price + q.ask_price) / 2
                limit_price = round(mid_price, 2)  # Round to cents
                logger.info(f"{signal.symbol} Quote: bid={q.bid_price:.2f}, ask={q.ask_price:.2f}, mid={mid_price:.2f}")
            except Exception as e:
                # Fallback to signal price if quote fetch fails
                logger.warning(f"Quote fetch failed for {signal.symbol}, using signal price: {e}")
                limit_price = signal.price

            # Use limit order at mid-price (GTC for swing trades)
            req = LimitOrderRequest(
                symbol=api_symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=limit_price
            )
            order = self.trading_client.submit_order(req)

            self.dashboard.log(f"LIMIT ORDER @ {limit_price:.2f} (spread savings)")

            # Get actual fill price from order, fallback to limit price
            actual_entry_price = limit_price
            if order and hasattr(order, 'filled_avg_price') and order.filled_avg_price:
                actual_entry_price = float(order.filled_avg_price)
            elif order and hasattr(order, 'id'):
                # Poll for fill price (limit orders may not fill immediately)
                import time
                for _ in range(5):
                    time.sleep(0.5)
                    try:
                        updated_order = self.trading_client.get_order_by_id(order.id)
                        if updated_order and hasattr(updated_order, 'filled_avg_price') and updated_order.filled_avg_price:
                            actual_entry_price = float(updated_order.filled_avg_price)
                            break
                    except:
                        pass

            # Record position opened
            self.monitor.record_position_opened(signal.symbol)

            self.positions[signal.symbol] = Position(
                symbol=signal.symbol,
                entry_price=actual_entry_price,
                quantity=qty,
                side='long',
                entry_time=datetime.now(),
                current_price=actual_entry_price,
                highest_price=actual_entry_price,
                api_symbol=api_symbol
            )

            # Set cooldown
            self.cooldowns[signal.symbol] = datetime.now() + timedelta(hours=CONFIG['cooldown_hours'])

            self.dashboard.update_position(signal.symbol, qty, actual_entry_price, actual_entry_price, 'LONG')
            self.dashboard.log(f"OPEN {signal.symbol} @ ${actual_entry_price:.2f} | {signal.entry_reason}")

            logger.info(f"Entered {signal.symbol} @ ${actual_entry_price:.2f} | {signal.entry_reason}")
            return True

        except Exception as e:
            self.dashboard.log(f"Entry Failed {signal.symbol}: {e}")
            logger.error(f"Entry failed for {signal.symbol}: {e}")
            return False

    def manage_position(self, symbol: str, current_price: float):
        """
        ML-Adaptive position management with:
        - ML-predicted TP/SL based on signal quality and market regime
        - Fallback to config-based levels
        - Trailing stop after activation
        - Time-based exit
        """
        pos = self.positions[symbol]
        pos.current_price = current_price

        # Update highest price for trailing
        if current_price > pos.highest_price:
            pos.highest_price = current_price

        # Calculate P&L
        pnl_pct = (current_price - pos.entry_price) / pos.entry_price
        pos.pnl = (current_price - pos.entry_price) * pos.quantity

        self.dashboard.update_position(symbol, pos.quantity, pos.entry_price, current_price, 'LONG')

        # Get ML-adapted parameters if available
        ml_params = self.position_ml_params.get(symbol)
        if ml_params:
            target_pct = ml_params.take_profit
            stop_pct = ml_params.stop_loss
            trail_activation = ml_params.trailing_activation if hasattr(ml_params, 'trailing_activation') else CONFIG['trail_activation']
            trail_distance = ml_params.trailing_pct if hasattr(ml_params, 'trailing_pct') else CONFIG['trail_distance']
        else:
            target_pct = CONFIG['base_target']
            stop_pct = CONFIG['base_stop']
            trail_activation = CONFIG['trail_activation']
            trail_distance = CONFIG['trail_distance']

        exit_reason = None

        # 1. TAKE PROFIT
        if pnl_pct >= target_pct:
            exit_reason = f"TP +{pnl_pct:.2%}"

        # 2. STOP LOSS
        elif pnl_pct <= -stop_pct:
            exit_reason = f"SL {pnl_pct:.2%}"

        # 3. TRAILING STOP (after activation threshold)
        elif pnl_pct >= trail_activation:
            drawdown = (pos.highest_price - current_price) / pos.highest_price
            if drawdown >= trail_distance:
                exit_reason = f"TRAIL +{pnl_pct:.2%}"

        # 4. TIME-BASED EXIT
        elif (datetime.now() - pos.entry_time).total_seconds() >= CONFIG['max_hours'] * 3600:
            exit_reason = f"TIMEOUT {pnl_pct:.2%}"

        if exit_reason:
            self.close_position(symbol, exit_reason)

    def close_position(self, symbol: str, reason: str):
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

        api_symbol = pos.api_symbol or symbol.replace("/", "")

        # Log estimated P&L BEFORE close
        est_pnl = pos.pnl
        logger.info(f"CLOSING {symbol}: Est P&L ${est_pnl:.2f} | Reason: {reason}")

        # CLOSE FIRST to get actual fill price
        actual_exit_price = pos.current_price  # fallback
        try:
            close_order = self.trading_client.close_position(api_symbol)
            # Extract actual fill price from order
            if close_order and hasattr(close_order, 'filled_avg_price') and close_order.filled_avg_price:
                actual_exit_price = float(close_order.filled_avg_price)
                logger.info(f"ACTUAL FILL: {symbol} @ ${actual_exit_price:.4f} (Est: ${pos.current_price:.4f})")
            elif close_order and hasattr(close_order, 'id'):
                # Poll for fill price (market orders should fill quickly)
                import time
                for _ in range(5):
                    time.sleep(0.2)
                    try:
                        updated_order = self.trading_client.get_order_by_id(close_order.id)
                        if updated_order and hasattr(updated_order, 'filled_avg_price') and updated_order.filled_avg_price:
                            actual_exit_price = float(updated_order.filled_avg_price)
                            logger.info(f"ACTUAL FILL: {symbol} @ ${actual_exit_price:.4f} (Est: ${pos.current_price:.4f})")
                            break
                    except:
                        pass
        except Exception as e:
            logger.error(f"Close failed {symbol}: {e}")

        # Recalculate P&L with ACTUAL fill price (crypto is always long)
        pnl = (actual_exit_price - pos.entry_price) * pos.qty
        pnl_pct = (actual_exit_price - pos.entry_price) / pos.entry_price if pos.entry_price > 0 else 0

        # Update position with actual values
        pos.current_price = actual_exit_price
        pos.pnl = pnl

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
            take_profit_used=ml_params.take_profit if ml_params else CONFIG['base_target'],
            stop_loss_used=ml_params.stop_loss if ml_params else CONFIG['base_stop'],
            z_score_at_entry=entry_features.ofi_zscore if entry_features else 0.0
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

        # Cleanup local state regardless
        if symbol in self.positions:
            del self.positions[symbol]
        self.dashboard.update_position(symbol, 0, 0, 0, "")
        self.dashboard.log(f"{reason} {symbol} | P&L: ${pnl:.2f}")

        # Record trade for dashboard P&L and performance metrics
        self.dashboard.record_trade(symbol, pnl, exit_type)

    # ========================================================================
    # POSITION SYNCHRONIZATION
    # ========================================================================

    def sync_positions(self):
        """Sync local position state and account data with Alpaca."""
        try:
            # Sync account data for dashboard P&L display
            account = self.trading_client.get_account()
            if account:
                equity = float(account.equity)
                last_equity = float(account.last_equity)
                daily_pnl = equity - last_equity
                daily_pnl_pct = (daily_pnl / last_equity * 100) if last_equity > 0 else 0.0
                self.dashboard.sync_account(
                    equity=equity,
                    daily_pnl=daily_pnl,
                    daily_pnl_pct=daily_pnl_pct
                )

            alpaca_positions = self.trading_client.get_all_positions()

            current_symbols = []
            for p in alpaca_positions:
                raw_symbol = p.symbol  # e.g. BTCUSD

                # Only process crypto positions
                if not any(crypto.replace("/", "") == raw_symbol for crypto in CRYPTO):
                    continue

                # Normalize symbol
                sym = raw_symbol
                if "USD" in sym and "/" not in sym:
                    sym = sym.replace("USD", "/USD")

                current_symbols.append(sym)

                qty = float(p.qty)
                entry = float(p.avg_entry_price)
                current = float(p.current_price)
                pnl = float(p.unrealized_pl)

                if sym not in self.positions:
                    # Discovered position (restart recovery)
                    self.positions[sym] = Position(
                        symbol=sym,
                        entry_price=entry,
                        quantity=abs(qty),
                        side='long' if qty > 0 else 'short',
                        entry_time=datetime.now(),
                        current_price=current,
                        pnl=pnl,
                        highest_price=max(entry, current),
                        api_symbol=raw_symbol
                    )
                    self.dashboard.log(f"SYNCED {sym}")
                else:
                    # Update existing
                    pos = self.positions[sym]
                    pos.current_price = current
                    pos.pnl = pnl
                    if current > pos.highest_price:
                        pos.highest_price = current

                self.dashboard.update_position(
                    sym, abs(qty), entry, current,
                    'LONG' if qty > 0 else 'SHORT'
                )

            # Cleanup closed positions
            for s in list(self.positions.keys()):
                if s not in current_symbols:
                    del self.positions[s]
                    self.dashboard.update_position(s, 0, 0, 0, "")

        except Exception as e:
            logger.debug(f"Sync error: {e}")

    # ========================================================================
    # MAIN LOOP
    # ========================================================================

    def run(self):
        """Main trading loop."""
        self.dashboard.log("Crypto Swing v3.0 Starting...")

        # Initial position sync
        self.sync_positions()

        scan_interval = 30  # Seconds between scans
        sync_counter = 0

        # Start Rich Live display (no scrolling)
        self.dashboard.start()

        try:
            while self.is_running:
                try:
                    for symbol in SYMBOLS:
                        # Analyze symbol
                        mtf = self.analyze_symbol(symbol)
                        if not mtf:
                            continue

                        # Update virtual trades for ML learning from skipped signals
                        # This allows ML to learn "what would have happened" if we traded
                        self.ml_engine.update_virtual_trades(symbol, mtf.price)

                        # Manage existing positions
                        if symbol in self.positions:
                            self.manage_position(symbol, mtf.price)
                            continue

                        # Check for new entry
                        signal = self.generate_signal(mtf)

                        if signal and signal.strength != SignalStrength.WEAK:
                            # Check position limit
                            if len(self.positions) >= CONFIG['max_positions']:
                                continue

                            # Check cooldown
                            if symbol in self.cooldowns:
                                if datetime.now() < self.cooldowns[symbol]:
                                    continue

                            # Enter position
                            self.enter_position(signal)

                    # Periodic position sync
                    sync_counter += 1
                    if sync_counter >= 6:  # Every ~3 minutes
                        self.sync_positions()
                        sync_counter = 0

                    self.dashboard.display()
                    time.sleep(scan_interval)

                except KeyboardInterrupt:
                    self.is_running = False
                    break
                except Exception as e:
                    logger.error(f"Loop error: {e}")
                    time.sleep(10)
        finally:
            self.dashboard.stop()


def main():
    trader = LiveCryptoSwingTrader(paper=True)
    try:
        trader.run()
    except KeyboardInterrupt:
        trader.is_running = False
        trader.monitor.force_save()
        logger.info("Graceful shutdown - adaptive params saved")


if __name__ == "__main__":
    main()
