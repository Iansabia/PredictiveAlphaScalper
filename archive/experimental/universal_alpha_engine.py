#!/usr/bin/env python3
"""
Universal Alpha Engine - Next Generation Trading System

This engine finds inefficiencies across ANY asset class by combining:
1. Multi-timeframe momentum analysis
2. Mean reversion detection
3. Microstructure signals (spread, volume imbalance)
4. Cross-asset correlation breaks
5. Regime-adaptive strategies
6. Machine learning signal fusion

The key innovation: We don't just trade one strategy - we dynamically
select the BEST strategy for current market conditions.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum, auto
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class AlphaType(Enum):
    """Types of alpha signals we can generate"""
    MOMENTUM = auto()          # Trend following
    MEAN_REVERSION = auto()    # Fade extremes
    BREAKOUT = auto()          # Range expansion
    MICROSTRUCTURE = auto()    # Order flow / spread
    CROSS_ASSET = auto()       # Relative value
    SENTIMENT = auto()         # News / social
    STATISTICAL = auto()       # Pure quant patterns


class MarketRegime(Enum):
    """Market regime classification"""
    TRENDING_UP = auto()
    TRENDING_DOWN = auto()
    RANGING = auto()
    HIGH_VOLATILITY = auto()
    LOW_VOLATILITY = auto()
    TRANSITIONING = auto()


class SignalDirection(Enum):
    LONG = 1
    SHORT = -1
    FLAT = 0


@dataclass
class AlphaSignal:
    """A single alpha signal with metadata"""
    symbol: str
    direction: SignalDirection
    alpha_type: AlphaType
    strength: float  # -1 to 1
    confidence: float  # 0 to 1
    timeframe: str
    timestamp: datetime
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    expected_return: float = 0.0
    expected_holding_hours: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def risk_reward(self) -> float:
        if self.stop_loss and self.entry_price and self.take_profit:
            risk = abs(self.entry_price - self.stop_loss)
            reward = abs(self.take_profit - self.entry_price)
            return reward / risk if risk > 0 else 0
        return 0

    @property
    def score(self) -> float:
        """Combined score for ranking signals"""
        return self.strength * self.confidence * (1 + self.expected_return)


@dataclass
class AssetProfile:
    """Profile of an asset's characteristics"""
    symbol: str
    asset_class: str  # 'crypto', 'equity', 'forex', 'commodity'
    avg_spread_pct: float
    avg_daily_volume: float
    volatility_percentile: float  # 0-100
    correlation_to_btc: float
    correlation_to_spy: float
    mean_reversion_score: float  # How mean-reverting is this asset
    momentum_score: float  # How trendy is this asset
    optimal_timeframe: str
    can_short: bool
    trading_hours: str  # '24/7' or 'market_hours'


class FeatureEngine:
    """
    Generates features for alpha detection across any asset.
    This is the core innovation - asset-agnostic feature extraction.
    """

    def __init__(self):
        self.feature_cache = {}

    def calculate_all_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Calculate comprehensive feature set for any asset"""
        df = df.copy()

        # === PRICE-BASED FEATURES ===
        df = self._add_price_features(df)

        # === MOMENTUM FEATURES ===
        df = self._add_momentum_features(df)

        # === MEAN REVERSION FEATURES ===
        df = self._add_mean_reversion_features(df)

        # === VOLATILITY FEATURES ===
        df = self._add_volatility_features(df)

        # === VOLUME FEATURES ===
        df = self._add_volume_features(df)

        # === MICROSTRUCTURE FEATURES ===
        df = self._add_microstructure_features(df)

        # === REGIME FEATURES ===
        df = self._add_regime_features(df)

        # === PATTERN FEATURES ===
        df = self._add_pattern_features(df)

        return df

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic price transformations"""
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Multi-period returns
        for period in [5, 10, 20, 50]:
            df[f'returns_{period}'] = df['close'].pct_change(period)

        # Price relative to moving averages
        for ma_len in [10, 20, 50, 100, 200]:
            df[f'sma_{ma_len}'] = df['close'].rolling(ma_len).mean()
            df[f'price_to_sma_{ma_len}'] = df['close'] / df[f'sma_{ma_len}'] - 1

        # EMA
        for ema_len in [8, 21, 55]:
            df[f'ema_{ema_len}'] = df['close'].ewm(span=ema_len, adjust=False).mean()

        return df

    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Momentum indicators"""
        # RSI
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / loss.replace(0, np.nan)
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # MACD
        ema_fast = df['close'].ewm(span=12, adjust=False).mean()
        ema_slow = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        df['macd_hist_change'] = df['macd_hist'].diff()

        # Zero-lag MACD (using DEMA)
        def dema(series, span):
            ema1 = series.ewm(span=span, adjust=False).mean()
            ema2 = ema1.ewm(span=span, adjust=False).mean()
            return 2 * ema1 - ema2

        df['zl_macd'] = dema(df['close'], 8) - dema(df['close'], 21)
        df['zl_macd_signal'] = dema(df['zl_macd'], 9)
        df['zl_macd_hist'] = df['zl_macd'] - df['zl_macd_signal']

        # Rate of Change
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = df['close'].pct_change(period) * 100

        # ADX - Average Directional Index
        df = self._calculate_adx(df, 14)

        # Stochastic
        for period in [7, 14]:
            low_min = df['low'].rolling(period).min()
            high_max = df['high'].rolling(period).max()
            df[f'stoch_k_{period}'] = 100 * (df['close'] - low_min) / (high_max - low_min)
            df[f'stoch_d_{period}'] = df[f'stoch_k_{period}'].rolling(3).mean()

        # Williams %R
        df['williams_r'] = -100 * (df['high'].rolling(14).max() - df['close']) / \
                           (df['high'].rolling(14).max() - df['low'].rolling(14).min())

        # CCI - Commodity Channel Index
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma_tp = typical_price.rolling(20).mean()
        mad = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
        df['cci'] = (typical_price - sma_tp) / (0.015 * mad)

        return df

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate ADX with +DI and -DI"""
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = low.diff().abs() * -1

        plus_dm = plus_dm.where((plus_dm > minus_dm.abs()) & (plus_dm > 0), 0)
        minus_dm = minus_dm.abs().where((minus_dm.abs() > plus_dm) & (minus_dm < 0), 0)

        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)

        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        df['adx'] = dx.rolling(period).mean()
        df['plus_di'] = plus_di
        df['minus_di'] = minus_di
        df['di_diff'] = plus_di - minus_di

        return df

    def _add_mean_reversion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mean reversion indicators"""
        # Bollinger Bands
        for period in [10, 20]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            df[f'bb_upper_{period}'] = sma + 2 * std
            df[f'bb_lower_{period}'] = sma - 2 * std
            df[f'bb_width_{period}'] = (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}']) / sma
            df[f'bb_position_{period}'] = (df['close'] - df[f'bb_lower_{period}']) / \
                                          (df[f'bb_upper_{period}'] - df[f'bb_lower_{period}'])

        # Z-Score of price
        for period in [20, 50, 100]:
            mean = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            df[f'z_score_{period}'] = (df['close'] - mean) / std

        # Distance from VWAP (if volume available)
        if 'volume' in df.columns:
            df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
            df['vwap_distance'] = (df['close'] - df['vwap']) / df['vwap']

        # Keltner Channels
        atr = self._calculate_atr(df, 10)
        ema_20 = df['close'].ewm(span=20, adjust=False).mean()
        df['keltner_upper'] = ema_20 + 2 * atr
        df['keltner_lower'] = ema_20 - 2 * atr
        df['keltner_position'] = (df['close'] - df['keltner_lower']) / \
                                  (df['keltner_upper'] - df['keltner_lower'])

        # Mean reversion score (composite)
        df['mean_rev_score'] = (
            (50 - df['rsi_14'].fillna(50)).abs() / 50 +  # RSI extremes
            df[f'z_score_20'].abs() / 3 +  # Z-score magnitude
            (0.5 - df['bb_position_20'].fillna(0.5)).abs() * 2  # BB position
        ) / 3

        return df

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        high = df['high']
        low = df['low']
        close = df['close']

        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)

        return tr.rolling(period).mean()

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility indicators"""
        # ATR
        for period in [7, 14, 21]:
            df[f'atr_{period}'] = self._calculate_atr(df, period)
            df[f'atr_pct_{period}'] = df[f'atr_{period}'] / df['close']

        # Historical volatility
        for period in [10, 20, 50]:
            df[f'volatility_{period}'] = df['returns'].rolling(period).std() * np.sqrt(252)

        # Volatility regime
        vol_20 = df['volatility_20']
        vol_50 = df['volatility_50']
        df['vol_regime'] = np.where(vol_20 > vol_50 * 1.5, 2,  # High vol
                                    np.where(vol_20 < vol_50 * 0.7, 0, 1))  # Low vol, Normal

        # Volatility percentile
        df['vol_percentile'] = df['volatility_20'].rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100
        )

        # Garman-Klass volatility (more efficient estimator)
        log_hl = np.log(df['high'] / df['low']) ** 2
        log_co = np.log(df['close'] / df['open']) ** 2
        df['gk_volatility'] = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)

        return df

    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume-based indicators"""
        if 'volume' not in df.columns:
            return df

        # Volume moving averages
        for period in [10, 20, 50]:
            df[f'volume_sma_{period}'] = df['volume'].rolling(period).mean()
            df[f'volume_ratio_{period}'] = df['volume'] / df[f'volume_sma_{period}']

        # On-Balance Volume
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).cumsum()
        df['obv_sma'] = df['obv'].rolling(20).mean()
        df['obv_divergence'] = np.sign(df['close'].diff(5)) != np.sign(df['obv'].diff(5))

        # Volume-Price Trend
        df['vpt'] = (df['volume'] * df['close'].pct_change()).cumsum()

        # Accumulation/Distribution
        clv = ((df['close'] - df['low']) - (df['high'] - df['close'])) / (df['high'] - df['low'])
        df['ad_line'] = (clv * df['volume']).cumsum()

        # Money Flow Index
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        raw_money_flow = typical_price * df['volume']
        positive_flow = raw_money_flow.where(typical_price > typical_price.shift(), 0)
        negative_flow = raw_money_flow.where(typical_price < typical_price.shift(), 0)
        mf_ratio = positive_flow.rolling(14).sum() / negative_flow.rolling(14).sum()
        df['mfi'] = 100 - (100 / (1 + mf_ratio))

        # Volume momentum
        df['volume_momentum'] = df['volume'].pct_change(5)

        # Climax detection (extreme volume with reversal)
        df['volume_climax'] = (df['volume_ratio_20'] > 2.0) & \
                               (df['returns'].abs() > df['returns'].rolling(20).std() * 2)

        return df

    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Market microstructure features"""
        # Intrabar momentum
        df['bar_momentum'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 0.0001)

        # Upper/Lower shadows
        df['upper_shadow'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 0.0001)
        df['lower_shadow'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 0.0001)

        # Body size relative to range
        df['body_size'] = (df['close'] - df['open']).abs() / (df['high'] - df['low'] + 0.0001)

        # Consecutive bars
        df['up_streak'] = df['returns'].gt(0).astype(int)
        df['up_streak'] = df['up_streak'].groupby((df['up_streak'] != df['up_streak'].shift()).cumsum()).cumsum()
        df['down_streak'] = df['returns'].lt(0).astype(int)
        df['down_streak'] = df['down_streak'].groupby((df['down_streak'] != df['down_streak'].shift()).cumsum()).cumsum()

        # Gap analysis
        df['gap'] = df['open'] - df['close'].shift()
        df['gap_pct'] = df['gap'] / df['close'].shift()
        df['gap_filled'] = ((df['high'] >= df['close'].shift()) & (df['open'] > df['close'].shift())) | \
                           ((df['low'] <= df['close'].shift()) & (df['open'] < df['close'].shift()))

        # Price efficiency (trending vs choppy)
        for period in [10, 20]:
            net_move = (df['close'] - df['close'].shift(period)).abs()
            total_move = df['returns'].abs().rolling(period).sum() * df['close']
            df[f'efficiency_{period}'] = net_move / (total_move + 0.0001)

        return df

    def _add_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Market regime classification features"""
        # Trend strength
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()

        df['trend_strength'] = (df['close'] - sma_50) / sma_50
        df['long_term_trend'] = (sma_50 - sma_200) / sma_200

        # Regime classification
        conditions = [
            (df['adx'] > 25) & (df['close'] > sma_50),  # Trending up
            (df['adx'] > 25) & (df['close'] < sma_50),  # Trending down
            (df['adx'] <= 25) & (df['volatility_20'] > df['volatility_50']),  # High vol range
            (df['adx'] <= 25)  # Low vol range
        ]
        choices = [1, -1, 2, 0]  # Up, Down, HighVolRange, LowVolRange
        df['regime'] = np.select(conditions, choices, default=0)

        # Regime persistence
        df['regime_duration'] = df.groupby((df['regime'] != df['regime'].shift()).cumsum()).cumcount() + 1

        # Cross-sectional momentum (relative strength)
        df['momentum_rank'] = df['returns_20'].rolling(50).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1]
        )

        return df

    def _add_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Technical pattern detection"""
        # Higher highs / Lower lows
        df['higher_high'] = df['high'] > df['high'].shift()
        df['lower_low'] = df['low'] < df['low'].shift()
        df['higher_low'] = df['low'] > df['low'].shift()
        df['lower_high'] = df['high'] < df['high'].shift()

        # Swing detection
        df['swing_high'] = (df['high'] > df['high'].shift()) & (df['high'] > df['high'].shift(-1))
        df['swing_low'] = (df['low'] < df['low'].shift()) & (df['low'] < df['low'].shift(-1))

        # Support/Resistance proximity
        for lookback in [20, 50]:
            df[f'resistance_{lookback}'] = df['high'].rolling(lookback).max()
            df[f'support_{lookback}'] = df['low'].rolling(lookback).min()
            df[f'resistance_dist_{lookback}'] = (df[f'resistance_{lookback}'] - df['close']) / df['close']
            df[f'support_dist_{lookback}'] = (df['close'] - df[f'support_{lookback}']) / df['close']

        # Breakout detection
        df['breakout_up_20'] = df['close'] > df['high'].rolling(20).max().shift()
        df['breakout_down_20'] = df['close'] < df['low'].rolling(20).min().shift()

        # Range compression (squeeze)
        bb_width = df['bb_width_20']
        keltner_width = (df['keltner_upper'] - df['keltner_lower']) / df['close']
        df['squeeze'] = bb_width < keltner_width

        # Divergence detection (price vs RSI)
        price_higher = df['close'] > df['close'].shift(14)
        rsi_higher = df['rsi_14'] > df['rsi_14'].shift(14)
        df['bullish_divergence'] = (~price_higher) & rsi_higher
        df['bearish_divergence'] = price_higher & (~rsi_higher)

        return df


class AlphaGenerator:
    """
    Generates alpha signals by analyzing features and market conditions.
    Uses multiple sub-strategies and combines them intelligently.
    """

    def __init__(self, feature_engine: FeatureEngine):
        self.feature_engine = feature_engine
        self.signal_history = []

    def generate_signals(
        self,
        df: pd.DataFrame,
        symbol: str,
        asset_profile: AssetProfile,
        current_positions: Dict[str, Any] = None
    ) -> List[AlphaSignal]:
        """Generate all possible alpha signals for an asset"""
        signals = []

        # Calculate all features
        df = self.feature_engine.calculate_all_features(df, symbol)

        if len(df) < 200:
            return signals

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        # === MOMENTUM SIGNALS ===
        momentum_signal = self._check_momentum_signal(df, latest, prev, symbol, asset_profile)
        if momentum_signal:
            signals.append(momentum_signal)

        # === MEAN REVERSION SIGNALS ===
        mr_signal = self._check_mean_reversion_signal(df, latest, prev, symbol, asset_profile)
        if mr_signal:
            signals.append(mr_signal)

        # === BREAKOUT SIGNALS ===
        breakout_signal = self._check_breakout_signal(df, latest, prev, symbol, asset_profile)
        if breakout_signal:
            signals.append(breakout_signal)

        # === MICROSTRUCTURE SIGNALS ===
        micro_signal = self._check_microstructure_signal(df, latest, prev, symbol, asset_profile)
        if micro_signal:
            signals.append(micro_signal)

        # Filter and rank signals
        signals = self._filter_signals(signals, asset_profile, current_positions)
        signals = sorted(signals, key=lambda x: x.score, reverse=True)

        return signals

    def _check_momentum_signal(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, profile: AssetProfile
    ) -> Optional[AlphaSignal]:
        """Check for momentum-based entry signals"""
        # Conditions for LONG momentum
        long_conditions = [
            latest['adx'] > 25,  # Strong trend
            latest['di_diff'] > 0,  # Bullish direction
            latest['zl_macd_hist'] > 0,  # MACD bullish
            latest['zl_macd_hist'] > prev['zl_macd_hist'],  # Accelerating
            latest['rsi_14'] > 50 and latest['rsi_14'] < 70,  # Momentum but not overbought
            latest['close'] > latest['ema_21'],  # Above short-term trend
            latest['efficiency_20'] > 0.3,  # Trending, not choppy
        ]

        # Conditions for SHORT momentum
        short_conditions = [
            latest['adx'] > 25,
            latest['di_diff'] < 0,
            latest['zl_macd_hist'] < 0,
            latest['zl_macd_hist'] < prev['zl_macd_hist'],
            latest['rsi_14'] < 50 and latest['rsi_14'] > 30,
            latest['close'] < latest['ema_21'],
            latest['efficiency_20'] > 0.3,
        ]

        atr = latest['atr_14']
        entry_price = latest['close']

        if sum(long_conditions) >= 5:
            strength = sum(long_conditions) / len(long_conditions)
            confidence = min(1.0, (latest['adx'] - 20) / 30) * strength

            return AlphaSignal(
                symbol=symbol,
                direction=SignalDirection.LONG,
                alpha_type=AlphaType.MOMENTUM,
                strength=strength,
                confidence=confidence,
                timeframe='1H',
                timestamp=datetime.now(),
                entry_price=entry_price,
                stop_loss=entry_price - 3 * atr,
                take_profit=entry_price + 4 * atr,
                expected_return=0.02 * strength,
                expected_holding_hours=24,
                metadata={
                    'adx': latest['adx'],
                    'rsi': latest['rsi_14'],
                    'macd_hist': latest['zl_macd_hist'],
                    'conditions_met': sum(long_conditions)
                }
            )

        elif sum(short_conditions) >= 5 and profile.can_short:
            strength = sum(short_conditions) / len(short_conditions)
            confidence = min(1.0, (latest['adx'] - 20) / 30) * strength

            return AlphaSignal(
                symbol=symbol,
                direction=SignalDirection.SHORT,
                alpha_type=AlphaType.MOMENTUM,
                strength=strength,
                confidence=confidence,
                timeframe='1H',
                timestamp=datetime.now(),
                entry_price=entry_price,
                stop_loss=entry_price + 3 * atr,
                take_profit=entry_price - 4 * atr,
                expected_return=0.02 * strength,
                expected_holding_hours=24,
                metadata={
                    'adx': latest['adx'],
                    'rsi': latest['rsi_14'],
                    'macd_hist': latest['zl_macd_hist'],
                    'conditions_met': sum(short_conditions)
                }
            )

        return None

    def _check_mean_reversion_signal(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, profile: AssetProfile
    ) -> Optional[AlphaSignal]:
        """Check for mean reversion entry signals"""
        atr = latest['atr_14']
        entry_price = latest['close']

        # Oversold conditions for LONG
        oversold_conditions = [
            latest['rsi_14'] < 30,
            latest['z_score_20'] < -2.0,
            latest['bb_position_20'] < 0.1,
            latest['stoch_k_14'] < 20,
            latest['mfi'] < 30 if 'mfi' in latest.index else True,
            latest['lower_shadow'] > 0.5,  # Rejection wick
            latest['adx'] < 25,  # Not strongly trending
        ]

        # Overbought conditions for SHORT
        overbought_conditions = [
            latest['rsi_14'] > 70,
            latest['z_score_20'] > 2.0,
            latest['bb_position_20'] > 0.9,
            latest['stoch_k_14'] > 80,
            latest['mfi'] > 70 if 'mfi' in latest.index else True,
            latest['upper_shadow'] > 0.5,
            latest['adx'] < 25,
        ]

        # Check for reversal confirmation
        rsi_turning_up = latest['rsi_14'] > prev['rsi_14']
        rsi_turning_down = latest['rsi_14'] < prev['rsi_14']

        if sum(oversold_conditions) >= 4 and rsi_turning_up:
            strength = sum(oversold_conditions) / len(oversold_conditions)
            # Mean reversion works better when asset has high MR score
            confidence = strength * profile.mean_reversion_score

            return AlphaSignal(
                symbol=symbol,
                direction=SignalDirection.LONG,
                alpha_type=AlphaType.MEAN_REVERSION,
                strength=strength,
                confidence=confidence,
                timeframe='1H',
                timestamp=datetime.now(),
                entry_price=entry_price,
                stop_loss=entry_price - 2 * atr,
                take_profit=entry_price + 3 * atr,
                expected_return=0.015 * strength,
                expected_holding_hours=12,
                metadata={
                    'rsi': latest['rsi_14'],
                    'z_score': latest['z_score_20'],
                    'bb_position': latest['bb_position_20'],
                    'conditions_met': sum(oversold_conditions)
                }
            )

        elif sum(overbought_conditions) >= 4 and rsi_turning_down and profile.can_short:
            strength = sum(overbought_conditions) / len(overbought_conditions)
            confidence = strength * profile.mean_reversion_score

            return AlphaSignal(
                symbol=symbol,
                direction=SignalDirection.SHORT,
                alpha_type=AlphaType.MEAN_REVERSION,
                strength=strength,
                confidence=confidence,
                timeframe='1H',
                timestamp=datetime.now(),
                entry_price=entry_price,
                stop_loss=entry_price + 2 * atr,
                take_profit=entry_price - 3 * atr,
                expected_return=0.015 * strength,
                expected_holding_hours=12,
                metadata={
                    'rsi': latest['rsi_14'],
                    'z_score': latest['z_score_20'],
                    'bb_position': latest['bb_position_20'],
                    'conditions_met': sum(overbought_conditions)
                }
            )

        return None

    def _check_breakout_signal(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, profile: AssetProfile
    ) -> Optional[AlphaSignal]:
        """Check for breakout signals"""
        atr = latest['atr_14']
        entry_price = latest['close']

        # Squeeze breakout (BB inside Keltner)
        was_squeezed = prev.get('squeeze', False)
        squeeze_released = was_squeezed and not latest.get('squeeze', True)

        # Volume confirmation
        volume_surge = latest.get('volume_ratio_20', 1) > 1.5

        # Upside breakout
        upside_breakout = [
            latest['breakout_up_20'],
            squeeze_released and latest['zl_macd_hist'] > 0,
            volume_surge,
            latest['adx'] > 20,
            latest['close'] > latest['resistance_20'],
        ]

        # Downside breakout
        downside_breakout = [
            latest['breakout_down_20'],
            squeeze_released and latest['zl_macd_hist'] < 0,
            volume_surge,
            latest['adx'] > 20,
            latest['close'] < latest['support_20'],
        ]

        if sum(upside_breakout) >= 3:
            strength = sum(upside_breakout) / len(upside_breakout)
            confidence = strength * (0.5 + 0.5 * volume_surge)

            return AlphaSignal(
                symbol=symbol,
                direction=SignalDirection.LONG,
                alpha_type=AlphaType.BREAKOUT,
                strength=strength,
                confidence=confidence,
                timeframe='1H',
                timestamp=datetime.now(),
                entry_price=entry_price,
                stop_loss=latest['support_20'] - atr,
                take_profit=entry_price + 5 * atr,
                expected_return=0.03 * strength,
                expected_holding_hours=48,
                metadata={
                    'squeeze_released': squeeze_released,
                    'volume_ratio': latest.get('volume_ratio_20', 1),
                    'resistance_break': entry_price > latest['resistance_20']
                }
            )

        elif sum(downside_breakout) >= 3 and profile.can_short:
            strength = sum(downside_breakout) / len(downside_breakout)
            confidence = strength * (0.5 + 0.5 * volume_surge)

            return AlphaSignal(
                symbol=symbol,
                direction=SignalDirection.SHORT,
                alpha_type=AlphaType.BREAKOUT,
                strength=strength,
                confidence=confidence,
                timeframe='1H',
                timestamp=datetime.now(),
                entry_price=entry_price,
                stop_loss=latest['resistance_20'] + atr,
                take_profit=entry_price - 5 * atr,
                expected_return=0.03 * strength,
                expected_holding_hours=48,
                metadata={
                    'squeeze_released': squeeze_released,
                    'volume_ratio': latest.get('volume_ratio_20', 1),
                    'support_break': entry_price < latest['support_20']
                }
            )

        return None

    def _check_microstructure_signal(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, profile: AssetProfile
    ) -> Optional[AlphaSignal]:
        """Check for microstructure-based signals"""
        atr = latest['atr_14']
        entry_price = latest['close']

        # Volume climax reversal
        if latest.get('volume_climax', False):
            # Bearish climax (high volume selloff) -> potential long
            if latest['returns'] < -0.02:
                return AlphaSignal(
                    symbol=symbol,
                    direction=SignalDirection.LONG,
                    alpha_type=AlphaType.MICROSTRUCTURE,
                    strength=0.6,
                    confidence=0.5,
                    timeframe='1H',
                    timestamp=datetime.now(),
                    entry_price=entry_price,
                    stop_loss=entry_price - 2 * atr,
                    take_profit=entry_price + 2.5 * atr,
                    expected_return=0.015,
                    expected_holding_hours=6,
                    metadata={
                        'signal_type': 'volume_climax_reversal',
                        'volume_ratio': latest.get('volume_ratio_20', 1)
                    }
                )

            # Bullish climax (high volume rally) -> potential short
            elif latest['returns'] > 0.02 and profile.can_short:
                return AlphaSignal(
                    symbol=symbol,
                    direction=SignalDirection.SHORT,
                    alpha_type=AlphaType.MICROSTRUCTURE,
                    strength=0.6,
                    confidence=0.5,
                    timeframe='1H',
                    timestamp=datetime.now(),
                    entry_price=entry_price,
                    stop_loss=entry_price + 2 * atr,
                    take_profit=entry_price - 2.5 * atr,
                    expected_return=0.015,
                    expected_holding_hours=6,
                    metadata={
                        'signal_type': 'volume_climax_reversal',
                        'volume_ratio': latest.get('volume_ratio_20', 1)
                    }
                )

        # Gap fade (unfilled gaps tend to fill)
        gap_pct = latest.get('gap_pct', 0)
        if abs(gap_pct) > 0.01 and not latest.get('gap_filled', True):
            if gap_pct > 0.01:  # Gap up - fade short
                if profile.can_short:
                    return AlphaSignal(
                        symbol=symbol,
                        direction=SignalDirection.SHORT,
                        alpha_type=AlphaType.MICROSTRUCTURE,
                        strength=0.5,
                        confidence=0.4,
                        timeframe='1H',
                        timestamp=datetime.now(),
                        entry_price=entry_price,
                        stop_loss=entry_price + 1.5 * atr,
                        take_profit=entry_price - abs(latest['gap']),
                        expected_return=abs(gap_pct),
                        expected_holding_hours=4,
                        metadata={'signal_type': 'gap_fade', 'gap_pct': gap_pct}
                    )
            elif gap_pct < -0.01:  # Gap down - fade long
                return AlphaSignal(
                    symbol=symbol,
                    direction=SignalDirection.LONG,
                    alpha_type=AlphaType.MICROSTRUCTURE,
                    strength=0.5,
                    confidence=0.4,
                    timeframe='1H',
                    timestamp=datetime.now(),
                    entry_price=entry_price,
                    stop_loss=entry_price - 1.5 * atr,
                    take_profit=entry_price + abs(latest['gap']),
                    expected_return=abs(gap_pct),
                    expected_holding_hours=4,
                    metadata={'signal_type': 'gap_fade', 'gap_pct': gap_pct}
                )

        return None

    def _filter_signals(
        self,
        signals: List[AlphaSignal],
        profile: AssetProfile,
        positions: Dict[str, Any]
    ) -> List[AlphaSignal]:
        """Filter out invalid or low-quality signals"""
        filtered = []

        for signal in signals:
            # Skip low confidence signals
            if signal.confidence < 0.3:
                continue

            # Skip if we already have a position in this direction
            if positions:
                pos = positions.get(signal.symbol)
                if pos:
                    pos_side = pos.get('side', '')
                    if (signal.direction == SignalDirection.LONG and pos_side == 'long') or \
                       (signal.direction == SignalDirection.SHORT and pos_side == 'short'):
                        continue

            # Skip shorts for assets that can't be shorted
            if signal.direction == SignalDirection.SHORT and not profile.can_short:
                continue

            # Risk/reward filter
            if signal.risk_reward < 1.5:
                continue

            filtered.append(signal)

        return filtered


class UniversalAlphaEngine:
    """
    The main engine that orchestrates alpha generation across all assets.
    """

    def __init__(self):
        self.feature_engine = FeatureEngine()
        self.alpha_generator = AlphaGenerator(self.feature_engine)
        self.asset_profiles: Dict[str, AssetProfile] = {}
        self.signal_history: List[AlphaSignal] = []

    def register_asset(self, profile: AssetProfile):
        """Register an asset with its profile"""
        self.asset_profiles[profile.symbol] = profile

    def scan_for_opportunities(
        self,
        market_data: Dict[str, pd.DataFrame],
        current_positions: Dict[str, Any] = None
    ) -> List[AlphaSignal]:
        """Scan all registered assets for alpha opportunities"""
        all_signals = []

        for symbol, df in market_data.items():
            if symbol not in self.asset_profiles:
                continue

            profile = self.asset_profiles[symbol]
            signals = self.alpha_generator.generate_signals(
                df, symbol, profile, current_positions
            )
            all_signals.extend(signals)

        # Rank all signals globally
        all_signals = sorted(all_signals, key=lambda x: x.score, reverse=True)

        # Store in history
        self.signal_history.extend(all_signals)

        return all_signals

    def get_best_opportunity(
        self,
        market_data: Dict[str, pd.DataFrame],
        current_positions: Dict[str, Any] = None,
        max_signals: int = 5
    ) -> List[AlphaSignal]:
        """Get the top N best trading opportunities"""
        all_signals = self.scan_for_opportunities(market_data, current_positions)
        return all_signals[:max_signals]

    def create_default_profiles(self) -> Dict[str, AssetProfile]:
        """Create default profiles for common assets"""
        profiles = {}

        # Crypto profiles (can't short on Alpaca)
        crypto_symbols = ['BTC/USD', 'ETH/USD', 'DOGE/USD', 'SHIB/USD', 'LTC/USD', 'BCH/USD', 'AVAX/USD', 'DOT/USD']
        for symbol in crypto_symbols:
            profiles[symbol] = AssetProfile(
                symbol=symbol,
                asset_class='crypto',
                avg_spread_pct=0.001,
                avg_daily_volume=1000000,
                volatility_percentile=70,
                correlation_to_btc=0.8 if symbol != 'BTC/USD' else 1.0,
                correlation_to_spy=0.3,
                mean_reversion_score=0.6,
                momentum_score=0.7,
                optimal_timeframe='1H',
                can_short=False,  # Alpaca restriction
                trading_hours='24/7'
            )

        # Equity profiles (can short)
        equity_symbols = ['SPY', 'QQQ', 'AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMD', 'AMZN']
        for symbol in equity_symbols:
            profiles[symbol] = AssetProfile(
                symbol=symbol,
                asset_class='equity',
                avg_spread_pct=0.0005,
                avg_daily_volume=50000000,
                volatility_percentile=50,
                correlation_to_btc=0.2,
                correlation_to_spy=0.9 if symbol not in ['SPY'] else 1.0,
                mean_reversion_score=0.5,
                momentum_score=0.6,
                optimal_timeframe='15Min',
                can_short=True,
                trading_hours='market_hours'
            )

        return profiles


# Example usage and testing
if __name__ == "__main__":
    print("Universal Alpha Engine - Test Mode")
    print("=" * 60)

    # Create engine
    engine = UniversalAlphaEngine()

    # Register assets
    profiles = engine.create_default_profiles()
    for profile in profiles.values():
        engine.register_asset(profile)

    print(f"Registered {len(profiles)} assets")
    print("\nAsset Profiles:")
    for symbol, profile in profiles.items():
        print(f"  {symbol}: {profile.asset_class}, can_short={profile.can_short}")

    print("\n" + "=" * 60)
    print("Engine ready for market data scanning")
