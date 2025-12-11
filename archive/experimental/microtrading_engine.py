#!/usr/bin/env python3
"""
Microtrading Alpha Engine - High Frequency Scalping

Designed for:
- Many trades per day (10-50+)
- Small profit targets (0.1-0.5%)
- Tight stop losses (0.2-0.5%)
- High win rate (60%+)
- Capturing micro price movements

Key Principles:
1. Trade WITH momentum, not against it
2. Quick entries, quicker exits
3. Never hold losers - cut fast
4. Compound small wins
5. Trade liquid assets only
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum, auto
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class MicroSignal(Enum):
    """Micro trading signal types"""
    MOMENTUM_BURST = auto()      # Quick momentum pop
    PULLBACK_BOUNCE = auto()     # Pullback in trend
    RANGE_BOUNCE = auto()        # Bounce off range boundary
    BREAKOUT_MICRO = auto()      # Small breakout
    REVERSAL_MICRO = auto()      # Quick reversal play


class TrendState(Enum):
    """Micro trend state"""
    STRONG_UP = auto()
    WEAK_UP = auto()
    NEUTRAL = auto()
    WEAK_DOWN = auto()
    STRONG_DOWN = auto()


@dataclass
class MicroOpportunity:
    """A microtrading opportunity"""
    symbol: str
    direction: int  # 1 = long, -1 = short
    signal_type: MicroSignal
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float  # 0-1

    # Micro-specific
    expected_hold_bars: int = 3  # Very short holds
    momentum_strength: float = 0.0
    volume_confirmation: bool = False
    trend_alignment: bool = False

    timestamp: datetime = field(default_factory=datetime.now)
    reasons: List[str] = field(default_factory=list)

    @property
    def risk_pct(self) -> float:
        return abs(self.entry_price - self.stop_loss) / self.entry_price

    @property
    def reward_pct(self) -> float:
        return abs(self.take_profit - self.entry_price) / self.entry_price

    @property
    def risk_reward(self) -> float:
        return self.reward_pct / self.risk_pct if self.risk_pct > 0 else 0

    @property
    def score(self) -> float:
        """Composite score for ranking"""
        base = self.confidence
        if self.trend_alignment:
            base *= 1.2
        if self.volume_confirmation:
            base *= 1.1
        if self.risk_reward >= 1.5:
            base *= 1.1
        return min(1.0, base)


class MicrotradingEngine:
    """
    High-frequency microtrading engine.

    Optimized for:
    - Many small wins
    - Tight risk management
    - Quick decision making
    - Momentum exploitation
    """

    def __init__(self, can_short: bool = False):
        self.can_short = can_short

        # Micro parameters - VOLATILITY ADAPTIVE
        self.params = {
            # Entry thresholds - STRICTER
            'min_momentum': 0.001,        # 0.1% minimum move (higher)
            'rsi_oversold': 25,           # More extreme for higher probability
            'rsi_overbought': 75,
            'volume_surge': 1.5,          # 50% above average (stronger confirmation)

            # Risk management - ATR BASED (not fixed %)
            'atr_stop_mult': 1.5,         # 1.5x ATR for stop loss
            'atr_target_mult': 2.0,       # 2.0x ATR for target (1.33 R:R)
            'stop_loss_pct': 0.008,       # 0.8% max stop loss (fallback)
            'take_profit_pct': 0.012,     # 1.2% max take profit (fallback)
            'trailing_stop_pct': 0.004,   # 0.4% trailing

            # Filters
            'min_adx': 20,                # Stronger trend required
            'max_spread_pct': 0.001,      # Max 0.1% spread
            'min_confidence': 0.6,        # Require 60% confidence

            # Timing
            'cooldown_bars': 3,           # More time between trades
            'max_hold_bars': 15,          # Maximum hold time
        }

    def analyze(self, df: pd.DataFrame, symbol: str) -> List[MicroOpportunity]:
        """Analyze for micro trading opportunities"""
        if len(df) < 50:
            return []

        # Calculate micro indicators
        df = self._calculate_micro_indicators(df)

        opportunities = []

        # Get current state
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        trend = self._get_trend_state(df)

        # === MOMENTUM BURST ===
        # Quick momentum in direction of micro trend
        opp = self._check_momentum_burst(df, latest, prev, symbol, trend)
        if opp:
            opportunities.append(opp)

        # === PULLBACK BOUNCE ===
        # Small pullback in trending market
        opp = self._check_pullback_bounce(df, latest, prev, symbol, trend)
        if opp:
            opportunities.append(opp)

        # === RANGE BOUNCE ===
        # Bounce off micro support/resistance
        opp = self._check_range_bounce(df, latest, prev, symbol, trend)
        if opp:
            opportunities.append(opp)

        # === MICRO BREAKOUT ===
        # Small range breakout
        opp = self._check_micro_breakout(df, latest, prev, symbol, trend)
        if opp:
            opportunities.append(opp)

        # === REVERSAL MICRO ===
        # Quick reversal after exhaustion
        opp = self._check_reversal_micro(df, latest, prev, symbol, trend)
        if opp:
            opportunities.append(opp)

        # Filter by minimum confidence threshold
        min_conf = self.params['min_confidence']
        opportunities = [o for o in opportunities if o.confidence >= min_conf]
        opportunities.sort(key=lambda x: x.score, reverse=True)

        # Only return top opportunity to avoid overtrading
        return opportunities[:1] if opportunities else []

    def _calculate_micro_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate indicators optimized for micro trading"""
        df = df.copy()

        # === FAST MOVING AVERAGES ===
        df['ema_3'] = df['close'].ewm(span=3, adjust=False).mean()
        df['ema_8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['ema_21'] = df['close'].ewm(span=21, adjust=False).mean()

        # EMA slopes (momentum)
        df['ema_3_slope'] = df['ema_3'].diff() / df['ema_3'].shift(1)
        df['ema_8_slope'] = df['ema_8'].diff() / df['ema_8'].shift(1)

        # === MICRO MOMENTUM ===
        df['returns'] = df['close'].pct_change()
        df['returns_3'] = df['close'].pct_change(3)
        df['momentum'] = df['returns'].rolling(3).sum()

        # Momentum acceleration
        df['momentum_accel'] = df['momentum'].diff()

        # === FAST RSI ===
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).ewm(span=7, adjust=False).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(span=7, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi_fast'] = 100 - (100 / (1 + rs))

        # RSI momentum
        df['rsi_slope'] = df['rsi_fast'].diff(2)

        # === FAST STOCHASTIC ===
        low_5 = df['low'].rolling(5).min()
        high_5 = df['high'].rolling(5).max()
        df['stoch_k'] = 100 * (df['close'] - low_5) / (high_5 - low_5 + 0.0001)
        df['stoch_d'] = df['stoch_k'].rolling(3).mean()

        # === VOLATILITY ===
        df['atr'] = self._calculate_atr(df, 7)
        df['atr_pct'] = df['atr'] / df['close']

        # Micro volatility (last 5 bars)
        df['micro_vol'] = df['returns'].rolling(5).std()

        # === VOLUME ===
        if 'volume' in df.columns:
            df['volume_sma'] = df['volume'].rolling(10).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']

            # Volume momentum
            df['volume_momentum'] = df['volume'].diff(3) / df['volume'].shift(3)
        else:
            df['volume_ratio'] = 1.0
            df['volume_momentum'] = 0.0

        # === MICRO MACD ===
        ema_fast = df['close'].ewm(span=5, adjust=False).mean()
        ema_slow = df['close'].ewm(span=13, adjust=False).mean()
        df['micro_macd'] = ema_fast - ema_slow
        df['micro_macd_signal'] = df['micro_macd'].ewm(span=5, adjust=False).mean()
        df['micro_macd_hist'] = df['micro_macd'] - df['micro_macd_signal']

        # === BOLLINGER MICRO ===
        sma_10 = df['close'].rolling(10).mean()
        std_10 = df['close'].rolling(10).std()
        df['bb_upper'] = sma_10 + 1.5 * std_10  # Tighter bands
        df['bb_lower'] = sma_10 - 1.5 * std_10
        df['bb_mid'] = sma_10
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 0.0001)

        # === MICRO TREND ===
        df['micro_trend'] = np.sign(df['ema_3'] - df['ema_8'])
        df['trend_strength'] = abs(df['ema_3'] - df['ema_8']) / df['close']

        # === SUPPORT/RESISTANCE MICRO ===
        df['micro_high'] = df['high'].rolling(10).max()
        df['micro_low'] = df['low'].rolling(10).min()
        df['micro_range'] = df['micro_high'] - df['micro_low']
        df['position_in_range'] = (df['close'] - df['micro_low']) / (df['micro_range'] + 0.0001)

        # === CANDLE PATTERNS ===
        df['body'] = df['close'] - df['open']
        df['body_pct'] = df['body'] / df['open']
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        df['range'] = df['high'] - df['low']

        # Bullish/Bearish bars
        df['is_bullish'] = df['close'] > df['open']
        df['is_strong_bar'] = abs(df['body_pct']) > df['atr_pct'] * 0.5

        return df

    def _calculate_atr(self, df: pd.DataFrame, period: int = 7) -> pd.Series:
        """Calculate ATR"""
        high = df['high']
        low = df['low']
        close = df['close']

        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)

        return tr.rolling(period).mean()

    def _get_trend_state(self, df: pd.DataFrame) -> TrendState:
        """Determine micro trend state"""
        latest = df.iloc[-1]

        ema_3 = latest['ema_3']
        ema_8 = latest['ema_8']
        ema_21 = latest['ema_21']
        momentum = latest['momentum']

        # Strong up: all EMAs aligned, strong momentum
        if ema_3 > ema_8 > ema_21 and momentum > 0.002:
            return TrendState.STRONG_UP

        # Strong down: all EMAs aligned bearish
        if ema_3 < ema_8 < ema_21 and momentum < -0.002:
            return TrendState.STRONG_DOWN

        # Weak up: short-term bullish
        if ema_3 > ema_8 and momentum > 0:
            return TrendState.WEAK_UP

        # Weak down: short-term bearish
        if ema_3 < ema_8 and momentum < 0:
            return TrendState.WEAK_DOWN

        return TrendState.NEUTRAL

    def _check_momentum_burst(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, trend: TrendState
    ) -> Optional[MicroOpportunity]:
        """Check for momentum burst entry"""
        entry_price = latest['close']
        atr = latest['atr']

        # === LONG MOMENTUM BURST ===
        long_conditions = [
            latest['momentum'] > self.params['min_momentum'],
            latest['momentum'] > prev['momentum'],  # Accelerating
            latest['micro_macd_hist'] > 0,
            latest['micro_macd_hist'] > prev['micro_macd_hist'],
            latest['rsi_fast'] > 50 and latest['rsi_fast'] < 75,
            latest['ema_3'] > latest['ema_8'],
        ]

        volume_confirm = latest['volume_ratio'] > self.params['volume_surge']
        trend_aligned = trend in [TrendState.STRONG_UP, TrendState.WEAK_UP]

        # Require 5/6 conditions AND volume confirmation AND trend alignment
        if sum(long_conditions) >= 5 and volume_confirm and trend_aligned:
            confidence = sum(long_conditions) / len(long_conditions)
            confidence += 0.15  # Bonus for passing strict filter

            # ATR-based stops for volatility adaptation
            atr = latest.get('micro_atr', entry_price * 0.005)  # Fallback to 0.5%
            stop_loss = entry_price - (atr * self.params['atr_stop_mult'])
            take_profit = entry_price + (atr * self.params['atr_target_mult'])

            return MicroOpportunity(
                symbol=symbol,
                direction=1,
                signal_type=MicroSignal.MOMENTUM_BURST,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                confidence=min(1.0, confidence),
                momentum_strength=latest['momentum'],
                volume_confirmation=volume_confirm,
                trend_alignment=trend_aligned,
                expected_hold_bars=5,
                reasons=[f"Momentum: {latest['momentum']*100:.3f}%",
                        f"MACD Hist: {latest['micro_macd_hist']:.4f}"]
            )

        # === SHORT MOMENTUM BURST ===
        if self.can_short:
            short_conditions = [
                latest['momentum'] < -self.params['min_momentum'],
                latest['momentum'] < prev['momentum'],
                latest['micro_macd_hist'] < 0,
                latest['micro_macd_hist'] < prev['micro_macd_hist'],
                latest['rsi_fast'] < 50 and latest['rsi_fast'] > 25,
                latest['ema_3'] < latest['ema_8'],
            ]

            trend_aligned = trend in [TrendState.STRONG_DOWN, TrendState.WEAK_DOWN]

            # Require 5/6 conditions AND volume confirmation AND trend alignment
            if sum(short_conditions) >= 5 and volume_confirm and trend_aligned:
                confidence = sum(short_conditions) / len(short_conditions)
                confidence += 0.15

                # ATR-based stops
                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = entry_price + (atr * self.params['atr_stop_mult'])
                take_profit = entry_price - (atr * self.params['atr_target_mult'])

                return MicroOpportunity(
                    symbol=symbol,
                    direction=-1,
                    signal_type=MicroSignal.MOMENTUM_BURST,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence),
                    momentum_strength=latest['momentum'],
                    volume_confirmation=volume_confirm,
                    trend_alignment=trend_aligned,
                    expected_hold_bars=5,
                    reasons=[f"Momentum: {latest['momentum']*100:.3f}%"]
                )

        return None

    def _check_pullback_bounce(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, trend: TrendState
    ) -> Optional[MicroOpportunity]:
        """Check for pullback bounce in trend"""
        entry_price = latest['close']

        # === LONG PULLBACK ===
        # Only in STRONG uptrend for higher probability
        if trend == TrendState.STRONG_UP:
            pullback_conditions = [
                latest['close'] <= latest['ema_8'] * 1.001,  # At or below EMA8
                latest['rsi_fast'] < 40,  # More pullback required
                latest['rsi_fast'] > prev['rsi_fast'],  # Turning up
                latest['stoch_k'] < 25,  # More oversold on stoch
                latest['close'] > latest['ema_21'],  # Still above trend
                latest['volume_ratio'] > 1.2,  # Volume confirmation built in
            ]

            # Require 5 of 6 conditions
            if sum(pullback_conditions) >= 5:
                confidence = sum(pullback_conditions) / len(pullback_conditions)
                confidence += 0.1  # Bonus for trend alignment

                # ATR-based stops
                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = entry_price - (atr * self.params['atr_stop_mult'])
                take_profit = entry_price + (atr * self.params['atr_target_mult'] * 1.2)

                return MicroOpportunity(
                    symbol=symbol,
                    direction=1,
                    signal_type=MicroSignal.PULLBACK_BOUNCE,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence),
                    volume_confirmation=True,
                    trend_alignment=True,
                    expected_hold_bars=7,
                    reasons=["Pullback in uptrend", f"RSI: {latest['rsi_fast']:.1f}"]
                )

        # === SHORT PULLBACK ===
        # Only in STRONG downtrend for higher probability
        if self.can_short and trend == TrendState.STRONG_DOWN:
            pullback_conditions = [
                latest['close'] >= latest['ema_8'] * 0.999,
                latest['rsi_fast'] > 60,
                latest['rsi_fast'] < prev['rsi_fast'],
                latest['stoch_k'] > 75,
                latest['close'] < latest['ema_21'],
                latest['volume_ratio'] > 1.2,
            ]

            # Require 5 of 6 conditions
            if sum(pullback_conditions) >= 5:
                confidence = sum(pullback_conditions) / len(pullback_conditions)
                confidence += 0.1

                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = entry_price + (atr * self.params['atr_stop_mult'])
                take_profit = entry_price - (atr * self.params['atr_target_mult'] * 1.2)

                return MicroOpportunity(
                    symbol=symbol,
                    direction=-1,
                    signal_type=MicroSignal.PULLBACK_BOUNCE,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence),
                    trend_alignment=True,
                    expected_hold_bars=7,
                    reasons=["Pullback in downtrend"]
                )

        return None

    def _check_range_bounce(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, trend: TrendState
    ) -> Optional[MicroOpportunity]:
        """Check for bounce off micro support/resistance"""
        entry_price = latest['close']

        # === BOUNCE OFF SUPPORT ===
        # Much stricter: only near extreme support with clear reversal
        at_support = latest['position_in_range'] < 0.10  # Stricter

        if at_support and trend not in [TrendState.STRONG_DOWN, TrendState.WEAK_DOWN]:
            bounce_conditions = [
                latest['is_bullish'],
                latest['rsi_fast'] < 30,  # More oversold
                latest['rsi_fast'] > prev['rsi_fast'],  # Turning
                latest['stoch_k'] < 20,  # Stoch oversold too
                latest['lower_wick'] > abs(latest['body']) * 1.5,  # Strong rejection wick
                latest['volume_ratio'] > 1.3,  # Volume confirmation
            ]

            # Require 5 of 6 conditions
            if sum(bounce_conditions) >= 5:
                confidence = sum(bounce_conditions) / len(bounce_conditions)

                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = latest['micro_low'] - atr * 0.5
                take_profit = entry_price + (atr * self.params['atr_target_mult'])

                return MicroOpportunity(
                    symbol=symbol,
                    direction=1,
                    signal_type=MicroSignal.RANGE_BOUNCE,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence + 0.1),
                    volume_confirmation=True,
                    expected_hold_bars=5,
                    reasons=["Support bounce", f"Position: {latest['position_in_range']*100:.1f}%"]
                )

        # === BOUNCE OFF RESISTANCE ===
        at_resistance = latest['position_in_range'] > 0.90  # Stricter

        if self.can_short and at_resistance and trend not in [TrendState.STRONG_UP, TrendState.WEAK_UP]:
            bounce_conditions = [
                not latest['is_bullish'],
                latest['rsi_fast'] > 70,  # More overbought
                latest['rsi_fast'] < prev['rsi_fast'],  # Turning
                latest['stoch_k'] > 80,  # Stoch overbought too
                latest['upper_wick'] > abs(latest['body']) * 1.5,  # Strong rejection
                latest['volume_ratio'] > 1.3,
            ]

            # Require 5 of 6 conditions
            if sum(bounce_conditions) >= 5:
                confidence = sum(bounce_conditions) / len(bounce_conditions)

                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = latest['micro_high'] + atr * 0.5
                take_profit = entry_price - (atr * self.params['atr_target_mult'])

                return MicroOpportunity(
                    symbol=symbol,
                    direction=-1,
                    signal_type=MicroSignal.RANGE_BOUNCE,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence + 0.1),
                    volume_confirmation=True,
                    expected_hold_bars=5,
                    reasons=["Resistance bounce"]
                )

        return None

    def _check_micro_breakout(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, trend: TrendState
    ) -> Optional[MicroOpportunity]:
        """Check for micro breakout"""
        entry_price = latest['close']

        # Range was contracting
        range_contracting = df['micro_range'].iloc[-5:].is_monotonic_decreasing

        # === UPSIDE BREAKOUT ===
        # Only when clearly breaking above range with strong volume
        broke_high = latest['close'] > prev['micro_high']

        if broke_high and range_contracting:
            breakout_conditions = [
                latest['momentum'] > self.params['min_momentum'],  # Clear momentum
                latest['volume_ratio'] > 1.5,  # Strong volume surge
                latest['micro_macd_hist'] > 0,
                latest['micro_macd_hist'] > prev['micro_macd_hist'],  # Accelerating
                latest['is_strong_bar'],
                trend in [TrendState.STRONG_UP, TrendState.WEAK_UP, TrendState.NEUTRAL],  # Not against trend
            ]

            # Require 5 of 6 conditions
            if sum(breakout_conditions) >= 5:
                confidence = sum(breakout_conditions) / len(breakout_conditions)

                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = prev['micro_high'] - atr * 0.5
                take_profit = entry_price + (atr * self.params['atr_target_mult'] * 1.5)

                return MicroOpportunity(
                    symbol=symbol,
                    direction=1,
                    signal_type=MicroSignal.BREAKOUT_MICRO,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence + 0.15),
                    volume_confirmation=True,
                    expected_hold_bars=8,
                    reasons=["Micro breakout", f"Vol: {latest['volume_ratio']:.2f}x"]
                )

        # === DOWNSIDE BREAKOUT ===
        if self.can_short:
            broke_low = latest['close'] < prev['micro_low']

            if broke_low and range_contracting:
                breakout_conditions = [
                    latest['momentum'] < -self.params['min_momentum'],
                    latest['volume_ratio'] > 1.5,
                    latest['micro_macd_hist'] < 0,
                    latest['micro_macd_hist'] < prev['micro_macd_hist'],
                    latest['is_strong_bar'],
                    trend in [TrendState.STRONG_DOWN, TrendState.WEAK_DOWN, TrendState.NEUTRAL],
                ]

                # Require 5 of 6 conditions
                if sum(breakout_conditions) >= 5:
                    confidence = sum(breakout_conditions) / len(breakout_conditions)

                    atr = latest.get('micro_atr', entry_price * 0.005)
                    stop_loss = prev['micro_low'] + atr * 0.5
                    take_profit = entry_price - (atr * self.params['atr_target_mult'] * 1.5)

                    return MicroOpportunity(
                        symbol=symbol,
                        direction=-1,
                        signal_type=MicroSignal.BREAKOUT_MICRO,
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        confidence=min(1.0, confidence + 0.15),
                        volume_confirmation=True,
                        expected_hold_bars=8,
                        reasons=["Micro breakdown"]
                    )

        return None

    def _check_reversal_micro(
        self, df: pd.DataFrame, latest: pd.Series, prev: pd.Series,
        symbol: str, trend: TrendState
    ) -> Optional[MicroOpportunity]:
        """Check for quick reversal after exhaustion"""
        entry_price = latest['close']

        # === BULLISH REVERSAL ===
        # Only on extreme exhaustion with clear reversal confirmation
        reversal_conditions = [
            latest['rsi_fast'] < 20,  # Extremely oversold
            latest['rsi_fast'] > prev['rsi_fast'],  # Turning up
            latest['momentum'] < -0.003,  # Extended down
            latest['is_bullish'],  # Bullish close
            latest['lower_wick'] > latest['range'] * 0.5,  # Strong rejection
            latest['volume_ratio'] > 1.5,  # Volume spike
            latest['stoch_k'] < 15,  # Stoch extremely oversold
        ]

        # Require 5 of 7 conditions for reversal (risky so be strict)
        if sum(reversal_conditions) >= 5:
            confidence = sum(reversal_conditions) / len(reversal_conditions)

            atr = latest.get('micro_atr', entry_price * 0.005)
            stop_loss = latest['low'] - atr * 0.3
            take_profit = entry_price + (atr * self.params['atr_target_mult'])

            return MicroOpportunity(
                symbol=symbol,
                direction=1,
                signal_type=MicroSignal.REVERSAL_MICRO,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                confidence=min(1.0, confidence),
                volume_confirmation=True,
                expected_hold_bars=3,  # Quick trade
                reasons=["Oversold reversal", f"RSI: {latest['rsi_fast']:.1f}"]
            )

        # === BEARISH REVERSAL ===
        if self.can_short:
            reversal_conditions = [
                latest['rsi_fast'] > 80,  # Extremely overbought
                latest['rsi_fast'] < prev['rsi_fast'],  # Turning down
                latest['momentum'] > 0.003,  # Extended up
                not latest['is_bullish'],  # Bearish close
                latest['upper_wick'] > latest['range'] * 0.5,  # Strong rejection
                latest['volume_ratio'] > 1.5,  # Volume spike
                latest['stoch_k'] > 85,  # Stoch extremely overbought
            ]

            # Require 5 of 7 conditions
            if sum(reversal_conditions) >= 5:
                confidence = sum(reversal_conditions) / len(reversal_conditions)

                atr = latest.get('micro_atr', entry_price * 0.005)
                stop_loss = latest['high'] + atr * 0.3
                take_profit = entry_price - (atr * self.params['atr_target_mult'])

                return MicroOpportunity(
                    symbol=symbol,
                    direction=-1,
                    signal_type=MicroSignal.REVERSAL_MICRO,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    confidence=min(1.0, confidence),
                    volume_confirmation=True,
                    expected_hold_bars=3,
                    reasons=["Overbought reversal"]
                )

        return None


class MicrotradingBacktester:
    """Backtest the microtrading engine"""

    def __init__(
        self,
        initial_capital: float = 100000,
        position_size_pct: float = 0.05,  # Smaller for micro
        commission_pct: float = 0.0005,   # Tighter for micro
        slippage_pct: float = 0.0002
    ):
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

    def backtest(
        self,
        df: pd.DataFrame,
        symbol: str,
        can_short: bool = False
    ) -> Dict[str, Any]:
        """Run microtrading backtest"""
        engine = MicrotradingEngine(can_short=can_short)

        capital = self.initial_capital
        equity_curve = [capital]
        trades = []
        position = None
        bars_since_trade = 0

        warmup = 50

        for i in range(warmup, len(df)):
            current_data = df.iloc[:i+1].copy()
            bar = df.iloc[i]

            bars_since_trade += 1

            # Check existing position
            if position:
                # Check exit
                exit_price, exit_reason = self._check_micro_exit(position, bar, bars_since_trade)

                if exit_price:
                    # Calculate PnL
                    if position['direction'] == 1:
                        pnl = (exit_price - position['entry']) * position['size']
                    else:
                        pnl = (position['entry'] - exit_price) * position['size']

                    pnl -= position['size'] * position['entry'] * self.commission_pct * 2

                    capital += pnl

                    trades.append({
                        'entry_time': position['entry_time'],
                        'exit_time': bar.name,
                        'direction': 'LONG' if position['direction'] == 1 else 'SHORT',
                        'signal_type': position['signal_type'],
                        'entry': position['entry'],
                        'exit': exit_price,
                        'pnl': pnl,
                        'pnl_pct': pnl / (position['size'] * position['entry']),
                        'exit_reason': exit_reason,
                        'bars_held': bars_since_trade
                    })

                    position = None
                    bars_since_trade = 0

            else:
                # Look for new entry
                if bars_since_trade >= engine.params['cooldown_bars']:
                    opportunities = engine.analyze(current_data, symbol)

                    if opportunities:
                        best = opportunities[0]

                        # Apply slippage
                        if best.direction == 1:
                            entry_price = best.entry_price * (1 + self.slippage_pct)
                        else:
                            entry_price = best.entry_price * (1 - self.slippage_pct)

                        position_value = capital * self.position_size_pct
                        position_size = position_value / entry_price

                        position = {
                            'direction': best.direction,
                            'entry': entry_price,
                            'stop': best.stop_loss,
                            'target': best.take_profit,
                            'size': position_size,
                            'entry_time': bar.name,
                            'signal_type': best.signal_type.name,
                            'max_bars': best.expected_hold_bars * 2
                        }

                        bars_since_trade = 0

            equity_curve.append(capital)

        # Close any open position
        if position:
            bar = df.iloc[-1]
            if position['direction'] == 1:
                pnl = (bar['close'] - position['entry']) * position['size']
            else:
                pnl = (position['entry'] - bar['close']) * position['size']

            capital += pnl
            trades.append({
                'entry_time': position['entry_time'],
                'exit_time': bar.name,
                'direction': 'LONG' if position['direction'] == 1 else 'SHORT',
                'signal_type': position['signal_type'],
                'entry': position['entry'],
                'exit': bar['close'],
                'pnl': pnl,
                'pnl_pct': pnl / (position['size'] * position['entry']),
                'exit_reason': 'END',
                'bars_held': bars_since_trade
            })
            equity_curve.append(capital)

        return self._calculate_stats(trades, equity_curve, symbol)

    def _check_micro_exit(
        self, position: Dict, bar: pd.Series, bars_held: int
    ) -> Tuple[Optional[float], Optional[str]]:
        """Check for micro exit"""
        if position['direction'] == 1:  # LONG
            # Stop loss
            if bar['low'] <= position['stop']:
                return position['stop'], 'STOP'

            # Take profit
            if bar['high'] >= position['target']:
                return position['target'], 'TARGET'

        else:  # SHORT
            # Stop loss
            if bar['high'] >= position['stop']:
                return position['stop'], 'STOP'

            # Take profit
            if bar['low'] <= position['target']:
                return position['target'], 'TARGET'

        # Max hold time
        if bars_held >= position['max_bars']:
            return bar['close'], 'TIMEOUT'

        return None, None

    def _calculate_stats(
        self, trades: List[Dict], equity_curve: List[float], symbol: str
    ) -> Dict[str, Any]:
        """Calculate backtest statistics"""
        if not trades:
            return {
                'symbol': symbol,
                'total_trades': 0,
                'win_rate': 0,
                'total_return': 0,
                'sharpe': 0,
                'max_dd': 0
            }

        wins = [t for t in trades if t['pnl'] > 0]
        losses = [t for t in trades if t['pnl'] <= 0]

        total_win = sum(t['pnl'] for t in wins) if wins else 0
        total_loss = abs(sum(t['pnl'] for t in losses)) if losses else 0

        # Max drawdown
        peak = equity_curve[0]
        max_dd = 0
        for val in equity_curve:
            if val > peak:
                peak = val
            dd = (peak - val) / peak
            max_dd = max(max_dd, dd)

        # Sharpe
        returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe = (np.mean(returns) * 8760 - 0.05) / (np.std(returns) * np.sqrt(8760))
        else:
            sharpe = 0

        # By signal type
        by_type = {}
        for t in trades:
            st = t['signal_type']
            if st not in by_type:
                by_type[st] = {'trades': 0, 'wins': 0, 'pnl': 0}
            by_type[st]['trades'] += 1
            if t['pnl'] > 0:
                by_type[st]['wins'] += 1
            by_type[st]['pnl'] += t['pnl_pct']

        return {
            'symbol': symbol,
            'total_trades': len(trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': len(wins) / len(trades),
            'avg_win_pct': np.mean([t['pnl_pct'] for t in wins]) if wins else 0,
            'avg_loss_pct': np.mean([t['pnl_pct'] for t in losses]) if losses else 0,
            'profit_factor': total_win / total_loss if total_loss > 0 else float('inf'),
            'total_return': (equity_curve[-1] - equity_curve[0]) / equity_curve[0],
            'sharpe': sharpe,
            'max_dd': max_dd,
            'avg_bars_held': np.mean([t['bars_held'] for t in trades]),
            'by_signal_type': by_type,
            'equity_curve': equity_curve,
            'trades': trades
        }


if __name__ == "__main__":
    print("Microtrading Engine - Ready for high frequency trading")
