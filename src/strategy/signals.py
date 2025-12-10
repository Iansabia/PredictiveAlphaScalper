from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List
import pandas as pd
import numpy as np


class SignalType(Enum):
    NONE = 0
    LONG = 1
    SHORT = -1
    EXIT_LONG = 2
    EXIT_SHORT = -2
    UPDATE_STOP = 3
    # For pairs trading
    LONG_PAIR = 4
    SHORT_PAIR = 5
    EXIT_PAIR = 6


@dataclass
class Signal:
    type: SignalType
    price: float
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str = ""
    confidence: float = 1.0  # Signal confidence (0-1)
    
    # Optional: For single asset trades, though often handled by the executor context
    symbol: str | None = None
    
    # Optional: For pairs trading or other multi-asset strategies
    symbols: tuple[str, str] | None = None
    meta: dict | None = None  # For hedge_ratio, spread_z_score, etc.


@dataclass
class MomentumState:
    """Track momentum persistence for signal quality filtering."""
    histogram_history: List[float] = field(default_factory=list)
    slope_history: List[float] = field(default_factory=list)
    max_history: int = 10

    def update(self, histogram: float, slope: float):
        """Update momentum state with new values."""
        self.histogram_history.append(histogram)
        self.slope_history.append(slope)
        if len(self.histogram_history) > self.max_history:
            self.histogram_history.pop(0)
            self.slope_history.pop(0)

    def get_histogram_momentum(self) -> float:
        """Get average histogram over recent bars (momentum persistence)."""
        if not self.histogram_history:
            return 0.0
        return np.mean(self.histogram_history)

    def get_slope_consistency(self) -> float:
        """Get ratio of consistent slope direction (0-1)."""
        if len(self.slope_history) < 2:
            return 0.5
        positive = sum(1 for s in self.slope_history if s > 0)
        return positive / len(self.slope_history)

    def is_momentum_persistent(self, direction: str, min_bars: int = 3) -> bool:
        """Check if momentum has been consistent in direction for min_bars."""
        if len(self.histogram_history) < min_bars:
            return True  # Not enough data, allow trade

        recent = self.histogram_history[-min_bars:]
        if direction == 'long':
            return all(h > 0 for h in recent) or (recent[-1] > recent[0])
        else:  # short
            return all(h < 0 for h in recent) or (recent[-1] < recent[0])
    
    def has_histogram_peaked(self, direction: str, lookback: int = 3) -> bool:
        """
        Check if histogram has peaked (was rising, now decreasing or stable).
        This indicates MACD convergence or peak momentum.
        
        For longs: Histogram was rising, now decreasing (but still positive) = convergence
        For shorts: Histogram was falling, now increasing (but still negative) = convergence
        """
        if len(self.histogram_history) < lookback + 1:
            return False  # Not enough data
        
        recent = self.histogram_history[-(lookback + 1):]
        
        if direction == 'long':
            # Check if histogram was rising then started decreasing
            # Peak detection: find max, then check if current is decreasing from peak
            if len(recent) < 3:
                return False
            
            # Find peak in recent history
            peak_idx = np.argmax([abs(h) for h in recent[:-1]])  # Exclude current bar
            peak_val = recent[peak_idx]
            current_val = recent[-1]
            
            # For longs: peak should be positive, and current should be decreasing from peak
            # OR histogram is converging (decreasing but still positive)
            if peak_val > 0 and current_val > 0:
                # Check if we're past the peak (current < peak)
                if current_val < peak_val:
                    return True
                # Check if histogram is converging (decreasing trend)
                if len(recent) >= 3:
                    trend = recent[-1] - recent[-2]
                    prev_trend = recent[-2] - recent[-3]
                    # Was rising, now decreasing = convergence
                    if prev_trend > 0 and trend <= 0:
                        return True
        else:  # short
            # Similar logic but inverted for shorts
            if len(recent) < 3:
                return False
            
            peak_idx = np.argmin([abs(h) for h in recent[:-1]])
            peak_val = recent[peak_idx]
            current_val = recent[-1]
            
            if peak_val < 0 and current_val < 0:
                # For shorts: peak should be negative, current should be increasing from peak
                if current_val > peak_val:
                    return True
                # Check convergence (increasing trend from negative)
                if len(recent) >= 3:
                    trend = recent[-1] - recent[-2]
                    prev_trend = recent[-2] - recent[-3]
                    # Was falling, now increasing = convergence
                    if prev_trend < 0 and trend >= 0:
                        return True
        
        return False

class SignalGenerator:
    """
    Generates trading signals with regime, RSI, and volume filters.

    Key Features:
    - Market Regime Filter: Only scalp in SIDEWAYS/appropriate regimes
    - RSI Momentum Confirmation: Must show momentum in trade direction
    - Volume Confirmation: Higher volume = stronger signal
    - Asymmetric Long/Short: Different params for each direction
    - Dynamic ADX: Adjusts threshold based on volatility regime
    - Momentum Persistence: Validates trend quality before entry
    - Profit-Based Time Exits: Scale hold time with unrealized profit
    """

    def __init__(self, config: dict):
        # Core MACD settings
        self.proximity_threshold = config['strategy']['proximity_threshold']
        self.stoch_oversold = config['strategy']['stoch_oversold']
        self.stoch_overbought = config['strategy']['stoch_overbought']

        # Volatility filter
        self.min_atr_pct = config['strategy'].get('min_atr_pct', 0.0010)
        self.max_atr_pct = config['strategy'].get('max_atr_pct', 0.0025)

        # ADX threshold (base value - can be dynamically adjusted)
        self.adx_threshold = config['strategy'].get('adx_threshold', 20)
        self.dynamic_adx = config['strategy'].get('dynamic_adx', True)
        self.adx_low_vol_boost = config['strategy'].get('adx_low_vol_boost', 5)  # Add to threshold in low vol

        # Profit thresholds
        self.min_profit_pct = config['strategy'].get('min_profit_pct', 0.003)
        self.reversal_exit_profit_pct = config['strategy'].get('reversal_exit_profit_pct', 0.002)

        # RSI confirmation settings
        self.rsi_oversold = config['strategy'].get('rsi_oversold', 35)
        self.rsi_overbought = config['strategy'].get('rsi_overbought', 65)
        self.require_rsi_confirmation = config['strategy'].get('require_rsi_confirmation', True)

        # Volume confirmation
        self.min_volume_ratio = config['strategy'].get('min_volume_ratio', 1.0)
        self.require_volume_confirmation = config['strategy'].get('require_volume_confirmation', True)

        # Regime filter
        self.use_regime_filter = config['strategy'].get('use_regime_filter', True)

        # Asymmetric settings for longs vs shorts
        long_config = config.get('long', {})
        short_config = config.get('short', {})

        self.long_atr_multiplier = long_config.get('atr_multiplier', config['risk'].get('atr_multiplier', 3.0))
        self.long_max_candles = long_config.get('max_candles', config['risk'].get('max_candles_open', 15))

        self.short_atr_multiplier = short_config.get('atr_multiplier', config['risk'].get('atr_multiplier', 2.5))
        self.short_max_candles = short_config.get('max_candles', config['risk'].get('max_candles_open', 10))

        # Fallback for when asymmetric not defined
        self.atr_multiplier = config['risk']['atr_multiplier']
        self.max_candles = config['risk']['max_candles_open']

        # Minimum hold period (prevents premature exits)
        self.min_hold_bars = config['strategy'].get('min_hold_bars', 5)

        # NEW: Momentum persistence settings
        self.require_momentum_persistence = config['strategy'].get('require_momentum_persistence', True)
        self.momentum_persistence_bars = config['strategy'].get('momentum_persistence_bars', 3)
        
        # NEW: MACD convergence/peak confirmation
        self.require_macd_convergence = config['strategy'].get('require_macd_convergence', True)
        self.macd_convergence_lookback = config['strategy'].get('macd_convergence_lookback', 3)

        # NEW: Dynamic time exit settings
        self.dynamic_time_exit = config['strategy'].get('dynamic_time_exit', True)
        self.profit_extension_threshold = config['strategy'].get('profit_extension_threshold', 0.005)  # 0.5%
        self.profit_extension_multiplier = config['strategy'].get('profit_extension_multiplier', 1.5)

        # NEW: Trailing stop acceleration
        self.trailing_acceleration = config['strategy'].get('trailing_acceleration', True)
        self.acceleration_profit_threshold = config['strategy'].get('acceleration_profit_threshold', 0.01)  # 1%
        self.accelerated_atr_divisor = config['strategy'].get('accelerated_atr_divisor', 2.0)

        # Per-symbol momentum state tracking
        self._momentum_states: dict[str, MomentumState] = {}

    def _get_momentum_state(self, symbol: str = 'default') -> MomentumState:
        """Get or create momentum state tracker for symbol."""
        if symbol not in self._momentum_states:
            self._momentum_states[symbol] = MomentumState()
        return self._momentum_states[symbol]

    def _get_dynamic_adx_threshold(self, atr_pct: float) -> float:
        """
        Dynamically adjust ADX threshold based on volatility.

        In low volatility: require stronger trend (higher ADX)
        In high volatility: accept weaker trend signals (lower ADX)
        """
        if not self.dynamic_adx or atr_pct is None or pd.isna(atr_pct):
            return self.adx_threshold

        mid_vol = (self.min_atr_pct + self.max_atr_pct) / 2

        if atr_pct < mid_vol:
            # Low volatility: require stronger trend
            return self.adx_threshold + self.adx_low_vol_boost
        elif atr_pct > self.max_atr_pct * 0.8:
            # High volatility: accept weaker trends
            return max(10, self.adx_threshold - 5)
        else:
            return self.adx_threshold

    def _calculate_signal_confidence(
        self,
        adx: float,
        volume_ratio: float,
        rsi: float,
        histogram: float,
        direction: str
    ) -> float:
        """
        Calculate signal confidence score (0-1) based on multiple factors.

        Higher confidence = stronger signal quality.
        """
        confidence = 0.0

        # ADX contribution (0-30 points)
        if adx > 30:
            confidence += 0.30
        elif adx > 20:
            confidence += 0.20
        elif adx > 15:
            confidence += 0.10

        # Volume contribution (0-25 points)
        if volume_ratio > 2.0:
            confidence += 0.25
        elif volume_ratio > 1.5:
            confidence += 0.20
        elif volume_ratio > 1.0:
            confidence += 0.10

        # RSI contribution (0-25 points) - favor extremes recovering
        if direction == 'long':
            if 30 < rsi < 50:  # Recovering from oversold
                confidence += 0.25
            elif rsi < 30:  # Very oversold
                confidence += 0.15
            elif rsi < 60:
                confidence += 0.10
        else:  # short
            if 50 < rsi < 70:  # Falling from overbought
                confidence += 0.25
            elif rsi > 70:  # Very overbought
                confidence += 0.15
            elif rsi > 40:
                confidence += 0.10

        # Histogram strength (0-20 points)
        hist_strength = abs(histogram)
        if hist_strength > 0.5:
            confidence += 0.20
        elif hist_strength > 0.2:
            confidence += 0.15
        elif hist_strength > 0.1:
            confidence += 0.10

        return min(1.0, confidence)
    
    def check_long_entry(self, row: pd.Series, prev_row: pd.Series, symbol: str = 'default') -> Signal | None:
        """
        Enhanced Long Entry with regime, RSI, volume filters, and dynamic ADX.

        Args:
            row: Current bar data
            prev_row: Previous bar data
            symbol: Symbol for momentum state tracking
        """
        # 1. REGIME FILTER - Skip longs in strong BULL (hold instead)
        regime = row.get('regime', 'SIDEWAYS')
        if self.use_regime_filter and regime == 'BULL':
            return None  # In bull market, don't scalp, just hold

        # 2. VOLATILITY FILTER
        atr_pct = row.get('atr_pct')
        if atr_pct is not None and not pd.isna(atr_pct):
            if atr_pct < self.min_atr_pct or atr_pct > self.max_atr_pct:
                return None

        # 3. MACD CHECK (NaN safety)
        histogram = row.get('histogram')
        prev_histogram = prev_row.get('histogram')
        if pd.isna(histogram) or pd.isna(prev_histogram):
            return None
        if pd.isna(row.get('macd')) or pd.isna(row.get('signal')):
            return None

        # 4. MACD ENTRY CONDITIONS
        histogram_cross = prev_histogram <= 0 and histogram > 0
        histogram_rising = histogram > prev_histogram and histogram > 0
        valid_histogram = histogram_cross or histogram_rising
        macd_above_signal = row['macd'] > row['signal']

        # 5. KALMAN TREND
        kalman_slope = row.get('kalman_slope', 0)
        kalman_bullish = kalman_slope > 0

        # 6. ADX STRENGTH (Dynamic threshold based on volatility)
        adx = row.get('adx', 0)
        dynamic_adx_threshold = self._get_dynamic_adx_threshold(atr_pct)
        strong_trend = adx > dynamic_adx_threshold

        # 7. RSI CONFIRMATION - Must be rising OR recovering from oversold
        rsi = row.get('rsi', 50)
        rsi_rising = row.get('rsi_rising', True)
        prev_rsi = prev_row.get('rsi', 50)

        rsi_ok = True
        if self.require_rsi_confirmation:
            rsi_ok = rsi_rising or (prev_rsi < self.rsi_oversold and rsi > prev_rsi)

        # 8. VOLUME CONFIRMATION - Must be above average
        volume_ratio = row.get('volume_ratio', 1.0)
        volume_ok = True
        if self.require_volume_confirmation:
            volume_ok = volume_ratio >= self.min_volume_ratio

        # 9. MOMENTUM PERSISTENCE CHECK
        momentum_state = self._get_momentum_state(symbol)
        momentum_state.update(histogram, kalman_slope)

        momentum_ok = True
        if self.require_momentum_persistence:
            momentum_ok = momentum_state.is_momentum_persistent('long', self.momentum_persistence_bars)

        # 10. MACD CONVERGENCE/PEAK CONFIRMATION (NEW)
        # Wait for better entry timing - avoid entering when MACD is still diverging rapidly
        # Enter when momentum is established but not exhausted
        convergence_ok = True
        if self.require_macd_convergence:
            if len(momentum_state.histogram_history) >= 3:
                recent_hist = momentum_state.histogram_history[-3:]
                current_hist = recent_hist[-1]
                prev_hist = recent_hist[-2]
                prev2_hist = recent_hist[-3]
                
                # Strategy: Enter when histogram growth is SLOWING (not accelerating)
                # This means momentum is established but not exhausted
                current_growth = current_hist - prev_hist
                prev_growth = prev_hist - prev2_hist
                
                # Allow entry if:
                # 1. Histogram crossed recently (momentum just started)
                if recent_hist[0] <= 0 and current_hist > 0:
                    # After cross, wait for at least 1-2 bars of positive momentum
                    if len(recent_hist) >= 2 and recent_hist[-2] > 0:
                        convergence_ok = True
                    else:
                        convergence_ok = False  # Too early after cross
                
                # 2. Histogram growth is slowing (convergence starting)
                elif current_hist > 0 and current_growth > 0 and current_growth < prev_growth:
                    convergence_ok = True  # Growth slowing = good entry
                
                # 3. Histogram has been positive for a while and is stable/rising slowly
                elif all(h > 0 for h in recent_hist) and current_growth >= 0:
                    # Check if growth rate is moderate (not accelerating)
                    if current_growth <= abs(prev_growth) * 1.5:  # Not accelerating too fast
                        convergence_ok = True
                    else:
                        convergence_ok = False  # Still accelerating too fast
                
                # 4. Histogram peaked and is now decreasing slightly (convergence)
                elif current_hist > 0 and current_growth < 0 and abs(current_growth) < abs(prev_growth):
                    convergence_ok = True  # Decreasing slowly = convergence
                
                else:
                    convergence_ok = False  # Too early or wrong pattern
            else:
                convergence_ok = False  # Not enough history

        # FINAL ENTRY CHECK
        if valid_histogram and macd_above_signal and kalman_bullish and strong_trend and rsi_ok and volume_ok and momentum_ok and convergence_ok:
            # Use asymmetric ATR multiplier for longs
            if pd.isna(atr_pct):
                stop_loss = row['close'] * (1 - 0.003)
            else:
                stop_loss = row['close'] * (1 - self.long_atr_multiplier * atr_pct)

            # Calculate signal confidence
            confidence = self._calculate_signal_confidence(
                adx, volume_ratio if not pd.isna(volume_ratio) else 1.0,
                rsi, histogram, 'long'
            )

            # Build reason with active filters
            filters = []
            if regime != 'SIDEWAYS':
                filters.append(f"regime={regime}")
            filters.append(f"rsi={rsi:.0f}")
            if volume_ratio and not pd.isna(volume_ratio):
                filters.append(f"vol={volume_ratio:.1f}x")
            filters.append(f"conf={confidence:.0%}")

            return Signal(
                type=SignalType.LONG,
                price=row['close'],
                stop_loss=stop_loss,
                reason=f"Long: adx={adx:.0f}/{dynamic_adx_threshold:.0f}, {', '.join(filters)}",
                confidence=confidence
            )

        return None

    def check_short_entry(self, row: pd.Series, prev_row: pd.Series, symbol: str = 'default') -> Signal | None:
        """
        Enhanced Short Entry with regime, RSI, volume filters, and dynamic ADX.

        Args:
            row: Current bar data
            prev_row: Previous bar data
            symbol: Symbol for momentum state tracking
        """
        # 1. REGIME FILTER - Skip shorts in BEAR (already trending down)
        regime = row.get('regime', 'SIDEWAYS')
        if self.use_regime_filter and regime == 'BEAR':
            return None  # In bear market, shorting is riskier (catching knives)

        # 2. VOLATILITY FILTER
        atr_pct = row.get('atr_pct')
        if atr_pct is not None and not pd.isna(atr_pct):
            if atr_pct < self.min_atr_pct or atr_pct > self.max_atr_pct:
                return None

        # 3. MACD CHECK (NaN safety)
        histogram = row.get('histogram')
        prev_histogram = prev_row.get('histogram')
        if pd.isna(histogram) or pd.isna(prev_histogram):
            return None
        if pd.isna(row.get('macd')) or pd.isna(row.get('signal')):
            return None

        # 4. MACD ENTRY CONDITIONS
        histogram_cross = prev_histogram >= 0 and histogram < 0
        histogram_falling = histogram < prev_histogram and histogram < 0
        valid_histogram = histogram_cross or histogram_falling
        macd_below_signal = row['macd'] < row['signal']

        # 5. KALMAN TREND
        kalman_slope = row.get('kalman_slope', 0)
        kalman_bearish = kalman_slope < 0

        # 6. ADX STRENGTH (Dynamic threshold based on volatility)
        adx = row.get('adx', 0)
        dynamic_adx_threshold = self._get_dynamic_adx_threshold(atr_pct)
        strong_trend = adx > dynamic_adx_threshold

        # 7. RSI CONFIRMATION - Must be falling OR rejecting from overbought
        rsi = row.get('rsi', 50)
        rsi_falling = not row.get('rsi_rising', False)
        prev_rsi = prev_row.get('rsi', 50)

        rsi_ok = True
        if self.require_rsi_confirmation:
            rsi_ok = rsi_falling or (prev_rsi > self.rsi_overbought and rsi < prev_rsi)

        # 8. VOLUME CONFIRMATION
        volume_ratio = row.get('volume_ratio', 1.0)
        volume_ok = True
        if self.require_volume_confirmation:
            volume_ok = volume_ratio >= self.min_volume_ratio

        # 9. MOMENTUM PERSISTENCE CHECK
        momentum_state = self._get_momentum_state(symbol)
        momentum_state.update(histogram, kalman_slope)

        momentum_ok = True
        if self.require_momentum_persistence:
            momentum_ok = momentum_state.is_momentum_persistent('short', self.momentum_persistence_bars)

        # 10. MACD CONVERGENCE/PEAK CONFIRMATION (NEW)
        convergence_ok = True
        if self.require_macd_convergence:
            if len(momentum_state.histogram_history) >= 3:
                recent_hist = momentum_state.histogram_history[-3:]
                current_hist = recent_hist[-1]
                prev_hist = recent_hist[-2]
                prev2_hist = recent_hist[-3]
                
                # Similar logic but inverted for shorts
                current_decline = current_hist - prev_hist
                prev_decline = prev_hist - prev2_hist
                
                # Allow entry if:
                # 1. Histogram crossed recently (momentum just started)
                if recent_hist[0] >= 0 and current_hist < 0:
                    if len(recent_hist) >= 2 and recent_hist[-2] < 0:
                        convergence_ok = True
                    else:
                        convergence_ok = False
                
                # 2. Histogram decline is slowing (convergence starting)
                elif current_hist < 0 and current_decline < 0 and current_decline > prev_decline:
                    convergence_ok = True
                
                # 3. Histogram has been negative for a while and is stable/falling slowly
                elif all(h < 0 for h in recent_hist) and current_decline <= 0:
                    if abs(current_decline) <= abs(prev_decline) * 1.5:
                        convergence_ok = True
                    else:
                        convergence_ok = False
                
                # 4. Histogram bottomed and is now increasing slightly (convergence)
                elif current_hist < 0 and current_decline > 0 and current_decline < abs(prev_decline):
                    convergence_ok = True
                
                else:
                    convergence_ok = False
            else:
                convergence_ok = False

        # FINAL ENTRY CHECK
        if valid_histogram and macd_below_signal and kalman_bearish and strong_trend and rsi_ok and volume_ok and momentum_ok and convergence_ok:
            # Use asymmetric ATR multiplier for shorts (tighter)
            if pd.isna(atr_pct):
                stop_loss = row['close'] * (1 + 0.003)
            else:
                stop_loss = row['close'] * (1 + self.short_atr_multiplier * atr_pct)

            # Calculate signal confidence
            confidence = self._calculate_signal_confidence(
                adx, volume_ratio if not pd.isna(volume_ratio) else 1.0,
                rsi, histogram, 'short'
            )

            # Build reason with active filters
            filters = []
            if regime != 'SIDEWAYS':
                filters.append(f"regime={regime}")
            filters.append(f"rsi={rsi:.0f}")
            if volume_ratio and not pd.isna(volume_ratio):
                filters.append(f"vol={volume_ratio:.1f}x")
            filters.append(f"conf={confidence:.0%}")

            return Signal(
                type=SignalType.SHORT,
                price=row['close'],
                stop_loss=stop_loss,
                reason=f"Short: adx={adx:.0f}/{dynamic_adx_threshold:.0f}, {', '.join(filters)}",
                confidence=confidence
            )

        return None
    
    def check_exit(
        self,
        row: pd.Series,
        position_side: SignalType,
        entry_price: float,
        candles_held: int,
        stop_loss_price: float | None = None
    ) -> Signal | None:
        """
        Enhanced Exit Logic with:
        - Asymmetric time stops for longs vs shorts
        - Profit-based dynamic time extension
        - Accelerated trailing stops in profit
        - MACD reversal protection
        """
        current_pnl = (row['close'] - entry_price) if position_side == SignalType.LONG else (entry_price - row['close'])
        profit_pct = current_pnl / entry_price

        # Base asymmetric settings
        if position_side == SignalType.LONG:
            atr_mult = self.long_atr_multiplier
            max_bars = self.long_max_candles
        else:
            atr_mult = self.short_atr_multiplier
            max_bars = self.short_max_candles

        atr = row.get('atr', row['close'] * 0.01)

        # DYNAMIC TIME EXTENSION: Extend hold time if trade is profitable
        effective_max_bars = max_bars
        if self.dynamic_time_exit and profit_pct >= self.profit_extension_threshold:
            effective_max_bars = int(max_bars * self.profit_extension_multiplier)

        # TRAILING STOP ACCELERATION: Tighter trailing when in profit
        trailing_mult = atr_mult
        if self.trailing_acceleration and profit_pct >= self.acceleration_profit_threshold:
            trailing_mult = atr_mult / self.accelerated_atr_divisor

        trailing_buffer = atr * trailing_mult

        if position_side == SignalType.LONG:
            # 1. HARD STOP
            if stop_loss_price and row['close'] <= stop_loss_price:
                return Signal(
                    type=SignalType.EXIT_LONG,
                    price=row['close'],
                    reason=f"Stop Loss: {row['close']:.4f} <= {stop_loss_price:.4f}"
                )

            # 2. TRAILING STOP UPDATE (with acceleration)
            new_stop = row['close'] - trailing_buffer
            if stop_loss_price and new_stop > stop_loss_price:
                improvement_pct = (new_stop - stop_loss_price) / stop_loss_price
                # Only update if improvement is meaningful (0.1%) or accelerated
                threshold = 0.0005 if profit_pct >= self.acceleration_profit_threshold else 0.001
                if improvement_pct > threshold:
                    accel_note = " (accel)" if trailing_mult < atr_mult else ""
                    return Signal(
                        type=SignalType.UPDATE_STOP,
                        price=row['close'],
                        stop_loss=new_stop,
                        reason=f"Trail: {new_stop:.4f}{accel_note}"
                    )

            # 3. MACD REVERSAL (with profit protection AND minimum hold)
            if candles_held >= self.min_hold_bars:
                histogram = row.get('histogram')
                if not pd.isna(histogram) and histogram < 0:
                    if profit_pct >= self.reversal_exit_profit_pct:
                        return Signal(
                            type=SignalType.EXIT_LONG,
                            price=row['close'],
                            reason=f"MACD reversal @ {profit_pct*100:.2f}%"
                        )

            # 4. PROFIT PROTECTION: If we had good profit but it's fading
            if profit_pct < 0 and candles_held > self.min_hold_bars * 2:
                # Check if we're losing momentum - slope turned negative
                kalman_slope = row.get('kalman_slope', 0)
                if kalman_slope < 0:
                    return Signal(
                        type=SignalType.EXIT_LONG,
                        price=row['close'],
                        reason=f"Momentum fade @ {profit_pct*100:.2f}%"
                    )

        else:  # SHORT
            # 1. HARD STOP
            if stop_loss_price and row['close'] >= stop_loss_price:
                return Signal(
                    type=SignalType.EXIT_SHORT,
                    price=row['close'],
                    reason=f"Stop Loss: {row['close']:.4f} >= {stop_loss_price:.4f}"
                )

            # 2. TRAILING STOP UPDATE (with acceleration)
            new_stop = row['close'] + trailing_buffer
            if stop_loss_price and new_stop < stop_loss_price:
                improvement_pct = (stop_loss_price - new_stop) / stop_loss_price
                threshold = 0.0005 if profit_pct >= self.acceleration_profit_threshold else 0.001
                if improvement_pct > threshold:
                    accel_note = " (accel)" if trailing_mult < atr_mult else ""
                    return Signal(
                        type=SignalType.UPDATE_STOP,
                        price=row['close'],
                        stop_loss=new_stop,
                        reason=f"Trail: {new_stop:.4f}{accel_note}"
                    )

            # 3. MACD REVERSAL (with profit protection AND minimum hold)
            if candles_held >= self.min_hold_bars:
                histogram = row.get('histogram')
                if not pd.isna(histogram) and histogram > 0:
                    if profit_pct >= self.reversal_exit_profit_pct:
                        return Signal(
                            type=SignalType.EXIT_SHORT,
                            price=row['close'],
                            reason=f"MACD reversal @ {profit_pct*100:.2f}%"
                        )

            # 4. PROFIT PROTECTION: If we had good profit but it's fading
            if profit_pct < 0 and candles_held > self.min_hold_bars * 2:
                kalman_slope = row.get('kalman_slope', 0)
                if kalman_slope > 0:  # Price trending up (bad for short)
                    return Signal(
                        type=SignalType.EXIT_SHORT,
                        price=row['close'],
                        reason=f"Momentum fade @ {profit_pct*100:.2f}%"
                    )

        # 5. TIME STOP - REMOVED for long-term trading potential
        # The algorithm can now hold positions indefinitely if momentum persists
        # Exits are purely based on:
        #   - Stop loss hits
        #   - MACD reversal signals
        #   - Momentum fade (losing money after 2x min_hold_bars)

        return None