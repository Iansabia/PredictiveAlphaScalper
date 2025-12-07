from dataclasses import dataclass
from enum import Enum
import pandas as pd

class SignalType(Enum):
    NONE = 0
    LONG = 1
    SHORT = -1
    EXIT_LONG = 2
    EXIT_SHORT = -2

@dataclass
class Signal:
    type: SignalType
    price: float
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str = ""

class SignalGenerator:
    """Generates trading signals based on indicator values."""
    
    def __init__(self, config: dict):
        self.proximity_threshold = config['strategy']['proximity_threshold']
        self.stoch_oversold = config['strategy']['stoch_oversold']
        self.stoch_overbought = config['strategy']['stoch_overbought']
        self.atr_multiplier = config['risk']['atr_multiplier']
        self.max_candles = config['risk']['max_candles_open']
    
    def check_long_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        """
        Aggressive MACD Long Entry:
        - MACD histogram crossing above zero OR
        - MACD histogram rising (bullish momentum) OR
        - MACD line crossing above signal line
        """
        # Check for None/NaN values
        if pd.isna(row['histogram']) or pd.isna(prev_row['histogram']):
            return None
        if pd.isna(row['macd']) or pd.isna(prev_row['macd']):
            return None
        if pd.isna(row['signal']) or pd.isna(prev_row['signal']):
            return None

        # Entry conditions (any of these trigger a long)
        histogram_cross_above_zero = prev_row['histogram'] <= 0 and row['histogram'] > 0
        histogram_rising = row['histogram'] > prev_row['histogram'] and row['histogram'] > 0
        macd_cross_above_signal = prev_row['macd'] <= prev_row['signal'] and row['macd'] > row['signal']

        # Aggressive: enter on any bullish MACD signal
        if histogram_cross_above_zero or histogram_rising or macd_cross_above_signal:
            # Use tighter stop for scalping
            if pd.isna(row['atr']):
                stop_loss = row['close'] - (row['close'] * 0.003)  # 0.3% stop if no ATR
            else:
                stop_loss = row['close'] - (self.atr_multiplier * row['atr'])

            return Signal(
                type=SignalType.LONG,
                price=row['close'],
                stop_loss=stop_loss,
                reason=f"Long: hist={row['histogram']:.4f}, macd={row['macd']:.4f}"
            )

        return None

    def check_short_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        """
        Aggressive MACD Short Entry:
        - MACD histogram crossing below zero OR
        - MACD histogram falling (bearish momentum) OR
        - MACD line crossing below signal line
        """
        # Check for None/NaN values
        if pd.isna(row['histogram']) or pd.isna(prev_row['histogram']):
            return None
        if pd.isna(row['macd']) or pd.isna(prev_row['macd']):
            return None
        if pd.isna(row['signal']) or pd.isna(prev_row['signal']):
            return None

        # Entry conditions (any of these trigger a short)
        histogram_cross_below_zero = prev_row['histogram'] >= 0 and row['histogram'] < 0
        histogram_falling = row['histogram'] < prev_row['histogram'] and row['histogram'] < 0
        macd_cross_below_signal = prev_row['macd'] >= prev_row['signal'] and row['macd'] < row['signal']

        # Aggressive: enter on any bearish MACD signal
        if histogram_cross_below_zero or histogram_falling or macd_cross_below_signal:
            # Use tighter stop for scalping
            if pd.isna(row['atr']):
                stop_loss = row['close'] + (row['close'] * 0.003)  # 0.3% stop if no ATR
            else:
                stop_loss = row['close'] + (self.atr_multiplier * row['atr'])

            return Signal(
                type=SignalType.SHORT,
                price=row['close'],
                stop_loss=stop_loss,
                reason=f"Short: hist={row['histogram']:.4f}, macd={row['macd']:.4f}"
            )

        return None
    
    def check_exit(
        self,
        row: pd.Series,
        position_side: SignalType,
        entry_price: float,
        candles_held: int
    ) -> Signal | None:
        """
        Aggressive Scalping Exit Logic:
        - Exit on MACD reversal (opposite signal)
        - Quick profit taking
        - Tight time stops
        """
        current_pnl = (row['close'] - entry_price) if position_side == SignalType.LONG else (entry_price - row['close'])

        # Exit on MACD reversal
        if position_side == SignalType.LONG:
            # Exit long if MACD turns bearish
            if not pd.isna(row['histogram']) and row['histogram'] < 0:
                return Signal(
                    type=SignalType.EXIT_LONG,
                    price=row['close'],
                    reason=f"MACD bearish: hist={row['histogram']:.4f}"
                )
            # Quick profit target (even small profits)
            if current_pnl > 0 and candles_held >= 1:
                return Signal(
                    type=SignalType.EXIT_LONG,
                    price=row['close'],
                    reason=f"Quick profit: ${current_pnl:.2f} after {candles_held} bars"
                )
        else:  # SHORT
            # Exit short if MACD turns bullish
            if not pd.isna(row['histogram']) and row['histogram'] > 0:
                return Signal(
                    type=SignalType.EXIT_SHORT,
                    price=row['close'],
                    reason=f"MACD bullish: hist={row['histogram']:.4f}"
                )
            # Quick profit target (even small profits)
            if current_pnl > 0 and candles_held >= 1:
                return Signal(
                    type=SignalType.EXIT_SHORT,
                    price=row['close'],
                    reason=f"Quick profit: ${current_pnl:.2f} after {candles_held} bars"
                )

        # Tight time stop - exit if losing after max candles
        if candles_held >= self.max_candles:
            exit_type = SignalType.EXIT_LONG if position_side == SignalType.LONG else SignalType.EXIT_SHORT
            return Signal(
                type=exit_type,
                price=row['close'],
                reason=f"Time stop: {candles_held} bars, PnL=${current_pnl:.2f}"
            )

        return None