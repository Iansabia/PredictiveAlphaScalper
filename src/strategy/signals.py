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
        Long Entry:
        1. Trend: kalman_price > vwap
        2. Setup: stoch < 20 OR crossed up from 20
        3. Trigger: histogram rising AND near crossover AND slope positive
        """
        # Trend filter
        if row['vwap'] is None:
            return None
        if row['kalman_price'] <= row['vwap']:
            return None
        
        # Setup: oversold or crossing up
        stoch_setup = (
            row['stoch_k'] < self.stoch_oversold or
            (prev_row['stoch_k'] <= self.stoch_oversold and row['stoch_k'] > self.stoch_oversold)
        )
        if not stoch_setup:
            return None
        
        # Trigger conditions
        histogram_rising = row['histogram'] > prev_row['histogram']
        slope_positive = row['kalman_slope'] > 0
        
        # Proximity to crossover
        if row['crossover_price'] is None:
            return None
        proximity = abs(row['close'] - row['crossover_price']) / row['close']
        near_crossover = proximity < self.proximity_threshold
        
        if histogram_rising and near_crossover and slope_positive:
            stop_loss = row['close'] - (self.atr_multiplier * row['atr'])
            return Signal(
                type=SignalType.LONG,
                price=row['close'],
                stop_loss=stop_loss,
                reason=f"Long: proximity={proximity:.4f}, slope={row['kalman_slope']:.4f}"
            )
        
        return None

    def check_short_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        """
        Short Entry:
        1. Trend: kalman_price < vwap
        2. Setup: stoch > 80 OR crossed down from 80
        3. Trigger: histogram falling AND near crossover AND slope negative
        """
        # Trend filter
        if row['vwap'] is None:
            return None
        if row['kalman_price'] >= row['vwap']:
            return None
        
        # Setup: overbought or crossing down
        stoch_setup = (
            row['stoch_k'] > self.stoch_overbought or
            (prev_row['stoch_k'] >= self.stoch_overbought and row['stoch_k'] < self.stoch_overbought)
        )
        if not stoch_setup:
            return None
        
        # Trigger conditions
        histogram_falling = row['histogram'] < prev_row['histogram']
        slope_negative = row['kalman_slope'] < 0
        
        # Proximity to crossover
        if row['crossover_price'] is None:
            return None
        proximity = abs(row['close'] - row['crossover_price']) / row['close']
        near_crossover = proximity < self.proximity_threshold
        
        if histogram_falling and near_crossover and slope_negative:
            stop_loss = row['close'] + (self.atr_multiplier * row['atr'])
            return Signal(
                type=SignalType.SHORT,
                price=row['close'],
                stop_loss=stop_loss,
                reason=f"Short: proximity={proximity:.4f}, slope={row['kalman_slope']:.4f}"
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
        Exit Logic:
        - Take Profit: BB band touch OR stoch extreme
        - Stop Loss: checked separately via stop price
        - Time Stop: >3 candles with no profit
        """
        current_pnl = (row['close'] - entry_price) if position_side == SignalType.LONG else (entry_price - row['close'])
        
        # Take Profit
        if position_side == SignalType.LONG:
            if row['close'] >= row['bb_upper'] or row['stoch_k'] > self.stoch_overbought:
                return Signal(
                    type=SignalType.EXIT_LONG,
                    price=row['close'],
                    reason="Take profit: BB upper or stoch overbought"
                )
        else:  # SHORT
            if row['close'] <= row['bb_lower'] or row['stoch_k'] < self.stoch_oversold:
                return Signal(
                    type=SignalType.EXIT_SHORT,
                    price=row['close'],
                    reason="Take profit: BB lower or stoch oversold"
                )
        
        # Time Stop
        if candles_held >= self.max_candles and current_pnl <= 0:
            exit_type = SignalType.EXIT_LONG if position_side == SignalType.LONG else SignalType.EXIT_SHORT
            return Signal(
                type=exit_type,
                price=row['close'],
                reason=f"Time stop: {candles_held} candles, PnL={current_pnl:.2f}"
            )
        
        return None