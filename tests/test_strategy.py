import pytest
import pandas as pd
import yaml

from src.strategy.signals import SignalGenerator, SignalType


@pytest.fixture
def config():
    """Minimal config for testing with all optional filters disabled."""
    return {
        'strategy': {
            'proximity_threshold': 0.01,
            'stoch_oversold': 30,
            'stoch_overbought': 70,
            'min_atr_pct': 0.0001,
            'max_atr_pct': 0.05,
            'adx_threshold': 10,       # Low threshold to pass
            'dynamic_adx': False,
            'min_profit_pct': 0.005,
            'reversal_exit_profit_pct': 0.004,
            'min_hold_bars': 2,
            'use_regime_filter': False,  # Disable regime filter
            'regime_lookback': 100,
            'regime_threshold': 0.03,
            'require_rsi_confirmation': False,  # Disable RSI
            'rsi_period': 14,
            'rsi_oversold': 30,
            'rsi_overbought': 70,
            'require_volume_confirmation': False,  # Disable volume
            'min_volume_ratio': 0.8,
            'volume_lookback': 20,
            'require_momentum_persistence': False,  # Disable momentum persistence
            'momentum_persistence_bars': 3,
            'require_macd_convergence': False,  # Disable MACD convergence check
            'macd_convergence_lookback': 3,
            'dynamic_time_exit': False,  # Disable dynamic time exit
            'profit_extension_threshold': 0.005,
            'profit_extension_multiplier': 1.5,
            'trailing_acceleration': False,  # Disable trailing acceleration
            'acceleration_profit_threshold': 0.01,
            'accelerated_atr_divisor': 2.0,
        },
        'risk': {
            'atr_multiplier': 1.5,
            'max_candles_open': 3,
        },
        'long': {'atr_multiplier': 1.5, 'max_candles': 4},
        'short': {'atr_multiplier': 1.5, 'max_candles': 4},
    }


@pytest.fixture
def signal_generator(config):
    return SignalGenerator(config)


@pytest.fixture
def sample_data():
    """Sample data with proper conditions for signal generation."""
    data = {
        'kalman_price': [100, 102, 101, 103, 105],
        'vwap': [99, 101, 102, 102, 104],
        'stoch_k': [15, 25, 18, 50, 90],
        'histogram': [-0.5, 0.2, -0.1, 0.3, 0.4],
        'kalman_slope': [0.1, 0.1, -0.05, 0.2, 0.2],
        'crossover_price': [102.1, 101.9, 101.1, 102.8, 104.9],
        'close': [102, 101.8, 101.2, 102.9, 105.1],
        'atr': [0.5, 0.5, 0.5, 0.5, 0.5],
        'atr_pct': [0.005, 0.005, 0.005, 0.005, 0.005],  # ATR as % of price
        'bb_upper': [103, 103, 103, 105, 106],
        'bb_lower': [101, 101, 100, 102, 104],
        'adx': [20, 20, 20, 20, 20],
        # MACD components needed for entry checks
        'macd': [-0.4, 0.3, -0.05, 0.4, 0.5],
        'signal': [0.1, 0.1, 0.05, 0.1, 0.1],  # MACD line must be > signal for long
    }
    return pd.DataFrame(data)


def test_check_long_entry(signal_generator, sample_data):
    """Test long entry signal generation."""
    # Test case where a long signal should be generated
    # Row 1: histogram crosses positive (prev=-0.5, curr=0.2), stoch oversold (25<30), slope positive
    # macd (0.3) > signal (0.1) = bullish
    row = sample_data.iloc[1]
    prev_row = sample_data.iloc[0]
    signal = signal_generator.check_long_entry(row, prev_row)

    assert signal is not None
    assert signal.type == SignalType.LONG
    assert signal.price == 101.8

    # Test case where no signal should be generated (negative histogram, no crossover)
    row = sample_data.iloc[2]
    prev_row = sample_data.iloc[1]
    signal = signal_generator.check_long_entry(row, prev_row)
    assert signal is None


def test_check_short_entry(signal_generator, sample_data):
    """Test short entry signal generation."""
    # Manually craft a short entry condition
    short_data = {
        'kalman_price': [105, 103],
        'vwap': [106, 104],
        'stoch_k': [85, 75],  # Overbought territory
        'histogram': [0.5, -0.2],  # Crossing negative
        'kalman_slope': [-0.1, -0.1],  # Negative slope
        'crossover_price': [102.9, 103.1],  # Close to crossover
        'close': [103.2, 103],
        'atr': [0.5, 0.5],
        'atr_pct': [0.005, 0.005],
        'bb_upper': [104, 104],
        'bb_lower': [102, 102],
        'adx': [20, 20],  # Above threshold
        # MACD must be below signal for short
        'macd': [0.4, -0.3],
        'signal': [0.1, -0.1],  # macd < signal on row 1
    }
    df = pd.DataFrame(short_data)
    row = df.iloc[1]
    prev_row = df.iloc[0]

    signal = signal_generator.check_short_entry(row, prev_row)
    assert signal is not None
    assert signal.type == SignalType.SHORT
    assert signal.price == 103


def test_check_exit(signal_generator, sample_data):
    """Test exit signal generation."""
    # Long exit via take profit (stoch overbought) - need to pass min_hold_bars
    row = sample_data.iloc[4]  # stoch_k=90, close=105.1, bb_upper=106
    signal = signal_generator.check_exit(
        row=row,
        position_side=SignalType.LONG,
        entry_price=104,
        candles_held=3,  # >= min_hold_bars (2)
        stop_loss_price=103
    )
    assert signal is not None
    # Could be EXIT_LONG or UPDATE_STOP depending on trailing stop logic
    assert signal.type in (SignalType.EXIT_LONG, SignalType.UPDATE_STOP)

    # Short exit via take profit (stoch oversold)
    row = sample_data.iloc[0]  # stoch_k=15, close=102, bb_lower=101
    signal = signal_generator.check_exit(
        row=row,
        position_side=SignalType.SHORT,
        entry_price=103,
        candles_held=3,
        stop_loss_price=104
    )
    assert signal is not None
    assert signal.type in (SignalType.EXIT_SHORT, SignalType.UPDATE_STOP)

    # Time stop - hold for max_candles (4) + 1
    row = sample_data.iloc[3]
    signal = signal_generator.check_exit(
        row=row,
        position_side=SignalType.LONG,
        entry_price=103,
        candles_held=5,  # > max_candles (4)
        stop_loss_price=101
    )
    assert signal is not None
    # Could be time stop, momentum fade, or trailing update
    assert signal.type in (SignalType.EXIT_LONG, SignalType.UPDATE_STOP)


def test_signal_generator_initialization(config):
    """Test that SignalGenerator initializes correctly with config."""
    sg = SignalGenerator(config)

    assert sg.proximity_threshold == 0.01
    assert sg.stoch_oversold == 30
    assert sg.stoch_overbought == 70


def test_no_signal_when_conditions_not_met(signal_generator, sample_data):
    """Test that no signal is generated when conditions aren't met."""
    # Create data where conditions don't align
    neutral_data = {
        'kalman_price': [100, 100],
        'vwap': [100, 100],
        'stoch_k': [50, 50],  # Neutral
        'histogram': [0.1, 0.1],  # No crossover
        'kalman_slope': [0.0, 0.0],  # Flat
        'crossover_price': [100, 100],
        'close': [100, 100],
        'atr': [0.5, 0.5],
        'atr_pct': [0.005, 0.005],
        'bb_upper': [101, 101],
        'bb_lower': [99, 99],
        'adx': [20, 20],
        'macd': [0.1, 0.1],
        'signal': [0.1, 0.1],  # MACD = signal = no direction
    }
    df = pd.DataFrame(neutral_data)

    long_signal = signal_generator.check_long_entry(df.iloc[1], df.iloc[0])
    short_signal = signal_generator.check_short_entry(df.iloc[1], df.iloc[0])

    assert long_signal is None
    assert short_signal is None
