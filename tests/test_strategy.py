import pytest
import pandas as pd
import yaml

from src.strategy.signals import SignalGenerator, SignalType

@pytest.fixture
def config():
    import os
    test_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(test_dir, '..', 'config', 'settings.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)

@pytest.fixture
def signal_generator(config):
    return SignalGenerator(config)

@pytest.fixture
def sample_data():
    data = {
        'kalman_price': [100, 102, 101, 103, 105],
        'vwap': [99, 101, 102, 102, 104],
        'stoch_k': [15, 25, 18, 50, 90],
        'histogram': [-0.5, 0.2, -0.1, 0.3, 0.4],
        'kalman_slope': [0.1, 0.1, -0.05, 0.2, 0.2],
        'crossover_price': [102.1, 101.9, 101.1, 102.8, 104.9],
        'close': [102, 101.8, 101.2, 102.9, 105.1],
        'atr': [0.5, 0.5, 0.5, 0.5, 0.5],
        'bb_upper': [103, 103, 103, 105, 106],
        'bb_lower': [101, 101, 100, 102, 104],
    }
    return pd.DataFrame(data)

def test_check_long_entry(signal_generator, sample_data):
    # Test case where a long signal should be generated
    row = sample_data.iloc[1]
    prev_row = sample_data.iloc[0]
    signal = signal_generator.check_long_entry(row, prev_row)
    assert signal is not None
    assert signal.type == SignalType.LONG
    assert signal.price == 101.8
    assert signal.stop_loss == 101.8 - (1.5 * 0.5)

    # Test case where no signal should be generated
    row = sample_data.iloc[2]
    prev_row = sample_data.iloc[1]
    signal = signal_generator.check_long_entry(row, prev_row)
    assert signal is None

def test_check_short_entry(signal_generator, sample_data):
    # Manually craft a short entry condition
    short_data = {
        'kalman_price': [105, 103],
        'vwap': [106, 104],
        'stoch_k': [85, 75],
        'histogram': [0.5, -0.2],
        'kalman_slope': [-0.1, -0.1],
        'crossover_price': [102.9, 103.1],
        'close': [103.2, 103],
        'atr': [0.5, 0.5],
        'bb_upper': [104, 104],
        'bb_lower': [102, 102],
    }
    df = pd.DataFrame(short_data)
    row = df.iloc[1]
    prev_row = df.iloc[0]

    signal = signal_generator.check_short_entry(row, prev_row)
    assert signal is not None
    assert signal.type == SignalType.SHORT
    assert signal.price == 103
    assert signal.stop_loss == 103 + (1.5 * 0.5)

def test_check_exit(signal_generator, sample_data):
    # Long exit
    row = sample_data.iloc[4]
    signal = signal_generator.check_exit(row, SignalType.LONG, 104, 2)
    assert signal is not None
    assert signal.type == SignalType.EXIT_LONG
    assert signal.reason == "Take profit: BB upper or stoch overbought"

    # Short exit
    row = sample_data.iloc[0]
    signal = signal_generator.check_exit(row, SignalType.SHORT, 101, 2)
    assert signal is not None
    assert signal.type == SignalType.EXIT_SHORT
    assert signal.reason == "Take profit: BB lower or stoch oversold"
    
    # Time stop
    row = sample_data.iloc[3]
    signal = signal_generator.check_exit(row, SignalType.LONG, 103, 4)
    assert signal is not None
    assert signal.type == SignalType.EXIT_LONG
    assert "Time stop" in signal.reason
