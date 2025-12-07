"""
Debug backtest to see why no trades.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.indicators import IndicatorEngine
from src.strategy.signals import SignalGenerator

def generate_synthetic_data(n_bars=1000, base_price=450):
    """Generate synthetic SPY-like data."""
    np.random.seed(42)

    # Create timestamps
    start_time = datetime.now() - timedelta(minutes=n_bars)
    timestamps = [start_time + timedelta(minutes=i) for i in range(n_bars)]

    # Generate price data with trend + noise
    returns = np.random.randn(n_bars) * 0.002  # 0.2% std per bar
    trend = np.linspace(0, 0.02, n_bars)  # 2% upward trend
    cumulative_returns = np.cumsum(returns + trend / n_bars)

    close = base_price * (1 + cumulative_returns)

    # Generate OHLCV
    volatility = 0.001
    high = close * (1 + np.abs(np.random.randn(n_bars)) * volatility)
    low = close * (1 - np.abs(np.random.randn(n_bars)) * volatility)
    open_price = close + np.random.randn(n_bars) * volatility * close
    volume = np.random.randint(100000, 1000000, n_bars)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    })

    df.set_index('timestamp', inplace=True)
    return df

if __name__ == "__main__":
    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Generate synthetic data
    df = generate_synthetic_data(n_bars=200, base_price=450)

    # Calculate indicators
    indicators = IndicatorEngine(config)
    df_with_indicators = indicators.calculate(df)

    # Check for any NaN values
    print("Checking for NaN values in indicators:")
    print(df_with_indicators.isna().sum())

    # Check a few rows after warmup
    warmup = config['trading']['warmup_bars']
    print(f"\nSample rows after warmup (starting at row {warmup}):")
    print(df_with_indicators.iloc[warmup:warmup+5][['close', 'kalman_price', 'vwap', 'stoch_k', 'histogram', 'kalman_slope', 'crossover_price']])

    # Check entry conditions
    signals = SignalGenerator(config)
    long_signals = 0
    short_signals = 0

    for i in range(warmup+1, len(df_with_indicators)):
        row = df_with_indicators.iloc[i]
        prev_row = df_with_indicators.iloc[i-1]

        long_signal = signals.check_long_entry(row, prev_row)
        short_signal = signals.check_short_entry(row, prev_row)

        if long_signal:
            long_signals += 1
        if short_signal:
            short_signals += 1

    print(f"\nTotal long signals: {long_signals}")
    print(f"Total short signals: {short_signals}")

    # Check specific conditions
    print("\nChecking entry conditions for a few bars:")
    for i in range(warmup+1, min(warmup+10, len(df_with_indicators))):
        row = df_with_indicators.iloc[i]
        print(f"\nBar {i}:")
        print(f"  kalman_price: {row['kalman_price']:.2f}, vwap: {row['vwap']:.2f} (kalman > vwap: {row['kalman_price'] > row['vwap']})")
        print(f"  stoch_k: {row['stoch_k']:.2f} (oversold < 20: {row['stoch_k'] < 20})")
        print(f"  histogram: {row['histogram']:.4f}, kalman_slope: {row['kalman_slope']:.4f}")
        if row['crossover_price'] is not None and not pd.isna(row['crossover_price']):
            proximity = abs(row['close'] - row['crossover_price']) / row['close']
            print(f"  proximity: {proximity:.4f} (< {config['strategy']['proximity_threshold']}: {proximity < config['strategy']['proximity_threshold']})")
