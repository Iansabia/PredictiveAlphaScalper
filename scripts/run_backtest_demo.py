"""
Demo backtest with synthetic data.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.backtest import Backtester
from src.utils.logger import setup_logger

def generate_synthetic_data(n_bars=1000, base_price=450):
    """Generate synthetic SPY-like data with trending and mean-reverting periods."""
    np.random.seed(42)

    # Create timestamps
    start_time = datetime.now() - timedelta(minutes=n_bars)
    timestamps = [start_time + timedelta(minutes=i) for i in range(n_bars)]

    # Generate price data with multiple regime changes
    close = np.zeros(n_bars)
    close[0] = base_price

    for i in range(1, n_bars):
        # Create alternating trending and ranging periods
        if (i // 100) % 2 == 0:  # Trending period
            drift = 0.0003 if (i // 100) % 4 == 0 else -0.0003
        else:  # Ranging period
            drift = 0

        volatility = 0.002
        close[i] = close[i-1] * (1 + drift + np.random.randn() * volatility)

    # Generate OHLCV
    bar_volatility = 0.0015
    high = close * (1 + np.abs(np.random.randn(n_bars)) * bar_volatility)
    low = close * (1 - np.abs(np.random.randn(n_bars)) * bar_volatility)
    open_price = close + np.random.randn(n_bars) * bar_volatility * close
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
    logger = setup_logger()

    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Generate synthetic data
    logger.info("Generating synthetic SPY data...")
    df = generate_synthetic_data(n_bars=1000, base_price=450)
    logger.info(f"Generated {len(df)} bars")

    # Run backtest with realistic spread simulation
    logger.info("Running backtest with bid/ask spread simulation...")
    bt = Backtester(
        df,
        config,
        initial_capital=100000,
        simulate_spread=True,
        spread_bps=5.0  # 5 basis points = 0.05% typical spread
    )
    result = bt.run()

    # Print results
    print("\n" + "="*50)
    print("BACKTEST RESULTS (Synthetic SPY Data)")
    print("="*50)
    print(f"Total Return:    {result.total_return*100:.2f}%")
    print(f"Sharpe Ratio:    {result.sharpe_ratio:.2f}")
    print(f"Max Drawdown:    {result.max_drawdown*100:.2f}%")
    print(f"Win Rate:        {result.win_rate*100:.1f}%")
    print(f"Profit Factor:   {result.profit_factor:.2f}")
    print(f"Total Trades:    {result.total_trades}")
    print(f"Avg Trade P&L:   ${result.avg_trade_pnl:.2f}")
    print(f"Avg Bars Held:   {result.avg_bars_held:.1f}")
    print("="*50)

    # Show sample trades
    if result.trades:
        print(f"\nFirst 5 trades:")
        for i, trade in enumerate(result.trades[:5]):
            print(f"  {i+1}. {trade['side'].name}: Entry=${trade['entry']:.2f}, "
                  f"Exit=${trade['exit']:.2f}, PnL=${trade['pnl']:.2f}, "
                  f"Reason={trade['reason']}")

    print(f"\nFinal Equity: ${result.equity_curve.iloc[-1]:.2f}")
