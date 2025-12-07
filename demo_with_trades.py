"""
Demonstrate the strategy generating actual trades with favorable synthetic data.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.backtest import Backtester
from src.utils.logger import setup_logger

def generate_tradeable_data(n_bars=500, base_price=450):
    """Generate synthetic data designed to trigger strategy entries."""
    np.random.seed(123)  # Different seed for different patterns

    timestamps = [datetime.now() - timedelta(minutes=n_bars-i) for i in range(n_bars)]
    close = np.zeros(n_bars)
    close[0] = base_price

    for i in range(1, n_bars):
        # Create clear trends with reversals to trigger entries
        cycle_position = (i % 50) / 50.0

        if cycle_position < 0.3:  # Downtrend
            drift = -0.0005
            vol = 0.0015
        elif cycle_position < 0.4:  # Reversal up (trigger long entries)
            drift = 0.001
            vol = 0.002
        elif cycle_position < 0.7:  # Uptrend
            drift = 0.0005
            vol = 0.0015
        else:  # Reversal down (trigger short entries)
            drift = -0.001
            vol = 0.002

        close[i] = close[i-1] * (1 + drift + np.random.randn() * vol)

    # Generate OHLCV
    bar_vol = 0.0012
    high = close * (1 + np.abs(np.random.randn(n_bars)) * bar_vol)
    low = close * (1 - np.abs(np.random.randn(n_bars)) * bar_vol)
    open_price = close + np.random.randn(n_bars) * bar_vol * close
    volume = np.random.randint(500000, 2000000, n_bars)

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

    # Generate tradeable data
    logger.info("Generating synthetic SPY data with clear trend patterns...")
    df = generate_tradeable_data(n_bars=500, base_price=450)
    logger.info(f"Generated {len(df)} bars")

    # Run backtest
    logger.info("Running backtest...")
    bt = Backtester(df, config, initial_capital=100000, commission=1.0)
    result = bt.run()

    # Print results
    print("\n" + "="*60)
    print("BACKTEST RESULTS - Strategy Demonstration")
    print("="*60)
    print(f"Total Return:    {result.total_return*100:>8.2f}%")
    print(f"Sharpe Ratio:    {result.sharpe_ratio:>8.2f}")
    print(f"Max Drawdown:    {result.max_drawdown*100:>8.2f}%")
    print(f"Win Rate:        {result.win_rate*100:>8.1f}%")
    print(f"Profit Factor:   {result.profit_factor:>8.2f}")
    print(f"Total Trades:    {result.total_trades:>8}")
    print(f"Avg Trade P&L:   ${result.avg_trade_pnl:>7.2f}")
    print(f"Avg Bars Held:   {result.avg_bars_held:>8.1f}")
    print(f"Final Equity:    ${result.equity_curve.iloc[-1]:>7.2f}")
    print("="*60)

    # Show all trades
    if result.trades:
        print(f"\nAll {len(result.trades)} Trades:")
        for i, trade in enumerate(result.trades):
            pnl_symbol = "📈" if trade['pnl'] > 0 else "📉"
            print(f"  {i+1:2d}. {pnl_symbol} {str(trade['side'].name):5s}: "
                  f"Entry=${trade['entry']:7.2f}, Exit=${trade['exit']:7.2f}, "
                  f"PnL=${trade['pnl']:7.2f} ({trade['bars_held']:2d} bars) - {trade['reason']}")

        # Calculate some stats
        pnls = [t['pnl'] for t in result.trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p <= 0]

        print(f"\nTrade Statistics:")
        print(f"  Winners: {len(winners)} (Avg: ${np.mean(winners):.2f})" if winners else "  Winners: 0")
        print(f"  Losers:  {len(losers)} (Avg: ${np.mean(losers):.2f})" if losers else "  Losers: 0")
        print(f"  Largest Win:  ${max(pnls):.2f}")
        print(f"  Largest Loss: ${min(pnls):.2f}")
    else:
        print("\n⚠ No trades generated - strategy conditions not met")
