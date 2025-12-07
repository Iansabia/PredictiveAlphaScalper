"""
Analyze actual trade behavior to understand why some assets fail.
"""
import yaml
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.utils.logger import setup_logger

load_dotenv()

# Load config
with open('config/settings.yaml') as f:
    config = yaml.safe_load(f)

client = AlpacaClient()
logger = setup_logger()

# Test on AMC (worst performer) and AFRM (best performer)
symbols = ['AMC', 'AFRM']

for symbol in symbols:
    print(f"\n{'='*80}")
    print(f"TRADE ANALYSIS: {symbol}")
    print(f"{'='*80}")

    df = client.get_bars(symbol, timeframe="1Min", limit=2000)

    # Run backtest
    bt = Backtester(df, config, initial_capital=100000, commission=0.0)
    result = bt.run()

    # Analyze trades
    trades = result.trades
    if not trades:
        print("No trades to analyze")
        continue

    # Convert to dataframe
    trades_df = pd.DataFrame(trades)

    print(f"\nTotal trades: {len(trades_df)}")
    print(f"Win rate: {result.win_rate*100:.1f}%")
    print(f"Profit factor: {result.profit_factor:.2f}")

    # PnL distribution
    print(f"\n--- PnL Distribution ---")
    print(f"Mean PnL: ${trades_df['pnl'].mean():.2f}")
    print(f"Median PnL: ${trades_df['pnl'].median():.2f}")
    print(f"Std PnL: ${trades_df['pnl'].std():.2f}")
    print(f"Max Win: ${trades_df['pnl'].max():.2f}")
    print(f"Max Loss: ${trades_df['pnl'].min():.2f}")

    # Win/loss analysis
    wins = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] < 0]

    print(f"\n--- Win/Loss Analysis ---")
    print(f"Avg Win: ${wins['pnl'].mean():.2f}" if len(wins) > 0 else "Avg Win: N/A")
    print(f"Avg Loss: ${losses['pnl'].mean():.2f}" if len(losses) > 0 else "Avg Loss: N/A")

    if len(wins) > 0 and len(losses) > 0:
        win_loss_ratio = abs(wins['pnl'].mean() / losses['pnl'].mean())
        print(f"Win/Loss Ratio: {win_loss_ratio:.2f}")

    # Hold time analysis
    if 'bars_held' in trades_df.columns:
        print(f"\n--- Hold Time Analysis ---")
        print(f"Avg bars held: {trades_df['bars_held'].mean():.1f}")
        print(f"Max bars held: {trades_df['bars_held'].max()}")

    # Exit reason analysis
    if 'exit_reason' in trades_df.columns:
        print(f"\n--- Exit Reasons ---")
        exit_reasons = trades_df['exit_reason'].value_counts()
        for reason, count in exit_reasons.items():
            reason_trades = trades_df[trades_df['exit_reason'] == reason]
            avg_pnl = reason_trades['pnl'].mean()
            print(f"  {reason}: {count} trades, avg PnL: ${avg_pnl:.2f}")

    # Direction analysis
    if 'side' in trades_df.columns:
        print(f"\n--- Direction Analysis ---")
        for side in trades_df['side'].unique():
            side_trades = trades_df[trades_df['side'] == side]
            side_wins = len(side_trades[side_trades['pnl'] > 0])
            side_pnl = side_trades['pnl'].sum()
            print(f"  {side}: {len(side_trades)} trades, {side_wins} wins ({side_wins/len(side_trades)*100:.1f}%), total PnL: ${side_pnl:.2f}")

    # Time of day analysis (if timestamps available)
    if 'entry_time' in trades_df.columns:
        trades_df['hour'] = pd.to_datetime(trades_df['entry_time']).dt.hour
        print(f"\n--- Time Analysis ---")
        hourly = trades_df.groupby('hour').agg({
            'pnl': ['count', 'sum', 'mean']
        }).round(2)
        hourly.columns = ['trades', 'total_pnl', 'avg_pnl']
        print(hourly[hourly['trades'] > 5])

print("\n" + "="*80)
print("CONCLUSION")
print("="*80)
