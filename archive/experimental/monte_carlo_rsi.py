#!/usr/bin/env python3
"""
Monte Carlo Simulation for RSI Scalper
Tests statistical significance of the strategy's performance
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

from src.strategy.simple_rsi_scalper import SimpleRSIScalper, SimpleRSIBacktester

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit


def fetch_stock(symbol: str, days: int = 30) -> pd.DataFrame:
    """Fetch stock data - 5-minute bars"""
    tf = TF(5, TimeFrameUnit.Minute)

    client = StockHistoricalDataClient(
        api_key=os.getenv('ALPACA_API_KEY'),
        secret_key=os.getenv('ALPACA_SECRET_KEY')
    )
    request = StockBarsRequest(
        symbol_or_symbols=symbol, timeframe=tf,
        start=datetime.now() - timedelta(days=days), end=datetime.now()
    )
    bars = client.get_stock_bars(request)
    if symbol not in bars.data:
        return pd.DataFrame()
    df = pd.DataFrame([{
        'timestamp': b.timestamp, 'open': b.open, 'high': b.high,
        'low': b.low, 'close': b.close, 'volume': b.volume
    } for b in bars.data[symbol]])
    df.set_index('timestamp', inplace=True)
    return df


def run_monte_carlo(trades: list, n_simulations: int = 10000) -> dict:
    """
    Run Monte Carlo simulation by shuffling trade order
    and measuring distribution of outcomes
    """
    if not trades:
        return {'mean': 0, 'std': 0, 'p_positive': 0}

    pnl_pcts = [t['pnl_pct'] for t in trades]
    n_trades = len(pnl_pcts)

    results = []
    for _ in range(n_simulations):
        # Randomly sample trades with replacement
        sampled = np.random.choice(pnl_pcts, size=n_trades, replace=True)
        # Calculate cumulative return
        total_return = np.prod(1 + np.array(sampled)) - 1
        results.append(total_return)

    results = np.array(results)

    return {
        'mean': np.mean(results),
        'std': np.std(results),
        'median': np.median(results),
        'p5': np.percentile(results, 5),
        'p25': np.percentile(results, 25),
        'p75': np.percentile(results, 75),
        'p95': np.percentile(results, 95),
        'p_positive': np.mean(results > 0),
        'p_negative': np.mean(results < 0),
        'worst': np.min(results),
        'best': np.max(results)
    }


def main():
    print("=" * 80)
    print("MONTE CARLO SIMULATION - RSI SCALPER")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()

    # Test on best performers
    symbols = ['AMD', 'NVDA', 'TSLA', 'COIN']

    for symbol in symbols:
        print(f"\n{'=' * 60}")
        print(f"Testing {symbol}")
        print("=" * 60)

        print(f"Fetching 30 days of data...", end=" ")
        df = fetch_stock(symbol, days=30)
        if df.empty:
            print("FAILED")
            continue
        print(f"{len(df)} bars")

        # Run backtest
        bt = SimpleRSIBacktester(
            initial_capital=10000,
            position_size_pct=0.05,
            commission_pct=0.0005
        )
        results = bt.backtest(df, symbol, can_short=True, is_crypto=False)

        print(f"\nBacktest Results:")
        print(f"  Total Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Total Return: {results['total_return']*100:.2f}%")
        print(f"  Avg Win: {results['avg_win_pct']*100:.3f}%")
        print(f"  Avg Loss: {results['avg_loss_pct']*100:.3f}%")

        if results['total_trades'] < 10:
            print("  Not enough trades for Monte Carlo")
            continue

        # Run Monte Carlo
        print(f"\nMonte Carlo Simulation (10,000 iterations):")
        mc = run_monte_carlo(results['trades'])

        print(f"  Mean Return: {mc['mean']*100:.2f}%")
        print(f"  Std Dev: {mc['std']*100:.2f}%")
        print(f"  Median Return: {mc['median']*100:.2f}%")
        print(f"  5th Percentile: {mc['p5']*100:.2f}%")
        print(f"  25th Percentile: {mc['p25']*100:.2f}%")
        print(f"  75th Percentile: {mc['p75']*100:.2f}%")
        print(f"  95th Percentile: {mc['p95']*100:.2f}%")
        print(f"  Best Case: {mc['best']*100:.2f}%")
        print(f"  Worst Case: {mc['worst']*100:.2f}%")
        print(f"  P(Positive): {mc['p_positive']*100:.1f}%")
        print(f"  P(Negative): {mc['p_negative']*100:.1f}%")

        # Grade the strategy
        if mc['p_positive'] > 0.7 and mc['median'] > 0:
            grade = "A - VERY PROMISING"
        elif mc['p_positive'] > 0.55 and mc['median'] > -0.01:
            grade = "B - PROMISING"
        elif mc['p_positive'] > 0.45:
            grade = "C - NEEDS WORK"
        else:
            grade = "F - NOT VIABLE"

        print(f"\n  GRADE: {grade}")

    print("\n" + "=" * 80)
    print("SIMULATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
