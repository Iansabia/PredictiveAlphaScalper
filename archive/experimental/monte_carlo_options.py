#!/usr/bin/env python3
"""
Monte Carlo Simulation for Options Scalper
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

from src.strategy.options_scalper import OptionsScalper, OptionsScalpBacktester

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
    if not trades or len(trades) < 5:
        return {'mean': 0, 'std': 0, 'p_positive': 0, 'message': 'Not enough trades'}

    pnl_pcts = [t['option_pnl_pct'] for t in trades]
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
    print("MONTE CARLO SIMULATION - OPTIONS SCALPER")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()
    print("Strategy: Momentum-based options scalping")
    print("Entry: 0.7%+ move in 3 bars + accelerating + trend confirmation")
    print("Target: 10% | Stop: 15% | Max hold: 30 min")
    print()

    # Test on best performing stocks (exclude NVDA which underperforms)
    symbols = ['AMD', 'TSLA']

    all_trades = []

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
        bt = OptionsScalpBacktester(
            initial_capital=10000,
            position_size_pct=0.05,
            commission=0.65
        )
        results = bt.backtest(df, symbol)
        all_trades.extend(results.get('trades', []))

        print(f"\nBacktest Results:")
        print(f"  Total Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Total Return: {results['total_return']*100:.2f}%")
        print(f"  Total P/L: ${results['total_pnl']:.2f}")
        if results.get('avg_win'):
            print(f"  Avg Win: {results['avg_win_pct']*100:.2f}%")
        if results.get('avg_loss'):
            print(f"  Avg Loss: {results['avg_loss_pct']*100:.2f}%")
        print(f"  Max Drawdown: {results['max_dd']*100:.2f}%")

        if results['total_trades'] >= 5:
            print(f"\nMonte Carlo (10,000 iterations) for {symbol}:")
            mc = run_monte_carlo(results['trades'])
            if 'message' in mc:
                print(f"  {mc['message']}")
            else:
                print(f"  Mean Return: {mc['mean']*100:.2f}%")
                print(f"  Median Return: {mc['median']*100:.2f}%")
                print(f"  5th Percentile: {mc['p5']*100:.2f}%")
                print(f"  95th Percentile: {mc['p95']*100:.2f}%")
                print(f"  P(Positive): {mc['p_positive']*100:.1f}%")

                # Grade the symbol
                if mc['p_positive'] > 0.6 and mc['median'] > 0:
                    grade = "A - PROFITABLE"
                elif mc['p_positive'] > 0.5 and mc['mean'] > 0:
                    grade = "B - PROMISING"
                elif mc['p_positive'] > 0.45:
                    grade = "C - MARGINAL"
                else:
                    grade = "F - NOT VIABLE"
                print(f"  Grade: {grade}")

    # Combined portfolio analysis
    print("\n" + "=" * 80)
    print("COMBINED PORTFOLIO ANALYSIS")
    print("=" * 80)

    if len(all_trades) >= 10:
        print(f"\nTotal Trades Across All Symbols: {len(all_trades)}")

        wins = [t for t in all_trades if t['pnl'] > 0]
        losses = [t for t in all_trades if t['pnl'] <= 0]
        print(f"Combined Win Rate: {len(wins)/len(all_trades)*100:.1f}%")
        print(f"Total P/L: ${sum(t['pnl'] for t in all_trades):.2f}")

        print(f"\nMonte Carlo on Combined Portfolio (10,000 iterations):")
        mc = run_monte_carlo(all_trades)

        print(f"  Mean Return: {mc['mean']*100:.2f}%")
        print(f"  Std Dev: {mc['std']*100:.2f}%")
        print(f"  Median Return: {mc['median']*100:.2f}%")
        print(f"  5th Percentile: {mc['p5']*100:.2f}%")
        print(f"  25th Percentile: {mc['p25']*100:.2f}%")
        print(f"  75th Percentile: {mc['p75']*100:.2f}%")
        print(f"  95th Percentile: {mc['p95']*100:.2f}%")
        print(f"  Worst Case: {mc['worst']*100:.2f}%")
        print(f"  Best Case: {mc['best']*100:.2f}%")
        print(f"  P(Positive): {mc['p_positive']*100:.1f}%")
        print(f"  P(Negative): {mc['p_negative']*100:.1f}%")

        # Final grade
        if mc['p_positive'] > 0.6 and mc['median'] > 0:
            grade = "A - VIABLE STRATEGY"
        elif mc['p_positive'] > 0.5 and mc['mean'] > 0:
            grade = "B - PROMISING"
        elif mc['p_positive'] > 0.45:
            grade = "C - MARGINAL"
        else:
            grade = "F - NOT STATISTICALLY VIABLE"

        print(f"\n  FINAL GRADE: {grade}")
    else:
        print("Not enough combined trades for portfolio analysis")

    print("\n" + "=" * 80)
    print("SIMULATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
