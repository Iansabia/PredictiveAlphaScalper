#!/usr/bin/env python3
"""Backtest the Options Scalper"""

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


def main():
    print("=" * 80)
    print("OPTIONS SCALPER BACKTEST (5-min bars, 30 days)")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()
    print("Strategy: Buy ATM calls/puts on RSI extremes + BB touches")
    print("Target: 20% option gain | Stop: 30% loss | Max hold: 30 min")
    print()

    all_results = []

    # Test on volatile stocks with liquid options
    symbols = ['AMD', 'NVDA', 'TSLA', 'AAPL', 'META', 'SPY', 'QQQ']

    for symbol in symbols:
        print(f"\n{'=' * 60}")
        print(f"Testing {symbol}")
        print("=" * 60)

        print(f"Fetching data...", end=" ")
        df = fetch_stock(symbol, days=30)
        if df.empty:
            print("FAILED")
            continue
        print(f"{len(df)} bars")

        bt = OptionsScalpBacktester(
            initial_capital=10000,
            position_size_pct=0.05,
            commission=0.65,
            estimated_delta=0.50
        )
        results = bt.backtest(df, symbol)
        all_results.append(results)

        print(f"\nResults:")
        print(f"  Total Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Total Return: {results['total_return']*100:.2f}%")
        print(f"  Total P/L: ${results['total_pnl']:.2f}")
        print(f"  Avg Win: ${results['avg_win']:.2f} ({results['avg_win_pct']*100:.1f}%)")
        print(f"  Avg Loss: ${results['avg_loss']:.2f} ({results['avg_loss_pct']*100:.1f}%)")
        print(f"  Profit Factor: {results['profit_factor']:.2f}")
        print(f"  Max Drawdown: {results['max_dd']*100:.2f}%")

        if results.get('by_exit_reason'):
            print("  By Exit Reason:")
            for reason, stats in results['by_exit_reason'].items():
                wr = stats['wins']/stats['count'] if stats['count'] else 0
                print(f"    {reason}: {stats['count']} trades, {wr*100:.0f}% win, ${stats['total_pnl']:.2f}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    results_with_trades = [r for r in all_results if r['total_trades'] > 0]
    if results_with_trades:
        print(f"\nTotal Trades: {sum(r['total_trades'] for r in results_with_trades)}")
        print(f"Avg Win Rate: {np.mean([r['win_rate'] for r in results_with_trades])*100:.1f}%")
        print(f"Avg Return: {np.mean([r['total_return'] for r in results_with_trades])*100:.2f}%")
        print(f"Total P/L: ${sum(r['total_pnl'] for r in results_with_trades):.2f}")

        # Best performers
        print("\nBest Performers:")
        sorted_results = sorted(results_with_trades, key=lambda x: x['total_return'], reverse=True)
        for r in sorted_results[:3]:
            print(f"  {r['symbol']}: {r['win_rate']*100:.1f}% win rate, {r['total_return']*100:.2f}% return, ${r['total_pnl']:.2f}")

        # Worst performers
        print("\nWorst Performers:")
        for r in sorted_results[-3:]:
            print(f"  {r['symbol']}: {r['win_rate']*100:.1f}% win rate, {r['total_return']*100:.2f}% return, ${r['total_pnl']:.2f}")


if __name__ == "__main__":
    main()
