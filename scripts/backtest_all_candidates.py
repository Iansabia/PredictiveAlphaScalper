#!/usr/bin/env python3
"""
Backtest options scalper on all candidate symbols.
Filter to only profitable ones.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
import json
load_dotenv()

from src.strategy.options_scalper import OptionsScalper, OptionsScalpBacktester

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit

# Import candidate symbols
from scalp_candidates import SCALP_SYMBOLS


def fetch_stock(symbol: str, client: StockHistoricalDataClient, days: int = 30) -> pd.DataFrame:
    """Fetch stock data - 5-minute bars"""
    try:
        tf = TF(5, TimeFrameUnit.Minute)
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
    except Exception as e:
        print(f"Error fetching {symbol}: {e}")
        return pd.DataFrame()


def run_monte_carlo(trades: list, n_simulations: int = 5000) -> dict:
    """Quick Monte Carlo simulation"""
    if not trades or len(trades) < 5:
        return {'p_positive': 0, 'median': 0}

    pnl_pcts = [t['option_pnl_pct'] for t in trades]
    n_trades = len(pnl_pcts)

    results = []
    for _ in range(n_simulations):
        sampled = np.random.choice(pnl_pcts, size=n_trades, replace=True)
        total_return = np.prod(1 + np.array(sampled)) - 1
        results.append(total_return)

    results = np.array(results)
    return {
        'p_positive': np.mean(results > 0),
        'median': np.median(results),
        'mean': np.mean(results),
        'p5': np.percentile(results, 5),
        'p95': np.percentile(results, 95)
    }


def main():
    print("=" * 80)
    print("OPTIONS SCALPER - COMPREHENSIVE BACKTEST")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print(f"Testing {len(SCALP_SYMBOLS)} candidate symbols...")
    print()

    client = StockHistoricalDataClient(
        api_key=os.getenv('ALPACA_API_KEY'),
        secret_key=os.getenv('ALPACA_SECRET_KEY')
    )

    all_results = []

    for i, symbol in enumerate(SCALP_SYMBOLS):
        print(f"[{i+1}/{len(SCALP_SYMBOLS)}] {symbol}...", end=" ")

        df = fetch_stock(symbol, client, days=30)
        if df.empty or len(df) < 500:
            print("SKIPPED (no data)")
            continue

        bt = OptionsScalpBacktester(
            initial_capital=10000,
            position_size_pct=0.05,
            commission=0.65
        )
        results = bt.backtest(df, symbol)

        if results['total_trades'] == 0:
            print("SKIPPED (no trades)")
            continue

        # Quick Monte Carlo
        mc = run_monte_carlo(results.get('trades', []))

        result = {
            'symbol': symbol,
            'trades': results['total_trades'],
            'win_rate': results['win_rate'],
            'return': results['total_return'],
            'pnl': results['total_pnl'],
            'max_dd': results['max_dd'],
            'profit_factor': results['profit_factor'],
            'mc_p_positive': mc['p_positive'],
            'mc_median': mc['median']
        }
        all_results.append(result)

        status = "PROFIT" if results['total_return'] > 0 else "LOSS"
        print(f"{results['total_trades']} trades, {results['win_rate']*100:.0f}% win, {results['total_return']*100:.1f}% return [{status}]")

    # Convert to DataFrame
    df_results = pd.DataFrame(all_results)

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    print(f"\nTotal symbols tested: {len(df_results)}")
    print(f"Total trades: {df_results['trades'].sum()}")

    # Filter profitable
    profitable = df_results[df_results['return'] > 0]
    print(f"\nProfitable symbols: {len(profitable)} ({len(profitable)/len(df_results)*100:.0f}%)")

    # Filter by Monte Carlo
    mc_viable = df_results[df_results['mc_p_positive'] >= 0.5]
    print(f"Monte Carlo viable (>=50% P(+)): {len(mc_viable)}")

    # Best performers
    print("\n" + "=" * 80)
    print("TOP 20 PERFORMERS (by return)")
    print("=" * 80)

    top = df_results.nlargest(20, 'return')
    print(f"\n{'Symbol':<8} {'Trades':>7} {'Win%':>6} {'Return':>8} {'P/L':>10} {'MC P(+)':>8} {'Grade':<12}")
    print("-" * 70)

    for _, row in top.iterrows():
        if row['mc_p_positive'] >= 0.6 and row['return'] > 0:
            grade = "A-TRADE"
        elif row['mc_p_positive'] >= 0.5 and row['return'] > 0:
            grade = "B-PROMISING"
        elif row['return'] > 0:
            grade = "C-MARGINAL"
        else:
            grade = "F-AVOID"

        print(f"{row['symbol']:<8} {row['trades']:>7} {row['win_rate']*100:>5.0f}% {row['return']*100:>7.1f}% ${row['pnl']:>8.2f} {row['mc_p_positive']*100:>7.0f}% {grade:<12}")

    # Grade A symbols (most reliable)
    grade_a = df_results[(df_results['mc_p_positive'] >= 0.55) & (df_results['return'] > 0)]
    grade_a = grade_a.sort_values('return', ascending=False)

    print("\n" + "=" * 80)
    print(f"GRADE A/B SYMBOLS ({len(grade_a)} total) - Recommended for trading")
    print("=" * 80)

    if len(grade_a) > 0:
        symbols_to_trade = grade_a['symbol'].tolist()
        print(f"\n{', '.join(symbols_to_trade)}")

        # Calculate combined stats
        total_pnl = grade_a['pnl'].sum()
        avg_return = grade_a['return'].mean()
        avg_win_rate = grade_a['win_rate'].mean()
        total_trades = grade_a['trades'].sum()

        print(f"\nCombined Stats:")
        print(f"  Total Trades: {total_trades}")
        print(f"  Avg Win Rate: {avg_win_rate*100:.1f}%")
        print(f"  Avg Return: {avg_return*100:.2f}%")
        print(f"  Total P/L: ${total_pnl:.2f}")

        # Expected trades per day
        trades_per_symbol_per_day = total_trades / len(grade_a) / 30  # 30 days of data
        total_daily_trades = trades_per_symbol_per_day * len(grade_a)
        print(f"  Expected trades/day (all symbols): ~{total_daily_trades:.0f}")

        # Save to file
        output = {
            'symbols': symbols_to_trade,
            'generated': str(datetime.now()),
            'stats': {
                'total_symbols': len(symbols_to_trade),
                'total_trades_30d': int(total_trades),
                'avg_win_rate': float(avg_win_rate),
                'avg_return': float(avg_return),
                'total_pnl': float(total_pnl),
                'expected_daily_trades': float(total_daily_trades)
            }
        }

        with open('profitable_symbols.json', 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nSaved {len(symbols_to_trade)} symbols to profitable_symbols.json")

        # Save as Python file
        with open('profitable_symbols.py', 'w') as f:
            f.write("# Auto-generated list of profitable scalping symbols\n")
            f.write(f"# Generated: {datetime.now()}\n")
            f.write(f"# Criteria: Monte Carlo P(+) >= 55%, positive return\n\n")
            f.write("PROFITABLE_SYMBOLS = [\n")
            for sym in symbols_to_trade:
                f.write(f"    '{sym}',\n")
            f.write("]\n")
        print(f"Saved Python list to profitable_symbols.py")

    else:
        print("\nNo Grade A/B symbols found. Strategy may need adjustment.")

    # Worst performers (to avoid)
    print("\n" + "=" * 80)
    print("BOTTOM 10 PERFORMERS (AVOID THESE)")
    print("=" * 80)

    bottom = df_results.nsmallest(10, 'return')
    print(f"\n{'Symbol':<8} {'Trades':>7} {'Win%':>6} {'Return':>8} {'P/L':>10}")
    print("-" * 50)

    for _, row in bottom.iterrows():
        print(f"{row['symbol']:<8} {row['trades']:>7} {row['win_rate']*100:>5.0f}% {row['return']*100:>7.1f}% ${row['pnl']:>8.2f}")

    print("\n" + "=" * 80)
    print("BACKTEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
