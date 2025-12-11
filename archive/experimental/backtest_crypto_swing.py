#!/usr/bin/env python3
"""
Backtest crypto swing strategy on 1-hour bars.
Find profitable cryptos for 24/7 trading with real gains.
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

from src.strategy.crypto_swing import CryptoSwingTrader, CryptoSwingBacktester

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame


# All cryptos to test
CRYPTO_SYMBOLS = [
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'DOGE/USD', 'AVAX/USD',
    'LINK/USD', 'LTC/USD', 'BCH/USD', 'UNI/USD', 'AAVE/USD',
    'DOT/USD', 'SHIB/USD', 'XRP/USD', 'CRV/USD', 'SUSHI/USD',
    'GRT/USD', 'BAT/USD', 'XTZ/USD',
]


def fetch_crypto_hourly(symbol: str, client: CryptoHistoricalDataClient, days: int = 30) -> pd.DataFrame:
    """Fetch 1-hour bars for crypto"""
    try:
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Hour,
            start=datetime.now() - timedelta(days=days),
            end=datetime.now()
        )
        bars = client.get_crypto_bars(request)

        if symbol not in bars.data or len(bars.data[symbol]) == 0:
            return pd.DataFrame()

        df = pd.DataFrame([{
            'timestamp': b.timestamp,
            'open': b.open,
            'high': b.high,
            'low': b.low,
            'close': b.close,
            'volume': b.volume
        } for b in bars.data[symbol]])

        df.set_index('timestamp', inplace=True)
        return df

    except Exception as e:
        print(f"Error fetching {symbol}: {e}")
        return pd.DataFrame()


def run_monte_carlo(trades: list, n_simulations: int = 10000) -> dict:
    """Monte Carlo simulation"""
    if not trades or len(trades) < 3:
        return {'p_positive': 0, 'median': 0, 'mean': 0, 'std': 0, 'sharpe': 0}

    pnl_pcts = [t['pnl_pct'] for t in trades]
    n_trades = len(pnl_pcts)

    results = []
    for _ in range(n_simulations):
        sampled = np.random.choice(pnl_pcts, size=n_trades, replace=True)
        total_return = np.sum(sampled)  # Additive for swing trades
        results.append(total_return)

    results = np.array(results)
    std = np.std(results)

    return {
        'p_positive': np.mean(results > 0),
        'median': np.median(results),
        'mean': np.mean(results),
        'std': std,
        'p5': np.percentile(results, 5),
        'p95': np.percentile(results, 95),
        'sharpe': np.mean(results) / std if std > 0 else 0
    }


def main():
    print("=" * 80)
    print("CRYPTO SWING TRADER BACKTEST - 1 HOUR BARS")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print(f"Testing {len(CRYPTO_SYMBOLS)} crypto symbols on 30 days of hourly data...")
    print()

    client = CryptoHistoricalDataClient()

    all_results = []

    for i, symbol in enumerate(CRYPTO_SYMBOLS):
        print(f"[{i+1}/{len(CRYPTO_SYMBOLS)}] {symbol}...", end=" ")

        df = fetch_crypto_hourly(symbol, client, days=30)
        if df.empty or len(df) < 200:
            print("SKIPPED (insufficient data)")
            continue

        bt = CryptoSwingBacktester(
            initial_capital=10000,
            position_size_pct=0.20,
            commission_pct=0.001
        )

        results = bt.backtest(df, symbol)

        if results['total_trades'] == 0:
            print("SKIPPED (no trades)")
            continue

        # Monte Carlo
        mc = run_monte_carlo(results.get('trades', []))

        result = {
            'symbol': symbol,
            'trades': results['total_trades'],
            'win_rate': results['win_rate'],
            'return': results['total_return'],
            'pnl': results['total_pnl'],
            'max_dd': results['max_dd'],
            'profit_factor': results['profit_factor'],
            'avg_hold': results['avg_bars_held'],
            'mc_p_positive': mc['p_positive'],
            'mc_median': mc['median'],
            'mc_sharpe': mc['sharpe']
        }
        all_results.append(result)

        status = "✓ PROFIT" if results['total_return'] > 0 else "✗ LOSS"
        print(f"{results['total_trades']} trades, {results['win_rate']*100:.0f}% win, {results['total_return']*100:.1f}% return [{status}]")

    # Results
    df_results = pd.DataFrame(all_results)

    if len(df_results) == 0:
        print("\nNo results!")
        return

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    profitable = df_results[df_results['return'] > 0]
    print(f"\nTotal cryptos tested: {len(df_results)}")
    print(f"Profitable: {len(profitable)} ({len(profitable)/len(df_results)*100:.0f}%)")
    print(f"Total trades: {df_results['trades'].sum()}")

    print("\n" + "=" * 80)
    print("ALL RESULTS (sorted by return)")
    print("=" * 80)

    df_sorted = df_results.sort_values('return', ascending=False)
    print(f"\n{'Symbol':<12} {'Trades':>6} {'Win%':>6} {'Return':>8} {'P/L':>10} {'AvgHold':>8} {'MC P(+)':>8} {'PF':>6}")
    print("-" * 80)

    for _, row in df_sorted.iterrows():
        pf = f"{row['profit_factor']:.2f}" if row['profit_factor'] < 100 else "∞"
        print(f"{row['symbol']:<12} {row['trades']:>6} {row['win_rate']*100:>5.0f}% {row['return']*100:>7.1f}% ${row['pnl']:>8.2f} {row['avg_hold']:>7.1f}h {row['mc_p_positive']*100:>7.0f}% {pf:>6}")

    # Recommended cryptos
    recommended = df_results[(df_results['mc_p_positive'] >= 0.55) & (df_results['return'] > 0)]
    recommended = recommended.sort_values('return', ascending=False)

    print("\n" + "=" * 80)
    print(f"RECOMMENDED FOR LIVE TRADING ({len(recommended)} cryptos)")
    print("=" * 80)

    if len(recommended) > 0:
        symbols = recommended['symbol'].tolist()
        print(f"\n{', '.join(symbols)}")

        total_trades = recommended['trades'].sum()
        avg_return = recommended['return'].mean()
        avg_win = recommended['win_rate'].mean()
        total_pnl = recommended['pnl'].sum()

        print(f"\nCombined Stats (30 days):")
        print(f"  Total Trades: {total_trades}")
        print(f"  Avg Win Rate: {avg_win*100:.1f}%")
        print(f"  Avg Return: {avg_return*100:.2f}%")
        print(f"  Total P/L: ${total_pnl:.2f}")
        print(f"  Trades per day: ~{total_trades/30:.1f}")

        # Save
        output = {
            'symbols': symbols,
            'generated': str(datetime.now()),
            'timeframe': '1H',
            'strategy': 'swing',
            'stats': {
                'total_symbols': len(symbols),
                'total_trades_30d': int(total_trades),
                'avg_win_rate': float(avg_win),
                'avg_return': float(avg_return),
                'total_pnl': float(total_pnl)
            }
        }

        with open('profitable_cryptos.json', 'w') as f:
            json.dump(output, f, indent=2)

        with open('profitable_cryptos.py', 'w') as f:
            f.write("# Auto-generated list of profitable crypto swing trading symbols\n")
            f.write(f"# Generated: {datetime.now()}\n")
            f.write(f"# Timeframe: 1 Hour bars\n")
            f.write(f"# Strategy: Swing (momentum breakout + mean reversion)\n\n")
            f.write("PROFITABLE_CRYPTOS = [\n")
            for sym in symbols:
                f.write(f"    '{sym}',\n")
            f.write("]\n")

        print(f"\nSaved to profitable_cryptos.py")

    else:
        # If no cryptos meet strict criteria, show best performers anyway
        print("\nNo cryptos met strict criteria. Best performers:")
        best = df_results.nlargest(5, 'return')
        for _, row in best.iterrows():
            print(f"  {row['symbol']}: {row['return']*100:.1f}% return, {row['win_rate']*100:.0f}% win rate")

    print("\n" + "=" * 80)
    print("BACKTEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
