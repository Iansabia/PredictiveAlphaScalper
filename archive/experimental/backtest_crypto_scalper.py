#!/usr/bin/env python3
"""
Backtest crypto scalper on all available Alpaca cryptos.
Find the most profitable ones for 24/7 trading.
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

from src.strategy.crypto_scalper import CryptoScalper, CryptoScalpBacktester

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit


# All cryptos available on Alpaca
CRYPTO_SYMBOLS = [
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'DOGE/USD', 'AVAX/USD',
    'LINK/USD', 'LTC/USD', 'BCH/USD', 'UNI/USD', 'AAVE/USD',
    'DOT/USD', 'SHIB/USD', 'MATIC/USD', 'XRP/USD', 'ALGO/USD',
    'ATOM/USD', 'CRV/USD', 'MKR/USD', 'SUSHI/USD', 'YFI/USD',
    'XLM/USD', 'ETC/USD', 'XTZ/USD', 'BAT/USD', 'GRT/USD',
]


def fetch_crypto(symbol: str, client: CryptoHistoricalDataClient, days: int = 14) -> pd.DataFrame:
    """Fetch crypto data - 5-minute bars"""
    try:
        tf = TF(5, TimeFrameUnit.Minute)
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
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


def run_monte_carlo(trades: list, n_simulations: int = 5000) -> dict:
    """Monte Carlo simulation"""
    if not trades or len(trades) < 3:
        return {'p_positive': 0, 'median': 0, 'mean': 0, 'std': 0, 'p5': 0, 'p95': 0, 'sharpe': 0}

    pnl_pcts = [t['pnl_pct'] for t in trades]
    n_trades = len(pnl_pcts)

    results = []
    for _ in range(n_simulations):
        sampled = np.random.choice(pnl_pcts, size=n_trades, replace=True)
        # Additive returns (not compound)
        total_return = np.sum(sampled) / n_trades
        results.append(total_return)

    results = np.array(results)
    return {
        'p_positive': np.mean(results > 0),
        'median': np.median(results),
        'mean': np.mean(results),
        'std': np.std(results),
        'p5': np.percentile(results, 5),
        'p95': np.percentile(results, 95),
        'sharpe': np.mean(results) / np.std(results) if np.std(results) > 0 else 0
    }


def main():
    print("=" * 80)
    print("CRYPTO SCALPER BACKTEST")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print(f"Testing {len(CRYPTO_SYMBOLS)} crypto symbols...")
    print()

    # No auth needed for crypto data
    client = CryptoHistoricalDataClient()

    all_results = []

    for i, symbol in enumerate(CRYPTO_SYMBOLS):
        print(f"[{i+1}/{len(CRYPTO_SYMBOLS)}] {symbol}...", end=" ")

        df = fetch_crypto(symbol, client, days=14)
        if df.empty or len(df) < 500:
            print("SKIPPED (insufficient data)")
            continue

        # Test both conservative and aggressive
        bt = CryptoScalpBacktester(
            initial_capital=10000,
            position_size_pct=0.10,
            commission_pct=0.001
        )

        # Conservative mode
        results_cons = bt.backtest(df, symbol, aggressive=False)

        # Aggressive mode
        results_agg = bt.backtest(df, symbol, aggressive=True)

        # Use whichever is better
        if results_cons['total_return'] > results_agg['total_return']:
            results = results_cons
            mode = 'conservative'
        else:
            results = results_agg
            mode = 'aggressive'

        if results['total_trades'] == 0:
            print("SKIPPED (no trades)")
            continue

        # Monte Carlo
        mc = run_monte_carlo(results.get('trades', []))

        result = {
            'symbol': symbol,
            'mode': mode,
            'trades': results['total_trades'],
            'win_rate': results['win_rate'],
            'return': results['total_return'],
            'pnl': results['total_pnl'],
            'max_dd': results['max_dd'],
            'profit_factor': results['profit_factor'],
            'mc_p_positive': mc['p_positive'],
            'mc_median': mc['median'],
            'mc_sharpe': mc['sharpe']
        }
        all_results.append(result)

        status = "PROFIT" if results['total_return'] > 0 else "LOSS"
        print(f"{results['total_trades']} trades, {results['win_rate']*100:.0f}% win, {results['total_return']*100:.2f}% [{status}] ({mode})")

    # Convert to DataFrame
    df_results = pd.DataFrame(all_results)

    if len(df_results) == 0:
        print("\nNo results to analyze!")
        return

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    print(f"\nTotal cryptos tested: {len(df_results)}")
    print(f"Total trades: {df_results['trades'].sum()}")

    # Filter profitable
    profitable = df_results[df_results['return'] > 0]
    print(f"\nProfitable cryptos: {len(profitable)} ({len(profitable)/len(df_results)*100:.0f}%)")

    # Filter by Monte Carlo
    mc_viable = df_results[df_results['mc_p_positive'] >= 0.55]
    print(f"Monte Carlo viable (>=55% P(+)): {len(mc_viable)}")

    print("\n" + "=" * 80)
    print("ALL RESULTS (by return)")
    print("=" * 80)

    df_sorted = df_results.sort_values('return', ascending=False)
    print(f"\n{'Symbol':<12} {'Mode':<12} {'Trades':>7} {'Win%':>6} {'Return':>8} {'P/L':>10} {'MC P(+)':>8} {'Sharpe':>7}")
    print("-" * 80)

    for _, row in df_sorted.iterrows():
        print(f"{row['symbol']:<12} {row['mode']:<12} {row['trades']:>7} {row['win_rate']*100:>5.0f}% {row['return']*100:>7.2f}% ${row['pnl']:>8.2f} {row['mc_p_positive']*100:>7.0f}% {row['mc_sharpe']:>6.2f}")

    # Grade A/B symbols
    grade_ab = df_results[(df_results['mc_p_positive'] >= 0.55) & (df_results['return'] > 0)]
    grade_ab = grade_ab.sort_values('return', ascending=False)

    print("\n" + "=" * 80)
    print(f"RECOMMENDED CRYPTOS ({len(grade_ab)} total)")
    print("=" * 80)

    if len(grade_ab) > 0:
        symbols_to_trade = grade_ab['symbol'].tolist()
        modes = {row['symbol']: row['mode'] for _, row in grade_ab.iterrows()}

        print(f"\n{', '.join(symbols_to_trade)}")

        # Combined stats
        total_trades = grade_ab['trades'].sum()
        avg_return = grade_ab['return'].mean()
        avg_win_rate = grade_ab['win_rate'].mean()

        print(f"\nCombined Stats:")
        print(f"  Total Trades (14d): {total_trades}")
        print(f"  Avg Win Rate: {avg_win_rate*100:.1f}%")
        print(f"  Avg Return: {avg_return*100:.2f}%")
        print(f"  Expected trades/day: ~{total_trades / 14:.0f}")

        # Save
        output = {
            'symbols': symbols_to_trade,
            'modes': modes,
            'generated': str(datetime.now()),
            'stats': {
                'total_symbols': len(symbols_to_trade),
                'total_trades_14d': int(total_trades),
                'avg_win_rate': float(avg_win_rate),
                'avg_return': float(avg_return)
            }
        }

        with open('profitable_cryptos.json', 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nSaved to profitable_cryptos.json")

        # Save as Python file
        with open('profitable_cryptos.py', 'w') as f:
            f.write("# Auto-generated list of profitable crypto scalping symbols\n")
            f.write(f"# Generated: {datetime.now()}\n")
            f.write(f"# Criteria: Monte Carlo P(+) >= 55%, positive return\n\n")
            f.write("PROFITABLE_CRYPTOS = [\n")
            for sym in symbols_to_trade:
                f.write(f"    '{sym}',\n")
            f.write("]\n\n")
            f.write("# Recommended mode for each crypto\n")
            f.write("CRYPTO_MODES = {\n")
            for sym, mode in modes.items():
                f.write(f"    '{sym}': '{mode}',\n")
            f.write("}\n")
        print(f"Saved to profitable_cryptos.py")

    else:
        print("\nNo profitable cryptos found with current parameters.")
        print("Try adjusting strategy parameters or using longer backtest period.")

    print("\n" + "=" * 80)
    print("BACKTEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
