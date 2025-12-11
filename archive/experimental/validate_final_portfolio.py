#!/usr/bin/env python3
"""
Final validation of the profitable symbols portfolio.
Comprehensive Monte Carlo simulation and statistics.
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

# Import profitable symbols
from profitable_symbols import PROFITABLE_SYMBOLS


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


def run_monte_carlo(trades: list, n_simulations: int = 10000) -> dict:
    """Comprehensive Monte Carlo simulation - using additive returns (not compound)"""
    if not trades or len(trades) < 5:
        return {'p_positive': 0, 'median': 0, 'message': 'Not enough trades'}

    # Use actual dollar P/L, normalized to position size
    # This gives us expected return per trade cycle
    pnl_pcts = [t['option_pnl_pct'] for t in trades]
    n_trades = len(pnl_pcts)

    results = []
    for _ in range(n_simulations):
        sampled = np.random.choice(pnl_pcts, size=n_trades, replace=True)
        # Use ADDITIVE returns (more realistic for fixed position sizing)
        total_return = np.sum(sampled) / n_trades  # Average return per trade
        results.append(total_return)

    results = np.array(results)

    return {
        'mean': np.mean(results),
        'std': np.std(results),
        'median': np.median(results),
        'p1': np.percentile(results, 1),
        'p5': np.percentile(results, 5),
        'p10': np.percentile(results, 10),
        'p25': np.percentile(results, 25),
        'p75': np.percentile(results, 75),
        'p90': np.percentile(results, 90),
        'p95': np.percentile(results, 95),
        'p99': np.percentile(results, 99),
        'p_positive': np.mean(results > 0),
        'p_negative': np.mean(results < 0),
        'worst': np.min(results),
        'best': np.max(results),
        'sharpe': np.mean(results) / np.std(results) if np.std(results) > 0 else 0
    }


def main():
    print("=" * 80)
    print("FINAL PORTFOLIO VALIDATION")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print(f"Validating {len(PROFITABLE_SYMBOLS)} profitable symbols...")
    print()

    client = StockHistoricalDataClient(
        api_key=os.getenv('ALPACA_API_KEY'),
        secret_key=os.getenv('ALPACA_SECRET_KEY')
    )

    all_trades = []
    symbol_stats = []

    for i, symbol in enumerate(PROFITABLE_SYMBOLS):
        print(f"[{i+1}/{len(PROFITABLE_SYMBOLS)}] {symbol}...", end=" ")

        df = fetch_stock(symbol, client, days=30)
        if df.empty or len(df) < 500:
            print("SKIPPED")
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

        trades = results.get('trades', [])
        all_trades.extend(trades)

        symbol_stats.append({
            'symbol': symbol,
            'trades': results['total_trades'],
            'win_rate': results['win_rate'],
            'return': results['total_return'],
            'pnl': results['total_pnl'],
            'max_dd': results['max_dd']
        })

        print(f"{results['total_trades']} trades, {results['win_rate']*100:.0f}% win, {results['total_return']*100:.1f}%")

    print("\n" + "=" * 80)
    print("COMBINED PORTFOLIO STATISTICS")
    print("=" * 80)

    df_stats = pd.DataFrame(symbol_stats)

    print(f"\nSymbols in portfolio: {len(df_stats)}")
    print(f"Total trades (30 days): {df_stats['trades'].sum()}")
    print(f"Expected trades per day: {df_stats['trades'].sum() / 30:.1f}")
    print(f"Expected trades per hour (6.5h market): {df_stats['trades'].sum() / 30 / 6.5:.1f}")

    print(f"\nAggregate Performance:")
    print(f"  Combined Win Rate: {len([t for t in all_trades if t['pnl'] > 0]) / len(all_trades) * 100:.1f}%")
    print(f"  Total P/L: ${sum(t['pnl'] for t in all_trades):.2f}")
    print(f"  Average Return per Symbol: {df_stats['return'].mean() * 100:.2f}%")

    wins = [t for t in all_trades if t['pnl'] > 0]
    losses = [t for t in all_trades if t['pnl'] <= 0]
    if wins and losses:
        print(f"  Avg Win: ${np.mean([t['pnl'] for t in wins]):.2f} ({np.mean([t['option_pnl_pct'] for t in wins])*100:.1f}%)")
        print(f"  Avg Loss: ${np.mean([t['pnl'] for t in losses]):.2f} ({np.mean([t['option_pnl_pct'] for t in losses])*100:.1f}%)")
        print(f"  Profit Factor: {sum(t['pnl'] for t in wins) / abs(sum(t['pnl'] for t in losses)):.2f}")

    print("\n" + "=" * 80)
    print("EXIT REASON ANALYSIS")
    print("=" * 80)

    by_exit = {}
    for t in all_trades:
        reason = t['exit_reason']
        if reason not in by_exit:
            by_exit[reason] = {'count': 0, 'wins': 0, 'pnl': 0}
        by_exit[reason]['count'] += 1
        if t['pnl'] > 0:
            by_exit[reason]['wins'] += 1
        by_exit[reason]['pnl'] += t['pnl']

    print(f"\n{'Exit Reason':<12} {'Count':>8} {'Win Rate':>10} {'Total P/L':>12}")
    print("-" * 50)
    for reason, stats in sorted(by_exit.items(), key=lambda x: x[1]['pnl'], reverse=True):
        wr = stats['wins'] / stats['count'] * 100 if stats['count'] > 0 else 0
        print(f"{reason:<12} {stats['count']:>8} {wr:>9.0f}% ${stats['pnl']:>10.2f}")

    print("\n" + "=" * 80)
    print("MONTE CARLO SIMULATION (10,000 iterations)")
    print("=" * 80)

    mc = run_monte_carlo(all_trades, n_simulations=10000)

    print(f"\nReturn Distribution:")
    print(f"  Mean Return: {mc['mean']*100:.2f}%")
    print(f"  Std Dev: {mc['std']*100:.2f}%")
    print(f"  Median Return: {mc['median']*100:.2f}%")

    print(f"\nPercentile Distribution:")
    print(f"  1st Percentile (worst 1%): {mc['p1']*100:.2f}%")
    print(f"  5th Percentile: {mc['p5']*100:.2f}%")
    print(f"  10th Percentile: {mc['p10']*100:.2f}%")
    print(f"  25th Percentile: {mc['p25']*100:.2f}%")
    print(f"  50th Percentile (median): {mc['median']*100:.2f}%")
    print(f"  75th Percentile: {mc['p75']*100:.2f}%")
    print(f"  90th Percentile: {mc['p90']*100:.2f}%")
    print(f"  95th Percentile: {mc['p95']*100:.2f}%")
    print(f"  99th Percentile (best 1%): {mc['p99']*100:.2f}%")

    print(f"\nRisk Metrics:")
    print(f"  Worst Case (min): {mc['worst']*100:.2f}%")
    print(f"  Best Case (max): {mc['best']*100:.2f}%")
    print(f"  P(Positive Return): {mc['p_positive']*100:.1f}%")
    print(f"  P(Negative Return): {mc['p_negative']*100:.1f}%")
    print(f"  Sharpe Ratio: {mc['sharpe']:.2f}")

    # Final Grade
    print("\n" + "=" * 80)
    print("FINAL ASSESSMENT")
    print("=" * 80)

    if mc['p_positive'] >= 0.65 and mc['median'] > 0.05:
        grade = "A+"
        verdict = "EXCELLENT - High confidence profitable strategy"
    elif mc['p_positive'] >= 0.60 and mc['median'] > 0:
        grade = "A"
        verdict = "VERY GOOD - Statistically profitable"
    elif mc['p_positive'] >= 0.55 and mc['median'] > 0:
        grade = "B+"
        verdict = "GOOD - Likely profitable with proper execution"
    elif mc['p_positive'] >= 0.50 and mc['mean'] > 0:
        grade = "B"
        verdict = "PROMISING - Positive expectancy"
    elif mc['p_positive'] >= 0.45:
        grade = "C"
        verdict = "MARGINAL - May be profitable but risky"
    else:
        grade = "F"
        verdict = "NOT RECOMMENDED - Negative expectancy"

    print(f"\n  GRADE: {grade}")
    print(f"  VERDICT: {verdict}")
    print(f"\n  Probability of profit: {mc['p_positive']*100:.1f}%")
    print(f"  Expected return (median): {mc['median']*100:.2f}%")

    # Save final results
    final_report = {
        'timestamp': str(datetime.now()),
        'symbols': PROFITABLE_SYMBOLS,
        'portfolio_stats': {
            'total_symbols': len(df_stats),
            'total_trades_30d': int(df_stats['trades'].sum()),
            'trades_per_day': float(df_stats['trades'].sum() / 30),
            'combined_win_rate': float(len(wins) / len(all_trades)),
            'total_pnl': float(sum(t['pnl'] for t in all_trades)),
            'avg_return_per_symbol': float(df_stats['return'].mean())
        },
        'monte_carlo': {
            'n_simulations': 10000,
            'mean_return': float(mc['mean']),
            'median_return': float(mc['median']),
            'std_dev': float(mc['std']),
            'p_positive': float(mc['p_positive']),
            'p5': float(mc['p5']),
            'p95': float(mc['p95']),
            'sharpe': float(mc['sharpe'])
        },
        'grade': grade,
        'verdict': verdict
    }

    with open('final_portfolio_report.json', 'w') as f:
        json.dump(final_report, f, indent=2)

    print(f"\n\nFull report saved to final_portfolio_report.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
