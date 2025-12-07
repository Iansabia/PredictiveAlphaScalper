"""
Multi-Period Backtest Validation
Tests strategy across different time periods to ensure robustness.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
import time
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester


def run_multi_period_backtest():
    """Run backtests across multiple time periods."""
    load_dotenv()

    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    client = AlpacaClient()

    # Core assets to test
    assets = ['BTC/USD', 'ETH/USD', 'SOL/USD', 'DOGE/USD']

    # Time periods to test (days ago from now)
    # Each period is ~5000 bars (~3.5 days of 1-min data)
    periods = [
        {'name': 'Recent (0-4 days)', 'start_offset': 0, 'bars': 5000},
        {'name': 'Week 1 (4-8 days)', 'start_offset': 4, 'bars': 5000},
        {'name': 'Week 2 (8-12 days)', 'start_offset': 8, 'bars': 5000},
        {'name': 'Week 3 (12-16 days)', 'start_offset': 12, 'bars': 5000},
        {'name': 'Week 4 (16-20 days)', 'start_offset': 16, 'bars': 5000},
        {'name': 'Month ago (25-29 days)', 'start_offset': 25, 'bars': 5000},
    ]

    INITIAL_CAPITAL = 100000

    all_results = []

    print("\n" + "="*80)
    print("MULTI-PERIOD BACKTEST VALIDATION")
    print(f"Assets: {assets}")
    print(f"Periods: {len(periods)}")
    print("="*80)

    for asset in assets:
        print(f"\n{'='*60}")
        print(f"Testing {asset} across {len(periods)} time periods")
        print("="*60)

        asset_results = []

        for period in periods:
            try:
                # Calculate start date for this period
                # We go back start_offset days, then get bars from there
                start_date = datetime.now() - timedelta(days=period['start_offset'] + 4)

                time.sleep(0.5)  # Rate limit

                df = client.get_bars(
                    asset,
                    timeframe="1Min",
                    limit=period['bars'],
                    start_date=start_date
                )

                # Slice to get the specific period (first N bars from start_date)
                if len(df) > period['bars']:
                    df = df.iloc[:period['bars']]

                if len(df) < config['trading']['warmup_bars']:
                    print(f"  {period['name']}: Insufficient data ({len(df)} bars)")
                    continue

                # Run backtest
                bt = Backtester(df, config, initial_capital=INITIAL_CAPITAL)
                res = bt.run()

                # Buy & hold benchmark
                bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1)

                result = {
                    'asset': asset,
                    'period': period['name'],
                    'start': df.index[0].strftime('%Y-%m-%d'),
                    'end': df.index[-1].strftime('%Y-%m-%d'),
                    'bars': len(df),
                    'total_return': res.total_return,
                    'sharpe': res.sharpe_ratio,
                    'max_dd': res.max_drawdown,
                    'win_rate': res.win_rate,
                    'profit_factor': res.profit_factor,
                    'trades': res.total_trades,
                    'buy_hold': bh_return,
                    'alpha': res.total_return - bh_return
                }

                asset_results.append(result)
                all_results.append(result)

                # Print result
                status = "✅" if res.total_return > 0 else "⚠️" if res.total_return > -0.02 else "❌"
                beat_bh = "📈" if result['alpha'] > 0 else "📉"
                print(f"  {status} {period['name']}: Return={res.total_return*100:+.2f}% | "
                      f"Sharpe={res.sharpe_ratio:.2f} | Trades={res.total_trades} | "
                      f"Alpha={result['alpha']*100:+.2f}% {beat_bh}")

            except Exception as e:
                print(f"  ❌ {period['name']}: Error - {e}")

        # Summary for this asset
        if asset_results:
            returns = [r['total_return'] for r in asset_results]
            alphas = [r['alpha'] for r in asset_results]
            sharpes = [r['sharpe'] for r in asset_results]

            print(f"\n  📊 {asset} SUMMARY:")
            print(f"     Periods Tested: {len(asset_results)}")
            print(f"     Profitable Periods: {sum(1 for r in returns if r > 0)}/{len(returns)}")
            print(f"     Beat B&H: {sum(1 for a in alphas if a > 0)}/{len(alphas)}")
            print(f"     Avg Return: {np.mean(returns)*100:+.2f}% (std: {np.std(returns)*100:.2f}%)")
            print(f"     Avg Sharpe: {np.mean(sharpes):.2f}")
            print(f"     Avg Alpha: {np.mean(alphas)*100:+.2f}%")

    # Overall summary
    print("\n" + "="*80)
    print("OVERALL MULTI-PERIOD SUMMARY")
    print("="*80)

    if all_results:
        df_results = pd.DataFrame(all_results)

        # By asset
        print("\n📊 BY ASSET:")
        for asset in assets:
            asset_df = df_results[df_results['asset'] == asset]
            if len(asset_df) > 0:
                profitable = (asset_df['total_return'] > 0).sum()
                beat_bh = (asset_df['alpha'] > 0).sum()
                avg_ret = asset_df['total_return'].mean() * 100
                avg_sharpe = asset_df['sharpe'].mean()
                consistency = profitable / len(asset_df) * 100

                status = "✅" if consistency >= 60 else "⚠️" if consistency >= 40 else "❌"
                print(f"  {status} {asset}: {profitable}/{len(asset_df)} profitable | "
                      f"Avg Return: {avg_ret:+.2f}% | Sharpe: {avg_sharpe:.2f} | "
                      f"Beat B&H: {beat_bh}/{len(asset_df)}")

        # By period
        print("\n📊 BY PERIOD:")
        for period in periods:
            period_df = df_results[df_results['period'] == period['name']]
            if len(period_df) > 0:
                profitable = (period_df['total_return'] > 0).sum()
                avg_ret = period_df['total_return'].mean() * 100

                status = "✅" if profitable >= 3 else "⚠️" if profitable >= 2 else "❌"
                print(f"  {status} {period['name']}: {profitable}/{len(period_df)} assets profitable | "
                      f"Avg Return: {avg_ret:+.2f}%")

        # Overall stats
        print("\n📊 OVERALL STATISTICS:")
        total_tests = len(all_results)
        profitable_tests = (df_results['total_return'] > 0).sum()
        beat_bh_tests = (df_results['alpha'] > 0).sum()

        print(f"  Total Period-Asset Tests: {total_tests}")
        print(f"  Profitable Tests: {profitable_tests}/{total_tests} ({profitable_tests/total_tests*100:.1f}%)")
        print(f"  Beat Buy & Hold: {beat_bh_tests}/{total_tests} ({beat_bh_tests/total_tests*100:.1f}%)")
        print(f"  Average Return: {df_results['total_return'].mean()*100:+.2f}%")
        print(f"  Return Std Dev: {df_results['total_return'].std()*100:.2f}%")
        print(f"  Average Sharpe: {df_results['sharpe'].mean():.2f}")
        print(f"  Average Alpha: {df_results['alpha'].mean()*100:+.2f}%")

        # Consistency check
        print("\n📊 CONSISTENCY CHECK:")
        return_range = df_results['total_return'].max() - df_results['total_return'].min()
        sharpe_range = df_results['sharpe'].max() - df_results['sharpe'].min()

        consistency_score = 0
        if profitable_tests/total_tests >= 0.6:
            consistency_score += 1
            print("  ✅ >60% of tests profitable")
        else:
            print("  ⚠️ <60% of tests profitable")

        if beat_bh_tests/total_tests >= 0.6:
            consistency_score += 1
            print("  ✅ >60% beat buy & hold")
        else:
            print("  ⚠️ <60% beat buy & hold")

        if df_results['total_return'].std() < 0.05:
            consistency_score += 1
            print("  ✅ Low return variance (consistent)")
        else:
            print(f"  ⚠️ High return variance ({df_results['total_return'].std()*100:.1f}%)")

        if df_results['sharpe'].mean() > 0.5:
            consistency_score += 1
            print("  ✅ Positive average Sharpe ratio")
        else:
            print("  ⚠️ Negative or low Sharpe ratio")

        print(f"\n  🎯 CONSISTENCY SCORE: {consistency_score}/4")

        if consistency_score >= 3:
            print("  🏆 VERDICT: Strategy shows CONSISTENT performance across periods")
        elif consistency_score >= 2:
            print("  ✅ VERDICT: Strategy shows ACCEPTABLE consistency")
        else:
            print("  ⚠️ VERDICT: Strategy shows INCONSISTENT performance - needs review")

    print("\n" + "="*80)

    return all_results


if __name__ == "__main__":
    run_multi_period_backtest()
