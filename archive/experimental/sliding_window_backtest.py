"""
Sliding Window Backtest Analysis
Tests strategy using rolling windows to find regime-dependent performance.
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


def run_sliding_window_analysis():
    """Run sliding window backtest analysis."""
    load_dotenv()

    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    client = AlpacaClient()

    # Test on major assets
    assets = ['BTC/USD', 'ETH/USD', 'DOGE/USD', 'SOL/USD']

    WINDOW_SIZE = 2000  # ~1.4 days of 1-min data
    STEP_SIZE = 500     # Slide by ~8 hours
    TOTAL_BARS = 20000  # ~14 days
    INITIAL_CAPITAL = 100000

    all_results = []

    print("\n" + "="*80)
    print("SLIDING WINDOW BACKTEST ANALYSIS")
    print(f"Window: {WINDOW_SIZE} bars | Step: {STEP_SIZE} bars | Total: {TOTAL_BARS} bars")
    print("="*80)

    for asset in assets:
        print(f"\n{'='*60}")
        print(f"Analyzing {asset}")
        print("="*60)

        try:
            time.sleep(0.5)
            df_full = client.get_bars(asset, timeframe="1Min", limit=TOTAL_BARS)
            print(f"  Loaded {len(df_full)} bars")

            if len(df_full) < WINDOW_SIZE + config['trading']['warmup_bars']:
                print(f"  ⚠️ Insufficient data")
                continue

            windows = []
            window_results = []

            # Slide through data
            for start_idx in range(0, len(df_full) - WINDOW_SIZE, STEP_SIZE):
                window_df = df_full.iloc[start_idx:start_idx + WINDOW_SIZE].copy()

                # Calculate market regime for this window
                price_change = (window_df['close'].iloc[-1] / window_df['close'].iloc[0] - 1)
                volatility = window_df['close'].pct_change().std() * np.sqrt(1440)  # Daily vol

                if price_change > 0.02:
                    regime = 'BULL'
                elif price_change < -0.02:
                    regime = 'BEAR'
                else:
                    regime = 'SIDEWAYS'

                # Run backtest
                bt = Backtester(window_df, config, initial_capital=INITIAL_CAPITAL)
                res = bt.run()

                bh_return = price_change

                result = {
                    'asset': asset,
                    'window_start': window_df.index[0],
                    'window_end': window_df.index[-1],
                    'regime': regime,
                    'volatility': volatility,
                    'price_change': price_change,
                    'bot_return': res.total_return,
                    'sharpe': res.sharpe_ratio,
                    'max_dd': res.max_drawdown,
                    'win_rate': res.win_rate,
                    'trades': res.total_trades,
                    'alpha': res.total_return - bh_return
                }
                window_results.append(result)
                all_results.append(result)

            # Analyze by regime
            df_results = pd.DataFrame(window_results)

            print(f"\n  📊 REGIME ANALYSIS ({len(window_results)} windows):")

            for regime in ['BULL', 'BEAR', 'SIDEWAYS']:
                regime_df = df_results[df_results['regime'] == regime]
                if len(regime_df) > 0:
                    profitable = (regime_df['bot_return'] > 0).sum()
                    beat_bh = (regime_df['alpha'] > 0).sum()
                    avg_ret = regime_df['bot_return'].mean() * 100
                    avg_alpha = regime_df['alpha'].mean() * 100

                    emoji = "🐂" if regime == 'BULL' else "🐻" if regime == 'BEAR' else "➡️"
                    status = "✅" if profitable/len(regime_df) >= 0.5 else "⚠️"

                    print(f"     {emoji} {regime}: {profitable}/{len(regime_df)} profitable | "
                          f"Avg Return: {avg_ret:+.2f}% | Alpha: {avg_alpha:+.2f}% | "
                          f"Beat B&H: {beat_bh}/{len(regime_df)} {status}")

            # Overall for this asset
            profitable = (df_results['bot_return'] > 0).sum()
            avg_ret = df_results['bot_return'].mean() * 100
            avg_sharpe = df_results['sharpe'].mean()

            print(f"\n  📈 OVERALL: {profitable}/{len(df_results)} profitable ({profitable/len(df_results)*100:.0f}%)")
            print(f"     Avg Return: {avg_ret:+.2f}% | Avg Sharpe: {avg_sharpe:.2f}")

        except Exception as e:
            print(f"  ❌ Error: {e}")

    # Global summary
    if all_results:
        df_all = pd.DataFrame(all_results)

        print("\n" + "="*80)
        print("GLOBAL SUMMARY")
        print("="*80)

        print("\n📊 BY REGIME (All Assets Combined):")
        for regime in ['BULL', 'BEAR', 'SIDEWAYS']:
            regime_df = df_all[df_all['regime'] == regime]
            if len(regime_df) > 0:
                profitable = (regime_df['bot_return'] > 0).sum()
                beat_bh = (regime_df['alpha'] > 0).sum()
                avg_ret = regime_df['bot_return'].mean() * 100
                avg_alpha = regime_df['alpha'].mean() * 100

                emoji = "🐂" if regime == 'BULL' else "🐻" if regime == 'BEAR' else "➡️"
                status = "✅" if beat_bh/len(regime_df) >= 0.5 else "⚠️"

                print(f"  {emoji} {regime} ({len(regime_df)} windows):")
                print(f"     Profitable: {profitable}/{len(regime_df)} ({profitable/len(regime_df)*100:.0f}%)")
                print(f"     Beat B&H: {beat_bh}/{len(regime_df)} ({beat_bh/len(regime_df)*100:.0f}%) {status}")
                print(f"     Avg Return: {avg_ret:+.2f}%")
                print(f"     Avg Alpha: {avg_alpha:+.2f}%")

        # Strategy sweet spot
        print("\n📊 STRATEGY SWEET SPOT:")

        # Best regime for alpha
        regime_alphas = df_all.groupby('regime')['alpha'].mean()
        best_regime = regime_alphas.idxmax()
        print(f"  Best Regime for Alpha: {best_regime} ({regime_alphas[best_regime]*100:+.2f}%)")

        # Correlation with volatility
        corr_vol = df_all['bot_return'].corr(df_all['volatility'])
        print(f"  Return-Volatility Correlation: {corr_vol:.2f}")

        # Win rates
        avg_wr = df_all['win_rate'].mean()
        print(f"  Average Win Rate: {avg_wr*100:.1f}%")

        # Final verdict
        print("\n" + "-"*60)
        total_windows = len(df_all)
        profitable_windows = (df_all['bot_return'] > 0).sum()
        beat_bh_windows = (df_all['alpha'] > 0).sum()

        pct_profitable = profitable_windows / total_windows * 100
        pct_beat_bh = beat_bh_windows / total_windows * 100

        if pct_profitable >= 55 and pct_beat_bh >= 50:
            verdict = "✅ CONSISTENT - Strategy performs well across regimes"
        elif pct_profitable >= 45:
            verdict = "⚠️ MIXED - Strategy has regime-dependent performance"
        else:
            verdict = "❌ INCONSISTENT - Strategy needs regime filtering"

        print(f"  Total Windows: {total_windows}")
        print(f"  Profitable: {profitable_windows} ({pct_profitable:.1f}%)")
        print(f"  Beat B&H: {beat_bh_windows} ({pct_beat_bh:.1f}%)")
        print(f"\n  {verdict}")
        print("-"*60)

    print("\n" + "="*80)
    return all_results


if __name__ == "__main__":
    run_sliding_window_analysis()
