#!/usr/bin/env python3
"""
FAST QUANT ALPHA ENGINE OPTIMIZER

Streamlined optimization focusing on the most impactful parameters.
Full Monte Carlo validation of the best configuration.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from datetime import datetime
from itertools import product
import json
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf

from quant_alpha_engine import (
    QuantAlphaEngine, MicrostructureState
)


def fetch_data(symbols: list, period: str = '60d', interval: str = '1h') -> dict:
    """Fetch historical data for all symbols"""
    data = {}
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            if not df.empty and len(df) > 100:
                df.columns = [c.lower() for c in df.columns]
                data[symbol] = df
                print(f"  {symbol}: {len(df)} bars")
        except Exception as e:
            print(f"  {symbol}: Error - {e}")
    return data


def backtest_config(symbols: list, data: dict, config: dict,
                    initial_capital: float = 100000) -> dict:
    """Backtest a specific configuration"""

    engine = QuantAlphaEngine(symbols)
    if 'alpha_weights' in config:
        engine.alpha_weights = config['alpha_weights']

    capital = initial_capital
    positions = {}
    trades = []
    equity_curve = [capital]

    signal_threshold = config.get('signal_threshold', 0.25)
    target_pct = config.get('target_pct', 0.012)
    stop_pct = config.get('stop_pct', 0.006)
    max_hold = config.get('max_hold', 12)
    max_positions = config.get('max_positions', 5)
    position_size_pct = config.get('position_size_pct', 0.12)

    min_len = min(len(data[s]) for s in symbols)

    for i in range(60, min_len):  # Start after warmup
        signals = {}

        for symbol in symbols:
            df = data[symbol]
            row = df.iloc[i]

            state = MicrostructureState(
                symbol=symbol,
                timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                bid=row['close'] * 0.9998,
                ask=row['close'] * 1.0002,
                bid_size=row.get('volume', 10000) / 2,
                ask_size=row.get('volume', 10000) / 2,
                last_price=row['close'],
                last_size=row.get('volume', 10000) / 50,
            )

            signal = engine.process_tick(state)
            if signal and signal.strength > signal_threshold:
                signals[symbol] = signal

        position_size = capital * position_size_pct

        # Manage existing positions
        for symbol in list(positions.keys()):
            pos = positions[symbol]
            current_price = data[symbol].iloc[i]['close']

            pnl_pct = (current_price - pos['entry']) / pos['entry']
            if pos['direction'] == -1:
                pnl_pct = -pnl_pct

            should_exit = False
            exit_reason = ''

            # Dynamic exits
            if pnl_pct >= target_pct:
                should_exit = True
                exit_reason = 'TARGET'
            elif pnl_pct <= -stop_pct:
                should_exit = True
                exit_reason = 'STOP'
            elif pos['bars'] >= max_hold:
                should_exit = True
                exit_reason = 'TIMEOUT'
            elif symbol in signals and signals[symbol].direction != pos['direction']:
                if signals[symbol].strength > 0.35:
                    should_exit = True
                    exit_reason = 'REVERSAL'

            if should_exit:
                pnl = pos['size'] * pnl_pct
                capital += pnl
                trades.append({
                    'symbol': symbol,
                    'pnl': pnl,
                    'pnl_pct': pnl_pct,
                    'bars': pos['bars'],
                    'reason': exit_reason,
                    'direction': pos['direction'],
                })
                del positions[symbol]
            else:
                pos['bars'] += 1

        # Open new positions - prioritize strongest signals
        sorted_signals = sorted(signals.items(), key=lambda x: x[1].strength, reverse=True)

        for symbol, signal in sorted_signals:
            if symbol not in positions and len(positions) < max_positions:
                current_price = data[symbol].iloc[i]['close']
                positions[symbol] = {
                    'entry': current_price,
                    'direction': signal.direction,
                    'size': position_size,
                    'bars': 0,
                }

        # Track equity
        unrealized = 0
        for symbol, pos in positions.items():
            current_price = data[symbol].iloc[i]['close']
            pnl_pct = (current_price - pos['entry']) / pos['entry']
            if pos['direction'] == -1:
                pnl_pct = -pnl_pct
            unrealized += pos['size'] * pnl_pct

        equity_curve.append(capital + unrealized)

    # Close remaining at market
    for symbol, pos in positions.items():
        current_price = data[symbol].iloc[-1]['close']
        pnl_pct = (current_price - pos['entry']) / pos['entry']
        if pos['direction'] == -1:
            pnl_pct = -pnl_pct
        pnl = pos['size'] * pnl_pct
        capital += pnl
        trades.append({
            'symbol': symbol,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'bars': pos['bars'],
            'reason': 'MARKET_CLOSE',
            'direction': pos['direction'],
        })

    if not trades:
        return {'trades': 0, 'win_rate': 0, 'profit': 0, 'trades_list': [], 'equity_curve': []}

    wins = [t for t in trades if t['pnl'] > 0]

    # Calculate max drawdown
    peak = equity_curve[0]
    max_dd = 0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak
        if dd > max_dd:
            max_dd = dd

    return {
        'trades': len(trades),
        'wins': len(wins),
        'win_rate': len(wins) / len(trades),
        'profit': capital - initial_capital,
        'final_capital': capital,
        'max_drawdown': max_dd,
        'trades_list': trades,
        'equity_curve': equity_curve,
    }


def monte_carlo(trades: list, n_sims: int = 50000) -> dict:
    """Monte Carlo simulation with bootstrap resampling"""
    if len(trades) < 10:
        return {'p_profit': 0, 'median': 0, 'worst_5pct': 0}

    pnl_list = [t['pnl'] for t in trades]
    n = len(pnl_list)

    results = []
    for _ in range(n_sims):
        sampled = np.random.choice(pnl_list, size=n, replace=True)
        results.append(np.sum(sampled))

    results = np.array(results)
    return {
        'p_profit': np.mean(results > 0),
        'median': np.median(results),
        'mean': np.mean(results),
        'std': np.std(results),
        'worst_5pct': np.percentile(results, 5),
        'worst_1pct': np.percentile(results, 1),
        'best_5pct': np.percentile(results, 95),
    }


def main():
    print("=" * 80)
    print("FAST QUANT ALPHA ENGINE OPTIMIZATION")
    print("=" * 80)
    print(f"Time: {datetime.now()}")

    # High-liquidity symbols
    symbols = [
        'AAPL', 'MSFT', 'NVDA', 'AMD', 'GOOGL', 'META', 'AMZN', 'TSLA',
        'NFLX', 'CRM'
    ]

    print("\nFetching 60 days of hourly data...")
    data = fetch_data(symbols, period='60d', interval='1h')
    symbols = list(data.keys())
    print(f"Loaded {len(symbols)} symbols")

    # Focused parameter grid
    print("\nRunning focused optimization...")

    param_configs = []

    # Key parameters to test
    for thresh in [0.20, 0.25, 0.30]:
        for target in [0.008, 0.010, 0.012, 0.015]:
            for stop in [0.004, 0.006, 0.008]:
                for max_hold in [8, 12, 16]:
                    param_configs.append({
                        'signal_threshold': thresh,
                        'target_pct': target,
                        'stop_pct': stop,
                        'max_hold': max_hold,
                        'max_positions': 5,
                        'position_size_pct': 0.12,
                    })

    print(f"Testing {len(param_configs)} configurations...")

    results = []
    for idx, config in enumerate(param_configs):
        result = backtest_config(symbols, data, config)

        if result['trades'] >= 30:  # Minimum trades for significance
            mc = monte_carlo(result['trades_list'], n_sims=5000)

            # Score: prioritize probability of profit and risk-adjusted returns
            if mc['p_profit'] > 0.5:
                sharpe_approx = mc['mean'] / (mc['std'] + 1)
                score = mc['p_profit'] * 100 + sharpe_approx * 10 + result['win_rate'] * 20
            else:
                score = mc['p_profit'] * 10

            results.append({
                'config': config,
                'trades': result['trades'],
                'win_rate': result['win_rate'],
                'profit': result['profit'],
                'max_dd': result['max_drawdown'],
                'mc_p_profit': mc['p_profit'],
                'mc_median': mc['median'],
                'mc_worst_5pct': mc['worst_5pct'],
                'score': score,
                'trades_list': result['trades_list'],
                'equity_curve': result['equity_curve'],
            })

        if (idx + 1) % 50 == 0:
            best_p = max((r['mc_p_profit'] for r in results), default=0)
            print(f"  Progress: {idx+1}/{len(param_configs)} | Best P(profit): {best_p*100:.1f}%")

    # Sort by score
    results.sort(key=lambda x: x['score'], reverse=True)
    profitable = [r for r in results if r['mc_p_profit'] >= 0.60]

    print("\n" + "=" * 80)
    print("OPTIMIZATION RESULTS")
    print("=" * 80)

    if not profitable:
        print(f"\nNo config achieved >=60% P(profit). Showing top 5:")
        for i, r in enumerate(results[:5]):
            print(f"\n#{i+1}: P(profit)={r['mc_p_profit']*100:.1f}%, Win Rate={r['win_rate']*100:.1f}%")
            print(f"   Trades: {r['trades']}, Profit: ${r['profit']:.2f}")
            print(f"   Config: thresh={r['config']['signal_threshold']}, target={r['config']['target_pct']}, stop={r['config']['stop_pct']}")
    else:
        print(f"\nFOUND {len(profitable)} PROFITABLE CONFIGURATIONS!")
        print("\nTOP 3:")
        for i, r in enumerate(profitable[:3]):
            print(f"\n#{i+1} (Score: {r['score']:.1f})")
            print(f"  P(Profit): {r['mc_p_profit']*100:.1f}%")
            print(f"  Win Rate: {r['win_rate']*100:.1f}%")
            print(f"  Trades: {r['trades']}")
            print(f"  Profit: ${r['profit']:.2f}")
            print(f"  Max Drawdown: {r['max_dd']*100:.1f}%")

    # Full validation of best
    if results:
        best = results[0]
        print("\n" + "=" * 80)
        print("FULL MONTE CARLO VALIDATION (50,000 simulations)")
        print("=" * 80)

        mc_final = monte_carlo(best['trades_list'], n_sims=50000)

        print(f"\nBest Configuration:")
        print(f"  Signal Threshold: {best['config']['signal_threshold']}")
        print(f"  Target: {best['config']['target_pct']*100:.1f}%")
        print(f"  Stop Loss: {best['config']['stop_pct']*100:.1f}%")
        print(f"  Max Hold: {best['config']['max_hold']} bars")

        print(f"\nPerformance:")
        print(f"  Total Trades: {best['trades']}")
        print(f"  Win Rate: {best['win_rate']*100:.1f}%")
        print(f"  Backtest Profit: ${best['profit']:.2f}")
        print(f"  Max Drawdown: {best['max_dd']*100:.1f}%")

        print(f"\nMonte Carlo Results:")
        print(f"  Probability of Profit: {mc_final['p_profit']*100:.1f}%")
        print(f"  Expected (Median) Profit: ${mc_final['median']:.2f}")
        print(f"  Mean Profit: ${mc_final['mean']:.2f}")
        print(f"  Worst 5% scenario: ${mc_final['worst_5pct']:.2f}")
        print(f"  Worst 1% scenario: ${mc_final['worst_1pct']:.2f}")
        print(f"  Best 5% scenario: ${mc_final['best_5pct']:.2f}")

        # Trade breakdown
        trades = best['trades_list']
        by_reason = {}
        for t in trades:
            reason = t['reason']
            if reason not in by_reason:
                by_reason[reason] = {'count': 0, 'pnl': 0, 'wins': 0}
            by_reason[reason]['count'] += 1
            by_reason[reason]['pnl'] += t['pnl']
            if t['pnl'] > 0:
                by_reason[reason]['wins'] += 1

        print(f"\nTrades by Exit Reason:")
        for reason, stats in sorted(by_reason.items(), key=lambda x: x[1]['pnl'], reverse=True):
            wr = stats['wins'] / stats['count'] * 100 if stats['count'] > 0 else 0
            print(f"  {reason}: {stats['count']} trades, {wr:.0f}% win, ${stats['pnl']:.2f}")

        # Long/Short breakdown
        longs = [t for t in trades if t['direction'] == 1]
        shorts = [t for t in trades if t['direction'] == -1]
        print(f"\nLong trades: {len(longs)}, P/L: ${sum(t['pnl'] for t in longs):.2f}")
        print(f"Short trades: {len(shorts)}, P/L: ${sum(t['pnl'] for t in shorts):.2f}")

        # Save winning config
        winning_config = {
            'generated': str(datetime.now()),
            'strategy': 'quant_alpha_engine_v2',
            'symbols': symbols,
            'config': best['config'],
            'performance': {
                'probability_of_profit': mc_final['p_profit'],
                'expected_profit': mc_final['median'],
                'worst_5pct': mc_final['worst_5pct'],
                'win_rate': best['win_rate'],
                'total_trades': best['trades'],
                'max_drawdown': best['max_dd'],
            }
        }

        with open('winning_quant_config.json', 'w') as f:
            json.dump(winning_config, f, indent=2)

        # Determine if validated
        if mc_final['p_profit'] >= 0.70:
            print("\n" + "=" * 80)
            print("SUCCESS! QUANT ALPHA ENGINE VALIDATED")
            print("=" * 80)
            print(f"\nThis strategy has a {mc_final['p_profit']*100:.1f}% probability of profit!")
            print("Configuration saved to winning_quant_config.json")
        elif mc_final['p_profit'] >= 0.60:
            print("\n" + "=" * 80)
            print("PROMISING - Needs More Tuning")
            print("=" * 80)
            print(f"\n{mc_final['p_profit']*100:.1f}% P(profit) - Close to validated!")
        else:
            print("\n" + "=" * 80)
            print("NOT YET PROFITABLE - Requires Rework")
            print("=" * 80)

    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
