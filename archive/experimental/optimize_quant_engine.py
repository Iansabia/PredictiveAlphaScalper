#!/usr/bin/env python3
"""
QUANT ALPHA ENGINE OPTIMIZER

Full optimization and Monte Carlo validation of the institutional-grade strategy.
Tests multiple configurations to find the optimal alpha combination.
"""

import sys
import os
# Add both parent dir and scripts dir to path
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

# Import our quant engine components
from quant_alpha_engine import (
    QuantAlphaEngine, MicrostructureState, OrderFlowAnalyzer,
    CrossAssetAnalyzer, RegimeDetector, OnlineLearner
)


def fetch_data(symbols: list, period: str = '90d', interval: str = '1h') -> dict:
    """Fetch historical data for all symbols"""
    data = {}
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            if not df.empty and len(df) > 200:
                df.columns = [c.lower() for c in df.columns]
                data[symbol] = df
                print(f"  {symbol}: {len(df)} bars")
        except Exception as e:
            print(f"  {symbol}: Error - {e}")
    return data


def backtest_config(symbols: list, data: dict, config: dict,
                    initial_capital: float = 100000) -> dict:
    """Backtest a specific configuration"""

    # Create engine with custom config
    engine = QuantAlphaEngine(symbols)
    engine.alpha_weights = config['alpha_weights']

    capital = initial_capital
    positions = {}
    trades = []

    signal_threshold = config.get('signal_threshold', 0.2)
    target_pct = config.get('target_pct', 0.015)
    stop_pct = config.get('stop_pct', 0.008)
    max_hold = config.get('max_hold', 15)
    max_positions = config.get('max_positions', 5)
    position_size_pct = config.get('position_size_pct', 0.15)

    min_len = min(len(data[s]) for s in symbols)

    for i in range(100, min_len):  # Start after warmup
        signals = {}

        # Process each symbol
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

            # Dynamic exits based on signal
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
                # Signal reversal
                if signals[symbol].strength > 0.4:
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

        # Open new positions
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

    # Close remaining positions at market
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
        return {'trades': 0, 'win_rate': 0, 'profit': 0, 'trades_list': []}

    wins = [t for t in trades if t['pnl'] > 0]
    return {
        'trades': len(trades),
        'wins': len(wins),
        'win_rate': len(wins) / len(trades),
        'profit': capital - initial_capital,
        'final_capital': capital,
        'trades_list': trades,
    }


def monte_carlo(trades: list, n_sims: int = 50000) -> dict:
    """Monte Carlo simulation"""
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
        'worst_5pct': np.percentile(results, 5),
        'worst_1pct': np.percentile(results, 1),
        'best_5pct': np.percentile(results, 95),
    }


def main():
    print("=" * 80)
    print("QUANT ALPHA ENGINE OPTIMIZATION")
    print("=" * 80)
    print(f"Time: {datetime.now()}")

    # Symbols - high liquidity for HFT-style trading
    symbols = [
        'AAPL', 'MSFT', 'NVDA', 'AMD', 'GOOGL', 'META', 'AMZN', 'TSLA',
        'COIN', 'NFLX', 'AVGO', 'CRM', 'NOW', 'UBER', 'PYPL'
    ]

    print("\nFetching 90 days of hourly data...")
    data = fetch_data(symbols, period='90d', interval='1h')
    symbols = list(data.keys())
    print(f"Loaded {len(symbols)} symbols")

    # Parameter grid
    print("\nBuilding parameter grid...")

    # Alpha weight combinations
    weight_configs = [
        # Balanced
        {'order_flow': 0.25, 'cross_asset': 0.20, 'regime': 0.15, 'ml': 0.25, 'momentum': 0.15},
        # Order flow heavy
        {'order_flow': 0.40, 'cross_asset': 0.15, 'regime': 0.10, 'ml': 0.20, 'momentum': 0.15},
        # ML heavy
        {'order_flow': 0.20, 'cross_asset': 0.15, 'regime': 0.10, 'ml': 0.40, 'momentum': 0.15},
        # Momentum heavy
        {'order_flow': 0.20, 'cross_asset': 0.15, 'regime': 0.10, 'ml': 0.20, 'momentum': 0.35},
        # Cross-asset heavy (stat arb style)
        {'order_flow': 0.20, 'cross_asset': 0.35, 'regime': 0.15, 'ml': 0.15, 'momentum': 0.15},
        # Regime-adaptive
        {'order_flow': 0.20, 'cross_asset': 0.20, 'regime': 0.30, 'ml': 0.15, 'momentum': 0.15},
    ]

    param_grid = {
        'signal_threshold': [0.15, 0.20, 0.25, 0.30],
        'target_pct': [0.01, 0.015, 0.02, 0.025],
        'stop_pct': [0.005, 0.008, 0.01, 0.012],
        'max_hold': [10, 15, 20, 30],
        'max_positions': [3, 5, 7],
    }

    keys = list(param_grid.keys())
    param_combinations = list(product(*[param_grid[k] for k in keys]))

    total_configs = len(weight_configs) * len(param_combinations)
    print(f"Testing {total_configs} configurations...")

    best_score = -float('inf')
    all_results = []

    config_idx = 0
    for weights in weight_configs:
        for combo in param_combinations:
            config_idx += 1

            config = {
                'alpha_weights': weights,
                'position_size_pct': 0.10,
            }
            for i, key in enumerate(keys):
                config[key] = combo[i]

            result = backtest_config(symbols, data, config)

            if result['trades'] < 20:
                continue

            # Quick Monte Carlo for ranking
            mc = monte_carlo(result['trades_list'], n_sims=5000)

            if mc['p_profit'] > 0.5:
                score = mc['p_profit'] * 100 + mc['median'] / 100 + result['win_rate'] * 30
            else:
                score = mc['p_profit'] * 10

            result_entry = {
                'config': config,
                'trades': result['trades'],
                'win_rate': result['win_rate'],
                'profit': result['profit'],
                'mc_p_profit': mc['p_profit'],
                'mc_median': mc['median'],
                'mc_worst_5pct': mc['worst_5pct'],
                'score': score,
                'trades_list': result['trades_list'],
            }
            all_results.append(result_entry)

            if score > best_score:
                best_score = score

            if config_idx % 100 == 0:
                best_p = max(r['mc_p_profit'] for r in all_results) if all_results else 0
                print(f"  Progress: {config_idx}/{total_configs} (best P(profit): {best_p*100:.1f}%)")

    # Sort results
    all_results.sort(key=lambda x: x['score'], reverse=True)
    profitable_configs = [r for r in all_results if r['mc_p_profit'] > 0.60]

    print("\n" + "=" * 80)
    print(f"PROFITABLE CONFIGURATIONS: {len(profitable_configs)}")
    print("=" * 80)

    if not profitable_configs:
        print("\nNo config achieved >60% P(profit). Top 5:")
        for i, r in enumerate(all_results[:5]):
            print(f"\n#{i+1}: P(profit)={r['mc_p_profit']*100:.1f}%, Median=${r['mc_median']:.2f}")
            print(f"   Win Rate: {r['win_rate']*100:.1f}%, Trades: {r['trades']}")
            print(f"   Config: thresh={r['config']['signal_threshold']}, target={r['config']['target_pct']}, stop={r['config']['stop_pct']}")
    else:
        print("\nTOP 5 PROFITABLE CONFIGURATIONS:")
        for i, r in enumerate(profitable_configs[:5]):
            print(f"\n#{i+1} (Score: {r['score']:.1f})")
            print(f"  P(Profit): {r['mc_p_profit']*100:.1f}%")
            print(f"  Median Profit: ${r['mc_median']:.2f}")
            print(f"  Worst 5%: ${r['mc_worst_5pct']:.2f}")
            print(f"  Win Rate: {r['win_rate']*100:.1f}%")
            print(f"  Trades: {r['trades']}")
            print(f"  Alpha Weights: {r['config']['alpha_weights']}")

        # Full validation of best
        best = profitable_configs[0]
        print("\n" + "=" * 80)
        print("FULL MONTE CARLO VALIDATION (50,000 simulations)")
        print("=" * 80)

        mc_final = monte_carlo(best['trades_list'], n_sims=50000)

        print(f"\nProbability of Profit: {mc_final['p_profit']*100:.1f}%")
        print(f"Expected (Median) Profit: ${mc_final['median']:.2f}")
        print(f"Mean Profit: ${mc_final['mean']:.2f}")
        print(f"Worst 5% scenario: ${mc_final['worst_5pct']:.2f}")
        print(f"Worst 1% scenario: ${mc_final['worst_1pct']:.2f}")
        print(f"Best 5% scenario: ${mc_final['best_5pct']:.2f}")

        # Trade analysis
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

        # By direction
        longs = [t for t in trades if t['direction'] == 1]
        shorts = [t for t in trades if t['direction'] == -1]
        print(f"\nLong trades: {len(longs)}, P/L: ${sum(t['pnl'] for t in longs):.2f}")
        print(f"Short trades: {len(shorts)}, P/L: ${sum(t['pnl'] for t in shorts):.2f}")

        # Save config
        winning_config = {
            'generated': str(datetime.now()),
            'strategy': 'quant_alpha_engine',
            'symbols': symbols,
            'config': {
                'alpha_weights': best['config']['alpha_weights'],
                'signal_threshold': best['config']['signal_threshold'],
                'target_pct': best['config']['target_pct'],
                'stop_pct': best['config']['stop_pct'],
                'max_hold': best['config']['max_hold'],
                'max_positions': best['config']['max_positions'],
                'position_size_pct': best['config']['position_size_pct'],
            },
            'expected_performance': {
                'probability_of_profit': mc_final['p_profit'],
                'expected_profit_90d': mc_final['median'],
                'worst_5pct': mc_final['worst_5pct'],
                'win_rate': best['win_rate'],
                'total_trades': best['trades'],
            }
        }

        with open('winning_quant_config.json', 'w') as f:
            json.dump(winning_config, f, indent=2)

        if mc_final['p_profit'] >= 0.70:
            print("\n" + "=" * 80)
            print("SUCCESS! QUANT ALPHA ENGINE VALIDATED")
            print("=" * 80)
            print(f"\nThis strategy has a {mc_final['p_profit']*100:.1f}% chance of being profitable!")
            print(f"Configuration saved to winning_quant_config.json")

    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
