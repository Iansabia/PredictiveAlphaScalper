#!/usr/bin/env python3
"""
OPTIONS SCALPER PARAMETER OPTIMIZATION
======================================
Uses Differential Evolution to find optimal parameters for gamma scalping.

Optimizes:
- Signal parameters (delta, RSI, momentum)
- Exit parameters (TP, SL, trailing)
- Entry filters (signal threshold)

Author: PredictiveAlpha Team
"""

import sys
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy.optimize import differential_evolution

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from loguru import logger
from dotenv import load_dotenv

from alpaca.data.historical import StockHistoricalDataClient, OptionHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from src.config.universe import OPTIONS

load_dotenv()

# Parameter bounds for optimization
PARAM_BOUNDS = {
    'target_delta': (0.20, 0.50),
    'signal_threshold': (0.30, 0.60),
    'rsi_threshold': (25, 45),
    'momentum_lookback': (5, 20),
    'take_profit': (0.10, 0.40),
    'stop_loss': (0.05, 0.25),
    'trailing_pct': (0.05, 0.20),
    'trailing_distance': (0.02, 0.10),
}

SYMBOLS = OPTIONS[:8]


def fetch_stock_data(symbols: list, days: int = 30) -> dict:
    """Fetch historical stock data for underlyings"""
    client = StockHistoricalDataClient(
        os.getenv('ALPACA_API_KEY'),
        os.getenv('ALPACA_SECRET_KEY')
    )

    end = datetime.now()
    start = end - timedelta(days=days)

    data = {}
    for symbol in symbols:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=start,
                end=end
            )
            bars = client.get_stock_bars(req).df
            if not bars.empty:
                if isinstance(bars.index, pd.MultiIndex):
                    bars = bars.xs(symbol, level='symbol')
                data[symbol] = bars
                print(f"  {symbol}: {len(bars):,} bars")
        except Exception as e:
            print(f"  {symbol}: Error - {e}")

    return data


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate technical indicators for options trading"""
    df = df.copy()

    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Momentum
    df['momentum'] = df['close'].pct_change(10)

    # Volume ratio
    df['volume_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1)

    # Volatility (for options pricing proxy)
    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(20).std() * np.sqrt(252 * 390)

    # Price velocity
    df['velocity'] = df['close'].pct_change(5)

    return df.dropna()


def simulate_options_strategy(data: dict, params: dict) -> dict:
    """Simulate options scalping strategy"""

    trades = []

    for symbol, df in data.items():
        df = calculate_indicators(df)
        if len(df) < 100:
            continue

        position = None

        for i in range(50, len(df)):
            row = df.iloc[i]
            price = row['close']

            # Entry logic (simplified - actual options use delta)
            if position is None:
                # Call signal: oversold RSI + positive momentum + volume
                call_signal = (
                    row['rsi'] < params['rsi_threshold'] and
                    row['momentum'] > 0.001 and  # Any positive momentum
                    row['volume_ratio'] > 1.1
                )

                # Put signal: overbought RSI + negative momentum
                put_signal = (
                    row['rsi'] > (100 - params['rsi_threshold']) and
                    row['momentum'] < -0.001 and  # Any negative momentum
                    row['volume_ratio'] > 1.1
                )

                if call_signal:
                    position = {
                        'entry_price': price,
                        'entry_idx': i,
                        'type': 'call',
                        'peak_price': price
                    }
                elif put_signal:
                    position = {
                        'entry_price': price,
                        'entry_idx': i,
                        'type': 'put',
                        'peak_price': price
                    }

            else:
                # Update peak for trailing
                if position['type'] == 'call':
                    position['peak_price'] = max(position['peak_price'], price)
                    pnl_pct = (price - position['entry_price']) / position['entry_price']
                    drawdown = (position['peak_price'] - price) / position['peak_price']
                else:
                    position['peak_price'] = min(position['peak_price'], price)
                    pnl_pct = (position['entry_price'] - price) / position['entry_price']
                    drawdown = (price - position['peak_price']) / position['peak_price']

                # Simulate option leverage (3-5x typical for 30 delta)
                option_pnl = pnl_pct * 4.0

                # Exit conditions
                exit_reason = None

                if option_pnl >= params['take_profit']:
                    exit_reason = 'TP'
                elif option_pnl <= -params['stop_loss']:
                    exit_reason = 'SL'
                elif option_pnl > params['trailing_pct'] and drawdown > params['trailing_distance']:
                    exit_reason = 'TRAIL'
                elif i - position['entry_idx'] > 30:  # Max hold 30 bars
                    exit_reason = 'TIMEOUT'

                if exit_reason:
                    trades.append({
                        'symbol': symbol,
                        'pnl': option_pnl,
                        'exit_reason': exit_reason,
                        'hold_time': i - position['entry_idx']
                    })
                    position = None

    if not trades:
        return {'profit_factor': 0, 'win_rate': 0, 'sharpe': -10, 'trades': 0, 'avg_pnl': 0, 'max_dd': 0}

    pnls = [t['pnl'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    profit_factor = sum(wins) / (abs(sum(losses)) + 0.001) if losses else 10
    win_rate = len(wins) / len(pnls)
    sharpe = np.mean(pnls) / (np.std(pnls) + 0.001) * np.sqrt(252)

    return {
        'profit_factor': profit_factor,
        'win_rate': win_rate,
        'sharpe': sharpe,
        'trades': len(trades),
        'avg_pnl': np.mean(pnls),
        'max_dd': min(pnls)
    }


def objective(x, data, param_names):
    """Objective function to minimize (negative fitness)"""
    params = dict(zip(param_names, x))

    results = simulate_options_strategy(data, params)

    if results['trades'] < 20:
        return 100  # Penalty for too few trades

    # Fitness: balance profit factor, win rate, and sharpe
    fitness = (
        results['profit_factor'] * 0.4 +
        results['win_rate'] * 10 * 0.3 +
        results['sharpe'] * 0.3
    )

    return -fitness  # Minimize negative fitness


def optimize():
    """Run differential evolution optimization"""
    print("=" * 80)
    print("OPTIONS SCALPER PARAMETER OPTIMIZATION")
    print("=" * 80)
    print(f"Started: {datetime.now()}")
    print(f"Symbols: {SYMBOLS}")
    print()

    print("Fetching 30 days of minute data for underlyings...")
    data = fetch_stock_data(SYMBOLS, days=30)

    if not data:
        print("ERROR: No data fetched")
        return

    print(f"\nLoaded data for {len(data)} symbols\n")

    param_names = list(PARAM_BOUNDS.keys())
    bounds = [PARAM_BOUNDS[p] for p in param_names]

    print(f"Optimizing {len(param_names)} parameters...")
    print(f"Parameter space: {param_names}\n")

    print("Phase 1: Differential Evolution (global search)...")
    result = differential_evolution(
        objective,
        bounds,
        args=(data, param_names),
        maxiter=50,
        popsize=15,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=42,
        disp=True,
        workers=1
    )

    best_params = dict(zip(param_names, result.x))
    final_results = simulate_options_strategy(data, best_params)

    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)
    print(f"\nBest Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v:.4f}")

    print(f"\nPerformance Metrics:")
    print(f"  Profit Factor: {final_results['profit_factor']:.2f}")
    print(f"  Win Rate: {final_results['win_rate']:.1%}")
    print(f"  Sharpe Ratio: {final_results['sharpe']:.2f}")
    print(f"  Total Trades: {final_results['trades']}")
    print(f"  Avg P&L: {final_results['avg_pnl']:.2%}")

    # Save results
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "optimized_params"
    )
    os.makedirs(output_dir, exist_ok=True)

    output = {
        'strategy': 'options_scalper',
        'optimized_at': datetime.now().isoformat(),
        'symbols': SYMBOLS,
        'parameters': best_params,
        'metrics': {
            'profit_factor': final_results['profit_factor'],
            'win_rate': final_results['win_rate'],
            'sharpe': final_results['sharpe'],
            'total_trades': final_results['trades']
        }
    }

    output_path = os.path.join(output_dir, "options_scalper_params.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    optimize()
