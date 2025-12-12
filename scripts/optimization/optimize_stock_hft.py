#!/usr/bin/env python3
"""
STOCK HFT (QUANT) PARAMETER OPTIMIZATION
=========================================
Uses Differential Evolution to find optimal parameters for stock HFT/OFI strategy.

Optimizes:
- OFI/Z-score thresholds
- Signal threshold and momentum weight
- Exit parameters (TP, SL, trailing)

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

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from src.config.universe import STOCKS

load_dotenv()

# Parameter bounds for optimization
PARAM_BOUNDS = {
    'ofi_threshold': (1.5, 4.0),
    'z_score_thresh': (1.5, 3.5),
    'signal_threshold': (0.30, 0.65),
    'momentum_weight': (0.15, 0.50),
    'take_profit': (0.003, 0.015),
    'stop_loss': (0.001, 0.008),
    'trailing_pct': (0.001, 0.006),
}

SYMBOLS = STOCKS[:10]


def fetch_stock_data(symbols: list, days: int = 30) -> dict:
    """Fetch historical stock data (minute bars for HFT simulation)"""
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


def calculate_hft_indicators(df: pd.DataFrame, ofi_window: int = 50) -> pd.DataFrame:
    """Calculate HFT-style indicators"""
    df = df.copy()

    # Simulated Order Flow Imbalance (using volume and price direction)
    df['price_direction'] = np.sign(df['close'].diff())
    df['ofi'] = (df['volume'] * df['price_direction']).rolling(ofi_window).sum()
    df['ofi_mean'] = df['ofi'].rolling(ofi_window * 2).mean()
    df['ofi_std'] = df['ofi'].rolling(ofi_window * 2).std()
    df['z_score'] = (df['ofi'] - df['ofi_mean']) / (df['ofi_std'] + 1e-10)

    # Momentum
    df['momentum'] = df['close'].pct_change(30)

    # Spread proxy (using high-low)
    df['spread_pct'] = (df['high'] - df['low']) / df['close']

    # Volume ratio
    df['volume_sma'] = df['volume'].rolling(50).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1)

    # Volatility
    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(30).std()

    # SMA for dip detection
    df['sma_50'] = df['close'].rolling(50).mean()
    df['sma_distance'] = (df['close'] - df['sma_50']) / df['sma_50']

    return df.dropna()


def simulate_hft_strategy(data: dict, params: dict) -> dict:
    """Simulate stock HFT strategy"""

    trades = []

    for symbol, df in data.items():
        df = calculate_hft_indicators(df)
        if len(df) < 200:
            continue

        position = None
        cooldown = 0

        for i in range(100, len(df)):
            row = df.iloc[i]
            price = row['close']

            if cooldown > 0:
                cooldown -= 1
                continue

            if position is None:
                # OFI-based signal
                z_signal = abs(row['z_score']) > params['z_score_thresh']
                ofi_signal = abs(row['ofi']) > params['ofi_threshold'] * row['ofi_std'] if row['ofi_std'] > 0 else False

                # Momentum confirmation
                momentum_ok = row['momentum'] > 0 if row['z_score'] > 0 else row['momentum'] < 0

                # Dip buyer logic
                dip_ok = row['sma_distance'] < 0 or abs(row['z_score']) > 4

                # Volume confirmation
                volume_ok = row['volume_ratio'] > 1.2

                # Combined signal
                signal_strength = (
                    (1 if z_signal else 0) * 0.5 +
                    (1 if ofi_signal else 0) * 0.3 +
                    (1 if momentum_ok else 0) * params['momentum_weight']
                )

                if signal_strength >= params['signal_threshold'] and volume_ok and dip_ok:
                    side = 'long' if row['z_score'] > 0 else 'short'
                    position = {
                        'entry_price': price,
                        'entry_idx': i,
                        'side': side,
                        'peak_price': price,
                        'trough_price': price
                    }

            else:
                # Update extremes
                position['peak_price'] = max(position['peak_price'], price)
                position['trough_price'] = min(position['trough_price'], price)

                if position['side'] == 'long':
                    pnl_pct = (price - position['entry_price']) / position['entry_price']
                    drawdown = (position['peak_price'] - price) / position['peak_price']
                else:
                    pnl_pct = (position['entry_price'] - price) / position['entry_price']
                    drawdown = (price - position['trough_price']) / position['trough_price'] if position['trough_price'] > 0 else 0

                hold_bars = i - position['entry_idx']

                # Exit conditions
                exit_reason = None

                if pnl_pct >= params['take_profit']:
                    exit_reason = 'TP'
                elif pnl_pct <= -params['stop_loss']:
                    exit_reason = 'SL'
                elif pnl_pct > params['trailing_pct'] * 2 and drawdown > params['trailing_pct']:
                    exit_reason = 'TRAIL'
                elif hold_bars > 60:  # Max 60 bars (1 hour)
                    exit_reason = 'TIMEOUT'

                if exit_reason:
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl_pct,
                        'exit_reason': exit_reason,
                        'hold_bars': hold_bars,
                        'side': position['side']
                    })
                    position = None
                    cooldown = 5  # Cooldown after trade

    if not trades:
        return {'profit_factor': 0, 'win_rate': 0, 'sharpe': -10, 'trades': 0}

    pnls = [t['pnl'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    profit_factor = sum(wins) / (abs(sum(losses)) + 0.001) if losses else 10
    win_rate = len(wins) / len(pnls)
    sharpe = np.mean(pnls) / (np.std(pnls) + 0.001) * np.sqrt(252 * 390)

    return {
        'profit_factor': profit_factor,
        'win_rate': win_rate,
        'sharpe': sharpe,
        'trades': len(trades),
        'avg_pnl': np.mean(pnls),
        'avg_hold': np.mean([t['hold_bars'] for t in trades])
    }


def objective(x, data, param_names):
    """Objective function to minimize"""
    params = dict(zip(param_names, x))

    results = simulate_hft_strategy(data, params)

    if results['trades'] < 30:
        return 100

    fitness = (
        results['profit_factor'] * 0.35 +
        results['win_rate'] * 10 * 0.25 +
        results['sharpe'] * 0.25 +
        min(results['trades'] / 100, 1) * 0.15
    )

    return -fitness


def optimize():
    """Run differential evolution optimization"""
    print("=" * 80)
    print("STOCK HFT (QUANT) PARAMETER OPTIMIZATION")
    print("=" * 80)
    print(f"Started: {datetime.now()}")
    print(f"Symbols: {SYMBOLS}")
    print()

    print("Fetching 30 days of minute data...")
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
    final_results = simulate_hft_strategy(data, best_params)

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
    print(f"  Avg P&L: {final_results['avg_pnl']:.4%}")
    print(f"  Avg Hold: {final_results['avg_hold']:.1f} bars")

    # Save results
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "optimized_params"
    )
    os.makedirs(output_dir, exist_ok=True)

    output = {
        'strategy': 'stock_hft',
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

    output_path = os.path.join(output_dir, "stock_hft_params.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    optimize()
