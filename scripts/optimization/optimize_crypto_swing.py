#!/usr/bin/env python3
"""
CRYPTO SWING PARAMETER OPTIMIZATION
====================================
Uses Differential Evolution to find optimal parameters for crypto swing trading.

Optimizes:
- RSI thresholds (oversold/overbought)
- Exit parameters (TP, SL, trailing)
- Signal weights (MACD, BB)
- Entry threshold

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

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

from src.config.universe import CRYPTO_SWING

load_dotenv()

# Parameter bounds for optimization
PARAM_BOUNDS = {
    'rsi_oversold': (20, 40),
    'rsi_overbought': (60, 80),
    'take_profit': (0.03, 0.12),
    'stop_loss': (0.015, 0.06),
    'trailing_pct': (0.01, 0.05),
    'signal_threshold': (0.20, 0.50),
    'macd_weight': (0.2, 0.6),
    'bb_weight': (0.1, 0.5),
}

SYMBOLS = CRYPTO_SWING


def fetch_crypto_data(symbols: list, days: int = 60) -> dict:
    """Fetch historical crypto data (1H bars for swing trading)"""
    client = CryptoHistoricalDataClient(
        os.getenv('ALPACA_API_KEY'),
        os.getenv('ALPACA_SECRET_KEY')
    )

    end = datetime.now()
    start = end - timedelta(days=days)

    data = {}
    for symbol in symbols:
        try:
            req = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Hour,
                start=start,
                end=end
            )
            bars = client.get_crypto_bars(req).df
            if not bars.empty:
                if isinstance(bars.index, pd.MultiIndex):
                    bars = bars.xs(symbol, level='symbol')
                data[symbol] = bars
                print(f"  {symbol}: {len(bars):,} bars")
        except Exception as e:
            print(f"  {symbol}: Error - {e}")

    return data


def calculate_swing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate swing trading indicators"""
    df = df.copy()

    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # MACD
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Bollinger Bands
    df['sma_20'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['sma_20'] + 2 * df['bb_std']
    df['bb_lower'] = df['sma_20'] - 2 * df['bb_std']
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    # Volume
    df['volume_sma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1)

    # Trend (EMA 50 vs 200)
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['trend'] = (df['ema_50'] > df['ema_200']).astype(int)

    return df.dropna()


def simulate_swing_strategy(data: dict, params: dict) -> dict:
    """Simulate crypto swing trading strategy"""

    trades = []

    for symbol, df in data.items():
        df = calculate_swing_indicators(df)
        if len(df) < 100:
            continue

        position = None

        for i in range(50, len(df)):
            row = df.iloc[i]
            price = row['close']

            if position is None:
                # Calculate signal strength
                rsi_signal = 1 if row['rsi'] < params['rsi_oversold'] else (
                    -1 if row['rsi'] > params['rsi_overbought'] else 0
                )
                macd_signal = 1 if row['macd_hist'] > 0 and row['macd'] > row['macd_signal'] else (
                    -1 if row['macd_hist'] < 0 else 0
                )
                bb_signal = 1 if row['bb_position'] < 0.2 else (
                    -1 if row['bb_position'] > 0.8 else 0
                )

                # Weighted signal
                signal_strength = (
                    rsi_signal * 0.4 +
                    macd_signal * params['macd_weight'] +
                    bb_signal * params['bb_weight']
                )

                # Volume confirmation
                volume_ok = row['volume_ratio'] > 1.2

                if signal_strength > params['signal_threshold'] and volume_ok and row['trend'] == 1:
                    position = {
                        'entry_price': price,
                        'entry_idx': i,
                        'side': 'long',
                        'peak_price': price
                    }

            else:
                # Update peak
                position['peak_price'] = max(position['peak_price'], price)
                pnl_pct = (price - position['entry_price']) / position['entry_price']
                drawdown = (position['peak_price'] - price) / position['peak_price']

                hold_hours = i - position['entry_idx']

                # Exit conditions
                exit_reason = None

                if pnl_pct >= params['take_profit']:
                    exit_reason = 'TP'
                elif pnl_pct <= -params['stop_loss']:
                    exit_reason = 'SL'
                elif pnl_pct > params['trailing_pct'] and drawdown > params['trailing_pct'] * 0.5:
                    exit_reason = 'TRAIL'
                elif hold_hours > 72:  # Max 3 days
                    exit_reason = 'TIMEOUT'

                if exit_reason:
                    trades.append({
                        'symbol': symbol,
                        'pnl': pnl_pct,
                        'exit_reason': exit_reason,
                        'hold_hours': hold_hours
                    })
                    position = None

    if not trades:
        return {'profit_factor': 0, 'win_rate': 0, 'sharpe': -10, 'trades': 0}

    pnls = [t['pnl'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    profit_factor = sum(wins) / (abs(sum(losses)) + 0.001) if losses else 10
    win_rate = len(wins) / len(pnls)
    sharpe = np.mean(pnls) / (np.std(pnls) + 0.001) * np.sqrt(365 * 24)

    return {
        'profit_factor': profit_factor,
        'win_rate': win_rate,
        'sharpe': sharpe,
        'trades': len(trades),
        'avg_pnl': np.mean(pnls),
        'avg_hold': np.mean([t['hold_hours'] for t in trades])
    }


def objective(x, data, param_names):
    """Objective function to minimize"""
    params = dict(zip(param_names, x))

    results = simulate_swing_strategy(data, params)

    if results['trades'] < 15:
        return 100

    fitness = (
        results['profit_factor'] * 0.4 +
        results['win_rate'] * 10 * 0.3 +
        results['sharpe'] * 0.2 +
        min(results['trades'] / 50, 1) * 0.1
    )

    return -fitness


def optimize():
    """Run differential evolution optimization"""
    print("=" * 80)
    print("CRYPTO SWING PARAMETER OPTIMIZATION")
    print("=" * 80)
    print(f"Started: {datetime.now()}")
    print(f"Symbols: {SYMBOLS}")
    print()

    print("Fetching 60 days of hourly data...")
    data = fetch_crypto_data(SYMBOLS, days=60)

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
    final_results = simulate_swing_strategy(data, best_params)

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
    print(f"  Avg Hold: {final_results['avg_hold']:.1f} hours")

    # Save results
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "optimized_params"
    )
    os.makedirs(output_dir, exist_ok=True)

    output = {
        'strategy': 'crypto_swing',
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

    output_path = os.path.join(output_dir, "crypto_swing_params.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    optimize()
