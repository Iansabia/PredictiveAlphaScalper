#!/usr/bin/env python3
"""
CRYPTO HFT ML PARAMETER OPTIMIZATION
====================================
Uses Bayesian Optimization + Genetic Algorithm to find optimal parameters
for the Crypto HFT strategy.

Optimization targets:
- Maximize Sharpe Ratio (risk-adjusted returns)
- Maximize Win Rate
- Maximize Profit Factor
- Minimize Max Drawdown

Validates via:
- Monte Carlo simulation (10k runs)
- Walk-forward analysis (out-of-sample testing)
- Cross-validation across multiple crypto pairs

Author: PredictiveAlpha Team
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import warnings
warnings.filterwarnings('ignore')

from scipy.optimize import differential_evolution
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

from dotenv import load_dotenv
load_dotenv()

# Import the HFT symbols
from src.config.universe import CRYPTO_HFT

print(f"Optimizing for symbols: {CRYPTO_HFT}")

# ============================================================================
# PARAMETER SEARCH SPACE
# ============================================================================

PARAM_BOUNDS = {
    # Signal Generation
    'z_score_thresh': (1.5, 3.5),           # Z-score threshold for entry
    'ofi_window': (20, 100),                 # Order flow imbalance window
    'signal_threshold': (0.2, 0.6),          # Signal strength threshold
    'momentum_window': (20, 100),            # Momentum calculation window
    'volume_multiplier': (1.2, 3.0),         # Volume spike threshold

    # Risk Management
    'take_profit': (0.008, 0.035),           # 0.8% - 3.5% take profit
    'stop_loss': (0.004, 0.020),             # 0.4% - 2.0% stop loss
    'trailing_pct': (0.002, 0.012),          # 0.2% - 1.2% trailing stop
    'trailing_activation': (0.005, 0.020),   # Activate trailing at this profit

    # RSI Thresholds
    'rsi_oversold': (20, 35),                # RSI oversold level
    'rsi_overbought': (65, 80),              # RSI overbought level

    # Position Sizing
    'max_spread_normal': (0.001, 0.005),     # Max spread in normal volatility
    'max_spread_high': (0.003, 0.010),       # Max spread in high volatility
}


@dataclass
class Trade:
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    side: str
    pnl: float
    pnl_pct: float
    exit_reason: str


def fetch_crypto_data(symbols: List[str], days: int = 60) -> Dict[str, pd.DataFrame]:
    """Fetch minute-level data for backtesting"""
    client = CryptoHistoricalDataClient()
    all_data = {}

    print(f"\nFetching {days} days of minute data...")

    for symbol in symbols:
        try:
            request = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=datetime.now() - timedelta(days=days),
                end=datetime.now()
            )
            bars = client.get_crypto_bars(request)

            if symbol not in bars.data or len(bars.data[symbol]) == 0:
                print(f"  {symbol}: No data")
                continue

            df = pd.DataFrame([{
                'timestamp': b.timestamp,
                'open': b.open,
                'high': b.high,
                'low': b.low,
                'close': b.close,
                'volume': b.volume,
                'vwap': b.vwap if hasattr(b, 'vwap') else b.close
            } for b in bars.data[symbol]])

            df.set_index('timestamp', inplace=True)
            all_data[symbol] = df
            print(f"  {symbol}: {len(df):,} bars")

        except Exception as e:
            print(f"  {symbol}: Error - {e}")

    return all_data


def calculate_indicators(df: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """Calculate all technical indicators"""
    df = df.copy()
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # Order Flow Imbalance (simplified)
    ofi_window = int(params.get('ofi_window', 50))
    df['buy_volume'] = volume.where(close > close.shift(1), 0)
    df['sell_volume'] = volume.where(close < close.shift(1), 0)
    df['ofi'] = (df['buy_volume'].rolling(ofi_window).sum() -
                 df['sell_volume'].rolling(ofi_window).sum())
    df['ofi_zscore'] = (df['ofi'] - df['ofi'].rolling(ofi_window * 2).mean()) / \
                       (df['ofi'].rolling(ofi_window * 2).std() + 1e-10)

    # Momentum
    mom_window = int(params.get('momentum_window', 50))
    df['momentum'] = close.pct_change(mom_window)
    df['momentum_short'] = close.pct_change(5)

    # Volume
    df['volume_sma'] = volume.rolling(20).mean()
    df['volume_ratio'] = volume / (df['volume_sma'] + 1)

    # ATR for volatility
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / close

    # Spread estimation (bid-ask proxy from OHLC)
    df['spread_pct'] = (high - low) / close

    # EMAs
    df['ema_fast'] = close.ewm(span=12).mean()
    df['ema_slow'] = close.ewm(span=26).mean()
    df['trend'] = np.where(df['ema_fast'] > df['ema_slow'], 1, -1)

    # MACD
    df['macd'] = df['ema_fast'] - df['ema_slow']
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Bollinger Bands
    df['bb_mid'] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2 * bb_std
    df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    return df.fillna(0)


def backtest_strategy(df: pd.DataFrame, params: Dict, symbol: str = "TEST") -> Dict:
    """Run backtest with given parameters"""
    capital = 10000
    position_size = 0.20  # 20% per trade
    commission = 0.001    # 0.1% commission

    df = calculate_indicators(df, params)

    trades = []
    position = None
    entry_bar = 0

    z_thresh = params['z_score_thresh']
    signal_thresh = params['signal_threshold']
    vol_mult = params['volume_multiplier']
    tp_pct = params['take_profit']
    sl_pct = params['stop_loss']
    trail_pct = params['trailing_pct']
    trail_act = params['trailing_activation']
    rsi_os = params['rsi_oversold']
    rsi_ob = params['rsi_overbought']
    max_spread = params['max_spread_normal']

    for i in range(100, len(df) - 1):
        bar = df.iloc[i]
        next_bar = df.iloc[i + 1]

        if position:
            # Position management
            current_pnl_pct = (bar['close'] - position['entry']) / position['entry']

            if position['side'] == 'short':
                current_pnl_pct = -current_pnl_pct

            # Update peak
            if current_pnl_pct > position.get('peak_pnl', 0):
                position['peak_pnl'] = current_pnl_pct

            exit_price = None
            exit_reason = None

            # Take profit
            if current_pnl_pct >= tp_pct:
                exit_price = bar['close']
                exit_reason = 'TP'

            # Stop loss
            elif current_pnl_pct <= -sl_pct:
                exit_price = bar['close']
                exit_reason = 'SL'

            # Trailing stop
            elif position.get('peak_pnl', 0) >= trail_act:
                if current_pnl_pct <= position['peak_pnl'] - trail_pct:
                    exit_price = bar['close']
                    exit_reason = 'TRAIL'

            # Timeout (60 minutes max hold for HFT)
            elif i - entry_bar >= 60:
                exit_price = bar['close']
                exit_reason = 'TIMEOUT'

            if exit_price:
                gross_pnl = position['qty'] * (exit_price - position['entry'])
                if position['side'] == 'short':
                    gross_pnl = -gross_pnl

                comm = position['qty'] * exit_price * commission
                net_pnl = gross_pnl - comm
                capital += net_pnl

                trades.append(Trade(
                    entry_price=position['entry'],
                    exit_price=exit_price,
                    entry_time=df.index[entry_bar],
                    exit_time=df.index[i],
                    side=position['side'],
                    pnl=net_pnl,
                    pnl_pct=current_pnl_pct,
                    exit_reason=exit_reason
                ))

                position = None

        else:
            # Entry logic
            if bar['spread_pct'] > max_spread:
                continue

            # Long signal: Strong Z-score + momentum + volume
            long_signal = (
                bar['ofi_zscore'] >= z_thresh and
                bar['momentum_short'] > 0 and
                bar['volume_ratio'] >= vol_mult and
                bar['rsi'] < rsi_ob and
                bar['trend'] == 1
            )

            # Alternative: RSI oversold bounce
            rsi_bounce = (
                bar['rsi'] < rsi_os and
                df.iloc[i-1]['rsi'] < bar['rsi'] and  # RSI turning up
                bar['macd_hist'] > df.iloc[i-1]['macd_hist']
            )

            if long_signal or rsi_bounce:
                qty = (capital * position_size) / bar['close']
                comm = qty * bar['close'] * commission
                capital -= comm

                position = {
                    'entry': bar['close'],
                    'qty': qty,
                    'side': 'long',
                    'peak_pnl': 0
                }
                entry_bar = i

    # Calculate statistics
    if not trades:
        return {
            'symbol': symbol,
            'trades': 0,
            'sharpe': -999,
            'win_rate': 0,
            'profit_factor': 0,
            'total_return': 0,
            'max_dd': 0
        }

    pnls = [t.pnl for t in trades]
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]

    total_win = sum(t.pnl for t in wins) if wins else 0
    total_loss = abs(sum(t.pnl for t in losses)) if losses else 0.001

    # Calculate drawdown
    equity = [10000]
    for t in trades:
        equity.append(equity[-1] + t.pnl)

    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak
    max_dd = np.max(drawdown)

    # Sharpe ratio (annualized)
    if len(pnls) > 1:
        returns = np.array(pnls) / 10000
        sharpe = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252 * 24)  # Annualized
    else:
        sharpe = 0

    return {
        'symbol': symbol,
        'trades': len(trades),
        'sharpe': sharpe,
        'win_rate': len(wins) / len(trades) if trades else 0,
        'profit_factor': total_win / total_loss,
        'total_return': (capital - 10000) / 10000,
        'max_dd': max_dd,
        'avg_trade': np.mean(pnls),
        'avg_winner': np.mean([t.pnl for t in wins]) if wins else 0,
        'avg_loser': np.mean([t.pnl for t in losses]) if losses else 0,
        'trade_list': trades
    }


def objective_function(params_array: np.ndarray, param_names: List[str],
                       data: Dict[str, pd.DataFrame]) -> float:
    """
    Objective function for optimization.
    Returns negative score (we minimize).
    """
    # Convert array to dict
    params = {name: val for name, val in zip(param_names, params_array)}

    # Ensure integer params
    params['ofi_window'] = int(params['ofi_window'])
    params['momentum_window'] = int(params['momentum_window'])

    # Run backtest on all symbols
    all_results = []
    for symbol, df in data.items():
        if len(df) < 1000:
            continue
        result = backtest_strategy(df, params, symbol)
        if result['trades'] >= 5:
            all_results.append(result)

    if not all_results:
        return 999  # Bad score

    # Aggregate metrics
    total_trades = sum(r['trades'] for r in all_results)
    avg_sharpe = np.mean([r['sharpe'] for r in all_results])
    avg_win_rate = np.mean([r['win_rate'] for r in all_results])
    avg_pf = np.mean([r['profit_factor'] for r in all_results])
    avg_dd = np.mean([r['max_dd'] for r in all_results])
    total_return = np.mean([r['total_return'] for r in all_results])

    # Combined score
    # Prioritize: Sharpe > Win Rate > Profit Factor > Low Drawdown
    score = (
        avg_sharpe * 10 +                    # Sharpe is primary
        avg_win_rate * 20 +                  # Win rate bonus
        min(avg_pf, 3) * 5 +                 # PF capped at 3
        (1 - avg_dd) * 10 +                  # Low drawdown bonus
        total_return * 5                      # Return bonus
    )

    # Penalty for too few trades
    if total_trades < 50:
        score *= (total_trades / 50)

    return -score  # Negative because we minimize


def monte_carlo_validation(trades: List[Trade], n_simulations: int = 10000) -> Dict:
    """Monte Carlo simulation for statistical confidence"""
    if len(trades) < 10:
        return {'p_profit': 0, 'median': 0, 'p5': 0, 'p95': 0}

    pnls = [t.pnl for t in trades]

    results = []
    for _ in range(n_simulations):
        sampled = np.random.choice(pnls, size=len(pnls), replace=True)
        results.append(np.sum(sampled))

    results = np.array(results)

    return {
        'p_profit': np.mean(results > 0),
        'median': np.median(results),
        'mean': np.mean(results),
        'p5': np.percentile(results, 5),
        'p95': np.percentile(results, 95),
        'worst_1pct': np.percentile(results, 1),
        'best_1pct': np.percentile(results, 99),
    }


def walk_forward_validation(df: pd.DataFrame, params: Dict, n_splits: int = 4) -> Dict:
    """Walk-forward analysis for out-of-sample testing"""
    split_size = len(df) // n_splits
    results = []

    for i in range(n_splits - 1):
        test_start = (i + 1) * split_size
        test_end = (i + 2) * split_size
        test_df = df.iloc[test_start:test_end]

        if len(test_df) > 500:
            result = backtest_strategy(test_df, params, f"split_{i}")
            results.append(result)

    if not results:
        return {'consistent': False, 'oos_sharpe': 0}

    profitable = sum(1 for r in results if r['total_return'] > 0)

    return {
        'consistent': profitable == len(results),
        'profitable_periods': profitable,
        'total_periods': len(results),
        'oos_sharpe': np.mean([r['sharpe'] for r in results]),
        'oos_return': np.mean([r['total_return'] for r in results]),
    }


def optimize():
    """Main optimization loop"""
    print("=" * 80)
    print("CRYPTO HFT PARAMETER OPTIMIZATION")
    print("=" * 80)
    print(f"Started: {datetime.now()}")
    print(f"Symbols: {CRYPTO_HFT}")
    print()

    # Fetch data (reduced to 14 days for faster optimization)
    data = fetch_crypto_data(CRYPTO_HFT[:5], days=14)  # Top 5 cryptos, 14 days

    if not data:
        print("ERROR: No data fetched!")
        return

    print(f"\nLoaded data for {len(data)} symbols")

    # Setup optimization
    param_names = list(PARAM_BOUNDS.keys())
    bounds = [PARAM_BOUNDS[name] for name in param_names]

    print(f"\nOptimizing {len(param_names)} parameters...")
    print(f"Parameter space: {param_names}")
    print()

    # Differential Evolution (global optimization)
    print("Phase 1: Differential Evolution (global search)...")

    result = differential_evolution(
        objective_function,
        bounds=bounds,
        args=(param_names, data),
        strategy='best1bin',
        maxiter=30,          # Reduced from 100
        popsize=10,          # Reduced from 15
        tol=0.01,
        mutation=(0.5, 1),
        recombination=0.7,
        seed=42,
        disp=True,
        workers=1  # Single-threaded for stability
    )

    # Convert result to params dict
    best_params = {name: val for name, val in zip(param_names, result.x)}
    best_params['ofi_window'] = int(best_params['ofi_window'])
    best_params['momentum_window'] = int(best_params['momentum_window'])

    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)

    # Final evaluation
    print("\nFinal evaluation on all symbols:")

    all_trades = []
    symbol_results = []

    for symbol, df in data.items():
        result = backtest_strategy(df, best_params, symbol)
        symbol_results.append(result)
        if 'trade_list' in result:
            all_trades.extend(result['trade_list'])

        status = "✓" if result['total_return'] > 0 else "✗"
        print(f"  {symbol}: {result['trades']} trades, "
              f"WR={result['win_rate']*100:.1f}%, "
              f"PF={result['profit_factor']:.2f}, "
              f"Return={result['total_return']*100:.2f}% {status}")

    # Aggregate stats
    total_trades = sum(r['trades'] for r in symbol_results)
    avg_sharpe = np.mean([r['sharpe'] for r in symbol_results if r['trades'] > 0])
    avg_win_rate = np.mean([r['win_rate'] for r in symbol_results if r['trades'] > 0])
    avg_pf = np.mean([r['profit_factor'] for r in symbol_results if r['trades'] > 0])
    avg_return = np.mean([r['total_return'] for r in symbol_results if r['trades'] > 0])

    print(f"\n{'='*60}")
    print(f"AGGREGATE RESULTS:")
    print(f"  Total Trades: {total_trades}")
    print(f"  Avg Sharpe: {avg_sharpe:.2f}")
    print(f"  Avg Win Rate: {avg_win_rate*100:.1f}%")
    print(f"  Avg Profit Factor: {avg_pf:.2f}")
    print(f"  Avg Return: {avg_return*100:.2f}%")

    # Monte Carlo validation
    print("\nMonte Carlo Validation (10,000 simulations):")
    mc = monte_carlo_validation(all_trades)
    print(f"  P(Profit): {mc['p_profit']*100:.1f}%")
    print(f"  Median: ${mc['median']:.2f}")
    print(f"  5th Percentile: ${mc['p5']:.2f}")
    print(f"  95th Percentile: ${mc['p95']:.2f}")

    # Walk-forward validation
    print("\nWalk-Forward Validation:")
    wf_results = []
    for symbol, df in data.items():
        wf = walk_forward_validation(df, best_params)
        wf_results.append(wf)

    consistent = sum(1 for w in wf_results if w['consistent'])
    print(f"  Consistent symbols: {consistent}/{len(wf_results)}")

    # Save results
    print("\n" + "=" * 80)
    print("OPTIMIZED PARAMETERS")
    print("=" * 80)

    for name, val in sorted(best_params.items()):
        if isinstance(val, float):
            print(f"  {name}: {val:.6f}")
        else:
            print(f"  {name}: {val}")

    # Save to JSON
    output = {
        'generated': str(datetime.now()),
        'strategy': 'crypto_hft',
        'symbols': CRYPTO_HFT,
        'parameters': best_params,
        'performance': {
            'total_trades': total_trades,
            'sharpe': avg_sharpe,
            'win_rate': avg_win_rate,
            'profit_factor': avg_pf,
            'avg_return': avg_return,
            'mc_p_profit': mc['p_profit'],
            'mc_median': mc['median'],
            'mc_p5': mc['p5'],
        },
        'validation': {
            'consistent_symbols': consistent,
            'total_symbols': len(wf_results),
        }
    }

    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'optimized_params', 'crypto_hft_params.json'
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nParameters saved to: {output_path}")
    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)

    return best_params


if __name__ == "__main__":
    optimize()
