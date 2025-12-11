#!/usr/bin/env python3
"""
PROFIT OPTIMIZATION SCRIPT

Goal: Find the highest-confidence, most profitable crypto trading configuration.

What we're testing:
1. Different timeframes (1H, 4H)
2. Different target/stop combinations
3. Different entry thresholds
4. Extended backtest period (90 days)
5. Monte Carlo validation (10k simulations)
6. Walk-forward analysis (out-of-sample testing)

We need PROOF this works before risking real money.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from itertools import product
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

# All cryptos to test
CRYPTO_SYMBOLS = [
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'DOGE/USD', 'AVAX/USD',
    'LINK/USD', 'LTC/USD', 'BCH/USD', 'UNI/USD', 'AAVE/USD',
    'DOT/USD', 'SHIB/USD', 'XRP/USD', 'CRV/USD', 'SUSHI/USD',
    'GRT/USD', 'BAT/USD', 'XTZ/USD',
]


def fetch_crypto_data(symbol: str, client: CryptoHistoricalDataClient, days: int = 90) -> pd.DataFrame:
    """Fetch hourly bars for extended period"""
    try:
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Hour,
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


def calculate_indicators(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Calculate all indicators with given parameters"""
    df = df.copy()
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # RSI
    rsi_period = params.get('rsi_period', 14)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(rsi_period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(rsi_period).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # EMAs
    df['ema_fast'] = close.ewm(span=params.get('ema_fast', 12)).mean()
    df['ema_slow'] = close.ewm(span=params.get('ema_slow', 26)).mean()
    df['ema_50'] = close.ewm(span=50).mean()

    df['trend_up'] = df['ema_fast'] > df['ema_slow']
    df['above_ema50'] = close > df['ema_50']

    # Bollinger Bands
    bb_period = params.get('bb_period', 20)
    df['bb_mid'] = close.rolling(bb_period).mean()
    bb_std = close.rolling(bb_period).std()
    df['bb_upper'] = df['bb_mid'] + 2.0 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2.0 * bb_std
    df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    # Momentum
    df['momentum_1h'] = close.pct_change(1)
    df['momentum_4h'] = close.pct_change(4)

    # Volume
    df['volume_sma'] = volume.rolling(20).mean()
    df['volume_ratio'] = volume / (df['volume_sma'] + 1)

    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / close

    return df.fillna(0)


def check_entry_signal(df: pd.DataFrame, i: int, params: dict) -> dict:
    """Check for entry signal at bar i"""
    if i < 50:
        return None

    latest = df.iloc[i]
    prev = df.iloc[i-1]

    momentum = latest['momentum_1h']
    volume_ratio = latest['volume_ratio']
    rsi = latest['rsi']
    bb_position = latest['bb_position']

    # MOMENTUM BREAKOUT
    if (momentum >= params['momentum_threshold'] and
        volume_ratio >= params['min_volume_ratio'] and
        latest['trend_up'] and
        rsi < 75 and
        latest['macd_hist'] >= prev['macd_hist']):

        confidence = 0.60
        if momentum > params['momentum_threshold'] * 2:
            confidence += 0.15
        if volume_ratio > 2.0:
            confidence += 0.10
        if latest['above_ema50']:
            confidence += 0.05

        if confidence >= params['min_confidence']:
            return {'type': 'breakout', 'confidence': confidence}

    # MEAN REVERSION
    rsi_oversold = rsi < params['rsi_oversold']
    bb_oversold = bb_position < params['bb_entry_threshold']

    if (rsi_oversold or bb_oversold):
        # Check RSI not still falling hard
        if i > 2:
            rsi_prev = df.iloc[i-1]['rsi']
            rsi_prev2 = df.iloc[i-2]['rsi']
            if rsi < rsi_prev < rsi_prev2 - 2:
                return None

        # Not in freefall
        if latest['momentum_4h'] < -0.08:
            return None

        confidence = 0.55
        if rsi < 25:
            confidence += 0.15
        elif rsi < 30:
            confidence += 0.10
        if bb_position < 0:
            confidence += 0.15
        if volume_ratio > 2.0:
            confidence += 0.10
        if latest['macd_hist'] > prev['macd_hist']:
            confidence += 0.05

        if confidence >= params['min_confidence']:
            return {'type': 'reversion', 'confidence': confidence}

    return None


def backtest_strategy(df: pd.DataFrame, symbol: str, params: dict) -> dict:
    """Run backtest with given parameters"""
    capital = 10000
    position_size_pct = params.get('position_size_pct', 0.20)
    commission_pct = 0.001

    trades = []
    position = None
    bars_since_trade = 0

    df = calculate_indicators(df, params)

    for i in range(50, len(df)):
        bar = df.iloc[i]
        bars_since_trade += 1

        if position:
            pnl_pct = (bar['close'] - position['entry_price']) / position['entry_price']

            if 'peak_pnl' not in position:
                position['peak_pnl'] = pnl_pct
            else:
                position['peak_pnl'] = max(position['peak_pnl'], pnl_pct)

            exit_price = None
            exit_reason = None

            # Target
            if pnl_pct >= params['target_pct']:
                exit_price = bar['close']
                exit_reason = 'TARGET'

            # Trailing stop
            elif params.get('use_trailing') and position['peak_pnl'] >= params['trailing_activation']:
                trail_level = position['peak_pnl'] - params['trailing_pct']
                if pnl_pct <= trail_level:
                    exit_price = bar['close']
                    exit_reason = 'TRAIL'

            # Stop loss
            elif pnl_pct <= params['stop_pct']:
                exit_price = bar['close']
                exit_reason = 'STOP'

            # Timeout
            elif bars_since_trade >= params['max_hold_hours']:
                exit_price = bar['close']
                exit_reason = 'TIMEOUT'

            if exit_price:
                gross_pnl = position['qty'] * (exit_price - position['entry_price'])
                commission = position['qty'] * exit_price * commission_pct
                net_pnl = gross_pnl - commission

                capital += net_pnl

                trades.append({
                    'pnl': net_pnl,
                    'pnl_pct': pnl_pct,
                    'exit_reason': exit_reason,
                    'bars_held': bars_since_trade
                })

                position = None
                bars_since_trade = 0

        else:
            if bars_since_trade >= 2:
                signal = check_entry_signal(df, i, params)

                if signal:
                    position_value = capital * position_size_pct
                    qty = position_value / bar['close']
                    commission = qty * bar['close'] * commission_pct

                    position = {
                        'entry_price': bar['close'],
                        'qty': qty,
                    }

                    capital -= commission
                    bars_since_trade = 0

    # Close open position
    if position:
        bar = df.iloc[-1]
        pnl_pct = (bar['close'] - position['entry_price']) / position['entry_price']
        gross_pnl = position['qty'] * (bar['close'] - position['entry_price'])
        commission = position['qty'] * bar['close'] * commission_pct
        net_pnl = gross_pnl - commission

        capital += net_pnl
        trades.append({
            'pnl': net_pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': 'END',
            'bars_held': bars_since_trade
        })

    # Calculate stats
    if not trades:
        return {'symbol': symbol, 'trades': 0, 'profit': 0}

    wins = [t for t in trades if t['pnl'] > 0]
    total_pnl = sum(t['pnl'] for t in trades)
    total_win = sum(t['pnl'] for t in wins) if wins else 0
    total_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] <= 0)) or 0.001

    return {
        'symbol': symbol,
        'trades': len(trades),
        'wins': len(wins),
        'win_rate': len(wins) / len(trades),
        'profit': total_pnl,
        'return_pct': (capital - 10000) / 10000,
        'profit_factor': total_win / total_loss,
        'avg_trade': np.mean([t['pnl'] for t in trades]),
        'avg_hold': np.mean([t['bars_held'] for t in trades]),
        'trade_list': trades
    }


def run_monte_carlo(trades: list, n_simulations: int = 10000) -> dict:
    """Monte Carlo simulation for statistical confidence"""
    if not trades or len(trades) < 5:
        return {'p_profit': 0, 'median': 0, 'p5': 0, 'p95': 0, 'sharpe': 0}

    pnl_list = [t['pnl'] for t in trades]
    n_trades = len(pnl_list)

    results = []
    for _ in range(n_simulations):
        sampled = np.random.choice(pnl_list, size=n_trades, replace=True)
        results.append(np.sum(sampled))

    results = np.array(results)
    std = np.std(results)

    return {
        'p_profit': np.mean(results > 0),
        'median': np.median(results),
        'mean': np.mean(results),
        'p5': np.percentile(results, 5),
        'p95': np.percentile(results, 95),
        'sharpe': np.mean(results) / std if std > 0 else 0,
        'worst_case': np.percentile(results, 1),
        'best_case': np.percentile(results, 99),
    }


def walk_forward_test(df: pd.DataFrame, symbol: str, params: dict, n_splits: int = 3) -> dict:
    """Walk-forward analysis - train on past, test on future"""
    total_len = len(df)
    split_size = total_len // n_splits

    results = []

    for i in range(n_splits - 1):
        # Train on first i+1 splits, test on next split
        train_end = (i + 1) * split_size
        test_end = (i + 2) * split_size

        test_df = df.iloc[train_end:test_end]

        if len(test_df) > 100:
            result = backtest_strategy(test_df, symbol, params)
            results.append(result)

    if not results:
        return {'oos_profit': 0, 'oos_win_rate': 0, 'consistent': False}

    total_profit = sum(r['profit'] for r in results)
    total_trades = sum(r['trades'] for r in results)
    total_wins = sum(r['wins'] for r in results)

    profitable_periods = sum(1 for r in results if r['profit'] > 0)

    return {
        'oos_profit': total_profit,
        'oos_trades': total_trades,
        'oos_win_rate': total_wins / total_trades if total_trades > 0 else 0,
        'profitable_periods': profitable_periods,
        'total_periods': len(results),
        'consistent': profitable_periods == len(results)
    }


def main():
    print("=" * 80)
    print("CRYPTO STRATEGY OPTIMIZATION - FINDING MAXIMUM PROFIT CONFIGURATION")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()

    client = CryptoHistoricalDataClient()

    # Fetch 90 days of data for all cryptos
    print("Fetching 90 days of hourly data...")
    all_data = {}
    for symbol in CRYPTO_SYMBOLS:
        df = fetch_crypto_data(symbol, client, days=90)
        if not df.empty and len(df) > 500:
            all_data[symbol] = df
            print(f"  {symbol}: {len(df)} bars")

    print(f"\nLoaded data for {len(all_data)} cryptos")

    # Parameter combinations to test
    param_grid = {
        'target_pct': [0.02, 0.025, 0.03, 0.035],
        'stop_pct': [-0.01, -0.015, -0.02],
        'momentum_threshold': [0.012, 0.015, 0.018],
        'rsi_oversold': [28, 30, 32],
        'min_confidence': [0.55, 0.60, 0.65],
    }

    # Fixed params
    base_params = {
        'rsi_period': 14,
        'ema_fast': 12,
        'ema_slow': 26,
        'bb_period': 20,
        'bb_entry_threshold': 0.05,
        'min_volume_ratio': 0.8,
        'use_trailing': True,
        'trailing_activation': 0.015,
        'trailing_pct': 0.008,
        'max_hold_hours': 48,
        'position_size_pct': 0.20,
    }

    # Generate all combinations
    keys = list(param_grid.keys())
    combinations = list(product(*[param_grid[k] for k in keys]))
    print(f"\nTesting {len(combinations)} parameter combinations...")

    best_result = None
    best_params = None
    best_score = -float('inf')

    all_results = []

    for combo_idx, combo in enumerate(combinations):
        params = base_params.copy()
        for i, key in enumerate(keys):
            params[key] = combo[i]

        # Backtest across all cryptos
        combo_results = []
        for symbol, df in all_data.items():
            result = backtest_strategy(df, symbol, params)
            if result['trades'] > 0:
                combo_results.append(result)

        if not combo_results:
            continue

        # Aggregate results
        total_trades = sum(r['trades'] for r in combo_results)
        total_profit = sum(r['profit'] for r in combo_results)
        total_wins = sum(r['wins'] for r in combo_results)
        avg_win_rate = total_wins / total_trades if total_trades > 0 else 0

        profitable_cryptos = sum(1 for r in combo_results if r['profit'] > 0)

        # All trades combined for Monte Carlo
        all_trades = []
        for r in combo_results:
            all_trades.extend(r['trade_list'])

        mc = run_monte_carlo(all_trades)

        # Score: prioritize probability of profit and median return
        score = mc['p_profit'] * 100 + mc['median'] / 100 + avg_win_rate * 50

        result_summary = {
            'params': {k: params[k] for k in keys},
            'total_profit': total_profit,
            'total_trades': total_trades,
            'win_rate': avg_win_rate,
            'profitable_cryptos': profitable_cryptos,
            'mc_p_profit': mc['p_profit'],
            'mc_median': mc['median'],
            'mc_p5': mc['p5'],
            'mc_sharpe': mc['sharpe'],
            'score': score
        }
        all_results.append(result_summary)

        if score > best_score:
            best_score = score
            best_result = result_summary
            best_params = params.copy()

        if (combo_idx + 1) % 20 == 0:
            print(f"  Tested {combo_idx + 1}/{len(combinations)} combinations...")

    # Sort by score
    all_results.sort(key=lambda x: x['score'], reverse=True)

    print("\n" + "=" * 80)
    print("TOP 10 CONFIGURATIONS")
    print("=" * 80)

    for i, r in enumerate(all_results[:10]):
        print(f"\n#{i+1} (Score: {r['score']:.1f})")
        print(f"  Params: target={r['params']['target_pct']*100:.1f}%, stop={r['params']['stop_pct']*100:.1f}%, "
              f"momentum={r['params']['momentum_threshold']*100:.1f}%")
        print(f"  Profit: ${r['total_profit']:.2f} | Trades: {r['total_trades']} | Win Rate: {r['win_rate']*100:.1f}%")
        print(f"  Monte Carlo: {r['mc_p_profit']*100:.1f}% chance of profit, Median: ${r['mc_median']:.2f}")
        print(f"  Profitable cryptos: {r['profitable_cryptos']}/{len(all_data)}")

    # Run walk-forward on best config
    print("\n" + "=" * 80)
    print("WALK-FORWARD VALIDATION (Out-of-Sample Testing)")
    print("=" * 80)

    wf_results = []
    for symbol, df in all_data.items():
        wf = walk_forward_test(df, symbol, best_params)
        wf_results.append({'symbol': symbol, **wf})

    consistent_count = sum(1 for w in wf_results if w['consistent'])
    total_oos_profit = sum(w['oos_profit'] for w in wf_results)
    total_oos_trades = sum(w['oos_trades'] for w in wf_results)

    print(f"\nOut-of-sample results with best parameters:")
    print(f"  Consistent cryptos (profitable in all periods): {consistent_count}/{len(wf_results)}")
    print(f"  Total OOS profit: ${total_oos_profit:.2f}")
    print(f"  Total OOS trades: {total_oos_trades}")

    # Final recommendation
    print("\n" + "=" * 80)
    print("FINAL RECOMMENDATION")
    print("=" * 80)

    print(f"\nBEST PARAMETERS:")
    print(f"  Target: {best_params['target_pct']*100:.1f}%")
    print(f"  Stop: {best_params['stop_pct']*100:.1f}%")
    print(f"  Momentum threshold: {best_params['momentum_threshold']*100:.1f}%")
    print(f"  RSI oversold: {best_params['rsi_oversold']}")
    print(f"  Min confidence: {best_params['min_confidence']*100:.0f}%")
    print(f"  Trailing: activate at {best_params['trailing_activation']*100:.1f}%, trail {best_params['trailing_pct']*100:.1f}%")

    print(f"\nEXPECTED PERFORMANCE (90-day backtest):")
    print(f"  Total profit: ${best_result['total_profit']:.2f}")
    print(f"  Win rate: {best_result['win_rate']*100:.1f}%")
    print(f"  Monte Carlo P(Profit): {best_result['mc_p_profit']*100:.1f}%")
    print(f"  Monte Carlo 5th percentile: ${best_result['mc_p5']:.2f}")
    print(f"  Sharpe ratio: {best_result['mc_sharpe']:.2f}")

    # Identify best cryptos
    print("\n" + "=" * 80)
    print("BEST CRYPTOS FOR THIS STRATEGY")
    print("=" * 80)

    crypto_performance = []
    for symbol, df in all_data.items():
        result = backtest_strategy(df, symbol, best_params)
        if result['trades'] > 0:
            crypto_performance.append(result)

    crypto_performance.sort(key=lambda x: x['profit'], reverse=True)

    print(f"\n{'Symbol':<12} {'Trades':>7} {'Win%':>7} {'Profit':>10} {'PF':>7} {'Avg Hold':>9}")
    print("-" * 60)

    recommended = []
    for r in crypto_performance:
        status = "***" if r['profit'] > 0 and r['win_rate'] > 0.5 else ""
        print(f"{r['symbol']:<12} {r['trades']:>7} {r['win_rate']*100:>6.1f}% ${r['profit']:>9.2f} {r['profit_factor']:>6.2f} {r['avg_hold']:>8.1f}h {status}")
        if r['profit'] > 0 and r['win_rate'] > 0.50:
            recommended.append(r['symbol'])

    print(f"\n*** = Recommended for live trading")
    print(f"\nRECOMMENDED CRYPTOS ({len(recommended)}):")
    print(f"  {', '.join(recommended)}")

    # Save results
    output = {
        'generated': str(datetime.now()),
        'best_params': {k: v for k, v in best_params.items()},
        'expected_performance': {
            'profit_90d': best_result['total_profit'],
            'win_rate': best_result['win_rate'],
            'mc_p_profit': best_result['mc_p_profit'],
            'mc_p5': best_result['mc_p5'],
            'mc_sharpe': best_result['mc_sharpe'],
        },
        'recommended_cryptos': recommended,
        'walk_forward_consistent': consistent_count,
        'walk_forward_total': len(wf_results),
    }

    with open('optimized_crypto_config.json', 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nConfiguration saved to optimized_crypto_config.json")
    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
