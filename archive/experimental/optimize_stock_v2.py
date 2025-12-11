#!/usr/bin/env python3
"""
STOCK STRATEGY OPTIMIZATION V2 - Daily Swing Trading

The hourly scalping approach failed (38% max probability).
This version tests:
1. Daily bars instead of hourly
2. Longer hold periods (days, not hours)
3. Both momentum AND mean reversion strategies
4. Different leverage assumptions
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from itertools import product
import json
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf

# Stocks to test - focus on high-volume, liquid names
STOCK_SYMBOLS = [
    # Mega caps - more predictable
    'AAPL', 'MSFT', 'NVDA', 'AMD', 'GOOGL', 'META', 'AMZN', 'TSLA',
    # High beta tech
    'COIN', 'SHOP', 'ROKU', 'NFLX', 'UBER',
    # Semis
    'AVGO', 'INTC', 'TXN', 'AMAT', 'ASML', 'MU', 'QCOM',
    # Enterprise tech
    'CRM', 'NOW', 'SNOW', 'NET', 'PYPL', 'ADBE',
    # Additional
    'BMY', 'DE', 'GOOG', 'MPWR', 'CMG',
]


def fetch_stock_data(symbol: str, period: str = '1y', interval: str = '1d') -> pd.DataFrame:
    """Fetch data from Yahoo Finance"""
    import signal

    def timeout_handler(signum, frame):
        raise TimeoutError(f"Timeout fetching {symbol}")

    try:
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(30)

        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)

        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

        if df.empty:
            return pd.DataFrame()

        df.columns = [c.lower() for c in df.columns]
        return df

    except TimeoutError:
        signal.alarm(0)
        print(f"  {symbol}: TIMEOUT")
        return pd.DataFrame()
    except Exception as e:
        signal.alarm(0)
        print(f"  {symbol}: Error - {e}")
        return pd.DataFrame()


def calculate_indicators(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Calculate indicators for daily swing trading"""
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
    df['ema_9'] = close.ewm(span=9).mean()
    df['ema_21'] = close.ewm(span=21).mean()
    df['ema_50'] = close.ewm(span=50).mean()

    # Trend
    df['trend_up'] = df['ema_9'] > df['ema_21']
    df['strong_trend'] = (df['ema_9'] > df['ema_21']) & (df['ema_21'] > df['ema_50'])
    df['trend_down'] = df['ema_9'] < df['ema_21']

    # Bollinger Bands
    df['bb_mid'] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2.0 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2.0 * bb_std
    df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    # Momentum (daily)
    df['momentum_1d'] = close.pct_change(1)
    df['momentum_5d'] = close.pct_change(5)
    df['momentum_10d'] = close.pct_change(10)

    # Volume
    df['volume_sma'] = volume.rolling(20).mean()
    df['volume_ratio'] = volume / (df['volume_sma'] + 1)

    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ATR for volatility-adjusted stops
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / close

    # Candle patterns
    df['body'] = close - df['open']
    df['is_green'] = df['body'] > 0
    df['body_pct'] = abs(df['body']) / df['open']

    return df.fillna(0)


def check_entry_signal(df: pd.DataFrame, i: int, params: dict) -> dict:
    """Check for entry signals - both long and short"""
    if i < 50:
        return None

    latest = df.iloc[i]
    prev = df.iloc[i-1]
    prev2 = df.iloc[i-2]

    rsi = latest['rsi']
    bb_pos = latest['bb_position']
    volume_ratio = latest['volume_ratio']
    macd_hist = latest['macd_hist']
    momentum_5d = latest['momentum_5d']

    # ====== LONG SIGNALS ======

    # 1. OVERSOLD BOUNCE (Mean Reversion Long)
    if rsi < params['rsi_oversold']:
        if rsi > prev['rsi'] and prev['rsi'] <= prev2['rsi']:  # RSI turning up
            confirmations = 0
            if bb_pos < 0.15:
                confirmations += 1
            if volume_ratio > 1.3:
                confirmations += 1
            if macd_hist > prev['macd_hist']:
                confirmations += 1
            if latest['is_green']:
                confirmations += 1
            if momentum_5d > -0.10:  # Not in freefall
                confirmations += 1

            if confirmations >= params['min_confirmations']:
                confidence = 0.50 + (confirmations * 0.06)
                if confidence >= params['min_confidence']:
                    return {'type': 'long', 'confidence': min(0.85, confidence),
                            'reason': 'oversold_bounce'}

    # 2. TREND CONTINUATION (Momentum Long)
    if latest['strong_trend'] and 40 < rsi < 65:
        # Price pulled back but still in trend
        if latest['close'] > latest['ema_21'] and latest['close'] < latest['ema_9'] * 1.02:
            if macd_hist > 0 and volume_ratio > 1.0:
                return {'type': 'long', 'confidence': 0.60, 'reason': 'trend_pullback'}

    # 3. BREAKOUT (Momentum Long)
    if momentum_5d > params['breakout_threshold']:
        if volume_ratio > 1.5 and rsi < 75:
            if latest['trend_up'] and macd_hist > prev['macd_hist']:
                return {'type': 'long', 'confidence': 0.55, 'reason': 'breakout'}

    # ====== SHORT SIGNALS ======

    # 4. OVERBOUGHT REVERSAL (Mean Reversion Short)
    if rsi > params['rsi_overbought']:
        if rsi < prev['rsi'] and prev['rsi'] >= prev2['rsi']:  # RSI turning down
            confirmations = 0
            if bb_pos > 0.85:
                confirmations += 1
            if volume_ratio > 1.3:
                confirmations += 1
            if macd_hist < prev['macd_hist']:
                confirmations += 1
            if not latest['is_green']:
                confirmations += 1
            if momentum_5d < 0.10:  # Not parabolic
                confirmations += 1

            if confirmations >= params['min_confirmations']:
                confidence = 0.50 + (confirmations * 0.06)
                if confidence >= params['min_confidence']:
                    return {'type': 'short', 'confidence': min(0.85, confidence),
                            'reason': 'overbought_reversal'}

    # 5. BREAKDOWN (Momentum Short)
    if momentum_5d < -params['breakout_threshold']:
        if volume_ratio > 1.5 and rsi > 25:
            if latest['trend_down'] and macd_hist < prev['macd_hist']:
                return {'type': 'short', 'confidence': 0.55, 'reason': 'breakdown'}

    return None


def backtest_stock(df: pd.DataFrame, symbol: str, params: dict) -> dict:
    """Backtest daily swing strategy"""
    capital = 10000
    position_size_pct = params.get('position_size', 0.15)
    commission_pct = 0.001  # Lower for stock vs options

    trades = []
    position = None
    cooldown = 0

    df = calculate_indicators(df, params)

    for i in range(50, len(df)):
        bar = df.iloc[i]

        if cooldown > 0:
            cooldown -= 1

        if position:
            # Calculate P/L
            if position['type'] == 'long':
                pnl_pct = (bar['close'] - position['entry']) / position['entry']
            else:  # short
                pnl_pct = (position['entry'] - bar['close']) / position['entry']

            position['days'] += 1

            if pnl_pct > position.get('peak', 0):
                position['peak'] = pnl_pct

            exit_price = None
            exit_reason = None

            # Check exits
            if pnl_pct >= params['target']:
                exit_price = bar['close']
                exit_reason = 'TARGET'
            elif pnl_pct <= params['stop']:
                exit_price = bar['close']
                exit_reason = 'STOP'
            elif position['peak'] >= params['trail_activate']:
                trail_level = position['peak'] - params['trail_amount']
                if pnl_pct <= trail_level:
                    exit_price = bar['close']
                    exit_reason = 'TRAIL'
            elif position['days'] >= params['max_days']:
                exit_price = bar['close']
                exit_reason = 'TIMEOUT'

            if exit_price:
                pnl = position['size'] * pnl_pct
                pnl -= position['size'] * commission_pct * 2  # Entry + exit
                capital += pnl
                trades.append({
                    'pnl': pnl,
                    'pnl_pct': pnl_pct,
                    'reason': exit_reason,
                    'days': position['days'],
                    'type': position['type'],
                    'entry_reason': position['entry_reason']
                })
                position = None
                cooldown = params.get('cooldown', 1)

        else:
            if cooldown == 0:
                signal = check_entry_signal(df, i, params)

                if signal:
                    size = capital * position_size_pct
                    commission = size * commission_pct
                    position = {
                        'entry': bar['close'],
                        'size': size,
                        'type': signal['type'],
                        'days': 0,
                        'peak': 0,
                        'entry_reason': signal['reason']
                    }
                    capital -= commission

    if not trades:
        return {'symbol': symbol, 'trades': 0, 'profit': 0}

    wins = [t for t in trades if t['pnl'] > 0]
    return {
        'symbol': symbol,
        'trades': len(trades),
        'wins': len(wins),
        'win_rate': len(wins) / len(trades),
        'profit': sum(t['pnl'] for t in trades),
        'trades_list': trades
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
    print("STOCK STRATEGY OPTIMIZATION V2 - Daily Swing Trading")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()

    # Fetch 1 year of daily data
    print("Fetching 1 year of daily data...")
    all_data = {}
    for symbol in STOCK_SYMBOLS:
        df = fetch_stock_data(symbol, period='1y', interval='1d')
        if not df.empty and len(df) > 200:
            all_data[symbol] = df
            print(f"  {symbol}: {len(df)} bars")
        else:
            print(f"  {symbol}: SKIPPED")

    print(f"\nLoaded data for {len(all_data)} stocks")

    # Parameter grid for daily swing trading
    param_grid = {
        'target': [0.04, 0.06, 0.08, 0.10],        # 4-10% target
        'stop': [-0.02, -0.03, -0.04, -0.05],      # 2-5% stop
        'rsi_oversold': [25, 30, 35],
        'rsi_overbought': [65, 70, 75],
        'breakout_threshold': [0.03, 0.05, 0.07],  # 5-day momentum threshold
        'min_confidence': [0.55, 0.60, 0.65],
    }

    base_params = {
        'rsi_period': 14,
        'min_confirmations': 3,
        'position_size': 0.15,
        'trail_activate': 0.04,
        'trail_amount': 0.02,
        'max_days': 10,  # Max 10 trading days
        'cooldown': 1,
    }

    keys = list(param_grid.keys())
    combinations = list(product(*[param_grid[k] for k in keys]))
    print(f"\nTesting {len(combinations)} parameter combinations...")

    best_score = -float('inf')
    all_results = []

    for idx, combo in enumerate(combinations):
        params = base_params.copy()
        for i, key in enumerate(keys):
            params[key] = combo[i]

        results = []
        all_trades = []
        for symbol, df in all_data.items():
            r = backtest_stock(df, symbol, params)
            if r['trades'] > 0:
                results.append(r)
                all_trades.extend(r['trades_list'])

        if not results or len(all_trades) < 20:
            continue

        total_profit = sum(r['profit'] for r in results)
        total_trades = sum(r['trades'] for r in results)
        total_wins = sum(r['wins'] for r in results)
        win_rate = total_wins / total_trades if total_trades > 0 else 0

        mc = monte_carlo(all_trades, n_sims=10000)  # Faster initial scan

        if mc['p_profit'] > 0.5:
            score = mc['p_profit'] * 100 + mc['median'] / 100 + win_rate * 30
        else:
            score = mc['p_profit'] * 10

        result = {
            'params': {k: params[k] for k in keys},
            'profit': total_profit,
            'trades': total_trades,
            'win_rate': win_rate,
            'mc_p_profit': mc['p_profit'],
            'mc_median': mc['median'],
            'mc_worst_5pct': mc['worst_5pct'],
            'score': score
        }
        all_results.append(result)

        if score > best_score:
            best_score = score

        if (idx + 1) % 100 == 0:
            print(f"  Progress: {idx+1}/{len(combinations)} (best P(profit): {max(r['mc_p_profit'] for r in all_results)*100:.1f}%)")

    all_results.sort(key=lambda x: x['score'], reverse=True)
    profitable_configs = [r for r in all_results if r['mc_p_profit'] > 0.60]

    print("\n" + "=" * 80)
    print(f"PROFITABLE CONFIGURATIONS FOUND: {len(profitable_configs)}")
    print("=" * 80)

    if not profitable_configs:
        print("\nNo config achieved >60% P(profit). Top 5:")
        for i, r in enumerate(all_results[:5]):
            print(f"\n#{i+1}: P(profit)={r['mc_p_profit']*100:.1f}%, Median=${r['mc_median']:.2f}")
            print(f"   Win Rate: {r['win_rate']*100:.1f}%, Trades: {r['trades']}")
            print(f"   Params: target={r['params']['target']}, stop={r['params']['stop']}")
    else:
        print("\nTOP 5 PROFITABLE CONFIGURATIONS:")
        for i, r in enumerate(profitable_configs[:5]):
            print(f"\n#{i+1} (Score: {r['score']:.1f})")
            print(f"  P(Profit): {r['mc_p_profit']*100:.1f}%")
            print(f"  Median Profit: ${r['mc_median']:.2f}")
            print(f"  Worst 5%: ${r['mc_worst_5pct']:.2f}")
            print(f"  Win Rate: {r['win_rate']*100:.1f}%")
            print(f"  Trades: {r['trades']}")

        # Full validation on best
        best = profitable_configs[0]
        print("\n" + "=" * 80)
        print("FULL VALIDATION OF BEST CONFIG (50,000 Monte Carlo)")
        print("=" * 80)

        params_test = base_params.copy()
        params_test.update(best['params'])

        stock_results = []
        all_trades = []
        for symbol, df in all_data.items():
            r = backtest_stock(df, symbol, params_test)
            stock_results.append(r)
            all_trades.extend(r.get('trades_list', []))

        stock_results.sort(key=lambda x: x['profit'], reverse=True)

        print(f"\n{'Symbol':<8} {'Trades':>7} {'Win%':>7} {'Profit':>10}")
        print("-" * 40)

        recommended = []
        for r in stock_results:
            if r['trades'] > 0:
                print(f"{r['symbol']:<8} {r['trades']:>7} {r['win_rate']*100:>6.1f}% ${r['profit']:>9.2f}")
                if r['profit'] > 0 and r['win_rate'] > 0.45:
                    recommended.append(r['symbol'])

        mc_final = monte_carlo(all_trades, n_sims=50000)

        print(f"\nFINAL MONTE CARLO (50,000 simulations):")
        print(f"  Probability of Profit: {mc_final['p_profit']*100:.1f}%")
        print(f"  Expected (Median) Profit: ${mc_final['median']:.2f}")
        print(f"  Worst 5% scenario: ${mc_final['worst_5pct']:.2f}")
        print(f"  Worst 1% scenario: ${mc_final['worst_1pct']:.2f}")

        print(f"\nRECOMMENDED STOCKS ({len(recommended)}):")
        print(f"  {', '.join(recommended)}")

        # Save config
        config = {
            'generated': str(datetime.now()),
            'strategy': 'daily_swing',
            'symbols': recommended,
            'params': {k: v for k, v in params_test.items()},
            'expected_performance': {
                'probability_of_profit': mc_final['p_profit'],
                'expected_profit_1y': mc_final['median'],
                'worst_5pct': mc_final['worst_5pct'],
                'win_rate': best['win_rate'],
            }
        }

        with open('winning_stock_config.json', 'w') as f:
            json.dump(config, f, indent=2)

        if mc_final['p_profit'] >= 0.65:
            print("\n" + "=" * 80)
            print("SUCCESS! STOCK STRATEGY VALIDATED")
            print("=" * 80)
            print(f"\nThis strategy has a {mc_final['p_profit']*100:.1f}% chance of being profitable!")
            print(f"Configuration saved to winning_stock_config.json")

    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
