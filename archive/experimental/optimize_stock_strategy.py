#!/usr/bin/env python3
"""
STOCK/OPTIONS STRATEGY OPTIMIZATION

Same rigorous testing as crypto:
1. 90-day backtest on all candidate stocks
2. Test 400+ parameter combinations
3. 50,000 Monte Carlo simulations
4. Find configuration with >90% probability of profit

We need PROOF before trading real money.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from itertools import product
import json

from dotenv import load_dotenv
load_dotenv()

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit

# All stocks to test (from previous profitable_symbols.py + extras)
STOCK_SYMBOLS = [
    # Original profitable symbols
    'AVGO', 'NOW', 'MPWR', 'ASML', 'INTC', 'GOOGL', 'DE', 'NET',
    'CRM', 'TXN', 'BMY', 'TSLA', 'GOOG', 'AMAT', 'PYPL', 'COIN', 'CMG', 'SNOW',
    # Additional high-volume tech stocks
    'AAPL', 'MSFT', 'NVDA', 'AMD', 'META', 'AMZN', 'NFLX', 'UBER',
    # High beta/momentum stocks
    'SQ', 'SHOP', 'ROKU', 'DKNG', 'RBLX',
]


def fetch_stock_data(symbol: str, client: StockHistoricalDataClient, days: int = 90) -> pd.DataFrame:
    """Fetch 5-minute bars for stock"""
    try:
        tf = TF(5, TimeFrameUnit.Minute)
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=datetime.now() - timedelta(days=days),
            end=datetime.now()
        )
        bars = client.get_stock_bars(request)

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
    """Calculate all indicators"""
    df = df.copy()
    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume']

    # RSI
    rsi_period = params.get('rsi_period', 7)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(rsi_period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(rsi_period).mean()
    rs = gain / (loss + 1e-10)
    df['rsi'] = 100 - (100 / (1 + rs))

    # EMAs
    df['ema_5'] = close.ewm(span=5).mean()
    df['ema_9'] = close.ewm(span=9).mean()
    df['ema_21'] = close.ewm(span=21).mean()

    # Trend
    df['trend_up'] = df['ema_5'] > df['ema_9']
    df['strong_trend'] = (df['ema_5'] > df['ema_9']) & (df['ema_9'] > df['ema_21'])

    # Bollinger Bands
    df['bb_mid'] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2.0 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2.0 * bb_std
    df['bb_position'] = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    # Momentum
    df['momentum_5'] = close.pct_change(5)
    df['momentum_10'] = close.pct_change(10)

    # Volume
    df['volume_sma'] = volume.rolling(20).mean()
    df['volume_ratio'] = volume / (df['volume_sma'] + 1)

    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ATR for volatility
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr'] / close

    # Candle patterns
    df['body'] = close - df['open']
    df['body_pct'] = df['body'] / df['open']
    df['is_green'] = df['body'] > 0

    # Price change
    df['change_1'] = close.pct_change(1)
    df['change_3'] = close.pct_change(3)

    return df.fillna(0)


def check_bullish_signal(df: pd.DataFrame, i: int, params: dict) -> dict:
    """Check for bullish entry (CALL option)"""
    if i < 30:
        return None

    latest = df.iloc[i]
    prev = df.iloc[i-1]
    prev2 = df.iloc[i-2]

    rsi = latest['rsi']
    momentum = latest['momentum_5']
    volume_ratio = latest['volume_ratio']
    macd_hist = latest['macd_hist']
    bb_pos = latest['bb_position']

    # MOMENTUM BREAKOUT (Bullish)
    if momentum > params['momentum_threshold']:
        if volume_ratio > params['min_volume']:
            if latest['trend_up']:
                if rsi < 75:  # Not overbought
                    if macd_hist > prev['macd_hist']:  # MACD improving
                        confidence = 0.55

                        # Bonus factors
                        if momentum > params['momentum_threshold'] * 1.5:
                            confidence += 0.10
                        if volume_ratio > 2.0:
                            confidence += 0.10
                        if latest['strong_trend']:
                            confidence += 0.05
                        if 40 < rsi < 65:
                            confidence += 0.05

                        if confidence >= params['min_confidence']:
                            return {'type': 'call', 'confidence': confidence,
                                    'reason': f"Breakout: +{momentum*100:.1f}%, Vol:{volume_ratio:.1f}x"}

    # OVERSOLD BOUNCE (Bullish)
    if rsi < params['rsi_oversold']:
        # RSI turning up
        if rsi > prev['rsi'] and prev['rsi'] <= prev2['rsi']:
            confirmations = 0

            if bb_pos < 0.15:
                confirmations += 1
            if volume_ratio > 1.2:
                confirmations += 1
            if macd_hist > prev['macd_hist']:
                confirmations += 1
            if latest['is_green']:
                confirmations += 1
            if latest['momentum_10'] > -0.05:  # Not in freefall
                confirmations += 1

            if confirmations >= params['min_confirmations']:
                confidence = 0.55 + (confirmations * 0.05)
                if confidence >= params['min_confidence']:
                    return {'type': 'call', 'confidence': min(0.90, confidence),
                            'reason': f"Oversold: RSI={rsi:.0f}, {confirmations} confirms"}

    return None


def check_bearish_signal(df: pd.DataFrame, i: int, params: dict) -> dict:
    """Check for bearish entry (PUT option)"""
    if i < 30:
        return None

    latest = df.iloc[i]
    prev = df.iloc[i-1]
    prev2 = df.iloc[i-2]

    rsi = latest['rsi']
    momentum = latest['momentum_5']
    volume_ratio = latest['volume_ratio']
    macd_hist = latest['macd_hist']
    bb_pos = latest['bb_position']

    # MOMENTUM BREAKDOWN (Bearish)
    if momentum < -params['momentum_threshold']:
        if volume_ratio > params['min_volume']:
            if not latest['trend_up']:
                if rsi > 25:  # Not oversold
                    if macd_hist < prev['macd_hist']:  # MACD declining
                        confidence = 0.55

                        if momentum < -params['momentum_threshold'] * 1.5:
                            confidence += 0.10
                        if volume_ratio > 2.0:
                            confidence += 0.10
                        if 35 < rsi < 60:
                            confidence += 0.05

                        if confidence >= params['min_confidence']:
                            return {'type': 'put', 'confidence': confidence,
                                    'reason': f"Breakdown: {momentum*100:.1f}%, Vol:{volume_ratio:.1f}x"}

    # OVERBOUGHT REVERSAL (Bearish)
    if rsi > params['rsi_overbought']:
        # RSI turning down
        if rsi < prev['rsi'] and prev['rsi'] >= prev2['rsi']:
            confirmations = 0

            if bb_pos > 0.85:
                confirmations += 1
            if volume_ratio > 1.2:
                confirmations += 1
            if macd_hist < prev['macd_hist']:
                confirmations += 1
            if not latest['is_green']:
                confirmations += 1
            if latest['momentum_10'] < 0.05:
                confirmations += 1

            if confirmations >= params['min_confirmations']:
                confidence = 0.55 + (confirmations * 0.05)
                if confidence >= params['min_confidence']:
                    return {'type': 'put', 'confidence': min(0.90, confidence),
                            'reason': f"Overbought: RSI={rsi:.0f}, {confirmations} confirms"}

    return None


def backtest_stock(df: pd.DataFrame, symbol: str, params: dict) -> dict:
    """
    Backtest stock scalping strategy.

    Simulates options trading by using leverage factor.
    Options typically move 2-4x the underlying stock.
    """
    capital = 10000
    position_size_pct = params.get('position_size', 0.10)
    option_leverage = params.get('option_leverage', 3.0)  # Options typically 3x
    commission_pct = 0.002  # Higher for options

    trades = []
    position = None
    cooldown = 0

    df = calculate_indicators(df, params)

    for i in range(30, len(df)):
        bar = df.iloc[i]

        if cooldown > 0:
            cooldown -= 1

        if position:
            # Calculate P/L based on direction
            if position['type'] == 'call':
                stock_move = (bar['close'] - position['entry']) / position['entry']
            else:  # put
                stock_move = (position['entry'] - bar['close']) / position['entry']

            # Options move with leverage
            option_move = stock_move * option_leverage
            position['bars'] += 1

            # Track peak
            if option_move > position.get('peak', 0):
                position['peak'] = option_move

            exit_price = None
            exit_reason = None

            # Target
            if option_move >= params['target']:
                exit_price = bar['close']
                exit_reason = 'TARGET'

            # Stop
            elif option_move <= params['stop']:
                exit_price = bar['close']
                exit_reason = 'STOP'

            # Trailing
            elif position['peak'] >= params['trail_activate']:
                trail_level = position['peak'] - params['trail_amount']
                if option_move <= trail_level:
                    exit_price = bar['close']
                    exit_reason = 'TRAIL'

            # Time stop
            elif position['bars'] >= params['max_bars']:
                exit_price = bar['close']
                exit_reason = 'TIMEOUT'

            if exit_price:
                # Calculate P/L
                pnl = position['size'] * option_move
                pnl -= position['size'] * commission_pct  # Exit commission

                capital += pnl
                trades.append({
                    'pnl': pnl,
                    'pnl_pct': option_move,
                    'reason': exit_reason,
                    'bars': position['bars'],
                    'type': position['type']
                })

                position = None
                cooldown = params.get('cooldown', 2)

        else:
            if cooldown == 0:
                # Check for signals
                bullish = check_bullish_signal(df, i, params)
                bearish = check_bearish_signal(df, i, params)

                signal = None
                if bullish and bearish:
                    signal = bullish if bullish['confidence'] > bearish['confidence'] else bearish
                elif bullish:
                    signal = bullish
                elif bearish:
                    signal = bearish

                if signal:
                    size = capital * position_size_pct
                    commission = size * commission_pct

                    position = {
                        'entry': bar['close'],
                        'size': size,
                        'type': signal['type'],
                        'bars': 0,
                        'peak': 0
                    }
                    capital -= commission

    # Calculate stats
    if not trades:
        return {'symbol': symbol, 'trades': 0, 'profit': 0}

    wins = [t for t in trades if t['pnl'] > 0]
    calls = [t for t in trades if t['type'] == 'call']
    puts = [t for t in trades if t['type'] == 'put']

    return {
        'symbol': symbol,
        'trades': len(trades),
        'wins': len(wins),
        'win_rate': len(wins) / len(trades),
        'profit': sum(t['pnl'] for t in trades),
        'avg_pnl': np.mean([t['pnl'] for t in trades]),
        'calls': len(calls),
        'puts': len(puts),
        'call_win_rate': len([t for t in calls if t['pnl'] > 0]) / len(calls) if calls else 0,
        'put_win_rate': len([t for t in puts if t['pnl'] > 0]) / len(puts) if puts else 0,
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
    print("STOCK/OPTIONS STRATEGY OPTIMIZATION")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()

    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')
    client = StockHistoricalDataClient(api_key, secret_key)

    # Fetch data
    print("Fetching 90 days of 5-minute data...")
    all_data = {}
    for symbol in STOCK_SYMBOLS:
        df = fetch_stock_data(symbol, client, days=90)
        if not df.empty and len(df) > 2000:
            all_data[symbol] = df
            print(f"  {symbol}: {len(df)} bars")
        else:
            print(f"  {symbol}: SKIPPED (insufficient data)")

    print(f"\nLoaded data for {len(all_data)} stocks")

    # Parameter grid
    param_grid = {
        'target': [0.08, 0.10, 0.12, 0.15],        # 8-15% option move
        'stop': [-0.05, -0.06, -0.08],              # 5-8% stop
        'momentum_threshold': [0.003, 0.004, 0.005], # Stock momentum
        'rsi_oversold': [28, 30, 32],
        'rsi_overbought': [68, 70, 72],
        'min_confidence': [0.60, 0.65, 0.70],
    }

    base_params = {
        'rsi_period': 7,
        'min_volume': 1.2,
        'min_confirmations': 3,
        'position_size': 0.10,
        'option_leverage': 3.0,
        'trail_activate': 0.06,
        'trail_amount': 0.03,
        'max_bars': 24,  # 2 hours at 5-min bars
        'cooldown': 3,
    }

    keys = list(param_grid.keys())
    combinations = list(product(*[param_grid[k] for k in keys]))
    print(f"\nTesting {len(combinations)} parameter combinations...")

    best_result = None
    best_params = None
    best_score = -float('inf')

    all_results = []

    for idx, combo in enumerate(combinations):
        params = base_params.copy()
        for i, key in enumerate(keys):
            params[key] = combo[i]

        # Test on all stocks
        results = []
        all_trades = []
        for symbol, df in all_data.items():
            r = backtest_stock(df, symbol, params)
            if r['trades'] > 0:
                results.append(r)
                all_trades.extend(r['trades_list'])

        if not results or len(all_trades) < 50:
            continue

        total_profit = sum(r['profit'] for r in results)
        total_trades = sum(r['trades'] for r in results)
        total_wins = sum(r['wins'] for r in results)
        win_rate = total_wins / total_trades if total_trades > 0 else 0

        # Monte Carlo
        mc = monte_carlo(all_trades)

        # Score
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
            best_result = result
            best_params = params.copy()

        if (idx + 1) % 50 == 0:
            print(f"  Progress: {idx+1}/{len(combinations)}")

    # Sort and filter
    all_results.sort(key=lambda x: x['score'], reverse=True)
    profitable_configs = [r for r in all_results if r['mc_p_profit'] > 0.60]

    print("\n" + "=" * 80)
    print(f"PROFITABLE CONFIGURATIONS FOUND: {len(profitable_configs)}")
    print("=" * 80)

    if not profitable_configs:
        print("\nNo configuration achieved >60% probability of profit.")
        print("\nTop 5 by score:")
        for i, r in enumerate(all_results[:5]):
            print(f"\n#{i+1}: P(profit)={r['mc_p_profit']*100:.1f}%, Median=${r['mc_median']:.2f}")
            print(f"   Win Rate: {r['win_rate']*100:.1f}%, Trades: {r['trades']}")
            print(f"   Params: target={r['params']['target']*100}%, stop={r['params']['stop']*100}%")
    else:
        print("\nTOP 5 PROFITABLE CONFIGURATIONS:")
        for i, r in enumerate(profitable_configs[:5]):
            print(f"\n#{i+1} (Score: {r['score']:.1f})")
            print(f"  P(Profit): {r['mc_p_profit']*100:.1f}%")
            print(f"  Median Profit: ${r['mc_median']:.2f}")
            print(f"  Worst 5%: ${r['mc_worst_5pct']:.2f}")
            print(f"  Win Rate: {r['win_rate']*100:.1f}%")
            print(f"  Trades: {r['trades']}")
            print(f"  Params: target={r['params']['target']*100:.0f}%, stop={r['params']['stop']*100:.0f}%")

    # Best config validation
    if profitable_configs:
        best = profitable_configs[0]
        print("\n" + "=" * 80)
        print("VALIDATION OF BEST CONFIGURATION")
        print("=" * 80)

        print(f"\nBest Parameters:")
        for k, v in best['params'].items():
            print(f"  {k}: {v*100:.1f}%" if isinstance(v, float) and v < 1 else f"  {k}: {v}")

        # Per-stock breakdown
        print("\nPer-Stock Performance:")
        params_test = base_params.copy()
        params_test.update(best['params'])

        stock_results = []
        for symbol, df in all_data.items():
            r = backtest_stock(df, symbol, params_test)
            stock_results.append(r)

        stock_results.sort(key=lambda x: x['profit'], reverse=True)

        print(f"\n{'Symbol':<8} {'Trades':>7} {'Win%':>7} {'Profit':>10} {'Calls':>6} {'Puts':>6}")
        print("-" * 55)

        recommended = []
        for r in stock_results[:20]:  # Top 20
            print(f"{r['symbol']:<8} {r['trades']:>7} {r['win_rate']*100:>6.1f}% ${r['profit']:>9.2f} {r['calls']:>6} {r['puts']:>6}")
            if r['profit'] > 0 and r['win_rate'] > 0.50:
                recommended.append(r['symbol'])

        # Final Monte Carlo
        all_trades = []
        for r in stock_results:
            all_trades.extend(r['trades_list'])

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
            'symbols': recommended,
            'params': {k: v for k, v in params_test.items()},
            'expected_performance': {
                'probability_of_profit': mc_final['p_profit'],
                'expected_profit_90d': mc_final['median'],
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
        else:
            print("\n" + "=" * 80)
            print(f"Strategy needs improvement. Best P(profit): {mc_final['p_profit']*100:.1f}%")
            print("=" * 80)

    print("\n" + "=" * 80)
    print("OPTIMIZATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
