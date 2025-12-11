#!/usr/bin/env python3
"""
Backtest the Mean Reversion Scalper with real Alpaca data.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

from src.strategy.mean_reversion_scalper import MeanReversionScalper, MeanReversionBacktester

from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame


def fetch_crypto_data(symbol: str, days: int = 7) -> pd.DataFrame:
    """Fetch minute-level crypto data"""
    client = CryptoHistoricalDataClient()
    request = CryptoBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=datetime.now() - timedelta(days=days),
        end=datetime.now()
    )
    bars = client.get_crypto_bars(request)
    if symbol not in bars.data or len(bars.data[symbol]) == 0:
        return pd.DataFrame()
    df = pd.DataFrame([{
        'timestamp': bar.timestamp,
        'open': bar.open,
        'high': bar.high,
        'low': bar.low,
        'close': bar.close,
        'volume': bar.volume
    } for bar in bars.data[symbol]])
    df.set_index('timestamp', inplace=True)
    return df


def fetch_stock_data(symbol: str, days: int = 7) -> pd.DataFrame:
    """Fetch minute-level stock data"""
    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')
    client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=datetime.now() - timedelta(days=days),
        end=datetime.now()
    )
    bars = client.get_stock_bars(request)
    if symbol not in bars.data or len(bars.data[symbol]) == 0:
        return pd.DataFrame()
    df = pd.DataFrame([{
        'timestamp': bar.timestamp,
        'open': bar.open,
        'high': bar.high,
        'low': bar.low,
        'close': bar.close,
        'volume': bar.volume
    } for bar in bars.data[symbol]])
    df.set_index('timestamp', inplace=True)
    return df


def run_backtest():
    print("=" * 80)
    print("MEAN REVERSION SCALPER BACKTEST")
    print("=" * 80)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    crypto_assets = ['BTC/USD', 'ETH/USD', 'DOGE/USD']
    stock_assets = ['SPY', 'QQQ', 'NVDA']

    all_results = []

    # Crypto
    print("=" * 80)
    print("CRYPTO (7 days, 1-minute bars)")
    print("=" * 80)

    for symbol in crypto_assets:
        print(f"\nFetching {symbol}...", end=" ")
        df = fetch_crypto_data(symbol, days=7)
        if df.empty:
            print("FAILED")
            continue
        print(f"{len(df)} bars")

        backtester = MeanReversionBacktester(
            initial_capital=10000,
            position_size_pct=0.03,
            commission_pct=0.001,
            slippage_pct=0.0002
        )
        results = backtester.backtest(df, symbol, can_short=False)
        results['symbol'] = symbol
        results['asset_class'] = 'crypto'
        all_results.append(results)

        print(f"\n--- {symbol} Results ---")
        print(f"  Total Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Total Return: {results['total_return']*100:.2f}%")
        print(f"  Sharpe Ratio: {results['sharpe']:.2f}")
        print(f"  Max Drawdown: {results['max_dd']*100:.2f}%")
        print(f"  Avg Hold: {results.get('avg_bars_held', 0):.1f} bars")
        print(f"  Profit Factor: {results['profit_factor']:.2f}")
        print(f"  Avg Win: {results['avg_win_pct']*100:.3f}%")
        print(f"  Avg Loss: {results['avg_loss_pct']*100:.3f}%")

        # Exit reasons
        if results.get('by_exit_reason'):
            print("  Exit Reasons:")
            for reason, stats in results['by_exit_reason'].items():
                wr = stats['wins'] / stats['count'] if stats['count'] > 0 else 0
                print(f"    {reason}: {stats['count']} trades, {wr*100:.1f}% win rate")

    # Stocks
    print("\n" + "=" * 80)
    print("STOCKS (7 days, 1-minute bars)")
    print("=" * 80)

    for symbol in stock_assets:
        print(f"\nFetching {symbol}...", end=" ")
        df = fetch_stock_data(symbol, days=7)
        if df.empty:
            print("FAILED")
            continue
        print(f"{len(df)} bars")

        backtester = MeanReversionBacktester(
            initial_capital=10000,
            position_size_pct=0.03,
            commission_pct=0.0005,
            slippage_pct=0.0001
        )
        results = backtester.backtest(df, symbol, can_short=True)
        results['symbol'] = symbol
        results['asset_class'] = 'stock'
        all_results.append(results)

        print(f"\n--- {symbol} Results ---")
        print(f"  Total Trades: {results['total_trades']}")
        print(f"  Win Rate: {results['win_rate']*100:.1f}%")
        print(f"  Total Return: {results['total_return']*100:.2f}%")
        print(f"  Sharpe Ratio: {results['sharpe']:.2f}")
        print(f"  Max Drawdown: {results['max_dd']*100:.2f}%")
        print(f"  Avg Hold: {results.get('avg_bars_held', 0):.1f} bars")
        print(f"  Profit Factor: {results['profit_factor']:.2f}")
        print(f"  Avg Win: {results['avg_win_pct']*100:.3f}%")
        print(f"  Avg Loss: {results['avg_loss_pct']*100:.3f}%")

        if results.get('by_exit_reason'):
            print("  Exit Reasons:")
            for reason, stats in results['by_exit_reason'].items():
                wr = stats['wins'] / stats['count'] if stats['count'] > 0 else 0
                print(f"    {reason}: {stats['count']} trades, {wr*100:.1f}% win rate")

    # Summary
    print("\n" + "=" * 80)
    print("OVERALL SUMMARY")
    print("=" * 80)

    if all_results:
        results_with_trades = [r for r in all_results if r['total_trades'] > 0]
        if results_with_trades:
            total_trades = sum(r['total_trades'] for r in results_with_trades)
            avg_win_rate = np.mean([r['win_rate'] for r in results_with_trades])
            avg_return = np.mean([r['total_return'] for r in results_with_trades])
            sharpe_vals = [r['sharpe'] for r in results_with_trades if not np.isnan(r['sharpe']) and not np.isinf(r['sharpe'])]
            avg_sharpe = np.mean(sharpe_vals) if sharpe_vals else 0

            print(f"\nAssets Tested: {len(results_with_trades)}")
            print(f"Total Trades: {total_trades}")
            print(f"Average Win Rate: {avg_win_rate*100:.1f}%")
            print(f"Average Return (7 days): {avg_return*100:.2f}%")
            print(f"Average Sharpe: {avg_sharpe:.2f}")

            avg_trades_per_day = total_trades / (7 * len(results_with_trades))
            print(f"Avg Trades Per Day (per asset): {avg_trades_per_day:.1f}")

            # By signal type
            print("\n--- By Signal Type ---")
            signal_stats = {}
            for r in results_with_trades:
                for sig_type, stats in r.get('by_signal_type', {}).items():
                    if sig_type not in signal_stats:
                        signal_stats[sig_type] = {'trades': 0, 'wins': 0, 'pnl': 0}
                    signal_stats[sig_type]['trades'] += stats.get('trades', 0)
                    signal_stats[sig_type]['wins'] += stats.get('wins', 0)
                    signal_stats[sig_type]['pnl'] += stats.get('pnl', 0)

            for sig_type, stats in signal_stats.items():
                if stats['trades'] > 0:
                    wr = stats['wins'] / stats['trades']
                    print(f"  {sig_type}: {stats['trades']} trades, {wr*100:.1f}% win rate, {stats['pnl']*100:.2f}% P/L")

    return all_results


if __name__ == "__main__":
    results = run_backtest()
