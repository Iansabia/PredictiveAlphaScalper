#!/usr/bin/env python3
"""Backtest the Simple RSI Scalper"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

from src.strategy.simple_rsi_scalper import SimpleRSIScalper, SimpleRSIBacktester

from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest
from alpaca.data.timeframe import TimeFrame as TF, TimeFrameUnit


def fetch_crypto(symbol: str, days: int = 14) -> pd.DataFrame:
    """Fetch crypto data - 5-minute bars"""
    tf = TF(5, TimeFrameUnit.Minute)

    client = CryptoHistoricalDataClient()
    request = CryptoBarsRequest(
        symbol_or_symbols=symbol, timeframe=tf,
        start=datetime.now() - timedelta(days=days), end=datetime.now()
    )
    bars = client.get_crypto_bars(request)
    if symbol not in bars.data:
        return pd.DataFrame()
    df = pd.DataFrame([{
        'timestamp': b.timestamp, 'open': b.open, 'high': b.high,
        'low': b.low, 'close': b.close, 'volume': b.volume
    } for b in bars.data[symbol]])
    df.set_index('timestamp', inplace=True)
    return df


def fetch_stock(symbol: str, days: int = 14) -> pd.DataFrame:
    """Fetch stock data - 5-minute bars"""
    tf = TF(5, TimeFrameUnit.Minute)

    client = StockHistoricalDataClient(
        api_key=os.getenv('ALPACA_API_KEY'),
        secret_key=os.getenv('ALPACA_SECRET_KEY')
    )
    request = StockBarsRequest(
        symbol_or_symbols=symbol, timeframe=tf,
        start=datetime.now() - timedelta(days=days), end=datetime.now()
    )
    bars = client.get_stock_bars(request)
    if symbol not in bars.data:
        return pd.DataFrame()
    df = pd.DataFrame([{
        'timestamp': b.timestamp, 'open': b.open, 'high': b.high,
        'low': b.low, 'close': b.close, 'volume': b.volume
    } for b in bars.data[symbol]])
    df.set_index('timestamp', inplace=True)
    return df


def main():
    print("=" * 80)
    print("SIMPLE RSI SCALPER BACKTEST (5-min bars, 14 days)")
    print("=" * 80)
    print(f"Time: {datetime.now()}")
    print()

    all_results = []

    # Crypto - volatile assets (LONG ONLY)
    print("CRYPTO (long only, 0.3% target):")
    print("-" * 40)
    for symbol in ['BTC/USD', 'ETH/USD', 'DOGE/USD', 'SOL/USD']:
        print(f"Fetching {symbol}...", end=" ")
        df = fetch_crypto(symbol, days=14)
        if df.empty:
            print("FAILED")
            continue
        print(f"{len(df)} bars")

        bt = SimpleRSIBacktester(
            initial_capital=10000,
            position_size_pct=0.05,
            commission_pct=0.001
        )
        r = bt.backtest(df, symbol, can_short=False, is_crypto=True)
        all_results.append(r)

        print(f"  Trades: {r['total_trades']}, Win Rate: {r['win_rate']*100:.1f}%, Return: {r['total_return']*100:.2f}%")
        print(f"    Avg Win: {r['avg_win_pct']*100:.3f}%, Avg Loss: {r['avg_loss_pct']*100:.3f}%")
        if r.get('by_exit_reason'):
            for reason, stats in r['by_exit_reason'].items():
                wr = stats['wins']/stats['count'] if stats['count'] else 0
                print(f"    {reason}: {stats['count']} ({wr*100:.0f}% win)")
    print()

    # Volatile stocks (can short)
    print("VOLATILE STOCKS (long/short, 0.15% target):")
    print("-" * 40)
    for symbol in ['NVDA', 'AMD', 'TSLA', 'COIN']:
        print(f"Fetching {symbol}...", end=" ")
        df = fetch_stock(symbol, days=14)
        if df.empty:
            print("FAILED")
            continue
        print(f"{len(df)} bars")

        bt = SimpleRSIBacktester(
            initial_capital=10000,
            position_size_pct=0.05,
            commission_pct=0.0005
        )
        r = bt.backtest(df, symbol, can_short=True, is_crypto=False)
        all_results.append(r)

        print(f"  Trades: {r['total_trades']}, Win Rate: {r['win_rate']*100:.1f}%, Return: {r['total_return']*100:.2f}%")
        print(f"    Avg Win: {r['avg_win_pct']*100:.3f}%, Avg Loss: {r['avg_loss_pct']*100:.3f}%")
        if r.get('by_exit_reason'):
            for reason, stats in r['by_exit_reason'].items():
                wr = stats['wins']/stats['count'] if stats['count'] else 0
                print(f"    {reason}: {stats['count']} ({wr*100:.0f}% win)")
    print()

    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    results_with_trades = [r for r in all_results if r['total_trades'] > 0]
    if results_with_trades:
        print(f"Total Trades: {sum(r['total_trades'] for r in results_with_trades)}")
        print(f"Avg Win Rate: {np.mean([r['win_rate'] for r in results_with_trades])*100:.1f}%")
        print(f"Avg Return: {np.mean([r['total_return'] for r in results_with_trades])*100:.2f}%")

        # Best performers
        print("\nBest Performers:")
        sorted_results = sorted(results_with_trades, key=lambda x: x['win_rate'], reverse=True)
        for r in sorted_results[:3]:
            print(f"  {r['symbol']}: {r['win_rate']*100:.1f}% win rate, {r['total_return']*100:.2f}% return")


if __name__ == "__main__":
    main()
