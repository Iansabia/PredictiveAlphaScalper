import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta
from dotenv import load_dotenv

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.strategy.signals import SignalGenerator, SignalType, Signal

# Modified Generator for Optimization
class ShortOptimizedSignalGenerator(SignalGenerator):
    def __init__(self, config, short_adx=20, ignore_kalman=False):
        super().__init__(config)
        self.short_adx = short_adx
        self.ignore_kalman = ignore_kalman

    def check_short_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        # Volatility filter
        atr_pct = row.get('atr_pct')
        if atr_pct is not None and not pd.isna(atr_pct):
            if atr_pct < self.min_atr_pct or atr_pct > self.max_atr_pct:
                return None

        if pd.isna(row['histogram']) or pd.isna(prev_row['histogram']): return None
        
        # Relaxed logic
        hist_cross = prev_row['histogram'] >= 0 and row['histogram'] < 0
        hist_falling = row['histogram'] < prev_row['histogram'] and row['histogram'] < 0
        valid_hist = hist_cross or hist_falling
        
        macd_confirmed = row['macd'] < row['signal']
        
        # Kalman (Optional ignore for speed)
        kalman_aligned = True
        if not self.ignore_kalman:
            kalman_aligned = row.get('kalman_slope', 0) < 0
            
        # ADX (Tunable)
        adx_ok = row.get('adx', 0) > self.short_adx

        if valid_hist and macd_confirmed and kalman_aligned and adx_ok:
            stop_loss = row['close'] * (1 + self.atr_multiplier * row.get('atr_pct', 0.01))
            return Signal(SignalType.SHORT, row['close'], stop_loss, "Opt Short")
        return None

def run_short_optimization():
    load_dotenv()
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Use BTC Bear Window (Hardcoded from previous finding for speed, or re-fetch)
    # Start: 2025-11-13 13:21:00+00:00 (approx)
    # Actually let's just fetch the last 7 days and find the crash again to be dynamic
    symbol = 'BTC/USD'
    client = AlpacaClient()
    print("Fetching data...")
    try:
        df = client.get_bars(symbol, timeframe="1Min", limit=10000)
    except:
        print("Fetch failed")
        return

    # Find worst 1000 bars
    worst_ret = 1
    worst_idx = 0
    window_len = 1000
    for i in range(0, len(df)-window_len, 100):
        w = df.iloc[i : i+window_len]
        ret = (w.iloc[-1]['close'] - w.iloc[0]['close']) / w.iloc[0]['close']
        if ret < worst_ret:
            worst_ret = ret
            worst_idx = i
            
    bear_df = df.iloc[worst_idx : worst_idx+window_len].copy()
    print(f"Bear Window: {bear_df.index[0]} -> {bear_df.index[-1]} (Drop: {worst_ret*100:.2f}%)")

    scenarios = [
        {'name': 'BASELINE (ADX 20)', 'adx': 20, 'no_kalman': False},
        {'name': 'FAST (ADX 15)', 'adx': 15, 'no_kalman': False},
        {'name': 'FASTER (ADX 10)', 'adx': 10, 'no_kalman': False},
        {'name': 'PANIC (ADX 10 + No Kalman)', 'adx': 10, 'no_kalman': True},
    ]
    
    print(f"\n{'SCENARIO':<25} | {'TRADES':<6} | {'PnL %':<8} | {'WIN RATE':<8} | {'MAX DD':<8}")
    print("-" * 75)
    
    for sc in scenarios:
        bt = Backtester(bear_df, config)
        bt.signals = ShortOptimizedSignalGenerator(config, short_adx=sc['adx'], ignore_kalman=sc['no_kalman'])
        
        res = bt.run()
        print(f"{sc['name']:<25} | {res.total_trades:<6} | {res.total_return*100:>7.2f}% | {res.win_rate*100:>7.1f}% | {res.max_drawdown*100:>7.2f}%")

if __name__ == "__main__":
    run_short_optimization()
