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
class LongOptimizedSignalGenerator(SignalGenerator):
    def __init__(self, config, long_adx=20, atr_mult=3):
        super().__init__(config)
        self.long_adx = long_adx
        self.atr_multiplier = atr_mult # Override config multiplier

    def check_long_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        # Volatility filter
        atr_pct = row.get('atr_pct')
        if atr_pct is not None and not pd.isna(atr_pct):
            if atr_pct < self.min_atr_pct or atr_pct > self.max_atr_pct:
                return None

        if pd.isna(row['histogram']) or pd.isna(prev_row['histogram']): return None
        
        # Relaxed logic
        hist_cross = prev_row['histogram'] <= 0 and row['histogram'] > 0
        hist_rising = row['histogram'] > prev_row['histogram'] and row['histogram'] > 0
        valid_hist = hist_cross or hist_rising
        
        macd_confirmed = row['macd'] > row['signal']
        
        kalman_aligned = row.get('kalman_slope', 0) > 0
        
        # ADX (Tunable)
        adx_ok = row.get('adx', 0) > self.long_adx

        if valid_hist and macd_confirmed and kalman_aligned and adx_ok:
            stop_loss = row['close'] * (1 - self.atr_multiplier * row.get('atr_pct', 0.01))
            return Signal(SignalType.LONG, row['close'], stop_loss, "Opt Long")
        return None

def run_long_optimization():
    load_dotenv()
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Use BTC Bull Window (Re-fetch logic)
    symbol = 'BTC/USD'
    client = AlpacaClient()
    print("Fetching data...")
    try:
        df = client.get_bars(symbol, timeframe="1Min", limit=20000)
    except:
        print("Fetch failed")
        return

    # Find BEST 1000 bars
    best_ret = -1
    best_idx = 0
    window_len = 1000
    for i in range(0, len(df)-window_len, 100):
        w = df.iloc[i : i+window_len]
        ret = (w.iloc[-1]['close'] - w.iloc[0]['close']) / w.iloc[0]['close']
        if ret > best_ret:
            best_ret = ret
            best_idx = i
            
    bull_df = df.iloc[best_idx : best_idx+window_len].copy()
    print(f"Bull Window: {bull_df.index[0]} -> {bull_df.index[-1]} (Rally: +{best_ret*100:.2f}%)")

    scenarios = [
        {'name': 'BASELINE (ADX 20, ATR 3)', 'adx': 20, 'mult': 3},
        {'name': 'FASTER (ADX 15, ATR 3)', 'adx': 15, 'mult': 3},
        {'name': 'AGGRESSIVE (ADX 10, ATR 3)', 'adx': 10, 'mult': 3},
        {'name': 'ROOMY (ADX 20, ATR 5)', 'adx': 20, 'mult': 5},
        {'name': 'FAST+ROOMY (ADX 15, ATR 5)', 'adx': 15, 'mult': 5},
        {'name': 'IDEAL (ADX 10, ATR 5)', 'adx': 10, 'mult': 5},
    ]
    
    print(f"\n{'SCENARIO':<25} | {'TRADES':<6} | {'PnL %':<8} | {'WIN RATE':<8} | {'MAX DD':<8}")
    print("-" * 75)
    
    for sc in scenarios:
        bt = Backtester(bull_df, config)
        bt.signals = LongOptimizedSignalGenerator(config, long_adx=sc['adx'], atr_mult=sc['mult'])
        
        res = bt.run()
        print(f"{sc['name']:<25} | {res.total_trades:<6} | {res.total_return*100:>7.2f}% | {res.win_rate*100:>7.1f}% | {res.max_drawdown*100:>7.2f}%")

if __name__ == "__main__":
    run_long_optimization()
