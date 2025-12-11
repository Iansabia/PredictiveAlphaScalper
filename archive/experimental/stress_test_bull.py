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

def run_bull_stress_test():
    load_dotenv()
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    # We test on BTC as the main market driver
    symbol = 'BTC/USD'
    bars_needed = 20000 # Deep scan for a good rally
    window_size = 1000
    
    print(f"Fetching {bars_needed} bars for {symbol} to find a Bull Market...")
    client = AlpacaClient()
    start_date = datetime.now() - timedelta(days=60)
    
    try:
        df = client.get_bars(symbol, timeframe="1Min", limit=bars_needed, start_date=start_date)
    except Exception as e:
        print(f"Error fetching data: {e}")
        return

    if len(df) < window_size:
        print(f"Not enough data found ({len(df)} bars).")
        return

    print(f"Downloaded {len(df)} bars.")

    # Find the BEST buy & hold performance window
    best_return = -1.0
    best_window_idx = 0
    step = 50 
    
    for i in range(0, len(df) - window_size, step):
        window = df.iloc[i : i+window_size]
        start_price = window.iloc[0]['close']
        end_price = window.iloc[-1]['close']
        ret = (end_price - start_price) / start_price
        
        if ret > best_return:
            best_return = ret
            best_window_idx = i

    best_bull_window = df.iloc[best_window_idx : best_window_idx + window_size].copy()
    
    print("\n" + "="*50)
    print(" BEST BULL MARKET PERIOD DISCOVERED ")
    print("="*50)
    print(f"Start: {best_bull_window.index[0]}")
    print(f"End:   {best_bull_window.index[-1]}")
    print(f"Buy & Hold Return: +{best_return*100:.2f}% (RALLY)")
    print("-" * 50)

    # Now Run Backtest
    print("\n>>> Testing Bot Trend Capture...")
    
    bt = Backtester(best_bull_window, config)
    res = bt.run()
    
    print("-" * 50)
    print(f"Bot Return:       {res.total_return*100:.2f}%")
    print(f"Max Drawdown:     {res.max_drawdown*100:.2f}%")
    print(f"Total Trades:     {res.total_trades}")
    print(f"Win Rate:         {res.win_rate*100:.1f}%")
    
    capture_ratio = res.total_return / best_return if best_return > 0 else 0
    print(f"\nTREND CAPTURE:    {capture_ratio*100:.1f}% of the move")
    
    if capture_ratio > 0.4:
        print("✅ SUCCESS: Bot captured significant upside.")
    elif capture_ratio > 0.2:
        print("⚠️ ACCEPTABLE: Bot captured some upside but lagged.")
    else:
        print("❌ FAILURE: Bot missed the rally.")
    print("="*50)

if __name__ == "__main__":
    run_bull_stress_test()
