import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Add project root to path for imports
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester

def run_bear_stress_test():
    load_dotenv()
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    symbol = 'BTC/USD'
    bars_needed = 10000 # Fetch deep history
    window_size = 1000
    
    print(f"Fetching {bars_needed} bars for {symbol} to find a Bear Market...")
    client = AlpacaClient()
    
    # Fetch as much as possible
    # Note: Alpaca Paper free data might be limited, but let's try 30 days back
    # If 1 min bars, 30 days * 1440 = 43,200 bars. 
    # Let's ask for 30 days ago.
    start_date = datetime.now() - timedelta(days=30)
    
    try:
        df = client.get_bars(symbol, timeframe="1Min", limit=bars_needed, start_date=start_date)
    except Exception as e:
        print(f"Error fetching data: {e}")
        return

    if len(df) < window_size:
        print(f"Not enough data found ({len(df)} bars). Need {window_size}+ to find a window.")
        return

    print(f"Downloaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Slide a window to find the WORST buy & hold performance
    worst_return = 1.0
    worst_window_idx = 0
    
    # Simple stride to save time
    step = 50 
    
    for i in range(0, len(df) - window_size, step):
        window = df.iloc[i : i+window_size]
        start_price = window.iloc[0]['close']
        end_price = window.iloc[-1]['close']
        ret = (end_price - start_price) / start_price
        
        if ret < worst_return:
            worst_return = ret
            worst_window_idx = i

    best_bear_window = df.iloc[worst_window_idx : worst_window_idx + window_size]
    
    print("\n" + "="*50)
    print(" WORST MARKET PERIOD DISCOVERED ")
    print("="*50)
    print(f"Start: {best_bear_window.index[0]}")
    print(f"End:   {best_bear_window.index[-1]}")
    print(f"Buy & Hold Return: {worst_return*100:.2f}% (CRASH/DOWNTREND)")
    print("-" * 50)

    # Now Run Backtest on this Nightmare Scenario
    print("\n>>> Testing Bot Survival in Nightmare Scenario...")
    
    bt = Backtester(best_bear_window, config)
    res = bt.run()
    
    print("-" * 50)
    print(f"Bot Return:       {res.total_return*100:.2f}%")
    print(f"Max Drawdown:     {res.max_drawdown*100:.2f}%")
    print(f"Total Trades:     {res.total_trades}")
    print(f"Win Rate:         {res.win_rate*100:.1f}%")
    
    alpha = res.total_return - worst_return
    print(f"\nALPHA GENERATED:  {alpha*100:.2f}%")
    
    if res.total_return > worst_return:
        print("✅ SUCCESS: Bot beat the crashing market.")
    else:
        print("❌ FAILURE: Bot did worse than holding.")

    if res.max_drawdown > -0.05:
         print("✅ SAFETY: Drawdown kept within safe limits (<5%).")
    else:
         print("❌ DANGER: Drawdown exceeded safety limits.")
    print("="*50)

if __name__ == "__main__":
    run_bear_stress_test()
