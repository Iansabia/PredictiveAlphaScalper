import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta
from dotenv import load_dotenv

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from monte_carlo_sim import MonteCarloSimulator

def run_bear_monte_carlo():
    load_dotenv()
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    # diverse list of assets to stress test
    symbols = ['BCH/USD', 'UNI/USD', 'DOGE/USD', 'XRP/USD', 'SPY', 'TSLA']
    
    client = AlpacaClient()
    start_date = datetime.now() - timedelta(days=60) # Look back further for stocks
    
    overall_results = []

    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f">>> STRESS TESTING {symbol} (BEAR MARKET SCENARIO)")
        print(f"{'='*60}")
        
        bars_needed = 5000 # Cap at 5000 to be safe with limits
        window_size = 500 # Shorter window for sharper crashes
        
        try:
            # Stocks need adjustment for market hours, keep it simple for now
            df = client.get_bars(symbol, timeframe="1Min", limit=bars_needed, start_date=start_date)
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            continue

        if len(df) < window_size:
            print(f"Skipping {symbol}: Not enough data ({len(df)} bars)")
            continue

        # Find the WORST buy & hold performance window
        worst_return = 1.0
        worst_window_idx = 0
        step = 50 
        
        for i in range(0, len(df) - window_size, step):
            window = df.iloc[i : i+window_size]
            start_price = window.iloc[0]['close']
            end_price = window.iloc[-1]['close']
            ret = (end_price - start_price) / start_price
            
            if ret < worst_return:
                worst_return = ret
                worst_window_idx = i

        best_bear_window = df.iloc[worst_window_idx : worst_window_idx + window_size].copy()
        
        start_t = best_bear_window.index[0]
        end_t = best_bear_window.index[-1]
        print(f"CRASH WINDOW: {start_t} -> {end_t}")
        print(f"Market Drop: {worst_return*100:.2f}%")

        # Run Monte Carlo on this specific Bear slice
        print(f"Running 30 Monte Carlo Simulations...")
        
        mc_sim = MonteCarloSimulator(
            df=best_bear_window,
            config=config,
            num_simulations=30,
            initial_capital=100000
        )
        
        results = mc_sim.run()
        
        # Quick stats
        prob_profit = (results['total_return'] > 0).sum() / len(results) * 100
        avg_return = results['total_return'].mean() * 100
        max_dd = results['max_drawdown'].mean() * 100
        
        overall_results.append({
            'Symbol': symbol,
            'Market Return': f"{worst_return*100:.2f}%",
            'Bot Return': f"{avg_return:.2f}%",
            'Win Rate': f"{prob_profit:.0f}%",
            'Max DD': f"{max_dd:.2f}%"
        })
        
        # Plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plot_name = f'bear_mc_{symbol.replace("/", "_")}_{timestamp}.png'
        mc_sim.plot_results(results, f"{symbol} (Bear)")
        print(f"Saved plot: {plot_name}")

    print(f"\n{'='*60}")
    print("FINAL BEAR MARKET STRESS TEST SUMMARY")
    print(f"{'='*60}")
    print(f"{'SYMBOL':<10} | {'MARKET':<10} | {'BOT AVG':<10} | {'PROB PROFIT':<12} | {'MAX DD':<10}")
    print("-" * 65)
    for r in overall_results:
        print(f"{r['Symbol']:<10} | {r['Market Return']:<10} | {r['Bot Return']:<10} | {r['Win Rate']:<12} | {r['Max DD']:<10}")
    print("-" * 65)


if __name__ == "__main__":
    run_bear_monte_carlo()
