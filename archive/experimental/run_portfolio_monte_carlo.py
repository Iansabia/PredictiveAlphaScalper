import yaml
import pandas as pd
from dotenv import load_dotenv
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from monte_carlo_sim import MonteCarloSimulator

def run_portfolio_monte_carlo():
    load_dotenv()
    
    # Portfolio of confirmed winners
    assets = [
        'XRP/USD', 'UNI/USD', 'LINK/USD', 
        'BCH/USD', 'AAVE/USD', 'DOGE/USD', 'BTC/USD'
    ]
    
    # Simulation Parameters
    # 1 week of 1-min data = 60 mins * 24 hours * 7 days = 10,080 bars
    BARS = 10080 
    SIMULATIONS = 30 # Reduced slightly for speed, still effectively random
    
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    client = AlpacaClient()
    
    summary_data = []

    print(f"\n{'='*80}")
    print(f"🚀 RUNNING 1-WEEK MONTE CARLO PORTFOLIO STRESS TEST")
    print(f"Assets: {len(assets)} | Bars: {BARS} | Sims per Asset: {SIMULATIONS}")
    print(f"{'='*80}\n")

    for symbol in assets:
        print(f"Processing {symbol}...")
        try:
            # Fetch Data
            df = client.get_bars(symbol, timeframe="1Min", limit=BARS)
            if len(df) < 1000:
                print(f"⚠️ Insufficient data for {symbol} (Got {len(df)} bars). Skipping.")
                continue
                
            # Run Simulation
            mc = MonteCarloSimulator(df, config, num_simulations=SIMULATIONS, initial_capital=100000)
            results = mc.run()
            
            # Aggregate Stats
            mean_ret = results['total_return'].mean()
            prob_profit = (results['total_return'] > 0).sum() / len(results) * 100
            worst_case = results['max_drawdown'].min()
            sharpe = results['sharpe_ratio'].mean()
            
            summary_data.append({
                'Asset': symbol,
                'Prob Profit': prob_profit,
                'Mean Return': mean_ret,
                'Worst DD': worst_case,
                'Sharpe': sharpe
            })
            
            # Save individual plot
            mc.plot_results(results, symbol)
            
        except Exception as e:
            print(f"❌ Error simulating {symbol}: {e}")

    # Print Final League Table
    print(f"\n{'='*80}")
    print(f"{'ASSET':<10} | {'PROB PROFIT':<12} | {'MEAN RETURN':<12} | {'WORST DD':<10} | {'SHARPE'}")
    print(f"{'-'*80}")
    
    # Sort by Probability of Profit
    summary_data.sort(key=lambda x: x['Prob Profit'], reverse=True)
    
    for row in summary_data:
        p_profit = f"{row['Prob Profit']:.1f}%"
        mean_r = f"{row['Mean Return']*100:+.2f}%"
        dd = f"{row['Worst DD']*100:.2f}%"
        sharpe = f"{row['Sharpe']:.2f}"
        
        # Color coding simplified for text output
        verdict = "✅" if row['Prob Profit'] > 50 else "⚠️"
        
        print(f"{row['Asset']:<10} | {p_profit:<12} | {mean_r:<12} | {dd:<10} | {sharpe} {verdict}")

    print(f"{'='*80}\n")

if __name__ == "__main__":
    run_portfolio_monte_carlo()
