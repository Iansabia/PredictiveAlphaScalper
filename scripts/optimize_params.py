"""
Parameter Optimization for New Model
Tests different parameter combinations to find optimal settings.
"""

import yaml
import sys
import os
from itertools import product
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester

load_dotenv()

# Parameter grid to test
PARAM_GRID = {
    'adx_threshold': [15, 20, 25],
    'atr_multiplier': [2.0, 2.5, 3.0],
    'max_candles_open': [10, 15, 20],
    'reversal_exit_profit_pct': [0.001, 0.002, 0.003]
}

SYMBOLS = ['BTC/USD', 'ETH/USD']  # Test on 2 symbols for speed
BARS = 2000
INITIAL_CAPITAL = 10000

def create_config_variant(base_config, params):
    """Create a config variant with specific parameters."""
    config = yaml.safe_load(yaml.dump(base_config))  # Deep copy
    config['strategy']['adx_threshold'] = params['adx_threshold']
    config['risk']['atr_multiplier'] = params['atr_multiplier']
    config['risk']['max_candles_open'] = params['max_candles_open']
    config['strategy']['reversal_exit_profit_pct'] = params['reversal_exit_profit_pct']
    return config

def main():
    # Load base config
    with open('config/settings.yaml') as f:
        base_config = yaml.safe_load(f)
    
    client = AlpacaClient()
    
    print("=" * 80)
    print("PARAMETER OPTIMIZATION")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Fetch data once
    data = {}
    for symbol in SYMBOLS:
        print(f"Fetching {symbol}...")
        df = client.get_bars(symbol, timeframe="1Min", limit=BARS)
        data[symbol] = df
        bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
        print(f"  {len(df)} bars, B&H: {bh_return:+.2f}%")
    
    # Generate all parameter combinations
    param_names = list(PARAM_GRID.keys())
    param_values = list(PARAM_GRID.values())
    combinations = list(product(*param_values))
    
    print(f"\nTesting {len(combinations)} parameter combinations...")
    print()
    
    results = []
    
    for i, combo in enumerate(combinations):
        params = dict(zip(param_names, combo))
        config = create_config_variant(base_config, params)
        
        total_return = 0
        total_alpha = 0
        total_trades = 0
        total_wr = 0
        
        for symbol, df in data.items():
            bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
            
            bt = Backtester(df, config, initial_capital=INITIAL_CAPITAL)
            result = bt.run()
            
            strat_return = result.total_return * 100
            total_return += strat_return
            total_alpha += (strat_return - bh_return)
            total_trades += result.total_trades
            total_wr += result.win_rate * 100
        
        avg_return = total_return / len(SYMBOLS)
        avg_alpha = total_alpha / len(SYMBOLS)
        avg_wr = total_wr / len(SYMBOLS)
        
        results.append({
            **params,
            'avg_return': avg_return,
            'avg_alpha': avg_alpha,
            'avg_wr': avg_wr,
            'total_trades': total_trades
        })
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{len(combinations)}...")
    
    # Sort by alpha
    results.sort(key=lambda x: x['avg_alpha'], reverse=True)
    
    print("\n" + "=" * 80)
    print("TOP 10 PARAMETER COMBINATIONS (by Alpha)")
    print("=" * 80)
    
    print(f"\n{'ADX':<6} {'ATR_M':<7} {'MaxBar':<7} {'RevExit':<8} {'Return':>10} {'Alpha':>10} {'WinRate':>10} {'Trades':>8}")
    print("-" * 80)
    
    for r in results[:10]:
        print(f"{r['adx_threshold']:<6} {r['atr_multiplier']:<7} {r['max_candles_open']:<7} {r['reversal_exit_profit_pct']:<8} {r['avg_return']:>+9.2f}% {r['avg_alpha']:>+9.2f}% {r['avg_wr']:>9.1f}% {r['total_trades']:>8}")
    
    print("\n" + "=" * 80)
    print("WORST 5 PARAMETER COMBINATIONS (by Alpha)")
    print("=" * 80)
    
    print(f"\n{'ADX':<6} {'ATR_M':<7} {'MaxBar':<7} {'RevExit':<8} {'Return':>10} {'Alpha':>10} {'WinRate':>10} {'Trades':>8}")
    print("-" * 80)
    
    for r in results[-5:]:
        print(f"{r['adx_threshold']:<6} {r['atr_multiplier']:<7} {r['max_candles_open']:<7} {r['reversal_exit_profit_pct']:<8} {r['avg_return']:>+9.2f}% {r['avg_alpha']:>+9.2f}% {r['avg_wr']:>9.1f}% {r['total_trades']:>8}")
    
    # Recommendation
    best = results[0]
    print("\n" + "=" * 80)
    print("RECOMMENDED SETTINGS (Best Alpha)")
    print("=" * 80)
    print(f"  adx_threshold:           {best['adx_threshold']}")
    print(f"  atr_multiplier:          {best['atr_multiplier']}")
    print(f"  max_candles_open:        {best['max_candles_open']}")
    print(f"  reversal_exit_profit_pct: {best['reversal_exit_profit_pct']}")
    print(f"\n  Expected Avg Return: {best['avg_return']:+.2f}%")
    print(f"  Expected Avg Alpha:  {best['avg_alpha']:+.2f}%")
    print(f"  Expected Win Rate:   {best['avg_wr']:.1f}%")
    print()

if __name__ == "__main__":
    main()
