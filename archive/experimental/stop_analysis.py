"""
Analyze stop loss effectiveness across different volatility assets.
"""
import yaml
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient
from src.indicators import IndicatorEngine
from src.utils.logger import setup_logger

load_dotenv()

# Load config
with open('config/settings.yaml') as f:
    config = yaml.safe_load(f)

client = AlpacaClient()
logger = setup_logger()

# Assets to analyze
symbols = ['AMC', 'AFRM', 'ROKU', 'DOGE/USD', 'BTC/USD', 'MARA']

results = []
for symbol in symbols:
    print(f"Analyzing {symbol}...")
    df = client.get_bars(symbol, timeframe="1Min", limit=2000)
    engine = IndicatorEngine(config)
    df = engine.calculate(df)
    df = df.iloc[config['trading']['warmup_bars']:]

    # ATR% statistics
    atr_pct = df['atr_pct'].dropna()

    # Price movement analysis
    returns = df['close'].pct_change().dropna()
    abs_returns = returns.abs()

    # Check how often a 1 ATR stop would be hit
    atr_multiplier = config['risk']['atr_multiplier']
    stop_distance_mean = atr_pct.mean() * atr_multiplier  # Stop distance as % of price

    # Compare to actual price movements
    # A stop hit means price moved more than stop distance in wrong direction
    stop_hit_potential = (abs_returns > stop_distance_mean).mean() * 100

    # 2-bar movement analysis (since we allow up to 5 bars)
    returns_2bar = df['close'].pct_change(2).dropna()
    abs_returns_2bar = returns_2bar.abs()

    # Average movement vs stop distance
    avg_move_to_stop = (abs_returns.mean() / stop_distance_mean) * 100

    results.append({
        'symbol': symbol,
        'price': df['close'].iloc[-1],
        'atr_pct_mean': atr_pct.mean() * 100,
        'atr_pct_5th': atr_pct.quantile(0.05) * 100,
        'atr_pct_95th': atr_pct.quantile(0.95) * 100,
        'stop_distance_mean': stop_distance_mean * 100,
        'avg_bar_move': abs_returns.mean() * 100,
        'avg_2bar_move': abs_returns_2bar.mean() * 100,
        'stop_hit_potential_1bar': stop_hit_potential,
        'move_to_stop_ratio': avg_move_to_stop,
    })

# Print results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('stop_hit_potential_1bar', ascending=False)

print("\n" + "="*100)
print("STOP LOSS ANALYSIS")
print("="*100)
print(f"\n{'Symbol':<12} {'Price':>10} {'ATR%':>8} {'Stop%':>8} {'Avg Move':>10} {'2-bar Move':>10} {'Hit Risk':>10} {'Move/Stop':>10}")
print("-"*100)

for _, row in results_df.iterrows():
    print(f"{row['symbol']:<12} ${row['price']:>9.2f} {row['atr_pct_mean']:>7.3f}% "
          f"{row['stop_distance_mean']:>7.3f}% {row['avg_bar_move']:>9.3f}% "
          f"{row['avg_2bar_move']:>9.3f}% {row['stop_hit_potential_1bar']:>9.1f}% "
          f"{row['move_to_stop_ratio']:>9.1f}%")

print("\n" + "="*100)
print("INSIGHT: WHAT'S HAPPENING WITH AMC")
print("="*100)
print("""
The 'Move/Stop' ratio tells us how much the average bar movement is relative to the stop distance.

- AMC: Very high volatility (0.38% ATR) means tight stops relative to price movement
- The stop distance (1x ATR) is small compared to actual bar-to-bar noise
- This causes stops to be hit on random noise rather than actual trend reversals

For AMC, the average bar movement is a large % of the stop distance, meaning
noise can easily trigger stops even when the direction is correct.

SOLUTION OPTIONS:
1. Increase ATR multiplier for high-vol assets
2. Add minimum stop distance (e.g., 0.3% minimum)
3. Use dynamic multiplier based on volatility regime
""")

# Recommendation
print("\n" + "="*100)
print("RECOMMENDATION")
print("="*100)

# Calculate optimal multiplier for each asset to have similar stop hit risk
target_hit_risk = 15  # Target ~15% chance of random stop hit

print("\nOptimal ATR multipliers to achieve ~15% stop hit risk:")
for _, row in results_df.iterrows():
    # Rough calculation: if current multiplier gives X%, multiply by X/target
    current_mult = config['risk']['atr_multiplier']
    current_risk = row['stop_hit_potential_1bar']
    optimal_mult = current_mult * (current_risk / target_hit_risk)
    optimal_mult = max(1.0, min(3.0, optimal_mult))  # Bound between 1-3
    print(f"  {row['symbol']}: {optimal_mult:.2f}x ATR (current: {current_mult}x)")
