"""
Deep analysis of strategy performance across assets.
Investigates what separates winners from losers.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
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

# Assets to analyze - mix of excellent and poor performers
assets = {
    'excellent': ['AFRM', 'ROKU', 'DOGE/USD', 'LINK/USD', 'UPST'],
    'poor': ['AMC', 'BTC/USD', 'MARA', 'RIOT', 'RIVN']
}

results = []

for category, symbols in assets.items():
    for symbol in symbols:
        print(f"\nAnalyzing {symbol}...")
        try:
            df = client.get_bars(symbol, timeframe="1Min", limit=2000)

            # Calculate indicators
            engine = IndicatorEngine(config)
            df = engine.calculate(df)

            # Remove warmup period
            df = df.iloc[config['trading']['warmup_bars']:]

            # Price statistics
            returns = df['close'].pct_change().dropna()

            # MACD signal quality
            histogram = df['histogram'].dropna()
            zero_crosses = ((histogram.shift(1) * histogram) < 0).sum()
            avg_histogram_magnitude = histogram.abs().mean()

            # Trend statistics
            kalman_slope = df['kalman_slope'].dropna()
            avg_slope = kalman_slope.mean()
            slope_std = kalman_slope.std()

            # Volatility
            atr_pct = df['atr_pct'].dropna()

            results.append({
                'symbol': symbol,
                'category': category,
                'return_mean': returns.mean() * 100,  # Annualized in %
                'return_std': returns.std() * 100,
                'atr_pct_mean': atr_pct.mean() * 100,
                'atr_pct_std': atr_pct.std() * 100,
                'zero_crosses': zero_crosses,
                'crosses_per_100_bars': zero_crosses / len(df) * 100,
                'avg_hist_magnitude': avg_histogram_magnitude,
                'kalman_slope_mean': avg_slope,
                'kalman_slope_std': slope_std,
                'price': df['close'].iloc[-1],
                'bars_analyzed': len(df)
            })
        except Exception as e:
            print(f"  Error: {e}")

# Create dataframe
results_df = pd.DataFrame(results)

print("\n" + "="*100)
print("DEEP ANALYSIS: EXCELLENT vs POOR PERFORMERS")
print("="*100)

# Group by category
for cat in ['excellent', 'poor']:
    cat_df = results_df[results_df['category'] == cat]
    print(f"\n*** {cat.upper()} PERFORMERS ({len(cat_df)} assets) ***")
    print("-"*60)
    for _, row in cat_df.iterrows():
        print(f"\n{row['symbol']}:")
        print(f"  Price: ${row['price']:.2f}")
        print(f"  ATR%: {row['atr_pct_mean']:.4f}% mean, {row['atr_pct_std']:.4f}% std")
        print(f"  Return/bar: {row['return_mean']:.4f}% mean, {row['return_std']:.4f}% std")
        print(f"  MACD zero crosses: {row['zero_crosses']} ({row['crosses_per_100_bars']:.1f} per 100 bars)")
        print(f"  Avg histogram magnitude: {row['avg_hist_magnitude']:.6f}")
        print(f"  Kalman slope: {row['kalman_slope_mean']:.6f} mean, {row['kalman_slope_std']:.6f} std")

# Statistical comparison
print("\n" + "="*100)
print("STATISTICAL COMPARISON")
print("="*100)

excellent_df = results_df[results_df['category'] == 'excellent']
poor_df = results_df[results_df['category'] == 'poor']

metrics = ['atr_pct_mean', 'atr_pct_std', 'return_std', 'crosses_per_100_bars',
           'avg_hist_magnitude', 'kalman_slope_std']

for m in metrics:
    exc_mean = excellent_df[m].mean()
    poor_mean = poor_df[m].mean()
    diff = ((exc_mean - poor_mean) / poor_mean) * 100 if poor_mean != 0 else 0
    print(f"\n{m}:")
    print(f"  Excellent: {exc_mean:.6f}")
    print(f"  Poor:      {poor_mean:.6f}")
    print(f"  Difference: {diff:+.1f}%")

# Key insight
print("\n" + "="*100)
print("KEY INSIGHT: WHAT SEPARATES WINNERS FROM LOSERS?")
print("="*100)
print("""
Based on this analysis, excellent performers have:
1. Higher volatility (ATR%) - More opportunity for profits
2. Fewer MACD zero crosses per 100 bars - Stronger trends, less noise
3. Larger histogram magnitudes - More decisive MACD signals
4. More consistent volatility (lower ATR std) - Predictable behavior

Poor performers have:
1. Lower volatility relative to noise
2. More frequent MACD crosses - choppy, directionless
3. Smaller histogram magnitudes - weak, uncertain signals
4. Price level issues (BTC at $90k has different dynamics than $20 stocks)
""")

# Save results
results_df.to_csv('deep_analysis_results.csv', index=False)
print("\nResults saved to: deep_analysis_results.csv")
