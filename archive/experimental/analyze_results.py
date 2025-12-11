"""
Analyze Monte Carlo results across multiple assets to identify patterns.
"""
import pandas as pd
import glob
import os

# Collect all CSV results
csv_files = glob.glob('monte_carlo_results_*.csv')

results = []
for f in csv_files:
    # Extract symbol from filename
    parts = f.replace('monte_carlo_results_', '').split('_')
    if 'USD' in parts[1]:
        symbol = f"{parts[0]}/{parts[1]}"
    else:
        symbol = parts[0]

    df = pd.read_csv(f)

    results.append({
        'symbol': symbol,
        'mean_return': df['total_return'].mean() * 100,
        'median_return': df['total_return'].median() * 100,
        'std_return': df['total_return'].std() * 100,
        'best_return': df['total_return'].max() * 100,
        'worst_return': df['total_return'].min() * 100,
        'mean_sharpe': df['sharpe_ratio'].mean(),
        'mean_win_rate': df['win_rate'].mean() * 100,
        'mean_profit_factor': df['profit_factor'].mean(),
        'mean_trades': df['total_trades'].mean(),
        'prob_profit': (df['total_return'] > 0).mean() * 100,
    })

# Create summary dataframe
summary = pd.DataFrame(results)
summary = summary.sort_values('prob_profit', ascending=False)

print("\n" + "="*100)
print("COMPREHENSIVE MONTE CARLO RESULTS ACROSS ALL ASSETS")
print("="*100)
print(f"\nTotal assets analyzed: {len(summary)}")
print("\n" + "-"*100)
print(f"{'Symbol':<12} {'Mean%':>8} {'StdDev':>8} {'Sharpe':>8} {'WinRate':>8} {'PF':>6} {'Trades':>7} {'Prob%':>7}")
print("-"*100)

for _, row in summary.iterrows():
    print(f"{row['symbol']:<12} {row['mean_return']:>7.2f}% {row['std_return']:>7.2f}% "
          f"{row['mean_sharpe']:>8.2f} {row['mean_win_rate']:>7.1f}% {row['mean_profit_factor']:>6.2f} "
          f"{row['mean_trades']:>7.0f} {row['prob_profit']:>6.1f}%")

print("-"*100)

# Categorize performance
excellent = summary[summary['prob_profit'] >= 95]
good = summary[(summary['prob_profit'] >= 70) & (summary['prob_profit'] < 95)]
poor = summary[summary['prob_profit'] < 50]

print(f"\n{'='*60}")
print("PERFORMANCE CATEGORIES")
print(f"{'='*60}")

print(f"\n*** EXCELLENT (>95% prob profit): {len(excellent)} assets ***")
for _, row in excellent.iterrows():
    print(f"  - {row['symbol']}: {row['mean_return']:.2f}% mean, {row['mean_profit_factor']:.2f} PF, {row['mean_win_rate']:.1f}% win rate")

print(f"\n*** GOOD (70-95% prob profit): {len(good)} assets ***")
for _, row in good.iterrows():
    print(f"  - {row['symbol']}: {row['mean_return']:.2f}% mean, {row['mean_profit_factor']:.2f} PF, {row['mean_win_rate']:.1f}% win rate")

print(f"\n*** POOR (<50% prob profit): {len(poor)} assets ***")
for _, row in poor.iterrows():
    print(f"  - {row['symbol']}: {row['mean_return']:.2f}% mean, {row['mean_profit_factor']:.2f} PF, {row['mean_win_rate']:.1f}% win rate")

# Key insights
print(f"\n{'='*60}")
print("KEY INSIGHTS")
print(f"{'='*60}")

# Correlation analysis
print("\nCorrelation between metrics and probability of profit:")
for col in ['mean_return', 'mean_sharpe', 'mean_win_rate', 'mean_profit_factor', 'mean_trades']:
    corr = summary['prob_profit'].corr(summary[col])
    print(f"  {col}: {corr:.3f}")

# Optimal characteristics
if len(excellent) > 0:
    print(f"\n*** Optimal asset characteristics (from {len(excellent)} excellent performers): ***")
    print(f"  Average win rate: {excellent['mean_win_rate'].mean():.1f}%")
    print(f"  Average profit factor: {excellent['mean_profit_factor'].mean():.2f}")
    print(f"  Average trades: {excellent['mean_trades'].mean():.0f}")
    print(f"  Average Sharpe: {excellent['mean_sharpe'].mean():.2f}")

# Save summary
summary.to_csv('monte_carlo_summary.csv', index=False)
print(f"\nSummary saved to: monte_carlo_summary.csv")
