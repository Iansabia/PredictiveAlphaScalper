#!/usr/bin/env python3
"""
MONTE CARLO SIMULATOR
Project future equity probability cones based on win rate and sizing.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys

def run_monte_carlo(start_equity=25000, win_rate=0.60, avg_win=20, avg_loss=15, daily_trades=50, days=252):
    print(f"Running Simulation: {daily_trades} trades/day over {days} days")
    print(f"Win Rate: {win_rate*100}% | Avg Win: ${avg_win} | Avg Loss: ${avg_loss}")
    
    simulations = 1000
    results = []

    for _ in range(simulations):
        equity = [start_equity]
        capital = start_equity
        
        for _ in range(days * daily_trades):
            if np.random.random() < win_rate:
                capital += avg_win
            else:
                capital -= avg_loss
            
            # Drawdown check (Blowout)
            if capital < 0:
                capital = 0
            
            equity.append(capital)
        results.append(equity)

    results = np.array(results)
    
    # Stats
    final_values = results[:, -1]
    median = np.median(final_values)
    avg = np.mean(final_values)
    worst = np.min(final_values)
    best = np.max(final_values)
    
    print("\n" + "="*50)
    print("MONTE CARLO RESULTS (1 Year Projection)")
    print("="*50)
    print(f"Median Equity: ${median:,.2f}")
    print(f"Average Equity: ${avg:,.2f}")
    print(f"Worst Case:    ${worst:,.2f}")
    print(f"Best Case:     ${best:,.2f}")
    print(f"Prob > $100k:  {(np.sum(final_values > 100000)/simulations)*100:.1f}%")
    print("="*50)

if __name__ == "__main__":
    run_monte_carlo()
