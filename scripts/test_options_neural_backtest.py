#!/usr/bin/env python3
"""
Options Neural Engine Backtest Simulation
==========================================

Simulates trading with the Options Neural Engine using synthetic market data
to estimate realistic performance expectations.

This is NOT a real backtest with historical data - it's a Monte Carlo simulation
to understand the expected edge and risk profile of the strategy.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Tuple
from collections import defaultdict

from src.alpha_trader.options_neural_engine import (
    create_options_neural_engine,
    OptionsNeuralEngine,
    VolatilityRegime
)


@dataclass
class SimulatedTrade:
    """A simulated trade result"""
    entry_time: datetime
    exit_time: datetime
    symbol: str
    direction: str  # 'long' or 'short' vol
    strategy: str
    entry_iv: float
    exit_iv: float
    pnl_pct: float
    vol_regime: str
    confidence: float


def simulate_iv_path(
    days: int = 30,
    initial_iv: float = 0.25,
    mean_iv: float = 0.22,
    vol_of_vol: float = 0.3,
    mean_reversion_speed: float = 0.1
) -> np.ndarray:
    """
    Simulate IV path using mean-reverting process (Ornstein-Uhlenbeck).

    IV tends to mean revert, which is why selling high IV is profitable.
    """
    dt = 1/252  # Daily
    n_steps = days * 24 * 12  # 5-minute intervals

    iv = np.zeros(n_steps)
    iv[0] = initial_iv

    for t in range(1, n_steps):
        # OU process: dIV = theta * (mu - IV) * dt + sigma * dW
        drift = mean_reversion_speed * (mean_iv - iv[t-1]) * dt
        diffusion = vol_of_vol * np.sqrt(dt) * np.random.normal()
        iv[t] = max(0.05, iv[t-1] + drift + diffusion)

    return iv


def simulate_underlying_price(
    days: int = 30,
    initial_price: float = 100,
    annual_vol: float = 0.20,
    annual_drift: float = 0.05
) -> np.ndarray:
    """Simulate underlying price path (GBM)"""
    dt = 1/252/24/12  # 5-minute
    n_steps = days * 24 * 12

    prices = np.zeros(n_steps)
    prices[0] = initial_price

    for t in range(1, n_steps):
        ret = annual_drift * dt + annual_vol * np.sqrt(dt) * np.random.normal()
        prices[t] = prices[t-1] * (1 + ret)

    return prices


def run_backtest_simulation(
    engine: OptionsNeuralEngine,
    days: int = 30,
    trades_per_day: int = 5,
    initial_capital: float = 100000
) -> Tuple[List[SimulatedTrade], pd.DataFrame]:
    """
    Run a Monte Carlo backtest simulation.

    This simulates:
    1. IV paths with mean reversion
    2. Price paths with drift
    3. Engine signals based on IV regime
    4. Trade outcomes based on IV changes
    """

    # Simulate market data
    iv_path = simulate_iv_path(days=days)
    price_path = simulate_underlying_price(days=days)

    trades = []
    equity = [initial_capital]
    current_capital = initial_capital

    # Pre-populate IV history for the engine
    for i in range(min(50, len(iv_path))):
        engine.update_iv_history('SIM', iv_path[i])

    # Trading simulation
    n_steps = len(iv_path)
    steps_per_day = 24 * 12  # 5-minute bars

    for day in range(days):
        day_start = day * steps_per_day
        day_end = min((day + 1) * steps_per_day, n_steps)

        daily_trades = 0

        for t in range(day_start + 50, day_end - 50, 12):  # Check every hour
            if daily_trades >= trades_per_day:
                break

            # Current market state
            current_iv = iv_path[t]
            current_price = price_path[t]

            # Update engine
            engine.update_iv_history('SIM', current_iv)

            # Generate signal
            signal = engine.generate_signal(
                symbol='SIM',
                underlying_price=current_price,
                strike=current_price,  # ATM
                dte=7,
                iv=current_iv,
                delta=0.50,
                gamma=0.02,
                theta=-0.01,
                vega=0.10,
                atm_iv=current_iv,
                underlying_return=(price_path[t] - price_path[t-12]) / price_path[t-12]
            )

            # Only trade if signal says enter
            if signal.recommended_action not in ['enter_long', 'enter_short']:
                continue

            # Determine hold period and exit
            hold_bars = min(signal.max_hold_minutes // 5, 50)
            exit_t = min(t + hold_bars, day_end - 1)

            exit_iv = iv_path[exit_t]
            exit_price = price_path[exit_t]

            # Calculate P&L based on direction
            iv_change = exit_iv - current_iv
            price_change = (exit_price - current_price) / current_price

            # Simplified P&L model:
            # Long vol: profit from IV increase and gamma scalping
            # Short vol: profit from IV decrease and theta decay

            if signal.direction == 1:  # Long vol
                # Profit from IV increase, gamma scalping on price moves
                pnl_pct = (iv_change / current_iv) * 0.5 + abs(price_change) * 0.3
            else:  # Short vol
                # Profit from IV decrease and theta
                theta_profit = hold_bars * 5 / (7 * 24 * 60) * 0.02  # ~2% theta per week
                pnl_pct = -(iv_change / current_iv) * 0.5 + theta_profit

            # Add spread costs (~0.5% round trip for options)
            pnl_pct -= 0.005

            # Risk management: clip to stop/target
            pnl_pct = np.clip(pnl_pct, -signal.stop_loss_pct, signal.take_profit_pct)

            # Apply position size
            position_value = current_capital * signal.position_size_pct
            trade_pnl = position_value * pnl_pct

            current_capital += trade_pnl
            equity.append(current_capital)

            trades.append(SimulatedTrade(
                entry_time=datetime.now() + timedelta(minutes=t*5),
                exit_time=datetime.now() + timedelta(minutes=exit_t*5),
                symbol='SIM',
                direction='long_vol' if signal.direction == 1 else 'short_vol',
                strategy=signal.strategy_type,
                entry_iv=current_iv,
                exit_iv=exit_iv,
                pnl_pct=pnl_pct,
                vol_regime=signal.vol_regime.value,
                confidence=signal.confidence
            ))

            daily_trades += 1

    # Create equity curve
    equity_df = pd.DataFrame({'equity': equity})

    return trades, equity_df


def analyze_results(trades: List[SimulatedTrade], equity_df: pd.DataFrame, days: int):
    """Analyze and print backtest results"""

    if not trades:
        print("No trades executed!")
        return

    # Trade statistics
    pnls = [t.pnl_pct for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = len(wins) / len(pnls) * 100
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    profit_factor = abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else float('inf')

    # Returns
    total_return = (equity_df['equity'].iloc[-1] / equity_df['equity'].iloc[0] - 1) * 100
    daily_return = total_return / days
    annual_return = daily_return * 252

    # Risk metrics
    returns = equity_df['equity'].pct_change().dropna()
    sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
    max_dd = (equity_df['equity'] / equity_df['equity'].cummax() - 1).min() * 100

    # By regime analysis
    regime_pnl = defaultdict(list)
    strategy_pnl = defaultdict(list)
    for t in trades:
        regime_pnl[t.vol_regime].append(t.pnl_pct)
        strategy_pnl[t.strategy].append(t.pnl_pct)

    print("\n" + "="*70)
    print("OPTIONS NEURAL ENGINE - MONTE CARLO BACKTEST RESULTS")
    print("="*70)
    print(f"\nSimulation Period: {days} days")
    print(f"Total Trades: {len(trades)}")
    print(f"Trades/Day: {len(trades)/days:.1f}")

    print(f"\n{'='*30} RETURNS {'='*30}")
    print(f"Total Return: {total_return:.2f}%")
    print(f"Daily Return: {daily_return:.3f}%")
    print(f"Annualized Return: {annual_return:.1f}%")

    print(f"\n{'='*30} RISK METRICS {'='*30}")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd:.2f}%")
    print(f"Win Rate: {win_rate:.1f}%")
    print(f"Profit Factor: {profit_factor:.2f}")
    print(f"Avg Win: {avg_win*100:.2f}%")
    print(f"Avg Loss: {avg_loss*100:.2f}%")

    print(f"\n{'='*30} BY VOL REGIME {'='*30}")
    for regime, pnls in sorted(regime_pnl.items()):
        avg = np.mean(pnls) * 100
        count = len(pnls)
        wr = len([p for p in pnls if p > 0]) / len(pnls) * 100
        print(f"  {regime:12s}: {count:3d} trades, WR={wr:.0f}%, Avg={avg:+.2f}%")

    print(f"\n{'='*30} BY STRATEGY {'='*30}")
    for strategy, pnls in sorted(strategy_pnl.items()):
        avg = np.mean(pnls) * 100
        count = len(pnls)
        wr = len([p for p in pnls if p > 0]) / len(pnls) * 100
        print(f"  {strategy:15s}: {count:3d} trades, WR={wr:.0f}%, Avg={avg:+.2f}%")

    print("\n" + "="*70)
    print("IMPORTANT: This is a Monte Carlo simulation, NOT real historical data.")
    print("Actual results will vary. IV mean reversion is a real edge but")
    print("execution costs, liquidity, and black swan events matter in practice.")
    print("="*70)

    return {
        'total_return': total_return,
        'daily_return': daily_return,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'win_rate': win_rate,
        'profit_factor': profit_factor
    }


def run_multiple_simulations(n_simulations: int = 100, days: int = 30):
    """Run multiple simulations to get distribution of outcomes"""

    print(f"\nRunning {n_simulations} Monte Carlo simulations ({days} days each)...")

    results = []

    for i in range(n_simulations):
        engine = create_options_neural_engine()
        trades, equity = run_backtest_simulation(engine, days=days)

        if trades:
            total_ret = (equity['equity'].iloc[-1] / equity['equity'].iloc[0] - 1) * 100
            results.append(total_ret)

        if (i + 1) % 20 == 0:
            print(f"  Completed {i+1}/{n_simulations}")

    results = np.array(results)

    print("\n" + "="*70)
    print(f"MONTE CARLO SIMULATION RESULTS ({n_simulations} runs, {days} days each)")
    print("="*70)
    print(f"\nReturn Distribution:")
    print(f"  Mean: {np.mean(results):.2f}%")
    print(f"  Median: {np.median(results):.2f}%")
    print(f"  Std Dev: {np.std(results):.2f}%")
    print(f"  5th Percentile: {np.percentile(results, 5):.2f}%")
    print(f"  95th Percentile: {np.percentile(results, 95):.2f}%")
    print(f"  Min: {np.min(results):.2f}%")
    print(f"  Max: {np.max(results):.2f}%")
    print(f"\n  Probability of Profit: {(results > 0).mean()*100:.1f}%")
    print(f"  Daily Return (mean): {np.mean(results)/days:.3f}%")
    print(f"  Annualized (mean): {np.mean(results)/days*252:.1f}%")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Options Neural Engine Backtest Simulation')
    parser.add_argument('--days', type=int, default=30, help='Days to simulate')
    parser.add_argument('--sims', type=int, default=100, help='Number of Monte Carlo simulations')
    parser.add_argument('--single', action='store_true', help='Run single detailed simulation')

    args = parser.parse_args()

    if args.single:
        # Run single detailed simulation
        print("Running single detailed simulation...")
        engine = create_options_neural_engine()
        trades, equity = run_backtest_simulation(engine, days=args.days)
        analyze_results(trades, equity, args.days)
    else:
        # Run Monte Carlo
        run_multiple_simulations(n_simulations=args.sims, days=args.days)
