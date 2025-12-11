#!/usr/bin/env python3
"""
OPTIONS PARAMETER OPTIMIZATION - Grid Search Backtest
=====================================================
Test multiple profit target / stop loss combinations to find optimal
risk/reward parameters for options scalping.

Focus on:
- Win Rate (higher is safer)
- Profit Factor (higher is better)
- Max Drawdown (lower is safer)
- Sharpe Ratio (risk-adjusted returns)
- Trade Frequency (more trades = faster compounding)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from dataclasses import dataclass
import itertools
from tabulate import tabulate

@dataclass
class BacktestConfig:
    """Configuration for a single backtest run"""
    profit_target_pct: float    # e.g., 0.10 = 10% profit target
    stop_loss_pct: float         # e.g., 0.05 = 5% stop loss
    max_hold_minutes: int        # Maximum hold time
    trailing_stop_activation: float
    trailing_stop_distance: float

@dataclass
class TradeResult:
    """Result of a single simulated trade"""
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    pnl_pct: float
    pnl_dollars: float
    exit_reason: str
    hold_minutes: int

@dataclass
class BacktestMetrics:
    """Performance metrics for a backtest run"""
    config: BacktestConfig
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float
    total_pnl_pct: float
    total_pnl_dollars: float
    max_drawdown_pct: float
    sharpe_ratio: float
    avg_hold_minutes: float
    trades_per_day: float


class OptionsBacktester:
    """
    Simulate options trades with different exit parameters.
    Uses simplified option price modeling based on underlying movement.
    """

    def __init__(self, initial_capital: float = 10000):
        self.initial_capital = initial_capital

    def simulate_option_price_path(
        self,
        underlying_prices: np.ndarray,
        delta: float = 0.30,
        gamma: float = 0.05,
        theta_daily: float = -0.02
    ) -> np.ndarray:
        """
        Simulate option price based on underlying movement.
        Simplified model: ΔOption ≈ delta * ΔUnderlying + 0.5 * gamma * (ΔUnderlying)^2 - theta
        """
        option_prices = [1.00]  # Normalized starting price

        for i in range(1, len(underlying_prices)):
            underlying_move_pct = (underlying_prices[i] - underlying_prices[i-1]) / underlying_prices[i-1]

            # Delta effect
            delta_effect = delta * underlying_move_pct

            # Gamma effect (convexity)
            gamma_effect = 0.5 * gamma * (underlying_move_pct ** 2)

            # Theta decay (per minute, assuming 6.5 hour trading day)
            minutes_per_day = 390
            theta_per_minute = theta_daily / minutes_per_day

            # New option price
            option_move_pct = delta_effect + gamma_effect + theta_per_minute
            new_price = option_prices[-1] * (1 + option_move_pct)
            option_prices.append(max(0.01, new_price))  # Can't go below $0.01

        return np.array(option_prices)

    def run_single_trade(
        self,
        option_prices: np.ndarray,
        config: BacktestConfig,
        entry_idx: int = 0
    ) -> TradeResult:
        """
        Simulate a single trade with given exit rules.
        """
        entry_price = option_prices[entry_idx]
        entry_time = datetime.now() + timedelta(minutes=entry_idx)
        highest_price = entry_price

        max_hold_bars = min(config.max_hold_minutes, len(option_prices) - entry_idx - 1)

        for i in range(1, max_hold_bars + 1):
            current_idx = entry_idx + i
            current_price = option_prices[current_idx]

            # Update highest for trailing
            if current_price > highest_price:
                highest_price = current_price

            pnl_pct = (current_price - entry_price) / entry_price

            # Exit Logic (same as live scalper)
            exit_reason = None

            # 1. Stop Loss
            if pnl_pct <= -config.stop_loss_pct:
                exit_reason = "SL"

            # 2. Take Profit
            elif pnl_pct >= config.profit_target_pct:
                exit_reason = "TP"

            # 3. Trailing Stop
            elif pnl_pct >= config.trailing_stop_activation:
                drawdown = (highest_price - current_price) / highest_price
                if drawdown >= config.trailing_stop_distance:
                    exit_reason = "TRAIL"

            # 4. Time Exit
            elif i >= config.max_hold_minutes:
                if pnl_pct < 0:
                    exit_reason = "TIMEOUT_NEG"
                elif pnl_pct > 0.03:
                    exit_reason = "TIMEOUT_POS"

            if exit_reason:
                exit_time = entry_time + timedelta(minutes=i)
                pnl_dollars = (current_price - entry_price) * 100  # 100 shares per contract

                return TradeResult(
                    entry_time=entry_time,
                    exit_time=exit_time,
                    entry_price=entry_price,
                    exit_price=current_price,
                    pnl_pct=pnl_pct,
                    pnl_dollars=pnl_dollars,
                    exit_reason=exit_reason,
                    hold_minutes=i
                )

        # Max hold reached
        exit_idx = entry_idx + max_hold_bars
        exit_price = option_prices[exit_idx]
        pnl_pct = (exit_price - entry_price) / entry_price
        pnl_dollars = (exit_price - entry_price) * 100

        return TradeResult(
            entry_time=entry_time,
            exit_time=entry_time + timedelta(minutes=max_hold_bars),
            entry_price=entry_price,
            exit_price=exit_price,
            pnl_pct=pnl_pct,
            pnl_dollars=pnl_dollars,
            exit_reason="MAX_HOLD",
            hold_minutes=max_hold_bars
        )

    def backtest_configuration(
        self,
        config: BacktestConfig,
        num_simulations: int = 500
    ) -> BacktestMetrics:
        """
        Run multiple simulated trades with given configuration.
        """
        all_trades = []

        for _ in range(num_simulations):
            # Simulate underlying price path (random walk with drift)
            num_bars = 120  # 2 hours of minute bars
            returns = np.random.normal(0.0001, 0.003, num_bars)  # Slight positive drift, realistic vol
            underlying_prices = 100 * np.exp(np.cumsum(returns))

            # Simulate option prices
            option_prices = self.simulate_option_price_path(underlying_prices)

            # Run trade
            trade = self.run_single_trade(option_prices, config)
            all_trades.append(trade)

        # Calculate metrics
        winning_trades = [t for t in all_trades if t.pnl_pct > 0]
        losing_trades = [t for t in all_trades if t.pnl_pct <= 0]

        total_wins = sum(t.pnl_dollars for t in winning_trades)
        total_losses = abs(sum(t.pnl_dollars for t in losing_trades))

        profit_factor = total_wins / total_losses if total_losses > 0 else np.inf

        # Calculate drawdown
        equity_curve = np.cumsum([t.pnl_dollars for t in all_trades])
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / (running_max + self.initial_capital)
        max_drawdown_pct = abs(drawdown.min()) if len(drawdown) > 0 else 0

        # Sharpe ratio (assuming 252 trading days, 6.5 hours per day)
        returns_pct = [t.pnl_pct for t in all_trades]
        sharpe_ratio = (np.mean(returns_pct) / np.std(returns_pct)) * np.sqrt(252 * 6.5 * 60) if np.std(returns_pct) > 0 else 0

        # Average hold time
        avg_hold_minutes = np.mean([t.hold_minutes for t in all_trades])

        # Trades per day (assuming 6.5 hour trading day)
        trades_per_day = (390 / avg_hold_minutes) if avg_hold_minutes > 0 else 0

        return BacktestMetrics(
            config=config,
            total_trades=len(all_trades),
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=len(winning_trades) / len(all_trades) if all_trades else 0,
            avg_win_pct=np.mean([t.pnl_pct for t in winning_trades]) if winning_trades else 0,
            avg_loss_pct=np.mean([t.pnl_pct for t in losing_trades]) if losing_trades else 0,
            profit_factor=profit_factor,
            total_pnl_pct=sum(t.pnl_pct for t in all_trades) / len(all_trades) if all_trades else 0,
            total_pnl_dollars=sum(t.pnl_dollars for t in all_trades),
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            avg_hold_minutes=avg_hold_minutes,
            trades_per_day=trades_per_day
        )


def run_parameter_sweep():
    """
    Test multiple profit target / stop loss combinations.
    Find the sweet spot for safest, most consistent profits.
    """
    print("="*80)
    print("OPTIONS SCALPER - PARAMETER OPTIMIZATION")
    print("="*80)
    print("Testing various profit target / stop loss combinations...")
    print()

    backtester = OptionsBacktester(initial_capital=10000)

    # Parameter grid
    profit_targets = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]  # 5% to 20%
    stop_losses = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15]      # 3% to 15%
    max_hold_times = [15, 20, 30]                           # 15-30 minutes

    results = []

    total_tests = len(profit_targets) * len(stop_losses) * len(max_hold_times)
    test_num = 0

    for profit_target in profit_targets:
        for stop_loss in stop_losses:
            for max_hold in max_hold_times:
                test_num += 1

                # Skip illogical combinations
                if profit_target <= stop_loss:
                    continue

                config = BacktestConfig(
                    profit_target_pct=profit_target,
                    stop_loss_pct=stop_loss,
                    max_hold_minutes=max_hold,
                    trailing_stop_activation=profit_target * 0.5,  # Activate at 50% of target
                    trailing_stop_distance=stop_loss * 0.6         # Trail at 60% of stop
                )

                print(f"[{test_num}/{total_tests}] Testing: TP={profit_target:.0%}, SL={stop_loss:.0%}, Hold={max_hold}min", end='\r')

                metrics = backtester.backtest_configuration(config, num_simulations=500)
                results.append(metrics)

    print("\n\n" + "="*80)
    print("BACKTEST RESULTS - RANKED BY PROFIT FACTOR")
    print("="*80)
    print()

    # Sort by profit factor (best risk/reward)
    results.sort(key=lambda x: x.profit_factor, reverse=True)

    # Display top 15 configurations
    table_data = []
    for i, metrics in enumerate(results[:15], 1):
        table_data.append([
            i,
            f"{metrics.config.profit_target_pct:.0%}",
            f"{metrics.config.stop_loss_pct:.0%}",
            f"{metrics.config.max_hold_minutes}m",
            f"{metrics.win_rate:.1%}",
            f"{metrics.avg_win_pct:.1%}",
            f"{metrics.avg_loss_pct:.1%}",
            f"{metrics.profit_factor:.2f}",
            f"{metrics.sharpe_ratio:.2f}",
            f"{metrics.max_drawdown_pct:.1%}",
            f"{metrics.trades_per_day:.1f}"
        ])

    headers = ["Rank", "TP", "SL", "Hold", "Win%", "AvgWin", "AvgLoss", "PF", "Sharpe", "MaxDD", "Trades/Day"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

    print("\n" + "="*80)
    print("TOP 3 RECOMMENDED CONFIGURATIONS")
    print("="*80)

    for i, metrics in enumerate(results[:3], 1):
        print(f"\n{'='*40}")
        print(f"RANK #{i}: PROFIT FACTOR = {metrics.profit_factor:.2f}")
        print(f"{'='*40}")
        print(f"Profit Target:     {metrics.config.profit_target_pct:.1%}")
        print(f"Stop Loss:         {metrics.config.stop_loss_pct:.1%}")
        print(f"Max Hold Time:     {metrics.config.max_hold_minutes} minutes")
        print(f"Risk/Reward Ratio: {metrics.config.profit_target_pct/metrics.config.stop_loss_pct:.2f}:1")
        print()
        print(f"Performance:")
        print(f"  Win Rate:        {metrics.win_rate:.1%}")
        print(f"  Avg Win:         +{metrics.avg_win_pct:.1%}")
        print(f"  Avg Loss:        {metrics.avg_loss_pct:.1%}")
        print(f"  Profit Factor:   {metrics.profit_factor:.2f}")
        print(f"  Sharpe Ratio:    {metrics.sharpe_ratio:.2f}")
        print(f"  Max Drawdown:    {metrics.max_drawdown_pct:.1%}")
        print(f"  Trades/Day:      {metrics.trades_per_day:.1f}")
        print()
        print(f"Expected Daily P&L (per position): ${metrics.total_pnl_dollars/500 * metrics.trades_per_day:.2f}")

    # Analysis insights
    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80)

    best = results[0]
    print(f"\n1. OPTIMAL PARAMETERS:")
    print(f"   - Profit Target: {best.config.profit_target_pct:.1%}")
    print(f"   - Stop Loss: {best.config.stop_loss_pct:.1%}")
    print(f"   - This creates a {best.config.profit_target_pct/best.config.stop_loss_pct:.2f}:1 risk/reward ratio")

    # Compare current vs optimal
    current = BacktestConfig(0.15, 0.08, 20, 0.08, 0.05)
    current_metrics = backtester.backtest_configuration(current, num_simulations=500)

    print(f"\n2. CURRENT SETTINGS (15% TP, 8% SL):")
    print(f"   - Profit Factor: {current_metrics.profit_factor:.2f}")
    print(f"   - Win Rate: {current_metrics.win_rate:.1%}")
    print(f"   - Sharpe Ratio: {current_metrics.sharpe_ratio:.2f}")

    print(f"\n3. OPTIMAL SETTINGS ({best.config.profit_target_pct:.0%} TP, {best.config.stop_loss_pct:.0%} SL):")
    print(f"   - Profit Factor: {best.profit_factor:.2f} ({(best.profit_factor/current_metrics.profit_factor - 1)*100:+.1f}%)")
    print(f"   - Win Rate: {best.win_rate:.1%} ({(best.win_rate - current_metrics.win_rate)*100:+.1f}%)")
    print(f"   - Sharpe Ratio: {best.sharpe_ratio:.2f} ({(best.sharpe_ratio - current_metrics.sharpe_ratio):+.2f})")

    print(f"\n4. RECOMMENDATION:")
    if best.config.profit_target_pct < 0.15:
        print(f"   ✅ TIGHTEN profit targets to {best.config.profit_target_pct:.0%} for higher win rate")
    if best.config.stop_loss_pct < 0.08:
        print(f"   ✅ TIGHTEN stop losses to {best.config.stop_loss_pct:.0%} for safer risk management")
    if best.profit_factor > current_metrics.profit_factor * 1.1:
        print(f"   ✅ Expected {(best.profit_factor/current_metrics.profit_factor - 1)*100:.0f}% improvement in profit factor")

    print("\n" + "="*80)

    return results


if __name__ == "__main__":
    results = run_parameter_sweep()
