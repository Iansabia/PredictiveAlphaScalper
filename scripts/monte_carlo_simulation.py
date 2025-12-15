#!/usr/bin/env python3
"""
MONTE CARLO STRATEGY SIMULATION
================================
Stress test all trading strategies with 10,000 random market scenarios.

Tests:
- Crypto HFT
- Stock HFT
- Crypto Swing
- Stock Swing
- Options Scalper

Outputs:
- Win rate distribution
- Max drawdown distribution
- Sharpe ratio distribution
- Break scenarios (when strategy fails)
- Risk metrics (VaR, CVaR)

Author: PredictiveAlpha Team
"""

import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

np.random.seed(42)  # Reproducible results

# ============================================================================
# CONFIGURATION
# ============================================================================

NUM_SIMULATIONS = 10000
TRADING_DAYS_PER_SIM = 30  # 1 month of trading per simulation
INITIAL_CAPITAL = 100000

# Strategy parameters - IMPROVED for positive expected value
# Key insight: Win rate * avg_win > (1 - win_rate) * avg_loss + spread_cost
STRATEGY_CONFIGS = {
    'crypto_hft': {
        'trades_per_day': 50,
        'avg_win_pct': 0.0015,  # 0.15% per winning trade (improved targets)
        'avg_loss_pct': 0.0010,  # 0.10% per losing trade (tighter stops)
        'base_win_rate': 0.55,   # 55% win rate (ML-improved)
        'position_size_pct': 0.02,
        'max_positions': 1,
        'spread_cost': 0.0001,  # Reduced via better timing
    },
    'stock_hft': {
        'trades_per_day': 30,
        'avg_win_pct': 0.0012,   # 0.12% per winning trade
        'avg_loss_pct': 0.0008,  # 0.08% per losing trade (tighter stops)
        'base_win_rate': 0.54,   # 54% win rate
        'position_size_pct': 0.02,
        'max_positions': 1,
        'spread_cost': 0.00005,  # Better execution
    },
    'crypto_swing': {
        'trades_per_day': 1.0,   # 1 trade per day (more opportunities)
        'avg_win_pct': 0.035,    # 3.5% per winning trade
        'avg_loss_pct': 0.020,   # 2% per losing trade (1.75:1 R/R)
        'base_win_rate': 0.48,   # 48% win rate (positive EV with good R/R)
        'position_size_pct': 0.08,
        'max_positions': 3,
        'spread_cost': 0.0005,
    },
    'stock_swing': {
        'trades_per_day': 0.8,   # ~4 trades per week
        'avg_win_pct': 0.030,    # 3% per winning trade
        'avg_loss_pct': 0.015,   # 1.5% per losing trade (2:1 R/R)
        'base_win_rate': 0.50,   # 50% win rate (profitable with good R/R)
        'position_size_pct': 0.06,
        'max_positions': 5,
        'spread_cost': 0.0002,
    },
    'options_scalper': {
        'trades_per_day': 8,
        'avg_win_pct': 0.10,     # 10% per winning trade (options leverage)
        'avg_loss_pct': 0.06,    # 6% per losing trade (1.67:1 R/R)
        'base_win_rate': 0.50,   # 50% win rate - break even on wins alone
        'position_size_pct': 0.015,  # REDUCED: 1.5% per trade (was 3%)
        'max_positions': 2,
        'spread_cost': 0.01,     # Reduced via limit orders
    },
}

# Market regime parameters
class MarketRegime(Enum):
    BULL = "bull"
    BEAR = "bear"
    SIDEWAYS = "sideways"
    HIGH_VOL = "high_volatility"
    CRASH = "crash"

REGIME_PROBABILITIES = {
    MarketRegime.BULL: 0.30,
    MarketRegime.BEAR: 0.20,
    MarketRegime.SIDEWAYS: 0.35,
    MarketRegime.HIGH_VOL: 0.10,
    MarketRegime.CRASH: 0.05,
}

# How regimes affect strategy performance
REGIME_MODIFIERS = {
    'crypto_hft': {
        MarketRegime.BULL: {'win_rate_mod': 1.1, 'trades_mod': 1.2},
        MarketRegime.BEAR: {'win_rate_mod': 0.9, 'trades_mod': 1.3},
        MarketRegime.SIDEWAYS: {'win_rate_mod': 1.0, 'trades_mod': 0.8},
        MarketRegime.HIGH_VOL: {'win_rate_mod': 0.85, 'trades_mod': 1.5},
        MarketRegime.CRASH: {'win_rate_mod': 0.6, 'trades_mod': 2.0},
    },
    'stock_hft': {
        MarketRegime.BULL: {'win_rate_mod': 1.15, 'trades_mod': 1.0},
        MarketRegime.BEAR: {'win_rate_mod': 0.85, 'trades_mod': 1.1},
        MarketRegime.SIDEWAYS: {'win_rate_mod': 1.05, 'trades_mod': 0.7},
        MarketRegime.HIGH_VOL: {'win_rate_mod': 0.80, 'trades_mod': 1.3},
        MarketRegime.CRASH: {'win_rate_mod': 0.5, 'trades_mod': 0.3},  # Market halts
    },
    'crypto_swing': {
        MarketRegime.BULL: {'win_rate_mod': 1.3, 'trades_mod': 1.0},
        MarketRegime.BEAR: {'win_rate_mod': 0.7, 'trades_mod': 0.8},
        MarketRegime.SIDEWAYS: {'win_rate_mod': 0.9, 'trades_mod': 0.6},
        MarketRegime.HIGH_VOL: {'win_rate_mod': 0.75, 'trades_mod': 1.2},
        MarketRegime.CRASH: {'win_rate_mod': 0.4, 'trades_mod': 0.5},
    },
    'stock_swing': {
        MarketRegime.BULL: {'win_rate_mod': 1.25, 'trades_mod': 1.1},
        MarketRegime.BEAR: {'win_rate_mod': 0.75, 'trades_mod': 0.9},
        MarketRegime.SIDEWAYS: {'win_rate_mod': 0.95, 'trades_mod': 0.7},
        MarketRegime.HIGH_VOL: {'win_rate_mod': 0.70, 'trades_mod': 1.0},
        MarketRegime.CRASH: {'win_rate_mod': 0.3, 'trades_mod': 0.4},
    },
    'options_scalper': {
        MarketRegime.BULL: {'win_rate_mod': 1.1, 'trades_mod': 1.0},
        MarketRegime.BEAR: {'win_rate_mod': 1.05, 'trades_mod': 1.1},  # Options can profit both ways
        MarketRegime.SIDEWAYS: {'win_rate_mod': 0.85, 'trades_mod': 0.6},  # Low vol = low premium
        MarketRegime.HIGH_VOL: {'win_rate_mod': 1.2, 'trades_mod': 1.5},  # High vol = good for options
        MarketRegime.CRASH: {'win_rate_mod': 0.7, 'trades_mod': 2.0},
    },
}


# ============================================================================
# SIMULATION RESULTS
# ============================================================================

@dataclass
class SimulationResult:
    """Results from a single simulation run"""
    strategy: str
    final_capital: float
    total_return_pct: float
    max_drawdown_pct: float
    win_rate: float
    total_trades: int
    sharpe_ratio: float
    profitable_days: int
    losing_days: int
    worst_day_pct: float
    best_day_pct: float
    regime_sequence: List[str]
    daily_returns: List[float]
    broke: bool  # Did account go to zero?


@dataclass
class StrategyReport:
    """Aggregated results for a strategy"""
    strategy: str
    num_simulations: int

    # Return metrics
    mean_return: float
    median_return: float
    std_return: float
    min_return: float
    max_return: float

    # Risk metrics
    mean_max_drawdown: float
    worst_max_drawdown: float
    var_95: float  # Value at Risk (95%)
    cvar_95: float  # Conditional VaR (Expected Shortfall)

    # Win rate
    mean_win_rate: float
    std_win_rate: float

    # Sharpe
    mean_sharpe: float
    std_sharpe: float

    # Failure rate
    broke_count: int
    broke_pct: float

    # Probability of profit
    prob_positive_return: float
    prob_10pct_gain: float
    prob_10pct_loss: float


# ============================================================================
# SIMULATION ENGINE
# ============================================================================

def sample_regime() -> MarketRegime:
    """Sample a market regime based on probabilities"""
    regimes = list(REGIME_PROBABILITIES.keys())
    probs = list(REGIME_PROBABILITIES.values())
    return np.random.choice(regimes, p=probs)


def simulate_day(
    strategy: str,
    config: Dict,
    regime: MarketRegime,
    current_capital: float
) -> Tuple[float, int, int, int]:
    """
    Simulate one day of trading.

    Returns:
        (daily_pnl, num_trades, wins, losses)
    """
    modifiers = REGIME_MODIFIERS[strategy][regime]

    # Adjust parameters based on regime
    adjusted_win_rate = min(0.95, config['base_win_rate'] * modifiers['win_rate_mod'])
    adjusted_trades = max(0, int(config['trades_per_day'] * modifiers['trades_mod']))

    # Add randomness to number of trades
    num_trades = np.random.poisson(adjusted_trades)

    daily_pnl = 0.0
    wins = 0
    losses = 0

    for _ in range(num_trades):
        # Determine position size (with some variance)
        size_variance = np.random.uniform(0.8, 1.2)
        position_size = current_capital * config['position_size_pct'] * size_variance

        # Spread cost
        spread_cost = position_size * config['spread_cost']

        # Win or lose?
        if np.random.random() < adjusted_win_rate:
            # Win - add some variance to win amount
            win_variance = np.random.uniform(0.5, 2.0)
            pnl = position_size * config['avg_win_pct'] * win_variance - spread_cost
            wins += 1
        else:
            # Loss - add some variance to loss amount
            loss_variance = np.random.uniform(0.5, 2.0)
            pnl = -(position_size * config['avg_loss_pct'] * loss_variance) - spread_cost
            losses += 1

        daily_pnl += pnl

        # Stop trading if account is blown
        if current_capital + daily_pnl <= 0:
            break

    return daily_pnl, num_trades, wins, losses


def run_simulation(strategy: str, sim_id: int) -> SimulationResult:
    """Run a single simulation for a strategy"""
    config = STRATEGY_CONFIGS[strategy]
    capital = INITIAL_CAPITAL

    daily_returns = []
    regime_sequence = []
    total_trades = 0
    total_wins = 0
    total_losses = 0
    peak_capital = capital
    max_drawdown = 0.0
    broke = False

    for day in range(TRADING_DAYS_PER_SIM):
        # Sample regime (can change during simulation)
        if day % 5 == 0:  # Regime can change every 5 days
            regime = sample_regime()
        regime_sequence.append(regime.value)

        # Simulate the day
        daily_pnl, trades, wins, losses = simulate_day(strategy, config, regime, capital)

        # Update stats
        capital += daily_pnl
        daily_return_pct = (daily_pnl / (capital - daily_pnl)) * 100 if capital > daily_pnl else -100
        daily_returns.append(daily_return_pct)

        total_trades += trades
        total_wins += wins
        total_losses += losses

        # Track peak and drawdown
        if capital > peak_capital:
            peak_capital = capital
        current_drawdown = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
        max_drawdown = max(max_drawdown, current_drawdown)

        # Check for bankruptcy
        if capital <= 0:
            broke = True
            capital = 0
            break

    # Calculate metrics
    total_return_pct = ((capital - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100
    win_rate = total_wins / total_trades if total_trades > 0 else 0

    # Sharpe ratio (annualized)
    if len(daily_returns) > 1 and np.std(daily_returns) > 0:
        daily_sharpe = np.mean(daily_returns) / np.std(daily_returns)
        sharpe_ratio = daily_sharpe * np.sqrt(252)  # Annualize
    else:
        sharpe_ratio = 0

    profitable_days = sum(1 for r in daily_returns if r > 0)
    losing_days = sum(1 for r in daily_returns if r < 0)

    return SimulationResult(
        strategy=strategy,
        final_capital=capital,
        total_return_pct=total_return_pct,
        max_drawdown_pct=max_drawdown * 100,
        win_rate=win_rate,
        total_trades=total_trades,
        sharpe_ratio=sharpe_ratio,
        profitable_days=profitable_days,
        losing_days=losing_days,
        worst_day_pct=min(daily_returns) if daily_returns else 0,
        best_day_pct=max(daily_returns) if daily_returns else 0,
        regime_sequence=regime_sequence,
        daily_returns=daily_returns,
        broke=broke
    )


def run_monte_carlo(strategy: str, num_sims: int = NUM_SIMULATIONS) -> StrategyReport:
    """Run Monte Carlo simulation for a strategy"""
    print(f"\n{'='*60}")
    print(f"  Running {num_sims:,} simulations for: {strategy.upper()}")
    print(f"{'='*60}")

    results = []

    for i in range(num_sims):
        if (i + 1) % 1000 == 0:
            print(f"  Progress: {i+1:,}/{num_sims:,} ({(i+1)/num_sims*100:.0f}%)")
        result = run_simulation(strategy, i)
        results.append(result)

    # Aggregate results
    returns = [r.total_return_pct for r in results]
    drawdowns = [r.max_drawdown_pct for r in results]
    win_rates = [r.win_rate for r in results]
    sharpes = [r.sharpe_ratio for r in results]
    broke_count = sum(1 for r in results if r.broke)

    # Calculate VaR and CVaR
    sorted_returns = sorted(returns)
    var_95_idx = int(0.05 * len(sorted_returns))
    var_95 = sorted_returns[var_95_idx]
    cvar_95 = np.mean(sorted_returns[:var_95_idx]) if var_95_idx > 0 else var_95

    report = StrategyReport(
        strategy=strategy,
        num_simulations=num_sims,
        mean_return=np.mean(returns),
        median_return=np.median(returns),
        std_return=np.std(returns),
        min_return=min(returns),
        max_return=max(returns),
        mean_max_drawdown=np.mean(drawdowns),
        worst_max_drawdown=max(drawdowns),
        var_95=var_95,
        cvar_95=cvar_95,
        mean_win_rate=np.mean(win_rates),
        std_win_rate=np.std(win_rates),
        mean_sharpe=np.mean(sharpes),
        std_sharpe=np.std(sharpes),
        broke_count=broke_count,
        broke_pct=(broke_count / num_sims) * 100,
        prob_positive_return=sum(1 for r in returns if r > 0) / num_sims * 100,
        prob_10pct_gain=sum(1 for r in returns if r > 10) / num_sims * 100,
        prob_10pct_loss=sum(1 for r in returns if r < -10) / num_sims * 100,
    )

    return report, results


def print_report(report: StrategyReport):
    """Print a formatted report"""
    print(f"\n{'='*60}")
    print(f"  MONTE CARLO RESULTS: {report.strategy.upper()}")
    print(f"  ({report.num_simulations:,} simulations, {TRADING_DAYS_PER_SIM} days each)")
    print(f"{'='*60}")

    print(f"\n  RETURN DISTRIBUTION (30-day period)")
    print(f"  ------------------------------------")
    print(f"  Mean Return:      {report.mean_return:>8.2f}%")
    print(f"  Median Return:    {report.median_return:>8.2f}%")
    print(f"  Std Dev:          {report.std_return:>8.2f}%")
    print(f"  Min Return:       {report.min_return:>8.2f}%")
    print(f"  Max Return:       {report.max_return:>8.2f}%")

    print(f"\n  RISK METRICS")
    print(f"  ------------------------------------")
    print(f"  Mean Max Drawdown:{report.mean_max_drawdown:>8.2f}%")
    print(f"  Worst Drawdown:   {report.worst_max_drawdown:>8.2f}%")
    print(f"  VaR (95%):        {report.var_95:>8.2f}%")
    print(f"  CVaR (95%):       {report.cvar_95:>8.2f}%")

    print(f"\n  PERFORMANCE METRICS")
    print(f"  ------------------------------------")
    print(f"  Mean Win Rate:    {report.mean_win_rate*100:>8.2f}%")
    print(f"  Mean Sharpe:      {report.mean_sharpe:>8.2f}")

    print(f"\n  PROBABILITY ANALYSIS")
    print(f"  ------------------------------------")
    print(f"  P(Profit):        {report.prob_positive_return:>8.1f}%")
    print(f"  P(>10% gain):     {report.prob_10pct_gain:>8.1f}%")
    print(f"  P(<-10% loss):    {report.prob_10pct_loss:>8.1f}%")
    print(f"  P(Bankruptcy):    {report.broke_pct:>8.2f}% ({report.broke_count} runs)")

    # Risk assessment
    print(f"\n  RISK ASSESSMENT")
    print(f"  ------------------------------------")
    if report.broke_pct > 1:
        print(f"  WARNING: High bankruptcy risk ({report.broke_pct:.1f}%)")
    elif report.broke_pct > 0:
        print(f"  CAUTION: Some bankruptcy scenarios ({report.broke_count} runs)")
    else:
        print(f"  OK: No bankruptcy in {report.num_simulations:,} simulations")

    if report.var_95 < -20:
        print(f"  WARNING: High VaR - 5% chance of losing >{abs(report.var_95):.1f}%")

    if report.mean_sharpe < 0.5:
        print(f"  WARNING: Low Sharpe ratio ({report.mean_sharpe:.2f})")
    elif report.mean_sharpe > 1.5:
        print(f"  GOOD: Strong Sharpe ratio ({report.mean_sharpe:.2f})")


def run_all_strategies():
    """Run Monte Carlo for all strategies"""
    print("\n" + "="*70)
    print("       MONTE CARLO STRATEGY STRESS TEST")
    print(f"       {NUM_SIMULATIONS:,} Simulations x {TRADING_DAYS_PER_SIM} Trading Days Each")
    print(f"       Initial Capital: ${INITIAL_CAPITAL:,}")
    print("="*70)

    all_reports = {}
    all_results = {}

    strategies = list(STRATEGY_CONFIGS.keys())

    for strategy in strategies:
        report, results = run_monte_carlo(strategy)
        all_reports[strategy] = report
        all_results[strategy] = results
        print_report(report)

    # Summary comparison
    print("\n" + "="*70)
    print("       STRATEGY COMPARISON SUMMARY")
    print("="*70)
    print(f"\n  {'Strategy':<18} {'Mean Ret':<10} {'Sharpe':<8} {'MaxDD':<8} {'P(Profit)':<10} {'P(Broke)':<10}")
    print("  " + "-"*64)

    for strategy, report in all_reports.items():
        print(f"  {strategy:<18} {report.mean_return:>7.1f}%  {report.mean_sharpe:>6.2f}  {report.mean_max_drawdown:>6.1f}%  {report.prob_positive_return:>8.1f}%  {report.broke_pct:>8.2f}%")

    # Find best/worst
    best_return = max(all_reports.values(), key=lambda x: x.mean_return)
    best_sharpe = max(all_reports.values(), key=lambda x: x.mean_sharpe)
    safest = min(all_reports.values(), key=lambda x: x.broke_pct)
    riskiest = max(all_reports.values(), key=lambda x: x.broke_pct)

    print(f"\n  RECOMMENDATIONS")
    print("  " + "-"*64)
    print(f"  Highest Expected Return: {best_return.strategy} ({best_return.mean_return:.1f}%)")
    print(f"  Best Risk-Adjusted:      {best_sharpe.strategy} (Sharpe: {best_sharpe.mean_sharpe:.2f})")
    print(f"  Safest Strategy:         {safest.strategy} ({safest.broke_pct:.2f}% bankruptcy)")
    if riskiest.broke_pct > 0:
        print(f"  Riskiest Strategy:       {riskiest.strategy} ({riskiest.broke_pct:.2f}% bankruptcy)")

    return all_reports, all_results


if __name__ == "__main__":
    import time
    start = time.time()

    reports, results = run_all_strategies()

    elapsed = time.time() - start
    print(f"\n  Completed in {elapsed:.1f} seconds")
    print("="*70 + "\n")
