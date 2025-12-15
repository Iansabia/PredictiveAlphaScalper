#!/usr/bin/env python3
"""
REAL MONTE CARLO STRATEGY SIMULATION
=====================================
Runs your ACTUAL trading model logic against synthetic market data.

Unlike the old simulation with hardcoded win rates, this:
1. Generates realistic synthetic market data (price, volume, bid/ask)
2. Feeds it through your REAL ML engine
3. Runs actual decision logic (all 4 filters, entry, exit)
4. Records real outcomes based on price movements

This tells you how your model would ACTUALLY perform.

Author: PredictiveAlpha Team
"""

import os
import sys
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import deque
from datetime import datetime, timedelta
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# Suppress verbose logging from ML engine
import logging
logging.getLogger('src.alpha_trader.ml_adaptive_engine').setLevel(logging.WARNING)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress loguru debug messages
from loguru import logger
logger.disable('src.alpha_trader.ml_adaptive_engine')

import alpha_core
from src.alpha_trader.ml_adaptive_engine import (
    MLAdaptiveEngine, MarketFeatures, AdaptedParameters,
    MarketRegime, STRATEGY_DEFAULTS
)

np.random.seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================

NUM_SIMULATIONS = 200   # Quick verification of changes
TICKS_PER_DAY = 300     # More realistic tick density
TRADING_DAYS_PER_SIM = 30
INITIAL_CAPITAL = 100000


# ============================================================================
# SYNTHETIC MARKET DATA GENERATOR
# ============================================================================

@dataclass
class MarketTick:
    """One market data point"""
    price: float
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    volume: float
    timestamp: datetime


class SyntheticMarket:
    """
    Generate realistic crypto price movements using Geometric Brownian Motion.
    Produces synthetic ticks with price, bid/ask, and order flow data.
    """

    def __init__(self, regime: str = 'sideways', symbol: str = 'BTC/USD'):
        self.price = 50000.0 if 'BTC' in symbol else 3000.0  # Starting price
        self.symbol = symbol
        self.regime = regime
        self.tick_count = 0
        self.timestamp = datetime.now()

        # Regime-specific parameters
        self.regime_params = {
            'bull': {'drift': 0.00005, 'vol': 0.0015, 'spread_base': 0.0008},
            'bear': {'drift': -0.00005, 'vol': 0.002, 'spread_base': 0.0012},
            'sideways': {'drift': 0.0, 'vol': 0.001, 'spread_base': 0.001},
            'high_vol': {'drift': 0.0, 'vol': 0.004, 'spread_base': 0.002},
            'crash': {'drift': -0.0002, 'vol': 0.006, 'spread_base': 0.003},
        }

        self.params = self.regime_params.get(regime, self.regime_params['sideways'])

        # Price history for momentum/SMA calculations
        self.price_history = deque(maxlen=300)
        self.volume_history = deque(maxlen=100)

    def tick(self) -> MarketTick:
        """Generate one realistic market tick"""
        self.tick_count += 1
        self.timestamp += timedelta(seconds=np.random.uniform(1, 10))

        # Price follows Geometric Brownian Motion
        drift = self.params['drift']
        vol = self.params['vol']

        # Add mean reversion tendency (realistic for crypto)
        mean_price = 50000.0
        reversion = 0.00001 * (mean_price - self.price) / self.price

        returns = np.random.normal(drift + reversion, vol)
        self.price *= (1 + returns)

        # Generate realistic spread (varies with volatility)
        spread_mult = 1.0 + abs(returns) * 50  # Widen spread on big moves
        spread_pct = self.params['spread_base'] * spread_mult * np.random.uniform(0.8, 1.5)

        bid = self.price * (1 - spread_pct / 2)
        ask = self.price * (1 + spread_pct / 2)

        # Generate volume with occasional spikes
        base_volume = 100
        if np.random.random() < 0.05:  # 5% chance of volume spike
            volume = base_volume * np.random.uniform(3, 10)
        else:
            volume = base_volume * np.random.lognormal(0, 0.5)

        # Generate bid/ask sizes (for OFI calculation)
        # Add autocorrelation to create momentum in order flow
        imbalance = np.random.normal(0, 0.3)
        if hasattr(self, 'last_imbalance'):
            imbalance = 0.5 * self.last_imbalance + 0.5 * imbalance
        self.last_imbalance = imbalance

        bid_size = max(10, base_volume * (1 + imbalance))
        ask_size = max(10, base_volume * (1 - imbalance))

        # Update histories
        self.price_history.append(self.price)
        self.volume_history.append(volume)

        return MarketTick(
            price=self.price,
            bid=bid,
            ask=ask,
            bid_size=bid_size,
            ask_size=ask_size,
            volume=volume,
            timestamp=self.timestamp
        )

    def get_sma(self, period: int = 200) -> float:
        """Get simple moving average"""
        if len(self.price_history) < period:
            return self.price
        return np.mean(list(self.price_history)[-period:])

    def get_momentum(self, period: int = 50) -> float:
        """Get price momentum (% change over period)"""
        if len(self.price_history) < period:
            return 0.0
        prices = list(self.price_history)
        return (prices[-1] - prices[-period]) / prices[-period] * 100


# ============================================================================
# POSITION AND TRADE TRACKING
# ============================================================================

@dataclass
class Position:
    """Active trading position"""
    entry_price: float
    entry_tick: int
    params: AdaptedParameters
    highest_price: float = 0.0
    entry_z_score: float = 0.0

    def __post_init__(self):
        if self.highest_price == 0.0:
            self.highest_price = self.entry_price


@dataclass
class Trade:
    """Completed trade record"""
    entry_price: float
    exit_price: float
    pnl_pct: float
    hold_ticks: int
    exit_reason: str
    regime: str


@dataclass
class SimResult:
    """Results from one simulation run"""
    trades: List[Trade]
    equity_curve: List[float]
    filter_stats: Dict[str, int]
    regime: str

    @property
    def total_return(self) -> float:
        if not self.equity_curve:
            return 0.0
        return (self.equity_curve[-1] - self.equity_curve[0]) / self.equity_curve[0]

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        wins = sum(1 for t in self.trades if t.pnl_pct > 0)
        return wins / len(self.trades)

    @property
    def max_drawdown(self) -> float:
        if not self.equity_curve:
            return 0.0
        peak = self.equity_curve[0]
        max_dd = 0.0
        for eq in self.equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            max_dd = max(max_dd, dd)
        return max_dd

    @property
    def num_trades(self) -> int:
        return len(self.trades)

    @property
    def profit_factor(self) -> float:
        if not self.trades:
            return 0.0
        gross_profit = sum(t.pnl_pct for t in self.trades if t.pnl_pct > 0)
        gross_loss = abs(sum(t.pnl_pct for t in self.trades if t.pnl_pct < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')


# ============================================================================
# STRATEGY SIMULATOR
# ============================================================================

class StrategySimulator:
    """
    Simulate ACTUAL strategy logic against synthetic data.
    Uses your REAL ML engine, Rust OFI calculation, and exit logic.
    """

    def __init__(self, strategy_type: str = 'crypto_hft'):
        self.strategy_type = strategy_type

        # Load REAL Rust OFI engine
        ofi_window = 52 if 'hft' in strategy_type else 100
        z_threshold = 2.2 if 'hft' in strategy_type else 2.5

        self.rust_engine = alpha_core.RustEngine(ofi_window, z_threshold)

        # Load REAL ML adaptive engine
        self.ml_engine = MLAdaptiveEngine(strategy_name=strategy_type)

        # Get strategy defaults for exit logic
        self.defaults = STRATEGY_DEFAULTS.get(strategy_type, STRATEGY_DEFAULTS['crypto_hft'])

    def run_simulation(self, market: SyntheticMarket, days: int = 30) -> SimResult:
        """Run one complete simulation using REAL model logic"""

        position: Optional[Position] = None
        trades: List[Trade] = []
        equity_curve = [INITIAL_CAPITAL]
        current_capital = INITIAL_CAPITAL

        # Track filter statistics
        filter_stats = {
            'total_signals': 0,
            'ml_skip': 0,
            'spread_filter': 0,
            'entry_filter': 0,
            'confirmation_filter': 0,
            'passed': 0,
            'no_signal': 0
        }

        cooldown_ticks = 0
        tick_id = 0

        for day in range(days):
            for tick_num in range(TICKS_PER_DAY):
                tick_id += 1
                tick = market.tick()

                # Cooldown between trades
                if cooldown_ticks > 0:
                    cooldown_ticks -= 1

                # Feed to REAL Rust OFI engine
                signal = self.rust_engine.process_quote(tick.bid_size, tick.ask_size)
                ofi, z_score = self.rust_engine.get_metrics()

                # Feed to VPIN/Lambda microstructure engine
                is_buy = tick.bid_size > tick.ask_size  # Approximate trade direction
                self.ml_engine.update_microstructure(
                    price=tick.price,
                    volume=tick.volume,
                    is_buy=is_buy,
                    bid_volume=tick.bid_size,
                    ask_volume=tick.ask_size
                )

                # If no position and cooldown expired, check for entry
                if position is None and cooldown_ticks == 0:
                    # Only trade on long signals (signal == 1)
                    if signal != 1:
                        filter_stats['no_signal'] += 1
                        continue

                    filter_stats['total_signals'] += 1

                    # Calculate REAL features for ML engine
                    spread_pct = (tick.ask - tick.bid) / tick.bid
                    momentum = market.get_momentum()
                    sma = market.get_sma()

                    features = self.ml_engine.calculate_features(
                        symbol=market.symbol,
                        current_price=tick.price,
                        ofi=ofi,
                        z_score=z_score,
                        bid=tick.bid,
                        ask=tick.ask,
                        volume=tick.volume
                    )

                    # Get REAL ML decision (unified should_trade)
                    should_trade, reason, params = self.ml_engine.should_trade(
                        features=features,
                        mid_price=tick.price,
                        spread_pct=spread_pct,
                        z_score=z_score,
                        momentum=momentum,
                        sma=sma,
                        apply_hft_filters=('hft' in self.strategy_type)
                    )

                    # Track filter reason
                    if reason in filter_stats:
                        filter_stats[reason] += 1
                    elif reason == 'passed':
                        filter_stats['passed'] += 1

                    if should_trade:
                        # ENTER POSITION
                        position = Position(
                            entry_price=tick.price,
                            entry_tick=tick_id,
                            params=params,
                            entry_z_score=z_score
                        )

                # If in position, check for exit
                elif position is not None:
                    pnl_pct = (tick.price - position.entry_price) / position.entry_price
                    hold_ticks = tick_id - position.entry_tick

                    # Update highest price for trailing stop
                    position.highest_price = max(position.highest_price, tick.price)
                    drawdown_from_high = (position.highest_price - tick.price) / position.highest_price

                    # Get current z-score for mean reversion exit
                    _, current_z = self.rust_engine.get_metrics()

                    # Check REAL exit conditions (same logic as live trading)
                    exit_reason = self._check_exit(
                        pnl_pct=pnl_pct,
                        hold_ticks=hold_ticks,
                        params=position.params,
                        z_score=current_z,
                        entry_z_score=position.entry_z_score,
                        drawdown_from_high=drawdown_from_high
                    )

                    if exit_reason:
                        # EXIT POSITION
                        trade = Trade(
                            entry_price=position.entry_price,
                            exit_price=tick.price,
                            pnl_pct=pnl_pct,
                            hold_ticks=hold_ticks,
                            exit_reason=exit_reason,
                            regime=market.regime
                        )
                        trades.append(trade)

                        # Update capital
                        position_size = current_capital * 0.02  # 2% position
                        pnl_dollars = position_size * pnl_pct
                        current_capital += pnl_dollars

                        position = None
                        cooldown_ticks = 30  # 30 tick cooldown

                        # Check for bankruptcy
                        if current_capital <= 0:
                            current_capital = 0
                            break

                # Track equity at end of each day
                if tick_num == TICKS_PER_DAY - 1:
                    equity_curve.append(current_capital)

            if current_capital <= 0:
                break

        return SimResult(
            trades=trades,
            equity_curve=equity_curve,
            filter_stats=filter_stats,
            regime=market.regime
        )

    def _check_exit(
        self,
        pnl_pct: float,
        hold_ticks: int,
        params: AdaptedParameters,
        z_score: float,
        entry_z_score: float,
        drawdown_from_high: float
    ) -> Optional[str]:
        """
        Check REAL exit conditions - same logic as live trading.
        Returns exit reason or None if should hold.
        """
        tp = params.take_profit
        sl = params.stop_loss
        trail_act = params.trailing_activation
        trail_pct = params.trailing_pct
        timeout = params.timeout_seconds  # Use as timeout ticks in simulation
        scratch = params.scratch_threshold

        # Convert timeout from seconds to ticks (~10 ticks per second assumed)
        timeout_ticks = int(timeout * 10)

        # 1. TAKE PROFIT
        if pnl_pct >= tp:
            return "take_profit"

        # 2. STOP LOSS
        if pnl_pct <= -sl:
            return "stop_loss"

        # 3. TRAILING STOP (activated after reaching activation threshold)
        if pnl_pct >= trail_act and drawdown_from_high >= trail_pct:
            return "trailing_stop"

        # 4. SCRATCH EXIT (after 50% of timeout, exit at small profit)
        if hold_ticks > timeout_ticks * 0.5:
            if pnl_pct >= scratch:
                return "scratch"

        # 5. MEAN REVERSION EXIT (z-score flipped sign)
        if hold_ticks > 50:  # Wait at least 50 ticks
            if entry_z_score > 0 and z_score < -0.5:  # Entered on buy, now sell signal
                return "mean_reversion"
            if entry_z_score < 0 and z_score > 0.5:  # Entered on sell, now buy signal
                return "mean_reversion"

        # 6. TIMEOUT
        if hold_ticks > timeout_ticks:
            return "timeout"

        # 7. BREAKEVEN after 75% of timeout
        if hold_ticks > timeout_ticks * 0.75:
            if pnl_pct >= 0:
                return "breakeven"

        return None


# ============================================================================
# MONTE CARLO RUNNER
# ============================================================================

def run_monte_carlo(strategy: str, num_sims: int = NUM_SIMULATIONS) -> Dict:
    """Run Monte Carlo simulation with REAL model logic"""

    print(f"\n{'='*70}")
    print(f"  REAL MONTE CARLO: {strategy.upper()}")
    print(f"  ({num_sims:,} simulations using ACTUAL model logic)")
    print(f"{'='*70}")

    results: List[SimResult] = []
    regime_results = {'bull': [], 'bear': [], 'sideways': [], 'high_vol': []}

    # Regime probabilities
    regimes = ['bull', 'bear', 'sideways', 'high_vol']
    probs = [0.25, 0.20, 0.40, 0.15]

    for i in range(num_sims):
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1:,}/{num_sims:,} ({(i+1)/num_sims*100:.0f}%)")

        # Random market regime
        regime = np.random.choice(regimes, p=probs)

        # Create fresh market and simulator for each run
        market = SyntheticMarket(regime=regime)
        simulator = StrategySimulator(strategy_type=strategy)

        # Run simulation
        result = simulator.run_simulation(market, days=TRADING_DAYS_PER_SIM)
        results.append(result)
        regime_results[regime].append(result)

    # Aggregate statistics
    returns = [r.total_return * 100 for r in results]
    win_rates = [r.win_rate * 100 for r in results]
    max_drawdowns = [r.max_drawdown * 100 for r in results]
    num_trades = [r.num_trades for r in results]
    profit_factors = [r.profit_factor for r in results if r.profit_factor < float('inf')]

    # Calculate VaR and CVaR
    sorted_returns = sorted(returns)
    var_95_idx = int(0.05 * len(sorted_returns))
    var_95 = sorted_returns[var_95_idx] if var_95_idx < len(sorted_returns) else sorted_returns[0]
    cvar_95 = np.mean(sorted_returns[:var_95_idx]) if var_95_idx > 0 else var_95

    # Aggregate filter stats
    total_filter_stats = {
        'total_signals': 0,
        'ml_skip': 0,
        'spread_filter': 0,
        'entry_filter': 0,
        'confirmation_filter': 0,
        'passed': 0,
        'no_signal': 0
    }
    for r in results:
        for k, v in r.filter_stats.items():
            total_filter_stats[k] = total_filter_stats.get(k, 0) + v

    # Exit reason breakdown
    exit_reasons = {}
    for r in results:
        for t in r.trades:
            exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1

    # Print results
    print(f"\n  TRADE STATISTICS")
    print(f"  ------------------------------------")
    print(f"  Avg Trades/Sim:    {np.mean(num_trades):>8.1f}")
    print(f"  Win Rate:          {np.mean(win_rates):>8.1f}%")
    print(f"  Profit Factor:     {np.mean(profit_factors):>8.2f}" if profit_factors else "  Profit Factor:     N/A")

    print(f"\n  FILTER BREAKDOWN (per simulation avg)")
    print(f"  ------------------------------------")
    avg_signals = total_filter_stats['total_signals'] / num_sims
    print(f"  Signals Generated: {avg_signals:>8.1f}")
    if avg_signals > 0:
        print(f"  ML Skip:           {total_filter_stats['ml_skip']/num_sims:>8.1f} ({total_filter_stats['ml_skip']/total_filter_stats['total_signals']*100:.1f}%)")
        print(f"  Spread Filter:     {total_filter_stats['spread_filter']/num_sims:>8.1f} ({total_filter_stats['spread_filter']/total_filter_stats['total_signals']*100:.1f}%)")
        print(f"  Entry Filter:      {total_filter_stats['entry_filter']/num_sims:>8.1f} ({total_filter_stats['entry_filter']/total_filter_stats['total_signals']*100:.1f}%)")
        print(f"  Confirmation:      {total_filter_stats['confirmation_filter']/num_sims:>8.1f} ({total_filter_stats['confirmation_filter']/total_filter_stats['total_signals']*100:.1f}%)")
        print(f"  PASSED:            {total_filter_stats['passed']/num_sims:>8.1f} ({total_filter_stats['passed']/total_filter_stats['total_signals']*100:.1f}%)")

    print(f"\n  EXIT REASONS")
    print(f"  ------------------------------------")
    total_exits = sum(exit_reasons.values())
    for reason, count in sorted(exit_reasons.items(), key=lambda x: -x[1]):
        pct = count / total_exits * 100 if total_exits > 0 else 0
        print(f"  {reason:<18} {count:>6} ({pct:.1f}%)")

    print(f"\n  RETURN DISTRIBUTION")
    print(f"  ------------------------------------")
    print(f"  Mean Return:       {np.mean(returns):>8.2f}%")
    print(f"  Median Return:     {np.median(returns):>8.2f}%")
    print(f"  Std Dev:           {np.std(returns):>8.2f}%")
    print(f"  Min Return:        {min(returns):>8.2f}%")
    print(f"  Max Return:        {max(returns):>8.2f}%")

    print(f"\n  RISK METRICS")
    print(f"  ------------------------------------")
    print(f"  Mean Max Drawdown: {np.mean(max_drawdowns):>8.2f}%")
    print(f"  Worst Drawdown:    {max(max_drawdowns):>8.2f}%")
    print(f"  VaR (95%):         {var_95:>8.2f}%")
    print(f"  CVaR (95%):        {cvar_95:>8.2f}%")

    print(f"\n  PROBABILITY ANALYSIS")
    print(f"  ------------------------------------")
    p_profit = sum(1 for r in returns if r > 0) / len(returns) * 100
    p_10_gain = sum(1 for r in returns if r > 10) / len(returns) * 100
    p_10_loss = sum(1 for r in returns if r < -10) / len(returns) * 100
    p_broke = sum(1 for r in results if r.equity_curve[-1] <= 0) / len(results) * 100
    print(f"  P(Profit):         {p_profit:>8.1f}%")
    print(f"  P(>10% gain):      {p_10_gain:>8.1f}%")
    print(f"  P(<-10% loss):     {p_10_loss:>8.1f}%")
    print(f"  P(Bankruptcy):     {p_broke:>8.2f}%")

    # Per-regime breakdown
    print(f"\n  PER-REGIME PERFORMANCE")
    print(f"  ------------------------------------")
    for regime, res_list in regime_results.items():
        if res_list:
            regime_returns = [r.total_return * 100 for r in res_list]
            regime_wr = [r.win_rate * 100 for r in res_list]
            print(f"  {regime.upper():<12} Return: {np.mean(regime_returns):>6.2f}%  WR: {np.mean(regime_wr):>5.1f}%  (n={len(res_list)})")

    return {
        'returns': returns,
        'win_rates': win_rates,
        'max_drawdowns': max_drawdowns,
        'filter_stats': total_filter_stats,
        'exit_reasons': exit_reasons,
        'p_profit': p_profit,
        'mean_return': np.mean(returns),
        'sharpe': np.mean(returns) / np.std(returns) * np.sqrt(252 / TRADING_DAYS_PER_SIM) if np.std(returns) > 0 else 0
    }


def run_all_strategies():
    """Run Monte Carlo for all strategies"""

    print("\n" + "="*70)
    print("       REAL MONTE CARLO STRATEGY STRESS TEST")
    print(f"       {NUM_SIMULATIONS:,} Simulations x {TRADING_DAYS_PER_SIM} Days Each")
    print(f"       Using ACTUAL ML Engine + Rust OFI + Real Exit Logic")
    print("="*70)

    strategies = ['crypto_hft', 'stock_hft', 'crypto_swing', 'stock_swing', 'options_scalper']
    all_results = {}

    for strategy in strategies:
        try:
            results = run_monte_carlo(strategy)
            all_results[strategy] = results
        except Exception as e:
            print(f"\n  ERROR running {strategy}: {e}")
            import traceback
            traceback.print_exc()

    # Summary comparison
    print("\n" + "="*70)
    print("       STRATEGY COMPARISON SUMMARY")
    print("="*70)
    print(f"\n  {'Strategy':<18} {'Mean Ret':<10} {'Sharpe':<8} {'WinRate':<10} {'P(Profit)':<10}")
    print("  " + "-"*56)

    for strategy, res in all_results.items():
        print(f"  {strategy:<18} {res['mean_return']:>7.2f}%  {res['sharpe']:>6.2f}  {np.mean(res['win_rates']):>7.1f}%  {res['p_profit']:>8.1f}%")

    return all_results


if __name__ == "__main__":
    import time
    start = time.time()

    results = run_all_strategies()

    elapsed = time.time() - start
    print(f"\n  Completed in {elapsed:.1f} seconds")
    print("="*70 + "\n")
