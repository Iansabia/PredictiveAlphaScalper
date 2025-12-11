#!/usr/bin/env python3
"""
Monte Carlo Simulation for Pairs Trading Strategy
Simulates trading on Alpaca with crypto shorting restrictions

Key Constraints:
- Alpaca does NOT allow shorting crypto
- Only LONG_PAIR signals can be executed (buy asset1, sell asset2 is blocked)
- We can only act on SHORT_PAIR signals where we buy both legs
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


@dataclass
class SimulationConfig:
    """Configuration for Monte Carlo simulation"""
    initial_capital: float = 29830.26  # Current Alpaca balance
    position_size_pct: float = 0.10  # 10% of portfolio per trade
    transaction_cost_pct: float = 0.001  # 0.1% per trade (spread + fees)
    slippage_pct: float = 0.0005  # 0.05% slippage
    n_simulations: int = 1000
    trading_hours_per_day: int = 24  # Crypto trades 24/7
    entry_threshold: float = 2.0  # Z-score threshold for entry
    exit_threshold: float = 0.5  # Z-score threshold for exit
    stop_loss_z: float = 4.0  # Stop loss at 4 z-score
    max_holding_hours: int = 168  # Max 1 week holding period


class DynamicHedgeKalmanFilter:
    """Kalman filter for dynamic hedge ratio estimation"""

    def __init__(self, delta: float = 1e-4, ve: float = 0.001):
        self.delta = delta
        self.ve = ve
        self.beta = np.zeros(2)
        self.P = np.eye(2)
        self.R = None
        self._initialized = False

    def update(self, price_y: float, price_x: float) -> Tuple[float, float, float]:
        """Update Kalman filter with new prices"""
        F = np.array([[price_x, 1.0]])
        y = price_y

        if not self._initialized:
            self.beta = np.array([price_y / price_x if price_x != 0 else 1.0, 0.0])
            self._initialized = True

        # Prediction
        Q = self.delta / (1 - self.delta) * self.P
        P_pred = self.P + Q

        # Update
        if self.R is None:
            self.R = self.ve

        y_pred = F @ self.beta
        e = y - y_pred

        S = F @ P_pred @ F.T + self.R
        K = P_pred @ F.T / S

        self.beta = self.beta + K.flatten() * e
        self.P = P_pred - np.outer(K.flatten(), F @ P_pred)

        # Update R using exponential smoothing
        self.R = 0.99 * self.R + 0.01 * e**2

        hedge_ratio = self.beta[0]
        spread = e
        spread_std = np.sqrt(S)

        return hedge_ratio, spread, spread_std


class PairsTradingSimulator:
    """Monte Carlo simulator for pairs trading with Alpaca constraints"""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.pairs_data = self._load_pairs()

    def _load_pairs(self) -> List[Dict]:
        """Load cointegrated pairs configuration"""
        with open('cointegrated_pairs.json', 'r') as f:
            pairs_raw = json.load(f)

        # Convert to standard format
        pairs_config = []
        for pair in pairs_raw:
            pairs_config.append({
                'asset1': pair['Symbol 1'],
                'asset2': pair['Symbol 2'],
                'p_value': pair['P-Value'],
                'hedge_ratio': pair['Hedge Ratio'],
                'half_life': pair['Half-Life (days)']
            })
        return pairs_config

    def _parse_price_data(self, raw_data: str) -> pd.DataFrame:
        """Parse the raw price data string into a DataFrame"""
        lines = raw_data.strip().split('\n')
        data = []

        for line in lines:
            if line.startswith('Time:'):
                parts = line.split(', ')
                try:
                    time_str = parts[0].replace('Time: ', '')
                    close_str = parts[4].replace('Close: $', '')
                    volume_str = parts[5].replace('Volume: ', '')

                    data.append({
                        'timestamp': pd.to_datetime(time_str),
                        'close': float(close_str),
                        'volume': float(volume_str)
                    })
                except (IndexError, ValueError):
                    continue

        df = pd.DataFrame(data)
        if not df.empty:
            df.set_index('timestamp', inplace=True)
            df.sort_index(inplace=True)
        return df

    def prepare_data(self, price_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Align all price data to common timestamps"""
        # Find common timestamps
        common_idx = None
        for symbol, df in price_data.items():
            if common_idx is None:
                common_idx = df.index
            else:
                common_idx = common_idx.intersection(df.index)

        # Align all data
        aligned = {}
        for symbol, df in price_data.items():
            aligned[symbol] = df.loc[common_idx].copy()

        return aligned

    def simulate_single_pair(
        self,
        prices1: np.ndarray,
        prices2: np.ndarray,
        hedge_ratios: np.ndarray,
        spreads: np.ndarray,
        z_scores: np.ndarray,
        pair_name: str,
        random_seed: int
    ) -> Dict:
        """Simulate trading for a single pair"""
        np.random.seed(random_seed)

        n_bars = len(prices1)
        capital = self.config.initial_capital
        position = None  # None, 'long', or 'short'
        entry_idx = None
        entry_z = None
        entry_prices = None
        entry_hedge = None

        trades = []
        equity_curve = [capital]

        # Add random noise to simulate execution uncertainty
        execution_noise = np.random.normal(0, self.config.slippage_pct, n_bars)

        for i in range(50, n_bars):  # Start after warmup period
            z = z_scores[i]
            current_hedge = hedge_ratios[i]

            # Apply execution noise
            p1 = prices1[i] * (1 + execution_noise[i])
            p2 = prices2[i] * (1 + execution_noise[i])

            # Position management
            if position is None:
                # Entry logic - ONLY LONG_PAIR allowed due to Alpaca restrictions
                # LONG_PAIR: z < -threshold (spread is low, expect mean reversion up)
                # This means: BUY asset1 (expecting it to rise relative to asset2)
                # But we can't SHORT asset2, so we simulate buying asset1 only

                if z < -self.config.entry_threshold:
                    # Long spread signal - we can only buy asset1
                    position = 'long_spread'
                    entry_idx = i
                    entry_z = z
                    entry_prices = (p1, p2)
                    entry_hedge = current_hedge

                    # Calculate position size (only buying asset1)
                    position_value = capital * self.config.position_size_pct
                    shares1 = position_value / p1

                    # Deduct transaction costs
                    cost = position_value * self.config.transaction_cost_pct
                    capital -= cost

                    trades.append({
                        'type': 'entry',
                        'signal': 'LONG_SPREAD',
                        'bar': i,
                        'z_score': z,
                        'price1': p1,
                        'price2': p2,
                        'hedge_ratio': current_hedge,
                        'shares1': shares1,
                        'cost': cost
                    })

            else:
                # Exit logic
                holding_time = i - entry_idx
                should_exit = False
                exit_reason = None

                # Mean reversion exit
                if abs(z) < self.config.exit_threshold:
                    should_exit = True
                    exit_reason = 'mean_reversion'

                # Stop loss
                elif position == 'long_spread' and z < -self.config.stop_loss_z:
                    should_exit = True
                    exit_reason = 'stop_loss'

                # Time-based exit
                elif holding_time >= self.config.max_holding_hours:
                    should_exit = True
                    exit_reason = 'timeout'

                if should_exit:
                    # Calculate PnL
                    # For long_spread: we bought asset1, so PnL = shares1 * (current_p1 - entry_p1)
                    position_value = capital * self.config.position_size_pct
                    shares1 = position_value / entry_prices[0]

                    pnl = shares1 * (p1 - entry_prices[0])

                    # Deduct exit transaction costs
                    exit_value = shares1 * p1
                    cost = exit_value * self.config.transaction_cost_pct

                    net_pnl = pnl - cost
                    capital += net_pnl

                    trades.append({
                        'type': 'exit',
                        'reason': exit_reason,
                        'bar': i,
                        'z_score': z,
                        'price1': p1,
                        'price2': p2,
                        'pnl': net_pnl,
                        'holding_hours': holding_time,
                        'cost': cost
                    })

                    position = None
                    entry_idx = None

            equity_curve.append(capital)

        # Close any open position at end
        if position is not None:
            position_value = capital * self.config.position_size_pct
            shares1 = position_value / entry_prices[0]
            p1 = prices1[-1]

            pnl = shares1 * (p1 - entry_prices[0])
            cost = shares1 * p1 * self.config.transaction_cost_pct
            net_pnl = pnl - cost
            capital += net_pnl
            equity_curve.append(capital)

        return {
            'final_capital': capital,
            'total_return': (capital - self.config.initial_capital) / self.config.initial_capital,
            'n_trades': len([t for t in trades if t['type'] == 'entry']),
            'trades': trades,
            'equity_curve': equity_curve,
            'max_drawdown': self._calculate_max_drawdown(equity_curve),
            'sharpe_ratio': self._calculate_sharpe(equity_curve)
        }

    def _calculate_max_drawdown(self, equity_curve: List[float]) -> float:
        """Calculate maximum drawdown from equity curve"""
        peak = equity_curve[0]
        max_dd = 0

        for value in equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd

        return max_dd

    def _calculate_sharpe(self, equity_curve: List[float], risk_free_rate: float = 0.05) -> float:
        """Calculate Sharpe ratio from equity curve"""
        if len(equity_curve) < 2:
            return 0

        returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
        if len(returns) == 0 or np.std(returns) == 0:
            return 0

        # Annualize (assuming hourly data, 8760 hours per year)
        annual_return = np.mean(returns) * 8760
        annual_vol = np.std(returns) * np.sqrt(8760)

        if annual_vol == 0:
            return 0

        return (annual_return - risk_free_rate) / annual_vol

    def run_monte_carlo(
        self,
        price_data: Dict[str, pd.DataFrame],
        pair_config: Dict
    ) -> Dict:
        """Run Monte Carlo simulation for a pair"""
        asset1 = pair_config['asset1']
        asset2 = pair_config['asset2']

        if asset1 not in price_data or asset2 not in price_data:
            return None

        # Align data on common timestamps
        df1 = price_data[asset1]
        df2 = price_data[asset2]
        common_idx = df1.index.intersection(df2.index)

        if len(common_idx) < 100:
            return None

        prices1 = df1.loc[common_idx, 'close'].values
        prices2 = df2.loc[common_idx, 'close'].values

        # Calculate Kalman filter outputs
        kf = DynamicHedgeKalmanFilter()
        hedge_ratios = []
        spreads = []
        spread_stds = []

        for i in range(len(prices1)):
            hr, spread, std = kf.update(prices1[i], prices2[i])
            hedge_ratios.append(hr)
            spreads.append(spread)
            spread_stds.append(std)

        hedge_ratios = np.array(hedge_ratios)
        spreads = np.array(spreads)
        spread_stds = np.array(spread_stds)

        # Calculate z-scores
        window = 50
        z_scores = np.zeros(len(spreads))
        for i in range(window, len(spreads)):
            window_spreads = spreads[i-window:i]
            mean = np.mean(window_spreads)
            std = np.std(window_spreads)
            if std > 0:
                z_scores[i] = (spreads[i] - mean) / std

        # Run simulations
        results = []
        for sim_id in range(self.config.n_simulations):
            result = self.simulate_single_pair(
                prices1, prices2, hedge_ratios, spreads, z_scores,
                f"{asset1}-{asset2}", random_seed=sim_id
            )
            results.append(result)

        return {
            'pair': f"{asset1}-{asset2}",
            'n_simulations': self.config.n_simulations,
            'results': results,
            'summary': self._summarize_results(results)
        }

    def _summarize_results(self, results: List[Dict]) -> Dict:
        """Summarize Monte Carlo results"""
        final_capitals = [r['final_capital'] for r in results]
        returns = [r['total_return'] for r in results]
        n_trades = [r['n_trades'] for r in results]
        max_drawdowns = [r['max_drawdown'] for r in results]
        sharpe_ratios = [r['sharpe_ratio'] for r in results]

        return {
            'mean_final_capital': np.mean(final_capitals),
            'median_final_capital': np.median(final_capitals),
            'std_final_capital': np.std(final_capitals),
            'percentile_5_capital': np.percentile(final_capitals, 5),
            'percentile_95_capital': np.percentile(final_capitals, 95),

            'mean_return': np.mean(returns),
            'median_return': np.median(returns),
            'std_return': np.std(returns),
            'percentile_5_return': np.percentile(returns, 5),
            'percentile_95_return': np.percentile(returns, 95),
            'prob_profit': sum(1 for r in returns if r > 0) / len(returns),

            'mean_trades': np.mean(n_trades),
            'mean_max_drawdown': np.mean(max_drawdowns),
            'max_max_drawdown': np.max(max_drawdowns),

            'mean_sharpe': np.mean(sharpe_ratios),
            'median_sharpe': np.median(sharpe_ratios)
        }


def format_results(simulation_results: Dict) -> str:
    """Format simulation results for display"""
    output = []
    output.append("=" * 70)
    output.append("MONTE CARLO SIMULATION RESULTS - PAIRS TRADING")
    output.append("=" * 70)
    output.append(f"\nConstraints Applied:")
    output.append("  - NO crypto shorting (Alpaca restriction)")
    output.append("  - Only LONG_SPREAD signals executed")
    output.append("  - Transaction costs: 0.1% per trade")
    output.append("  - Slippage: 0.05%")
    output.append("")

    for pair_name, pair_results in simulation_results.items():
        if pair_results is None:
            output.append(f"\n{pair_name}: Insufficient data")
            continue

        summary = pair_results['summary']
        output.append(f"\n{'─' * 70}")
        output.append(f"PAIR: {pair_name}")
        output.append(f"{'─' * 70}")

        output.append(f"\n📊 CAPITAL METRICS (Starting: $29,830.26)")
        output.append(f"  Mean Final Capital:     ${summary['mean_final_capital']:,.2f}")
        output.append(f"  Median Final Capital:   ${summary['median_final_capital']:,.2f}")
        output.append(f"  Std Dev:                ${summary['std_final_capital']:,.2f}")
        output.append(f"  5th Percentile:         ${summary['percentile_5_capital']:,.2f}")
        output.append(f"  95th Percentile:        ${summary['percentile_95_capital']:,.2f}")

        output.append(f"\n📈 RETURN METRICS")
        output.append(f"  Mean Return:            {summary['mean_return']*100:+.2f}%")
        output.append(f"  Median Return:          {summary['median_return']*100:+.2f}%")
        output.append(f"  Std Dev:                {summary['std_return']*100:.2f}%")
        output.append(f"  5th Percentile:         {summary['percentile_5_return']*100:+.2f}%")
        output.append(f"  95th Percentile:        {summary['percentile_95_return']*100:+.2f}%")
        output.append(f"  Probability of Profit:  {summary['prob_profit']*100:.1f}%")

        output.append(f"\n📉 RISK METRICS")
        output.append(f"  Mean Max Drawdown:      {summary['mean_max_drawdown']*100:.2f}%")
        output.append(f"  Worst Max Drawdown:     {summary['max_max_drawdown']*100:.2f}%")
        output.append(f"  Mean Sharpe Ratio:      {summary['mean_sharpe']:.2f}")
        output.append(f"  Median Sharpe Ratio:    {summary['median_sharpe']:.2f}")

        output.append(f"\n📊 TRADING ACTIVITY")
        output.append(f"  Mean # of Trades:       {summary['mean_trades']:.1f}")

    return "\n".join(output)


def run_portfolio_simulation(
    price_data: Dict[str, pd.DataFrame],
    pairs_config: List[Dict],
    config: SimulationConfig
) -> Dict:
    """Run simulation across entire portfolio of pairs"""
    np.random.seed(42)

    n_sims = config.n_simulations
    portfolio_results = []

    for sim_id in range(n_sims):
        sim_capital = config.initial_capital
        all_trades = []
        pair_allocations = {}

        # Simulate each pair getting equal allocation
        allocation_per_pair = sim_capital / len(pairs_config)

        for pair in pairs_config:
            asset1 = pair['asset1']
            asset2 = pair['asset2']

            if asset1 not in price_data or asset2 not in price_data:
                continue

            # Align data on common timestamps
            df1 = price_data[asset1]
            df2 = price_data[asset2]
            common_idx = df1.index.intersection(df2.index)

            if len(common_idx) < 100:
                continue

            prices1 = df1.loc[common_idx, 'close'].values
            prices2 = df2.loc[common_idx, 'close'].values

            # Create simulator for this pair with reduced allocation
            pair_sim_config = SimulationConfig(
                initial_capital=allocation_per_pair,
                n_simulations=1,
                position_size_pct=0.20  # 20% of pair allocation
            )

            simulator = PairsTradingSimulator(pair_sim_config)

            # Calculate Kalman outputs
            kf = DynamicHedgeKalmanFilter()
            hedge_ratios = []
            spreads = []

            for i in range(len(prices1)):
                hr, spread, std = kf.update(prices1[i], prices2[i])
                hedge_ratios.append(hr)
                spreads.append(spread)

            hedge_ratios = np.array(hedge_ratios)
            spreads = np.array(spreads)

            # Calculate z-scores
            window = 50
            z_scores = np.zeros(len(spreads))
            for i in range(window, len(spreads)):
                window_spreads = spreads[i-window:i]
                mean = np.mean(window_spreads)
                std = np.std(window_spreads)
                if std > 0:
                    z_scores[i] = (spreads[i] - mean) / std

            result = simulator.simulate_single_pair(
                prices1, prices2, hedge_ratios, spreads, z_scores,
                f"{asset1}-{asset2}", random_seed=sim_id * 100 + hash(asset1) % 100
            )

            pair_allocations[f"{asset1}-{asset2}"] = result['final_capital']
            all_trades.extend(result['trades'])

        total_final = sum(pair_allocations.values())
        portfolio_results.append({
            'final_capital': total_final,
            'return': (total_final - config.initial_capital) / config.initial_capital,
            'pair_breakdown': pair_allocations,
            'n_trades': len([t for t in all_trades if t.get('type') == 'entry'])
        })

    # Summarize portfolio results
    final_capitals = [r['final_capital'] for r in portfolio_results]
    returns = [r['return'] for r in portfolio_results]
    n_trades = [r['n_trades'] for r in portfolio_results]

    return {
        'mean_final_capital': np.mean(final_capitals),
        'median_final_capital': np.median(final_capitals),
        'std_final_capital': np.std(final_capitals),
        'percentile_5': np.percentile(final_capitals, 5),
        'percentile_25': np.percentile(final_capitals, 25),
        'percentile_75': np.percentile(final_capitals, 75),
        'percentile_95': np.percentile(final_capitals, 95),
        'mean_return': np.mean(returns),
        'median_return': np.median(returns),
        'prob_profit': sum(1 for r in returns if r > 0) / len(returns),
        'mean_trades': np.mean(n_trades),
        'var_95': np.percentile(returns, 5),  # Value at Risk
        'cvar_95': np.mean([r for r in returns if r <= np.percentile(returns, 5)])  # Conditional VaR
    }


# Main execution with embedded data
if __name__ == "__main__":
    # Price data will be loaded separately
    print("Monte Carlo Pairs Trading Simulation")
    print("Run this with price data from Alpaca")
