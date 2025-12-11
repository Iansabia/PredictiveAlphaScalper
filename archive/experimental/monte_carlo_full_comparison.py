#!/usr/bin/env python3
"""
Enhanced Monte Carlo Simulation comparing:
1. Alpaca-restricted (LONG_SPREAD only)
2. Full pairs trading (both LONG_SPREAD and SHORT_SPREAD)

This shows the performance impact of Alpaca's no-shorting restriction.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class SimulationConfig:
    """Configuration for Monte Carlo simulation"""
    initial_capital: float = 29830.26
    position_size_pct: float = 0.10
    transaction_cost_pct: float = 0.001
    slippage_pct: float = 0.0005
    n_simulations: int = 500  # Reduced for faster execution
    entry_threshold: float = 2.0
    exit_threshold: float = 0.5
    stop_loss_z: float = 4.0
    max_holding_hours: int = 168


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
        F = np.array([[price_x, 1.0]])
        y = price_y

        if not self._initialized:
            self.beta = np.array([price_y / price_x if price_x != 0 else 1.0, 0.0])
            self._initialized = True

        Q = self.delta / (1 - self.delta) * self.P
        P_pred = self.P + Q

        if self.R is None:
            self.R = self.ve

        y_pred = F @ self.beta
        e = y - y_pred

        S = F @ P_pred @ F.T + self.R
        K = P_pred @ F.T / S

        self.beta = self.beta + K.flatten() * e
        self.P = P_pred - np.outer(K.flatten(), F @ P_pred)
        self.R = 0.99 * self.R + 0.01 * e**2

        return self.beta[0], e, np.sqrt(S)


def simulate_pair(
    prices1: np.ndarray,
    prices2: np.ndarray,
    z_scores: np.ndarray,
    hedge_ratios: np.ndarray,
    config: SimulationConfig,
    allow_short_spread: bool,
    random_seed: int
) -> Dict:
    """
    Simulate trading for a pair

    allow_short_spread: If False, only LONG_SPREAD signals (z < -threshold)
                        If True, both LONG_SPREAD and SHORT_SPREAD
    """
    np.random.seed(random_seed)

    n_bars = len(prices1)
    capital = config.initial_capital
    position = None
    entry_idx = None
    entry_prices = None
    position_type = None

    trades = []
    equity_curve = [capital]

    # Add execution noise
    noise = np.random.normal(0, config.slippage_pct, n_bars)

    for i in range(50, n_bars):
        z = z_scores[i]
        p1 = prices1[i] * (1 + noise[i])
        p2 = prices2[i] * (1 + noise[i])

        if position is None:
            # Entry signals
            if z < -config.entry_threshold:
                # LONG_SPREAD: Buy asset1 when spread is low
                position = 'long_spread'
                entry_idx = i
                entry_prices = (p1, p2)
                position_type = 'long'

                position_value = capital * config.position_size_pct
                cost = position_value * config.transaction_cost_pct
                capital -= cost

                trades.append({
                    'type': 'entry',
                    'signal': 'LONG_SPREAD',
                    'bar': i,
                    'z_score': z,
                    'cost': cost
                })

            elif allow_short_spread and z > config.entry_threshold:
                # SHORT_SPREAD: Sell asset1 when spread is high
                position = 'short_spread'
                entry_idx = i
                entry_prices = (p1, p2)
                position_type = 'short'

                position_value = capital * config.position_size_pct
                cost = position_value * config.transaction_cost_pct
                capital -= cost

                trades.append({
                    'type': 'entry',
                    'signal': 'SHORT_SPREAD',
                    'bar': i,
                    'z_score': z,
                    'cost': cost
                })
        else:
            # Exit logic
            holding_time = i - entry_idx
            should_exit = False
            exit_reason = None

            # Mean reversion exit
            if abs(z) < config.exit_threshold:
                should_exit = True
                exit_reason = 'mean_reversion'

            # Stop loss
            elif position == 'long_spread' and z < -config.stop_loss_z:
                should_exit = True
                exit_reason = 'stop_loss'
            elif position == 'short_spread' and z > config.stop_loss_z:
                should_exit = True
                exit_reason = 'stop_loss'

            # Timeout
            elif holding_time >= config.max_holding_hours:
                should_exit = True
                exit_reason = 'timeout'

            if should_exit:
                position_value = capital * config.position_size_pct
                shares = position_value / entry_prices[0]

                if position == 'long_spread':
                    pnl = shares * (p1 - entry_prices[0])
                else:  # short_spread
                    pnl = shares * (entry_prices[0] - p1)

                exit_value = abs(shares * p1)
                cost = exit_value * config.transaction_cost_pct
                net_pnl = pnl - cost
                capital += net_pnl

                trades.append({
                    'type': 'exit',
                    'reason': exit_reason,
                    'bar': i,
                    'pnl': net_pnl,
                    'holding_hours': holding_time
                })

                position = None
                entry_idx = None

        equity_curve.append(capital)

    # Close any open position
    if position is not None:
        position_value = capital * config.position_size_pct
        shares = position_value / entry_prices[0]
        p1 = prices1[-1]

        if position == 'long_spread':
            pnl = shares * (p1 - entry_prices[0])
        else:
            pnl = shares * (entry_prices[0] - p1)

        cost = abs(shares * p1) * config.transaction_cost_pct
        net_pnl = pnl - cost
        capital += net_pnl
        equity_curve.append(capital)

    # Calculate metrics
    peak = equity_curve[0]
    max_dd = 0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak
        max_dd = max(max_dd, dd)

    returns = np.diff(equity_curve) / np.array(equity_curve[:-1])
    sharpe = 0
    if len(returns) > 0 and np.std(returns) > 0:
        sharpe = (np.mean(returns) * 8760 - 0.05) / (np.std(returns) * np.sqrt(8760))

    return {
        'final_capital': capital,
        'return': (capital - config.initial_capital) / config.initial_capital,
        'n_trades': len([t for t in trades if t['type'] == 'entry']),
        'max_drawdown': max_dd,
        'sharpe': sharpe,
        'trades': trades,
        'long_trades': len([t for t in trades if t.get('signal') == 'LONG_SPREAD']),
        'short_trades': len([t for t in trades if t.get('signal') == 'SHORT_SPREAD'])
    }


def fetch_crypto_data():
    """Fetch crypto data using Alpaca API"""
    try:
        from alpaca.data.historical import CryptoHistoricalDataClient
        from alpaca.data.requests import CryptoBarsRequest
        from alpaca.data.timeframe import TimeFrame
        from datetime import timedelta

        client = CryptoHistoricalDataClient()
        symbols = ["DOGE/USD", "BCH/USD", "SHIB/USD", "LTC/USD", "AVAX/USD", "DOT/USD"]
        end = datetime.now()
        start = end - timedelta(days=60)

        price_data = {}

        for symbol in symbols:
            try:
                request = CryptoBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=TimeFrame.Hour,
                    start=start,
                    end=end
                )
                bars = client.get_crypto_bars(request)

                if symbol in bars.data and len(bars.data[symbol]) > 0:
                    df = pd.DataFrame([{
                        'timestamp': bar.timestamp,
                        'close': bar.close,
                        'volume': bar.volume
                    } for bar in bars.data[symbol]])
                    df.set_index('timestamp', inplace=True)
                    price_data[symbol] = df
                    print(f"  Loaded {len(df)} bars for {symbol}")
            except Exception as e:
                print(f"  Error loading {symbol}: {e}")

        return price_data
    except ImportError:
        return None


def run_comparison():
    """Run comparison between restricted and full pairs trading"""

    print("=" * 80)
    print("MONTE CARLO COMPARISON: ALPACA-RESTRICTED vs FULL PAIRS TRADING")
    print("=" * 80)
    print()

    # Load data
    print("Loading 60 days of hourly crypto data from Alpaca...")
    price_data = fetch_crypto_data()

    if not price_data or len(price_data) < 6:
        print("ERROR: Could not load price data")
        return

    print(f"\nLoaded {len(price_data)} symbols")

    # Load pairs config
    with open('cointegrated_pairs.json', 'r') as f:
        pairs_raw = json.load(f)

    pairs_config = []
    for pair in pairs_raw:
        pairs_config.append({
            'asset1': pair['Symbol 1'],
            'asset2': pair['Symbol 2'],
            'p_value': pair['P-Value'],
            'half_life': pair['Half-Life (days)']
        })

    config = SimulationConfig(
        initial_capital=29830.26,
        position_size_pct=0.10,
        n_simulations=500
    )

    print(f"\nRunning {config.n_simulations} simulations per scenario...")
    print()

    # Results storage
    all_results = {
        'restricted': {},  # Alpaca restricted (long only)
        'full': {}         # Full pairs trading
    }

    for pair in pairs_config:
        asset1 = pair['asset1']
        asset2 = pair['asset2']
        pair_name = f"{asset1}-{asset2}"

        if asset1 not in price_data or asset2 not in price_data:
            continue

        print(f"\n{'─' * 80}")
        print(f"PAIR: {pair_name}")
        print(f"  P-Value: {pair['p_value']:.4f}  |  Half-Life: {pair['half_life']:.1f} days")
        print(f"{'─' * 80}")

        # Align data
        df1 = price_data[asset1]
        df2 = price_data[asset2]
        common_idx = df1.index.intersection(df2.index)

        if len(common_idx) < 100:
            print(f"  Insufficient data ({len(common_idx)} bars)")
            continue

        prices1 = df1.loc[common_idx, 'close'].values
        prices2 = df2.loc[common_idx, 'close'].values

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
        z_scores = np.zeros(len(spreads))
        window = 50
        for i in range(window, len(spreads)):
            mean = np.mean(spreads[i-window:i])
            std = np.std(spreads[i-window:i])
            if std > 0:
                z_scores[i] = (spreads[i] - mean) / std

        # Count potential signals
        long_signals = np.sum(z_scores < -config.entry_threshold)
        short_signals = np.sum(z_scores > config.entry_threshold)
        print(f"  Potential LONG_SPREAD signals: {long_signals}")
        print(f"  Potential SHORT_SPREAD signals: {short_signals} (blocked on Alpaca)")

        # Run simulations for both scenarios
        restricted_results = []
        full_results = []

        for sim_id in range(config.n_simulations):
            # Restricted (Alpaca)
            res_restricted = simulate_pair(
                prices1, prices2, z_scores, hedge_ratios,
                config, allow_short_spread=False, random_seed=sim_id
            )
            restricted_results.append(res_restricted)

            # Full pairs trading
            res_full = simulate_pair(
                prices1, prices2, z_scores, hedge_ratios,
                config, allow_short_spread=True, random_seed=sim_id
            )
            full_results.append(res_full)

        # Summarize
        def summarize(results):
            returns = [r['return'] for r in results]
            capitals = [r['final_capital'] for r in results]
            trades = [r['n_trades'] for r in results]
            drawdowns = [r['max_drawdown'] for r in results]
            sharpes = [r['sharpe'] for r in results]

            return {
                'mean_return': np.mean(returns),
                'median_return': np.median(returns),
                'std_return': np.std(returns),
                'p5_return': np.percentile(returns, 5),
                'p95_return': np.percentile(returns, 95),
                'prob_profit': sum(1 for r in returns if r > 0) / len(returns),
                'mean_capital': np.mean(capitals),
                'mean_trades': np.mean(trades),
                'mean_drawdown': np.mean(drawdowns),
                'mean_sharpe': np.mean(sharpes)
            }

        restricted_summary = summarize(restricted_results)
        full_summary = summarize(full_results)

        all_results['restricted'][pair_name] = restricted_summary
        all_results['full'][pair_name] = full_summary

        # Print comparison
        print()
        print(f"  {'Metric':<25} {'RESTRICTED':>15} {'FULL':>15} {'DIFFERENCE':>15}")
        print(f"  {'-' * 70}")

        ret_diff = full_summary['mean_return'] - restricted_summary['mean_return']
        print(f"  {'Mean Return':<25} {restricted_summary['mean_return']*100:>14.2f}% {full_summary['mean_return']*100:>14.2f}% {ret_diff*100:>+14.2f}%")

        prob_diff = full_summary['prob_profit'] - restricted_summary['prob_profit']
        print(f"  {'P(Profit)':<25} {restricted_summary['prob_profit']*100:>14.1f}% {full_summary['prob_profit']*100:>14.1f}% {prob_diff*100:>+14.1f}%")

        trade_diff = full_summary['mean_trades'] - restricted_summary['mean_trades']
        print(f"  {'Mean Trades':<25} {restricted_summary['mean_trades']:>15.1f} {full_summary['mean_trades']:>15.1f} {trade_diff:>+15.1f}")

        dd_diff = full_summary['mean_drawdown'] - restricted_summary['mean_drawdown']
        print(f"  {'Mean Max Drawdown':<25} {restricted_summary['mean_drawdown']*100:>14.2f}% {full_summary['mean_drawdown']*100:>14.2f}% {dd_diff*100:>+14.2f}%")

        sharpe_diff = full_summary['mean_sharpe'] - restricted_summary['mean_sharpe']
        print(f"  {'Mean Sharpe Ratio':<25} {restricted_summary['mean_sharpe']:>15.2f} {full_summary['mean_sharpe']:>15.2f} {sharpe_diff:>+15.2f}")

    # Portfolio-level summary
    print()
    print("=" * 80)
    print("PORTFOLIO SUMMARY (EQUAL WEIGHTED)")
    print("=" * 80)

    restricted_returns = [r['mean_return'] for r in all_results['restricted'].values()]
    full_returns = [r['mean_return'] for r in all_results['full'].values()]

    print()
    print(f"  {'Metric':<35} {'RESTRICTED':>18} {'FULL PAIRS':>18}")
    print(f"  {'-' * 75}")
    print(f"  {'Portfolio Mean Return':<35} {np.mean(restricted_returns)*100:>17.2f}% {np.mean(full_returns)*100:>17.2f}%")
    print(f"  {'Best Pair Return':<35} {max(restricted_returns)*100:>17.2f}% {max(full_returns)*100:>17.2f}%")
    print(f"  {'Worst Pair Return':<35} {min(restricted_returns)*100:>17.2f}% {min(full_returns)*100:>17.2f}%")

    profitable_restricted = sum(1 for r in restricted_returns if r > 0)
    profitable_full = sum(1 for r in full_returns if r > 0)
    print(f"  {'Profitable Pairs':<35} {profitable_restricted}/{len(restricted_returns):>16} {profitable_full}/{len(full_returns):>16}")

    # Performance impact
    print()
    print("=" * 80)
    print("ALPACA SHORTING RESTRICTION IMPACT")
    print("=" * 80)

    avg_impact = np.mean(full_returns) - np.mean(restricted_returns)
    print(f"""
  The Alpaca crypto shorting restriction costs approximately {avg_impact*100:.2f}% in returns.

  This is because:
  1. You can only trade ~50% of the signals (LONG_SPREAD only)
  2. You miss profitable SHORT_SPREAD opportunities when spread is high
  3. Mean reversion signals are asymmetric (can't profit both directions)

  RECOMMENDATION:
""")

    if np.mean(restricted_returns) > 0.01:  # > 1% return
        print("  ✅ Strategy still shows positive edge with restrictions")
        print("  ✅ Consider live trading with reduced position sizes")
    elif np.mean(restricted_returns) > 0:
        print("  ⚠️  Strategy is marginally profitable")
        print("  ⚠️  Consider paper trading first to validate")
    else:
        print("  ❌ Strategy shows negative expected value on Alpaca")
        print("  ❌ Consider alternative exchanges that allow shorting:")
        print("     - Kraken (margin trading)")
        print("     - Binance (futures)")
        print("     - FTX alternatives with perps")

    print()
    print("=" * 80)
    print("VIABLE ALTERNATIVES")
    print("=" * 80)
    print("""
  To enable full pairs trading with crypto, consider:

  1. PRE-HOLDING INVENTORY
     - Buy and hold both assets of a pair
     - "Short" by selling your held inventory
     - Requires more capital tied up

  2. USE A DIFFERENT BROKER
     - Kraken: Supports margin trading for many cryptos
     - Interactive Brokers: Crypto with margin (limited)
     - Exchanges with perpetual futures

  3. SWITCH TO EQUITIES
     - Pairs trade correlated stocks instead
     - Alpaca allows short selling stocks
     - Better liquidity, tighter spreads

  4. SYNTHETIC SHORTS
     - Use inverse ETFs when available
     - Options strategies (puts)
     - Requires different infrastructure
""")

    return all_results


if __name__ == "__main__":
    results = run_comparison()
