#!/usr/bin/env python3
"""
Run Monte Carlo simulation for pairs trading strategy
Uses historical data from Alpaca
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime
import json

from scripts.monte_carlo_pairs_simulation import (
    SimulationConfig,
    PairsTradingSimulator,
    DynamicHedgeKalmanFilter,
    format_results,
    run_portfolio_simulation
)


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
        print("Alpaca SDK not available, using embedded data")
        return None


def generate_synthetic_data(n_bars: int = 1440) -> dict:
    """Generate synthetic price data for simulation testing"""
    np.random.seed(42)

    # Base prices
    base_prices = {
        'DOGE/USD': 0.40,
        'SHIB/USD': 0.000025,
        'BCH/USD': 500.0,
        'LTC/USD': 120.0,
        'AVAX/USD': 45.0,
        'DOT/USD': 8.0
    }

    price_data = {}

    for symbol, base in base_prices.items():
        # Generate correlated random walk
        returns = np.random.normal(0.0001, 0.02, n_bars)
        prices = base * np.exp(np.cumsum(returns))

        timestamps = pd.date_range(
            end=datetime.now(),
            periods=n_bars,
            freq='h'
        )

        df = pd.DataFrame({
            'close': prices,
            'volume': np.random.exponential(1000, n_bars)
        }, index=timestamps)

        price_data[symbol] = df

    # Add correlation between pairs
    # DOGE-SHIB pair (highly correlated)
    correlation_factor = 0.8
    doge_returns = np.diff(np.log(price_data['DOGE/USD']['close']))
    noise = np.random.normal(0, 0.01, len(doge_returns))
    shib_returns = correlation_factor * doge_returns + (1 - correlation_factor) * noise
    shib_prices = price_data['SHIB/USD']['close'].values[0] * np.exp(np.cumsum(np.insert(shib_returns, 0, 0)))
    price_data['SHIB/USD']['close'] = shib_prices

    # BCH-LTC pair (highly correlated)
    bch_returns = np.diff(np.log(price_data['BCH/USD']['close']))
    noise = np.random.normal(0, 0.01, len(bch_returns))
    ltc_returns = correlation_factor * bch_returns + (1 - correlation_factor) * noise
    ltc_prices = price_data['LTC/USD']['close'].values[0] * np.exp(np.cumsum(np.insert(ltc_returns, 0, 0)))
    price_data['LTC/USD']['close'] = ltc_prices

    # AVAX-DOT pair (moderately correlated)
    avax_returns = np.diff(np.log(price_data['AVAX/USD']['close']))
    noise = np.random.normal(0, 0.015, len(avax_returns))
    dot_returns = 0.6 * avax_returns + 0.4 * noise
    dot_prices = price_data['DOT/USD']['close'].values[0] * np.exp(np.cumsum(np.insert(dot_returns, 0, 0)))
    price_data['DOT/USD']['close'] = dot_prices

    return price_data


def run_full_simulation():
    """Run the complete Monte Carlo simulation"""

    print("=" * 70)
    print("MONTE CARLO SIMULATION FOR PAIRS TRADING")
    print("With Alpaca Crypto Shorting Restrictions")
    print("=" * 70)
    print()

    # Try to fetch real data, fall back to synthetic
    print("Loading price data...")
    price_data = fetch_crypto_data()

    if price_data is None or len(price_data) < 6:
        print("Using synthetic data for simulation...")
        price_data = generate_synthetic_data(1440)  # 60 days of hourly data

    print(f"\nLoaded data for {len(price_data)} symbols")
    for symbol, df in price_data.items():
        print(f"  {symbol}: {len(df)} bars, latest close: ${df['close'].iloc[-1]:.6f}")

    # Load pairs configuration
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

    print(f"\nSimulating {len(pairs_config)} cointegrated pairs:")
    for pair in pairs_config:
        print(f"  - {pair['asset1']} / {pair['asset2']} (p-value: {pair['p_value']:.4f}, half-life: {pair['half_life']:.1f} days)")

    # Configuration
    config = SimulationConfig(
        initial_capital=29830.26,
        position_size_pct=0.10,
        transaction_cost_pct=0.001,
        slippage_pct=0.0005,
        n_simulations=1000,
        entry_threshold=2.0,
        exit_threshold=0.5,
        stop_loss_z=4.0,
        max_holding_hours=168
    )

    print(f"\n{'─' * 70}")
    print("SIMULATION PARAMETERS")
    print(f"{'─' * 70}")
    print(f"  Initial Capital:      ${config.initial_capital:,.2f}")
    print(f"  Position Size:        {config.position_size_pct*100:.0f}% per trade")
    print(f"  Transaction Costs:    {config.transaction_cost_pct*100:.2f}%")
    print(f"  Slippage:             {config.slippage_pct*100:.3f}%")
    print(f"  Entry Z-Score:        ±{config.entry_threshold}")
    print(f"  Exit Z-Score:         ±{config.exit_threshold}")
    print(f"  Stop Loss Z-Score:    ±{config.stop_loss_z}")
    print(f"  Max Holding Period:   {config.max_holding_hours} hours")
    print(f"  Number of Simulations: {config.n_simulations}")

    print(f"\n{'─' * 70}")
    print("KEY CONSTRAINT: NO CRYPTO SHORTING ALLOWED")
    print(f"{'─' * 70}")
    print("  Due to Alpaca restrictions, we can only execute LONG_SPREAD signals")
    print("  This means we buy Asset1 when spread is low (expecting mean reversion)")
    print("  SHORT_SPREAD signals (selling Asset1) are blocked")
    print()

    # Run individual pair simulations
    print("Running Monte Carlo simulations...")
    print()

    simulator = PairsTradingSimulator(config)
    pair_results = {}

    for pair in pairs_config:
        pair_name = f"{pair['asset1']}-{pair['asset2']}"
        print(f"  Simulating {pair_name}...", end=" ", flush=True)

        result = simulator.run_monte_carlo(price_data, pair)
        if result:
            pair_results[pair_name] = result
            summary = result['summary']
            print(f"Mean return: {summary['mean_return']*100:+.2f}%, "
                  f"P(profit): {summary['prob_profit']*100:.0f}%")
        else:
            print("Insufficient data")

    # Print detailed results
    print()
    print(format_results(pair_results))

    # Run portfolio simulation
    print()
    print("=" * 70)
    print("PORTFOLIO-LEVEL SIMULATION")
    print("(Equal allocation across all pairs)")
    print("=" * 70)

    portfolio_summary = run_portfolio_simulation(
        price_data, pairs_config, config
    )

    print(f"\n📊 PORTFOLIO CAPITAL METRICS")
    print(f"  Mean Final Capital:     ${portfolio_summary['mean_final_capital']:,.2f}")
    print(f"  Median Final Capital:   ${portfolio_summary['median_final_capital']:,.2f}")
    print(f"  Std Dev:                ${portfolio_summary['std_final_capital']:,.2f}")
    print(f"  5th Percentile:         ${portfolio_summary['percentile_5']:,.2f}")
    print(f"  25th Percentile:        ${portfolio_summary['percentile_25']:,.2f}")
    print(f"  75th Percentile:        ${portfolio_summary['percentile_75']:,.2f}")
    print(f"  95th Percentile:        ${portfolio_summary['percentile_95']:,.2f}")

    print(f"\n📈 PORTFOLIO RETURN METRICS")
    print(f"  Mean Return:            {portfolio_summary['mean_return']*100:+.2f}%")
    print(f"  Median Return:          {portfolio_summary['median_return']*100:+.2f}%")
    print(f"  Probability of Profit:  {portfolio_summary['prob_profit']*100:.1f}%")
    print(f"  Value at Risk (95%):    {portfolio_summary['var_95']*100:+.2f}%")
    print(f"  Conditional VaR (95%):  {portfolio_summary['cvar_95']*100:+.2f}%")

    print(f"\n📊 TRADING ACTIVITY")
    print(f"  Mean # of Trades:       {portfolio_summary['mean_trades']:.1f}")

    # Risk assessment
    print()
    print("=" * 70)
    print("RISK ASSESSMENT")
    print("=" * 70)

    mean_ret = portfolio_summary['mean_return']
    prob_profit = portfolio_summary['prob_profit']
    var_95 = portfolio_summary['var_95']

    if prob_profit > 0.6 and mean_ret > 0.02:
        risk_rating = "LOW-MEDIUM"
        recommendation = "Strategy shows positive expected value with reasonable win rate"
    elif prob_profit > 0.5 and mean_ret > 0:
        risk_rating = "MEDIUM"
        recommendation = "Strategy is marginally profitable, consider increasing position sizing or widening entry thresholds"
    elif prob_profit > 0.4:
        risk_rating = "MEDIUM-HIGH"
        recommendation = "Strategy has mixed results, may need parameter tuning"
    else:
        risk_rating = "HIGH"
        recommendation = "Strategy shows negative edge, not recommended for live trading"

    print(f"\n  Risk Rating:    {risk_rating}")
    print(f"  Recommendation: {recommendation}")

    print()
    print("=" * 70)
    print("IMPORTANT CAVEATS")
    print("=" * 70)
    print("""
  1. This simulation uses ONLY LONG_SPREAD signals due to Alpaca's
     crypto shorting restriction. Real pairs trading typically uses
     both long and short spread signals.

  2. Results assume perfect execution at simulated prices.
     Real trading may have worse fills, especially in crypto markets.

  3. Past cointegration doesn't guarantee future cointegration.
     The pairs may diverge unexpectedly.

  4. The simulation doesn't account for:
     - Market impact of your trades
     - Overnight funding/holding costs
     - Exchange-specific risks
     - Black swan events

  5. Consider paper trading for 2-4 weeks before going live.
""")

    return {
        'pair_results': pair_results,
        'portfolio_summary': portfolio_summary
    }


if __name__ == "__main__":
    results = run_full_simulation()
