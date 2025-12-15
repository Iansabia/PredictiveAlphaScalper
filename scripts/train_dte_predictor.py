#!/usr/bin/env python3
"""
DTE PREDICTOR TRAINER - Pre-train DTE selection model from Historical Data
==========================================================================

This script trains the DTE (Days To Expiration) prediction engine using
historical market data from Alpaca.

It:
1. Fetches recent price data and VIX proxy (VIXY) data
2. Simulates what trades with different DTEs would have performed
3. Labels each scenario with the best-performing DTE
4. Trains the LightGBM classifier for DTE prediction
5. Saves the model for Monday's live trading

The goal is to learn which DTE (0, 7, 14, 21) performs best under
various market conditions (VIX levels, time of day, volatility, etc.)

Usage:
    python scripts/train_dte_predictor.py

Author: PredictiveAlpha Team
"""

import os
import sys
import asyncio
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
from collections import deque

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from src.alpha_trader.ml_adaptive_engine import (
    DTEFeatures, DTEPrediction, DTEPredictionEngine
)

# Target symbols - same as live options scalper
SYMBOLS = ["TSLA", "NVDA", "AAPL", "AMD", "GOOG", "META", "AMZN", "MSFT", "SPY", "QQQ"]

# DTE classes to simulate
DTE_CLASSES = [0, 7, 14, 21]

# Training configuration
DAYS_OF_DATA = 30  # Use last 30 trading days for more diverse conditions
MIN_SAMPLES = 500  # Generate at least 500 training samples


def calculate_rsi(prices: List[float], period: int = 14) -> float:
    """Calculate RSI from price list"""
    if len(prices) < period + 1:
        return 50.0

    deltas = np.diff(prices[-period-1:])
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    avg_gain = np.mean(gains) if len(gains) > 0 else 0
    avg_loss = np.mean(losses) if len(losses) > 0 else 0

    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_volatility(prices: List[float]) -> float:
    """Calculate volatility as std of returns"""
    if len(prices) < 2:
        return 0.0
    returns = np.diff(prices) / np.array(prices[:-1])
    return float(np.std(returns)) if len(returns) > 0 else 0.0


def simulate_dte_performance(
    entry_price: float,
    future_prices: List[float],
    direction: str,  # 'call' or 'put'
    dte: int,
    hold_minutes: int = 300,  # 5 minutes default hold
) -> float:
    """
    Simulate trade performance for a given DTE.

    Different DTEs have different characteristics:
    - 0 DTE: High gamma, fast moves, high risk
    - 7 DTE: Balanced gamma/theta
    - 14 DTE: Lower gamma, more time value protection
    - 21 DTE: Lowest gamma, slowest response to underlying

    Returns simulated P&L percentage.
    """
    if len(future_prices) < 10:
        return 0.0

    # Gamma factor based on DTE (0 DTE has highest gamma)
    # This affects how much the option moves per underlying move
    gamma_factor = {
        0: 5.0,   # 0 DTE: Very high gamma
        7: 3.5,   # 7 DTE: High gamma
        14: 2.5,  # 14 DTE: Moderate gamma
        21: 2.0,  # 21 DTE: Lower gamma
    }.get(dte, 3.0)

    # Theta decay factor (0 DTE decays fastest)
    # Expressed as decay per hour
    theta_decay_per_hour = {
        0: 0.015,   # 0 DTE: 1.5% decay per hour
        7: 0.005,   # 7 DTE: 0.5% decay per hour
        14: 0.003,  # 14 DTE: 0.3% decay per hour
        21: 0.002,  # 21 DTE: 0.2% decay per hour
    }.get(dte, 0.005)

    # Take profit / stop loss (same for all DTEs for fair comparison)
    TP_PCT = 0.10  # 10% take profit
    SL_PCT = 0.15  # 15% stop loss

    # Track P&L over time
    cumulative_theta_decay = 0.0
    hold_hours = hold_minutes / 60.0

    for i, price in enumerate(future_prices[:hold_minutes]):
        # Calculate underlying move
        price_change = (price - entry_price) / entry_price

        # Option P&L based on direction and gamma
        if direction == 'call':
            raw_pnl = price_change * gamma_factor
        else:
            raw_pnl = -price_change * gamma_factor

        # Apply theta decay (proportional to time held)
        time_fraction = (i + 1) / hold_minutes
        cumulative_theta_decay = theta_decay_per_hour * hold_hours * time_fraction
        pnl_pct = raw_pnl - cumulative_theta_decay

        # Check exit conditions
        if pnl_pct >= TP_PCT:
            return pnl_pct  # Take profit hit
        if pnl_pct <= -SL_PCT:
            return pnl_pct  # Stop loss hit

    # Hold timeout - return final P&L
    final_price = future_prices[min(hold_minutes - 1, len(future_prices) - 1)]
    price_change = (final_price - entry_price) / entry_price

    if direction == 'call':
        final_pnl = price_change * gamma_factor
    else:
        final_pnl = -price_change * gamma_factor

    # Apply full theta decay for hold period
    final_pnl -= theta_decay_per_hour * hold_hours

    return final_pnl


def generate_dte_features(
    vix_level: float,
    timestamp: datetime,
    volatility: float,
    momentum: float,
    symbol: str = "SIM",
) -> DTEFeatures:
    """Generate DTEFeatures for training (matching ml_adaptive_engine.py field names)"""

    hour = timestamp.hour
    minute = timestamp.minute
    day_of_week = timestamp.weekday()

    # Minutes until market close (4 PM ET)
    market_close_hour = 16
    minutes_to_close = (market_close_hour - hour) * 60 - minute
    minutes_to_close = max(0, minutes_to_close)

    # Friday afternoon check
    is_friday_afternoon = (day_of_week == 4 and hour >= 14)

    # VIX percentile (simulated based on level)
    # VIX 12-15 = low (20th percentile), 15-20 = normal (50th), 20-25 = elevated (75th), >25 = high (90th+)
    if vix_level < 15:
        vix_percentile = 20 + (vix_level - 12) * 10
    elif vix_level < 20:
        vix_percentile = 50 + (vix_level - 15) * 5
    elif vix_level < 25:
        vix_percentile = 75 + (vix_level - 20) * 3
    else:
        vix_percentile = min(95, 90 + (vix_level - 25))

    return DTEFeatures(
        timestamp=timestamp,
        symbol=symbol,
        vix_level=vix_level,
        vix_percentile_30d=vix_percentile,
        vix_change_1h=np.random.uniform(-0.05, 0.05),  # Simulated
        hour_of_day=hour,
        minutes_to_close=minutes_to_close,
        day_of_week=day_of_week,
        is_friday_afternoon=is_friday_afternoon,
        realized_vol_5d=volatility,
        realized_vol_20d=volatility,
        vol_ratio=1.0,
        iv_percentile=vix_percentile,  # Use VIX percentile as proxy
        atm_iv=0.20,
        dte_0_win_rate_7d=0.45 + np.random.uniform(-0.1, 0.1),  # Simulated
        dte_7_win_rate_7d=0.50 + np.random.uniform(-0.1, 0.1),
        dte_14_win_rate_7d=0.48 + np.random.uniform(-0.1, 0.1),
        dte_21_win_rate_7d=0.47 + np.random.uniform(-0.1, 0.1),
        dte_0_avg_pnl_7d=0.0,
        dte_7_avg_pnl_7d=0.0,
        dte_14_avg_pnl_7d=0.0,
        dte_21_avg_pnl_7d=0.0,
        market_regime="normal" if vix_level < 20 else "volatile",
        regime_confidence=0.5,
        underlying_momentum_1h=momentum,
        underlying_trend_strength=0.0
    )


async def fetch_historical_data(days: int = 30) -> Tuple[Dict, List]:
    """
    Fetch historical data for symbols and VIX proxy (VIXY).

    Returns: (symbol_data, vix_data)
    """
    logger.info(f"Fetching {days} days of historical data...")

    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')

    client = StockHistoricalDataClient(api_key, secret_key)

    end = datetime.now()
    start = end - timedelta(days=days)

    symbol_data = {}
    vix_data = []

    # Fetch VIX proxy (VIXY) first
    try:
        request = StockBarsRequest(
            symbol_or_symbols="VIXY",
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
        )
        bars = client.get_stock_bars(request)
        if "VIXY" in bars.data:
            vix_data = [(float(bar.close), bar.timestamp) for bar in bars.data["VIXY"]]
            logger.info(f"  VIXY: {len(vix_data)} bars")
    except Exception as e:
        logger.error(f"  VIXY: Error - {e}")
        # Use synthetic VIX data if VIXY not available
        vix_data = [(15.0, start + timedelta(minutes=i)) for i in range(days * 390)]

    # Fetch underlying symbols
    for symbol in SYMBOLS:
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=start,
                end=end,
            )
            bars = client.get_stock_bars(request)

            if symbol in bars.data:
                symbol_bars = bars.data[symbol]
                prices = [float(bar.close) for bar in symbol_bars]
                timestamps = [bar.timestamp for bar in symbol_bars]
                symbol_data[symbol] = (prices, timestamps)
                logger.info(f"  {symbol}: {len(prices)} bars")
            else:
                logger.warning(f"  {symbol}: No data")

        except Exception as e:
            logger.error(f"  {symbol}: Error - {e}")

    return symbol_data, vix_data


def generate_training_samples(
    symbol_data: Dict,
    vix_data: List,
    min_samples: int = 500,
) -> List[Tuple[DTEFeatures, int, float]]:
    """
    Generate training samples with best DTE labels.

    For each entry point:
    1. Simulate trades with each DTE (0, 7, 14, 21)
    2. Label with the best-performing DTE

    Returns: List of (features, best_dte, best_pnl)
    """
    logger.info("Generating training samples...")

    samples = []
    vix_lookup = {ts: vix for vix, ts in vix_data}

    for symbol, (prices, timestamps) in symbol_data.items():
        if len(prices) < 500:
            logger.warning(f"{symbol}: Not enough data ({len(prices)} bars)")
            continue

        # Sample entry points
        num_samples_per_symbol = min_samples // len(symbol_data) + 50
        indices = np.random.choice(
            range(100, len(prices) - 400),
            size=min(num_samples_per_symbol, len(prices) - 500),
            replace=False
        )

        for i in indices:
            entry_price = prices[i]
            future_prices = prices[i:i+350]  # 350 minutes of future data
            timestamp = timestamps[i]

            # Get VIX level at this time (approximate)
            vix_level = vix_lookup.get(timestamp, 15.0)
            if vix_level == 0:
                vix_level = 15.0  # Default

            # Calculate features at entry
            price_history = prices[max(0, i-50):i+1]
            volatility = calculate_volatility(price_history)
            momentum = (prices[i] - prices[max(0, i-20)]) / prices[max(0, i-20)] if i >= 20 else 0

            # Determine direction based on momentum
            direction = 'call' if momentum > 0 else 'put'

            # Simulate each DTE
            dte_results = {}
            for dte in DTE_CLASSES:
                pnl = simulate_dte_performance(
                    entry_price=entry_price,
                    future_prices=future_prices,
                    direction=direction,
                    dte=dte,
                    hold_minutes=300  # 5 minute hold
                )
                dte_results[dte] = pnl

            # Find best DTE
            best_dte = max(dte_results, key=dte_results.get)
            best_pnl = dte_results[best_dte]

            # Generate features
            features = generate_dte_features(
                vix_level=vix_level,
                timestamp=timestamp,
                volatility=volatility,
                momentum=momentum,
                symbol=symbol
            )

            # Apply safety rules to modify labels
            # If VIX > 25, 0 DTE should never be best (relabel to 7)
            if vix_level > 25 and best_dte == 0:
                # Relabel - find next best non-0 DTE
                non_zero_results = {k: v for k, v in dte_results.items() if k > 0}
                if non_zero_results:
                    best_dte = max(non_zero_results, key=non_zero_results.get)
                    best_pnl = non_zero_results[best_dte]

            # If Friday afternoon, 0 DTE should never be best
            if features.is_friday_afternoon and best_dte == 0:
                non_zero_results = {k: v for k, v in dte_results.items() if k > 0}
                if non_zero_results:
                    best_dte = max(non_zero_results, key=non_zero_results.get)
                    best_pnl = non_zero_results[best_dte]

            samples.append((features, best_dte, best_pnl))

    logger.info(f"Generated {len(samples)} training samples")

    # Log distribution of best DTEs
    dte_counts = {dte: 0 for dte in DTE_CLASSES}
    for _, best_dte, _ in samples:
        dte_counts[best_dte] += 1

    logger.info("DTE distribution in training data:")
    for dte, count in dte_counts.items():
        pct = count / len(samples) * 100 if samples else 0
        logger.info(f"  {dte} DTE: {count} ({pct:.1f}%)")

    return samples


async def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("DTE PREDICTOR TRAINER")
    logger.info("=" * 60)

    # 1. Fetch historical data
    symbol_data, vix_data = await fetch_historical_data(days=DAYS_OF_DATA)

    if not symbol_data:
        logger.error("No historical data fetched. Check API credentials.")
        return

    # 2. Initialize DTE engine
    logger.info("\nInitializing DTE Prediction Engine...")
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dte_engine = DTEPredictionEngine(
        model_path=os.path.join(base_path, "ml_models", "dte_predictor"),
        min_samples_to_train=50,
        retrain_interval=100,
        confidence_threshold=0.6
    )

    # 3. Generate training samples
    samples = generate_training_samples(
        symbol_data=symbol_data,
        vix_data=vix_data,
        min_samples=MIN_SAMPLES
    )

    if len(samples) < 50:
        logger.error(f"Not enough samples ({len(samples)}). Need at least 50.")
        return

    # 4. Feed samples to DTE engine
    logger.info("\nTraining DTE model...")
    for features, best_dte, pnl in samples:
        # Record as if we used the best DTE (positive P&L label)
        dte_engine.record_outcome(
            dte_used=best_dte,
            features=features,
            pnl_pct=pnl
        )

    # 5. Force training
    logger.info("\nForcing model training...")
    if len(dte_engine.feature_history) >= dte_engine.min_samples:
        try:
            dte_engine._train_model()
            logger.info(f"DTE model trained on {len(dte_engine.feature_history)} samples")
        except Exception as e:
            logger.error(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        logger.warning(f"Not enough samples ({len(dte_engine.feature_history)})")

    # 6. Save model
    logger.info("\nSaving DTE model...")
    dte_engine.save()

    # 7. Test predictions
    logger.info("\n" + "=" * 60)
    logger.info("TEST PREDICTIONS")
    logger.info("=" * 60)

    # Test various scenarios using generate_dte_features helper
    now = datetime.now()
    # Create a Friday timestamp for testing
    days_until_friday = (4 - now.weekday()) % 7
    friday_timestamp = now + timedelta(days=days_until_friday)
    friday_timestamp = friday_timestamp.replace(hour=15, minute=0)

    test_scenarios = [
        ("Low VIX, midday", generate_dte_features(vix_level=14, timestamp=now.replace(hour=11, minute=0), volatility=0.02, momentum=0.001)),
        ("High VIX, midday", generate_dte_features(vix_level=28, timestamp=now.replace(hour=11, minute=0), volatility=0.05, momentum=0.001)),
        ("Low VIX, Friday PM", generate_dte_features(vix_level=14, timestamp=friday_timestamp, volatility=0.02, momentum=0.001)),
        ("Moderate VIX, morning", generate_dte_features(vix_level=18, timestamp=now.replace(hour=9, minute=30), volatility=0.03, momentum=0.002)),
        ("High VIX, near close", generate_dte_features(vix_level=25, timestamp=now.replace(hour=15, minute=30), volatility=0.04, momentum=-0.001)),
    ]

    for name, features in test_scenarios:
        prediction = dte_engine.predict(features)
        logger.info(
            f"  {name}: "
            f"Recommended={prediction.recommended_dte} DTE | "
            f"Confidence={prediction.confidence:.1%} | "
            f"0DTE_allowed={prediction.is_0dte_allowed} | "
            f"Fallback={prediction.fallback_reason or 'None'}"
        )

    # 8. Summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"DTE model trained: {dte_engine.is_trained}")
    logger.info(f"Training samples: {len(dte_engine.feature_history)}")
    logger.info(f"Model saved to: ml_models/dte_predictor/")
    logger.info("\nReady for Monday's trading!")


if __name__ == "__main__":
    asyncio.run(main())
