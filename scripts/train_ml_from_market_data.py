#!/usr/bin/env python3
"""
ML MODEL TRAINER - Pre-train from Historical Market Data
=========================================================

This script trains the ML adaptive engine using historical market data
from Alpaca, without needing actual live trades.

It:
1. Fetches recent price data for target symbols
2. Simulates what trades WOULD have been like based on price movements
3. Trains the ML models on these synthetic trade outcomes
4. Saves models so they're ready for Monday's live trading

Usage:
    python scripts/train_ml_from_market_data.py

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
    PerAssetMLManager,
    MarketFeatures,
    TradeRecord,
)

# Target symbols - same as live options scalper
SYMBOLS = ["TSLA", "NVDA", "AAPL", "AMD", "GOOG", "META", "AMZN", "MSFT"]

# Training configuration
DAYS_OF_DATA = 5  # Use last 5 trading days
MIN_SAMPLES_PER_SYMBOL = 100  # Generate at least 100 synthetic trades per symbol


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


def simulate_trade_outcome(
    entry_price: float,
    future_prices: List[float],
    direction: str,  # 'call' or 'put'
    hold_seconds: int = 300,  # 5 minutes
) -> Tuple[float, str]:
    """
    Simulate what a trade outcome would have been.

    Returns: (pnl_pct, exit_reason)
    """
    if len(future_prices) < 2:
        return 0.0, "NO_DATA"

    # Options have ~5x leverage on the underlying
    LEVERAGE = 5.0

    # Take profit / stop loss thresholds
    TP_PCT = 0.05  # 5% take profit
    SL_PCT = 0.08  # 8% stop loss

    # Track the trade
    best_price = entry_price
    worst_price = entry_price

    for i, price in enumerate(future_prices):
        # Calculate underlying move
        price_change = (price - entry_price) / entry_price

        # Options P&L based on direction
        if direction == 'call':
            pnl_pct = price_change * LEVERAGE
        else:
            pnl_pct = -price_change * LEVERAGE

        # Track best/worst
        if pnl_pct > (best_price - entry_price) / entry_price * LEVERAGE:
            best_price = price
        if pnl_pct < (worst_price - entry_price) / entry_price * LEVERAGE:
            worst_price = price

        # Check exit conditions
        if pnl_pct >= TP_PCT:
            return pnl_pct, "TAKE_PROFIT"
        if pnl_pct <= -SL_PCT:
            return pnl_pct, "STOP_LOSS"

    # Timeout - return final P&L
    final_price = future_prices[-1]
    price_change = (final_price - entry_price) / entry_price
    if direction == 'call':
        final_pnl = price_change * LEVERAGE
    else:
        final_pnl = -price_change * LEVERAGE

    return final_pnl, "TIMEOUT"


def generate_features(
    symbol: str,
    prices: List[float],
    volumes: List[float],
    timestamp: datetime,
    index: int,
) -> MarketFeatures:
    """Generate MarketFeatures from historical data"""

    # Get price history up to this point
    lookback = min(index, 100)
    price_history = prices[max(0, index-lookback):index+1]
    vol_history = volumes[max(0, index-lookback):index+1] if volumes else []

    current_price = prices[index]

    # Price changes
    price_change_1m = (current_price - prices[max(0, index-1)]) / prices[max(0, index-1)] if index > 0 else 0
    price_change_5m = (current_price - prices[max(0, index-5)]) / prices[max(0, index-5)] if index > 5 else 0
    price_change_15m = (current_price - prices[max(0, index-15)]) / prices[max(0, index-15)] if index > 15 else 0
    price_change_1h = (current_price - prices[max(0, index-60)]) / prices[max(0, index-60)] if index > 60 else 0

    # Volatility
    vol_1m = calculate_volatility(prices[max(0, index-10):index+1])
    vol_5m = calculate_volatility(prices[max(0, index-50):index+1])
    vol_15m = calculate_volatility(prices[max(0, index-150):index+1])

    # RSI
    rsi = calculate_rsi(price_history)

    # Momentum
    momentum_10 = price_change_5m
    momentum_20 = price_change_15m

    # Volume ratio
    if vol_history and len(vol_history) > 20:
        recent_vol = np.mean(vol_history[-5:])
        avg_vol = np.mean(vol_history[-20:])
        volume_ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0
    else:
        volume_ratio = 1.0

    # Time features
    hour = timestamp.hour
    minute = timestamp.minute
    day_of_week = timestamp.weekday()
    minutes_since_open = (hour - 9) * 60 + (minute - 30) if hour >= 9 else 0

    return MarketFeatures(
        timestamp=timestamp,
        symbol=symbol,
        price=current_price,
        price_change_1m=price_change_1m,
        price_change_5m=price_change_5m,
        price_change_15m=price_change_15m,
        price_change_1h=price_change_1h,
        volatility_1m=vol_1m,
        volatility_5m=vol_5m,
        volatility_15m=vol_15m,
        atr_14=vol_5m * current_price,  # Approximate ATR
        rsi_14=rsi,
        momentum_10=momentum_10,
        momentum_20=momentum_20,
        volume_ratio=volume_ratio,
        volume_trend=0.0,
        ofi=momentum_10 * 100,  # Use momentum as OFI proxy
        ofi_zscore=momentum_10 * 10,
        bid_ask_imbalance=0.0,
        spread_pct=0.001,  # Assume 0.1% spread
        sma_distance=(current_price - np.mean(price_history[-20:])) / np.mean(price_history[-20:]) if len(price_history) >= 20 else 0,
        ema_distance=0.0,
        bb_position=0.5,
        recent_win_rate=0.5,
        recent_avg_pnl=0.0,
        recent_sharpe=0.0,
        streak=0,
        time_since_last_trade=300.0,
        hour_of_day=hour,
        day_of_week=day_of_week,
        is_market_open=9 <= hour < 16,
        minutes_since_open=minutes_since_open,
    )


async def fetch_historical_data(symbols: List[str], days: int = 5) -> Dict[str, Tuple[List, List, List]]:
    """
    Fetch historical minute bars from Alpaca.

    Returns: {symbol: (prices, volumes, timestamps)}
    """
    logger.info(f"Fetching {days} days of historical data for {len(symbols)} symbols...")

    api_key = os.getenv('ALPACA_API_KEY')
    secret_key = os.getenv('ALPACA_SECRET_KEY')

    client = StockHistoricalDataClient(api_key, secret_key)

    end = datetime.now()
    start = end - timedelta(days=days)

    result = {}

    for symbol in symbols:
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
                volumes = [float(bar.volume) for bar in symbol_bars]
                timestamps = [bar.timestamp for bar in symbol_bars]

                result[symbol] = (prices, volumes, timestamps)
                logger.info(f"  {symbol}: {len(prices)} bars")
            else:
                logger.warning(f"  {symbol}: No data")

        except Exception as e:
            logger.error(f"  {symbol}: Error - {e}")

    return result


def generate_synthetic_trades(
    symbol: str,
    prices: List[float],
    volumes: List[float],
    timestamps: List,
    min_samples: int = 100,
) -> List[TradeRecord]:
    """
    Generate synthetic trades from historical price data.

    Simulates entries at momentum signals and tracks outcomes.
    """
    trades = []

    if len(prices) < 100:
        logger.warning(f"{symbol}: Not enough data ({len(prices)} bars)")
        return trades

    # Find entry points based on momentum
    momentum_threshold = 0.001  # 0.1% move triggers potential entry

    i = 50  # Start after warmup
    while i < len(prices) - 60:  # Need 60 bars for outcome simulation
        # Calculate momentum
        momentum = (prices[i] - prices[i-10]) / prices[i-10]

        # Strong momentum = potential entry
        if abs(momentum) > momentum_threshold:
            # Determine direction
            direction = 'call' if momentum > 0 else 'put'

            # Get future prices for outcome simulation (next 60 minutes)
            future_prices = prices[i:i+60]

            # Generate features at entry
            features = generate_features(
                symbol=symbol,
                prices=prices,
                volumes=volumes,
                timestamp=timestamps[i] if timestamps else datetime.now(),
                index=i,
            )

            # Simulate trade outcome
            pnl_pct, exit_reason = simulate_trade_outcome(
                entry_price=prices[i],
                future_prices=future_prices,
                direction=direction,
            )

            # Create trade record
            trade = TradeRecord(
                trade_id=f"{symbol}_{i}_{direction}",
                symbol=symbol,
                entry_time=timestamps[i] if timestamps else datetime.now(),
                exit_time=timestamps[min(i+59, len(timestamps)-1)] if timestamps else datetime.now(),
                entry_price=prices[i],
                exit_price=future_prices[-1] if future_prices else prices[i],
                pnl=pnl_pct * 100,  # Assume $100 position
                pnl_pct=pnl_pct,
                exit_reason=exit_reason,
                hold_time_seconds=300,
                features_at_entry=features,
            )

            trades.append(trade)

            # Skip ahead to avoid overlapping trades
            i += 30  # 30 minute gap between trades
        else:
            i += 1

    # If not enough trades, generate more with relaxed threshold
    if len(trades) < min_samples:
        logger.info(f"{symbol}: Only {len(trades)} trades, generating more...")

        # Random sampling with outcome simulation
        remaining = min_samples - len(trades)
        indices = np.random.choice(
            range(50, len(prices) - 60),
            size=min(remaining, len(prices) - 110),
            replace=False
        )

        for i in indices:
            direction = 'call' if np.random.random() > 0.5 else 'put'
            future_prices = prices[i:i+60]

            features = generate_features(
                symbol=symbol,
                prices=prices,
                volumes=volumes,
                timestamp=timestamps[i] if timestamps else datetime.now(),
                index=i,
            )

            pnl_pct, exit_reason = simulate_trade_outcome(
                entry_price=prices[i],
                future_prices=future_prices,
                direction=direction,
            )

            trade = TradeRecord(
                trade_id=f"{symbol}_{i}_random_{direction}",
                symbol=symbol,
                entry_time=timestamps[i] if timestamps else datetime.now(),
                exit_time=timestamps[min(i+59, len(timestamps)-1)] if timestamps else datetime.now(),
                entry_price=prices[i],
                exit_price=future_prices[-1] if future_prices else prices[i],
                pnl=pnl_pct * 100,
                pnl_pct=pnl_pct,
                exit_reason=exit_reason,
                hold_time_seconds=300,
                features_at_entry=features,
            )

            trades.append(trade)

    return trades


async def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("ML MODEL TRAINER - Options Scalper")
    logger.info("=" * 60)

    # 1. Fetch historical data
    historical_data = await fetch_historical_data(SYMBOLS, days=DAYS_OF_DATA)

    if not historical_data:
        logger.error("No historical data fetched. Check API credentials.")
        return

    # 2. Initialize ML engine
    logger.info("\nInitializing ML engines...")
    ml_manager = PerAssetMLManager(
        symbols=SYMBOLS,
        strategy_name="options_scalper",
        min_samples_to_train=30,
        retrain_interval=50,
    )

    # 3. Generate synthetic trades for each symbol
    total_trades = 0
    all_trades = []

    logger.info("\nGenerating synthetic trades...")
    for symbol, (prices, volumes, timestamps) in historical_data.items():
        trades = generate_synthetic_trades(
            symbol=symbol,
            prices=prices,
            volumes=volumes,
            timestamps=timestamps,
            min_samples=MIN_SAMPLES_PER_SYMBOL,
        )

        if trades:
            # Calculate statistics
            win_rate = sum(1 for t in trades if t.pnl_pct > 0) / len(trades) if trades else 0
            avg_pnl = np.mean([t.pnl_pct for t in trades]) if trades else 0

            logger.info(f"  {symbol}: {len(trades)} trades | Win rate: {win_rate:.1%} | Avg P&L: {avg_pnl:.2%}")

            all_trades.extend(trades)
            total_trades += len(trades)

    logger.info(f"\nTotal synthetic trades: {total_trades}")

    # 4. Feed trades to ML engine
    logger.info("\nTraining ML models...")
    for trade in all_trades:
        ml_manager.record_trade(trade)

    # 5. Force training - use the actual training method
    logger.info("\nForcing model training...")
    for symbol, engine in ml_manager.engines.items():
        if len(engine.feature_history) >= engine.min_samples:
            try:
                engine._retrain_models()  # This is the actual training method
                logger.info(f"  {symbol}: Trained on {len(engine.feature_history)} samples")
            except Exception as e:
                logger.error(f"  {symbol}: Training failed - {e}")
        else:
            logger.warning(f"  {symbol}: Not enough samples ({len(engine.feature_history)})")

    # Train global engine
    if len(ml_manager.global_engine.feature_history) >= ml_manager.global_engine.min_samples:
        try:
            ml_manager.global_engine._retrain_models()
            logger.info(f"  GLOBAL: Trained on {len(ml_manager.global_engine.feature_history)} samples")
        except Exception as e:
            logger.error(f"  GLOBAL: Training failed - {e}")

    # 6. Save models
    logger.info("\nSaving models...")
    ml_manager.save_all()

    # 7. Summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    trained_count = sum(1 for e in ml_manager.engines.values() if e.is_trained)
    logger.info(f"Models trained: {trained_count}/{len(SYMBOLS)} symbols")
    logger.info(f"Global model trained: {ml_manager.global_engine.is_trained}")
    logger.info(f"Total training samples: {total_trades}")

    # Show per-symbol stats
    logger.info("\nPer-symbol status:")
    for symbol, engine in ml_manager.engines.items():
        status = "READY" if engine.is_trained else "NOT TRAINED"
        samples = len(engine.feature_history)
        logger.info(f"  {symbol}: {status} ({samples} samples)")

    logger.info("\nModels saved to: ml_models/per_asset/options_scalper/")
    logger.info("Ready for Monday's trading!")


if __name__ == "__main__":
    asyncio.run(main())
