#!/usr/bin/env python3
"""
NEURAL MODEL TRAINING PIPELINE
==============================

Trains all neural models for the Neural Alpha Engine:
1. NeuralOFIPredictor - VAR-NN for OFI prediction
2. LOBTransformer - LiT architecture for LOB patterns
3. PPO Agent - Reinforcement learning for position sizing

Also implements:
- Tick Imbalance Bars
- VPIN (Volume-Synchronized Probability of Informed Trading)
- Kyle's Lambda (Market Impact)

Author: PredictiveAlpha Team
"""

import os
import sys
import json
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from collections import deque
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from loguru import logger
from dotenv import load_dotenv

from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest, StockBarsRequest, CryptoTradesRequest, StockTradesRequest
from alpaca.data.timeframe import TimeFrame

from src.alpha_trader.neural_models import (
    NeuralOFIPredictor, LOBTransformer, TradingPPOEnv,
    create_ofi_predictor, create_lob_transformer, create_trading_env
)
from src.config.universe import CRYPTO_HFT, CRYPTO_SWING, OPTIONS

load_dotenv()

# Configure logging
logger.remove()
logger.add(sys.stdout, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>")
logger.add("logs/training.log", rotation="50 MB", level="DEBUG")

# Device selection - M4 Max optimization
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Training device: {DEVICE}")

# M4 Max optimizations
if DEVICE == "mps":
    # Enable MPS fallback for unsupported ops
    import os
    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"  # Use all available memory

    # Set optimal thread count for M4 Max (16 perf cores)
    torch.set_num_threads(16)
    torch.set_num_interop_threads(8)

    logger.info(f"M4 Max optimizations enabled: {torch.get_num_threads()} threads")

# Model save path
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ml_models", "neural_alpha")
os.makedirs(MODEL_PATH, exist_ok=True)


# =============================================================================
# DATA COLLECTION
# =============================================================================

class HistoricalDataCollector:
    """Collects and processes historical data for training"""

    def __init__(self):
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')

        self.crypto_client = CryptoHistoricalDataClient(api_key, secret_key)
        self.stock_client = StockHistoricalDataClient(api_key, secret_key)

    def fetch_crypto_bars(self, symbols: List[str], days: int = 30, timeframe: TimeFrame = TimeFrame.Minute) -> Dict[str, pd.DataFrame]:
        """Fetch historical crypto bars"""
        logger.info(f"Fetching {days} days of {timeframe} bars for {len(symbols)} crypto symbols...")

        end = datetime.now()
        start = end - timedelta(days=days)

        results = {}
        for symbol in symbols:
            try:
                request = CryptoBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=timeframe,
                    start=start,
                    end=end
                )
                bars = self.crypto_client.get_crypto_bars(request)
                df = bars.df
                if not df.empty:
                    if isinstance(df.index, pd.MultiIndex):
                        df = df.xs(symbol, level='symbol')
                    results[symbol] = df
                    logger.debug(f"  {symbol}: {len(df)} bars")
            except Exception as e:
                logger.warning(f"  {symbol}: Failed - {e}")

        logger.info(f"Collected data for {len(results)} symbols")
        return results

    def fetch_stock_bars(self, symbols: List[str], days: int = 30, timeframe: TimeFrame = TimeFrame.Minute) -> Dict[str, pd.DataFrame]:
        """Fetch historical stock bars"""
        logger.info(f"Fetching {days} days of {timeframe} bars for {len(symbols)} stock symbols...")

        end = datetime.now()
        start = end - timedelta(days=days)

        results = {}
        for symbol in symbols:
            try:
                request = StockBarsRequest(
                    symbol_or_symbols=symbol,
                    timeframe=timeframe,
                    start=start,
                    end=end
                )
                bars = self.stock_client.get_stock_bars(request)
                df = bars.df
                if not df.empty:
                    if isinstance(df.index, pd.MultiIndex):
                        df = df.xs(symbol, level='symbol')
                    results[symbol] = df
                    logger.debug(f"  {symbol}: {len(df)} bars")
            except Exception as e:
                logger.warning(f"  {symbol}: Failed - {e}")

        logger.info(f"Collected data for {len(results)} symbols")
        return results


# =============================================================================
# TICK IMBALANCE BARS
# =============================================================================

class TickImbalanceBars:
    """
    Tick Imbalance Bars - Alternative to time bars for HFT

    Based on: Advances in Financial Machine Learning (Lopez de Prado)

    Creates bars when cumulative tick imbalance exceeds a threshold,
    capturing information arrival more accurately than time bars.
    """

    def __init__(self, initial_threshold: float = 100.0, ewma_span: int = 100):
        self.threshold = initial_threshold
        self.ewma_span = ewma_span
        self.cumulative_imbalance = 0.0
        self.tick_count = 0
        self.bar_ticks = []
        self.bars = []
        self.thresholds_history = []

    def update(self, price: float, volume: float, side: int) -> Optional[dict]:
        """
        Update with new tick

        Args:
            price: Trade price
            volume: Trade volume
            side: 1 for buy, -1 for sell (can use tick rule if unknown)

        Returns:
            Bar dict if threshold crossed, None otherwise
        """
        self.tick_count += 1
        tick_imbalance = side * volume
        self.cumulative_imbalance += tick_imbalance

        self.bar_ticks.append({
            'price': price,
            'volume': volume,
            'side': side,
            'imbalance': tick_imbalance
        })

        # Check if threshold exceeded
        if abs(self.cumulative_imbalance) >= self.threshold:
            bar = self._create_bar()
            self._update_threshold()
            return bar

        return None

    def _create_bar(self) -> dict:
        """Create bar from accumulated ticks"""
        prices = [t['price'] for t in self.bar_ticks]
        volumes = [t['volume'] for t in self.bar_ticks]

        bar = {
            'open': prices[0],
            'high': max(prices),
            'low': min(prices),
            'close': prices[-1],
            'volume': sum(volumes),
            'tick_count': len(self.bar_ticks),
            'imbalance': self.cumulative_imbalance,
            'threshold': self.threshold
        }

        self.bars.append(bar)
        self.bar_ticks = []
        self.cumulative_imbalance = 0.0

        return bar

    def _update_threshold(self):
        """Update threshold using EWMA of recent bar sizes"""
        if len(self.bars) > 1:
            recent_imbalances = [abs(b['imbalance']) for b in self.bars[-self.ewma_span:]]
            ewma = pd.Series(recent_imbalances).ewm(span=self.ewma_span).mean().iloc[-1]
            self.threshold = ewma
            self.thresholds_history.append(self.threshold)

    @staticmethod
    def apply_tick_rule(prices: pd.Series) -> pd.Series:
        """
        Apply tick rule to determine trade direction

        If price > previous price: buy (+1)
        If price < previous price: sell (-1)
        If price == previous price: same as previous
        """
        diff = prices.diff()
        sides = np.where(diff > 0, 1, np.where(diff < 0, -1, 0))

        # Forward fill zeros
        for i in range(1, len(sides)):
            if sides[i] == 0:
                sides[i] = sides[i-1]

        return pd.Series(sides, index=prices.index)


# =============================================================================
# VPIN - Volume-Synchronized Probability of Informed Trading
# =============================================================================

class VPIN:
    """
    VPIN (Volume-Synchronized Probability of Informed Trading)

    Based on: Easley, Lopez de Prado, O'Hara (2012)

    Measures the probability of informed trading using volume buckets.
    High VPIN indicates potential toxic flow (informed traders).
    """

    def __init__(self, bucket_size: float = 10000.0, n_buckets: int = 50):
        self.bucket_size = bucket_size
        self.n_buckets = n_buckets
        self.current_bucket_volume = 0.0
        self.current_bucket_buy_volume = 0.0
        self.buckets: deque = deque(maxlen=n_buckets)
        self.vpin_history = []

    def update(self, volume: float, side: int) -> Optional[float]:
        """
        Update VPIN with new trade

        Args:
            volume: Trade volume
            side: 1 for buy, -1 for sell

        Returns:
            Current VPIN if bucket completed, None otherwise
        """
        buy_volume = volume if side == 1 else 0

        remaining_volume = volume

        while remaining_volume > 0:
            space_in_bucket = self.bucket_size - self.current_bucket_volume

            if remaining_volume >= space_in_bucket:
                # Complete current bucket
                buy_portion = buy_volume * (space_in_bucket / volume) if volume > 0 else 0
                self.current_bucket_buy_volume += buy_portion

                # Store bucket
                order_imbalance = abs(2 * self.current_bucket_buy_volume - self.bucket_size)
                self.buckets.append(order_imbalance)

                # Reset
                self.current_bucket_volume = 0.0
                self.current_bucket_buy_volume = 0.0
                remaining_volume -= space_in_bucket
                buy_volume -= buy_portion

            else:
                # Add to current bucket
                self.current_bucket_volume += remaining_volume
                self.current_bucket_buy_volume += buy_volume
                remaining_volume = 0

        # Calculate VPIN if we have enough buckets
        if len(self.buckets) >= self.n_buckets:
            vpin = sum(self.buckets) / (self.n_buckets * self.bucket_size)
            self.vpin_history.append(vpin)
            return vpin

        return None

    def get_current_vpin(self) -> float:
        """Get current VPIN value"""
        if len(self.buckets) < self.n_buckets:
            return 0.0
        return sum(self.buckets) / (self.n_buckets * self.bucket_size)

    def is_toxic(self, threshold: float = 0.4) -> bool:
        """Check if current flow is toxic (high informed trading probability)"""
        return self.get_current_vpin() > threshold


# =============================================================================
# KYLE'S LAMBDA - Market Impact Estimation
# =============================================================================

class KylesLambda:
    """
    Kyle's Lambda - Market Impact Estimation

    Based on: Kyle (1985) - Continuous Auctions and Insider Trading

    Measures market impact: how much price moves per unit of order flow.
    Lambda = Cov(ΔP, V) / Var(V)

    Higher lambda = more price impact = less liquid
    """

    def __init__(self, window: int = 100):
        self.window = window
        self.price_changes: deque = deque(maxlen=window)
        self.volumes: deque = deque(maxlen=window)
        self.signed_volumes: deque = deque(maxlen=window)
        self.lambda_history = []

    def update(self, price_change: float, volume: float, side: int) -> Optional[float]:
        """
        Update lambda estimate with new observation

        Args:
            price_change: Change in price (can be log returns)
            volume: Trade volume
            side: 1 for buy, -1 for sell

        Returns:
            Current lambda estimate
        """
        signed_volume = side * volume

        self.price_changes.append(price_change)
        self.volumes.append(volume)
        self.signed_volumes.append(signed_volume)

        if len(self.price_changes) >= self.window // 2:
            lambda_val = self._calculate_lambda()
            self.lambda_history.append(lambda_val)
            return lambda_val

        return None

    def _calculate_lambda(self) -> float:
        """Calculate Kyle's lambda using regression"""
        if len(self.price_changes) < 10:
            return 0.0

        dp = np.array(self.price_changes)
        sv = np.array(self.signed_volumes)

        # Lambda = Cov(ΔP, SignedVolume) / Var(SignedVolume)
        cov = np.cov(dp, sv)[0, 1]
        var = np.var(sv)

        if var > 0:
            return cov / var
        return 0.0

    def get_current_lambda(self) -> float:
        """Get current lambda estimate"""
        return self._calculate_lambda()

    def estimate_impact(self, order_size: float, side: int) -> float:
        """Estimate price impact of an order"""
        lambda_val = self.get_current_lambda()
        return lambda_val * side * order_size


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def calculate_ofi_features(df: pd.DataFrame) -> np.ndarray:
    """
    Calculate OFI (Order Flow Imbalance) features from bar data

    Features:
    1. Price returns
    2. Volume imbalance proxy (using price direction)
    3. Volatility (rolling std)
    4. Volume ratio
    5. Momentum
    6. RSI proxy
    7. Spread proxy (high-low)
    8. VWAP deviation
    9. Tick imbalance proxy
    10. Cumulative OFI
    """
    features = []

    # Price returns
    returns = df['close'].pct_change().fillna(0)

    # Volume imbalance proxy (positive return = buy, negative = sell)
    volume_imbalance = np.where(returns > 0, df['volume'], -df['volume'])

    # Rolling features
    vol_5 = returns.rolling(5).std().fillna(0)
    vol_20 = returns.rolling(20).std().fillna(0)

    # Volume ratio
    vol_ratio = df['volume'] / df['volume'].rolling(20).mean().fillna(df['volume'])

    # Momentum
    mom_5 = returns.rolling(5).sum().fillna(0)
    mom_20 = returns.rolling(20).sum().fillna(0)

    # RSI proxy (up moves / total moves)
    up_moves = (returns > 0).rolling(14).sum()
    total_moves = 14
    rsi_proxy = (up_moves / total_moves).fillna(0.5)

    # Spread proxy
    spread_proxy = (df['high'] - df['low']) / df['close']

    # VWAP deviation
    vwap = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
    vwap_dev = (df['close'] - vwap) / vwap

    # Cumulative OFI
    cum_ofi = pd.Series(volume_imbalance).cumsum()
    cum_ofi_norm = cum_ofi / cum_ofi.abs().rolling(100).max().fillna(1)

    # Stack features
    feature_matrix = np.column_stack([
        returns.values,
        volume_imbalance / df['volume'].mean(),  # Normalized
        vol_5.values,
        vol_20.values,
        vol_ratio.fillna(1).values,
        mom_5.values,
        mom_20.values,
        rsi_proxy.values,
        spread_proxy.fillna(0).values,
        cum_ofi_norm.fillna(0).values
    ])

    return feature_matrix


def calculate_lob_features(df: pd.DataFrame) -> np.ndarray:
    """
    Calculate LOB (Limit Order Book) proxy features from bar data

    Since we don't have actual LOB data, we create proxies:
    - Price levels from OHLC
    - Volume distribution proxies
    """
    n_levels = 10
    features_per_level = 4  # bid_price, bid_size, ask_price, ask_size

    lob_features = []

    for i in range(len(df)):
        row = df.iloc[i]

        # Create synthetic LOB from OHLC
        mid = row['close']
        spread = (row['high'] - row['low']) / 2

        # Synthetic bid/ask levels
        bid_prices = [mid - spread * (j + 1) / n_levels for j in range(n_levels)]
        ask_prices = [mid + spread * (j + 1) / n_levels for j in range(n_levels)]

        # Volume distribution (exponential decay from best level)
        total_vol = row['volume']
        bid_sizes = [total_vol * 0.5 * np.exp(-j * 0.3) for j in range(n_levels)]
        ask_sizes = [total_vol * 0.5 * np.exp(-j * 0.3) for j in range(n_levels)]

        # Flatten: [bid_p1, bid_s1, ask_p1, ask_s1, bid_p2, ...]
        level_features = []
        for j in range(n_levels):
            level_features.extend([
                bid_prices[j] / mid,  # Normalized
                bid_sizes[j] / total_vol if total_vol > 0 else 0,
                ask_prices[j] / mid,
                ask_sizes[j] / total_vol if total_vol > 0 else 0
            ])

        lob_features.append(level_features)

    return np.array(lob_features)


# =============================================================================
# MODEL TRAINING
# =============================================================================

def train_ofi_predictor(
    data: Dict[str, pd.DataFrame],
    epochs: int = 30,  # Fewer epochs, bigger batches
    batch_size: int = 16384,  # MASSIVE batch for M4 Max - 128GB unified memory
    learning_rate: float = 0.005,  # Higher LR for big batches
    sequence_length: int = 20,
    num_workers: int = 8  # Max parallel data loading for M4 Max
) -> NeuralOFIPredictor:
    """Train the OFI Predictor model"""
    logger.info("=" * 60)
    logger.info("TRAINING OFI PREDICTOR (VAR-NN Hybrid)")
    logger.info("=" * 60)

    # Prepare training data
    X_train, y_train = [], []

    for symbol, df in data.items():
        if len(df) < sequence_length + 1:
            continue

        features = calculate_ofi_features(df)

        # Create sequences
        for i in range(sequence_length, len(features) - 1):
            X_train.append(features[i-sequence_length:i])
            # Target: next OFI value (first feature is returns/OFI proxy)
            y_train.append(features[i+1, 0])

    if len(X_train) == 0:
        logger.error("No training data available!")
        return None

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    logger.info(f"Training data: {X_train.shape[0]} sequences, {X_train.shape[1]} timesteps, {X_train.shape[2]} features")

    # Create model
    model = create_ofi_predictor(
        device=DEVICE,
        input_dim=X_train.shape[2],
        hidden_dim=64,
        var_lags=5
    )

    # Create data loader
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    # Training with gradient accumulation for even larger effective batch
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate * 10,
        epochs=epochs, steps_per_epoch=len(loader)
    )

    model.train()
    best_loss = float('inf')

    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            pred, _, _ = model(X_batch)
            loss = criterion(pred[:, 0:1], y_batch)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(MODEL_PATH, "ofi_predictor.pth"))

        if (epoch + 1) % 10 == 0:
            logger.info(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f} (Best: {best_loss:.6f})")

    logger.info(f"OFI Predictor trained! Best loss: {best_loss:.6f}")
    return model


def train_lob_transformer(
    data: Dict[str, pd.DataFrame],
    epochs: int = 30,  # Fewer epochs with massive batches
    batch_size: int = 8192,  # HUGE batch for M4 Max GPU
    learning_rate: float = 0.003,  # Higher LR for big batches
    sequence_length: int = 50,
    num_workers: int = 8  # Max workers for M4 Max
) -> LOBTransformer:
    """Train the LOB Transformer model"""
    logger.info("=" * 60)
    logger.info("TRAINING LOB TRANSFORMER (LiT Architecture)")
    logger.info("=" * 60)

    # Prepare training data
    X_train, y_train = [], []

    for symbol, df in data.items():
        if len(df) < sequence_length + 1:
            continue

        features = calculate_lob_features(df)
        returns = df['close'].pct_change().fillna(0).values

        # Create sequences
        for i in range(sequence_length, len(features) - 1):
            X_train.append(features[i-sequence_length:i])
            # Target: direction (0=down, 1=flat, 2=up)
            next_return = returns[i+1]
            if next_return > 0.001:
                y_train.append(2)  # Up
            elif next_return < -0.001:
                y_train.append(0)  # Down
            else:
                y_train.append(1)  # Flat

    if len(X_train) == 0:
        logger.error("No training data available!")
        return None

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    logger.info(f"Training data: {X_train.shape[0]} sequences, {X_train.shape[1]} timesteps, {X_train.shape[2]} features")

    # Create model
    model = create_lob_transformer(
        device=DEVICE,
        n_levels=10,
        d_model=64,
        n_heads=4,
        n_layers=3,
        seq_len=sequence_length
    )

    # Create data loader
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    # Training with OneCycleLR for faster convergence
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate * 10,
        epochs=epochs, steps_per_epoch=len(loader)
    )

    model.train()
    best_acc = 0

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            dir_logits, _, _ = model(X_batch)
            loss = criterion(dir_logits, y_batch)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            _, predicted = torch.max(dir_logits, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

        avg_loss = total_loss / len(loader)
        accuracy = correct / total

        if accuracy > best_acc:
            best_acc = accuracy
            torch.save(model.state_dict(), os.path.join(MODEL_PATH, "lob_transformer.pth"))

        if (epoch + 1) % 10 == 0:
            logger.info(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2%} (Best: {best_acc:.2%})")

    logger.info(f"LOB Transformer trained! Best accuracy: {best_acc:.2%}")
    return model


def train_ppo_agent(
    data: Dict[str, pd.DataFrame],
    total_timesteps: int = 100000  # More timesteps for better learning
) -> any:
    """Train PPO agent for position sizing"""
    logger.info("=" * 60)
    logger.info("TRAINING PPO POSITION SIZING AGENT")
    logger.info("=" * 60)

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    except ImportError:
        logger.error("stable_baselines3 not installed!")
        return None

    # Prepare features from data
    all_features = []
    for symbol, df in data.items():
        features = calculate_ofi_features(df)
        all_features.append(features)

    if not all_features:
        logger.error("No training data!")
        return None

    # Create multiple parallel environments for faster training
    n_envs = 8  # Parallel environments
    def make_env():
        return create_trading_env(feature_dim=20)

    # Use SubprocVecEnv for true parallelism (each env in separate process)
    try:
        vec_env = SubprocVecEnv([make_env for _ in range(n_envs)])
    except Exception:
        # Fallback to DummyVecEnv if subprocess fails
        vec_env = DummyVecEnv([make_env for _ in range(n_envs)])

    # Create and train PPO agent with larger batches
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=0.0003,
        n_steps=4096,  # More steps per update
        batch_size=512,  # Much larger batch for GPU
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,  # Entropy bonus for exploration
        verbose=1,
        device=DEVICE  # Use MPS GPU
    )

    logger.info(f"Training PPO for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)

    # Save model
    model.save(os.path.join(MODEL_PATH, "ppo_position_sizer"))
    logger.info("PPO agent trained and saved!")

    return model


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================

async def main():
    """Main training pipeline"""
    logger.info("=" * 70)
    logger.info("NEURAL ALPHA ENGINE - FULL MODEL TRAINING PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Model path: {MODEL_PATH}")

    # 1. Collect Historical Data
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: COLLECTING HISTORICAL DATA")
    logger.info("=" * 60)

    collector = HistoricalDataCollector()

    # Collect crypto data (30 days of minute bars)
    crypto_data = collector.fetch_crypto_bars(CRYPTO_HFT[:5], days=30, timeframe=TimeFrame.Minute)

    # Collect stock data for options underlyings
    stock_data = collector.fetch_stock_bars(OPTIONS[:5], days=30, timeframe=TimeFrame.Minute)

    # Combine all data
    all_data = {**crypto_data, **stock_data}
    logger.info(f"Total symbols with data: {len(all_data)}")

    if not all_data:
        logger.error("No data collected! Check API credentials.")
        return

    # 2. Train OFI Predictor (M4 Max optimized - MASSIVE batches)
    logger.info("\n")
    ofi_model = train_ofi_predictor(all_data, epochs=30, batch_size=16384, num_workers=8)

    # 3. Train LOB Transformer (M4 Max optimized - HUGE batches)
    logger.info("\n")
    lob_model = train_lob_transformer(all_data, epochs=30, batch_size=8192, num_workers=8)

    # 4. Train PPO Agent (more timesteps for better learning)
    logger.info("\n")
    ppo_model = train_ppo_agent(all_data, total_timesteps=100000)

    # 5. Save training metadata
    metadata = {
        "trained_at": datetime.now().isoformat(),
        "device": DEVICE,
        "symbols_trained": list(all_data.keys()),
        "total_bars": sum(len(df) for df in all_data.values()),
        "models": {
            "ofi_predictor": "ofi_predictor.pth",
            "lob_transformer": "lob_transformer.pth",
            "ppo_agent": "ppo_position_sizer.zip"
        },
        "features": {
            "ofi": ["returns", "volume_imbalance", "vol_5", "vol_20", "vol_ratio",
                   "mom_5", "mom_20", "rsi_proxy", "spread_proxy", "cum_ofi"],
            "lob": "40-dim synthetic LOB from OHLC"
        }
    }

    with open(os.path.join(MODEL_PATH, "training_metadata.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"Models saved to: {MODEL_PATH}")
    logger.info(f"  - ofi_predictor.pth")
    logger.info(f"  - lob_transformer.pth")
    logger.info(f"  - ppo_position_sizer.zip")
    logger.info(f"  - training_metadata.json")


if __name__ == "__main__":
    asyncio.run(main())
