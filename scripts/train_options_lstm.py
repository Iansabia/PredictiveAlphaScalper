#!/usr/bin/env python3
"""
Train Options LSTM Model
========================

Trains the LSTM model on simulated IV mean-reversion data.

The key insight: IV is mean-reverting. When IV is high, it tends to fall.
When IV is low, it tends to rise. The LSTM learns these patterns.

This creates labeled training data where:
- High IV rank + positive IV momentum -> Label: SELL (expect IV drop)
- Low IV rank + negative IV momentum -> Label: BUY (expect IV rise)
- Middle range -> Label: NEUTRAL

The model learns to predict:
1. Future IV change direction
2. Confidence in the prediction
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from datetime import datetime
from pathlib import Path
import json

# Check for PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    print("PyTorch not available. Cannot train LSTM.")
    sys.exit(1)

from src.alpha_trader.options_neural_engine import OptionsLSTM
from loguru import logger


def generate_iv_path(
    n_steps: int = 10000,
    initial_iv: float = 0.25,
    mean_iv: float = 0.22,
    vol_of_vol: float = 0.4,  # Higher = more volatile IV
    mean_reversion_speed: float = 0.15,  # Higher = faster reversion
    regime_changes: bool = True
) -> np.ndarray:
    """
    Generate realistic IV path with mean reversion.

    IV follows Ornstein-Uhlenbeck process:
    dIV = theta * (mu - IV) * dt + sigma * dW

    Plus occasional regime shifts to simulate market stress.
    """
    dt = 1 / (252 * 24 * 12)  # 5-minute steps

    iv = np.zeros(n_steps)
    iv[0] = initial_iv

    current_mean = mean_iv

    for t in range(1, n_steps):
        # Occasional regime shifts (vol spikes)
        if regime_changes and np.random.random() < 0.0001:  # ~0.01% chance per step
            # Vol spike event
            iv[t-1] *= np.random.uniform(1.3, 1.8)
            current_mean = mean_iv * np.random.uniform(1.0, 1.3)

        # Mean reversion with decay back to normal
        if current_mean > mean_iv:
            current_mean = mean_iv + (current_mean - mean_iv) * 0.9999

        # OU process
        drift = mean_reversion_speed * (current_mean - iv[t-1]) * dt
        diffusion = vol_of_vol * np.sqrt(dt) * np.random.normal()

        iv[t] = max(0.05, min(1.5, iv[t-1] + drift + diffusion))

    return iv


def create_features(iv_path: np.ndarray, seq_len: int = 20) -> np.ndarray:
    """
    Create feature sequences for LSTM training.

    Features per timestep:
    - IV rank (normalized 0-1)
    - IV percentile (normalized 0-1)
    - IV z-score (clipped)
    - Log IV change (momentum)
    - 5-period momentum
    - 20-period momentum
    - Volatility of IV
    - Trend direction
    - Distance from mean
    - Acceleration
    - RSI-like oversold/overbought
    - Time since extreme
    """
    n = len(iv_path)

    # Calculate rolling statistics
    window = 252 * 12  # ~21 days of 5-min data

    features_list = []

    for t in range(window, n - seq_len - 10):
        # Get historical window for rank/percentile
        history = iv_path[t-window:t]
        current_iv = iv_path[t]

        # IV Rank
        iv_min, iv_max = np.min(history), np.max(history)
        iv_rank = (current_iv - iv_min) / (iv_max - iv_min + 1e-8)

        # IV Percentile
        iv_percentile = np.sum(history < current_iv) / len(history)

        # IV z-score
        iv_zscore = (current_iv - np.mean(history)) / (np.std(history) + 1e-8)
        iv_zscore = np.clip(iv_zscore, -3, 3) / 3  # Normalize to [-1, 1]

        # Create sequence of features
        seq_features = []
        for s in range(seq_len):
            idx = t - seq_len + s + 1

            # Momentum features
            if idx >= 5:
                mom_5 = (iv_path[idx] - iv_path[idx-5]) / (iv_path[idx-5] + 1e-8)
            else:
                mom_5 = 0

            if idx >= 20:
                mom_20 = (iv_path[idx] - iv_path[idx-20]) / (iv_path[idx-20] + 1e-8)
            else:
                mom_20 = 0

            # Local IV rank for this step
            local_history = iv_path[max(0, idx-window):idx]
            if len(local_history) > 0:
                local_rank = (iv_path[idx] - np.min(local_history)) / (np.max(local_history) - np.min(local_history) + 1e-8)
                local_pct = np.sum(local_history < iv_path[idx]) / len(local_history)
            else:
                local_rank = 0.5
                local_pct = 0.5

            # Volatility of volatility
            if idx >= 20:
                vol_of_vol = np.std(iv_path[idx-20:idx]) / (np.mean(iv_path[idx-20:idx]) + 1e-8)
            else:
                vol_of_vol = 0

            # Distance from rolling mean
            if idx >= 50:
                rolling_mean = np.mean(iv_path[idx-50:idx])
                dist_from_mean = (iv_path[idx] - rolling_mean) / (rolling_mean + 1e-8)
            else:
                dist_from_mean = 0

            # RSI-like indicator
            if idx >= 14:
                changes = np.diff(iv_path[idx-14:idx+1])
                gains = np.sum(changes[changes > 0])
                losses = -np.sum(changes[changes < 0])
                if losses > 0:
                    rs = gains / losses
                    rsi = 1 - 1 / (1 + rs)
                else:
                    rsi = 1.0
                rsi = (rsi - 0.5) * 2  # Normalize to [-1, 1]
            else:
                rsi = 0

            step_features = [
                local_rank,
                local_pct,
                iv_zscore,
                mom_5 * 10,  # Scale up
                mom_20 * 10,
                vol_of_vol,
                dist_from_mean * 5,
                rsi,
                np.sin(idx / 1000),  # Cyclical feature
                np.cos(idx / 1000),
                (idx % (252 * 12)) / (252 * 12),  # Day-of-year like
                iv_path[idx] / 0.3  # Normalized IV level
            ]

            seq_features.append(step_features)

        features_list.append(seq_features)

    return np.array(features_list, dtype=np.float32)


def create_labels(iv_path: np.ndarray, seq_len: int = 20, lookahead: int = 10) -> tuple:
    """
    Create labels for training.

    Labels:
    - iv_change: Normalized IV change over lookahead period
    - direction: 0=sell vol (IV will drop), 1=neutral, 2=buy vol (IV will rise)
    - confidence: Based on how clear the signal is
    """
    n = len(iv_path)
    window = 252 * 12

    iv_changes = []
    directions = []
    confidences = []

    for t in range(window, n - seq_len - lookahead):
        # Future IV change
        current_iv = iv_path[t]
        future_iv = iv_path[t + lookahead]
        iv_change = (future_iv - current_iv) / (current_iv + 1e-8)

        # Direction label
        # -1 (sell) if IV will drop, 0 neutral, 1 (buy) if IV will rise
        if iv_change < -0.02:  # IV drops >2%
            direction = 0  # Sell vol was right
        elif iv_change > 0.02:  # IV rises >2%
            direction = 2  # Buy vol was right
        else:
            direction = 1  # Neutral

        # Confidence based on magnitude
        confidence = min(1.0, abs(iv_change) * 10)

        iv_changes.append(iv_change)
        directions.append(direction)
        confidences.append(confidence)

    return (
        np.array(iv_changes, dtype=np.float32),
        np.array(directions, dtype=np.int64),
        np.array(confidences, dtype=np.float32)
    )


def train_lstm(
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    n_samples: int = 50000,
    save_path: str = "ml_models/options_lstm.pt"
):
    """
    Train the LSTM model on simulated IV data.
    """
    logger.info("="*60)
    logger.info("TRAINING OPTIONS LSTM MODEL")
    logger.info("="*60)

    # Generate training data
    logger.info(f"Generating {n_samples} training samples...")

    # Generate multiple IV paths for variety
    all_features = []
    all_iv_changes = []
    all_directions = []
    all_confidences = []

    n_paths = 10
    samples_per_path = n_samples // n_paths

    for i in range(n_paths):
        logger.info(f"  Generating path {i+1}/{n_paths}...")

        # Vary parameters for diversity
        iv_path = generate_iv_path(
            n_steps=samples_per_path + 5000,
            initial_iv=np.random.uniform(0.15, 0.35),
            mean_iv=np.random.uniform(0.18, 0.28),
            vol_of_vol=np.random.uniform(0.3, 0.5),
            mean_reversion_speed=np.random.uniform(0.1, 0.2),
            regime_changes=True
        )

        features = create_features(iv_path)
        iv_changes, directions, confidences = create_labels(iv_path)

        # Ensure same length
        min_len = min(len(features), len(iv_changes))

        all_features.append(features[:min_len])
        all_iv_changes.append(iv_changes[:min_len])
        all_directions.append(directions[:min_len])
        all_confidences.append(confidences[:min_len])

    # Combine all data
    X = np.concatenate(all_features, axis=0)
    y_iv = np.concatenate(all_iv_changes, axis=0)
    y_dir = np.concatenate(all_directions, axis=0)
    y_conf = np.concatenate(all_confidences, axis=0)

    logger.info(f"Total samples: {len(X)}")
    logger.info(f"Feature shape: {X.shape}")

    # Class balance
    unique, counts = np.unique(y_dir, return_counts=True)
    logger.info(f"Direction distribution: {dict(zip(unique, counts))}")

    # Convert to tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_iv_tensor = torch.tensor(y_iv, dtype=torch.float32).unsqueeze(1)
    y_dir_tensor = torch.tensor(y_dir, dtype=torch.long)
    y_conf_tensor = torch.tensor(y_conf, dtype=torch.float32).unsqueeze(1)

    # Split train/val
    n_train = int(len(X) * 0.8)

    train_dataset = TensorDataset(
        X_tensor[:n_train],
        y_iv_tensor[:n_train],
        y_dir_tensor[:n_train],
        y_conf_tensor[:n_train]
    )
    val_dataset = TensorDataset(
        X_tensor[n_train:],
        y_iv_tensor[n_train:],
        y_dir_tensor[n_train:],
        y_conf_tensor[n_train:]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Initialize model
    model = OptionsLSTM(input_size=12, hidden_size=64, num_layers=2, dropout=0.2)

    # Loss functions
    iv_criterion = nn.MSELoss()
    dir_criterion = nn.CrossEntropyLoss()
    conf_criterion = nn.MSELoss()

    # Optimizer with weight decay for regularization
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    # Training loop
    logger.info(f"\nTraining for {epochs} epochs...")

    best_val_loss = float('inf')
    best_val_acc = 0
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_x, batch_iv, batch_dir, batch_conf in train_loader:
            optimizer.zero_grad()

            iv_pred, dir_pred, conf_pred = model(batch_x)

            # Combined loss
            loss_iv = iv_criterion(iv_pred, batch_iv) * 0.3
            loss_dir = dir_criterion(dir_pred, batch_dir) * 0.5
            loss_conf = conf_criterion(conf_pred, batch_conf) * 0.2

            loss = loss_iv + loss_dir + loss_conf

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

            # Accuracy
            _, predicted = torch.max(dir_pred, 1)
            train_total += batch_dir.size(0)
            train_correct += (predicted == batch_dir).sum().item()

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_x, batch_iv, batch_dir, batch_conf in val_loader:
                iv_pred, dir_pred, conf_pred = model(batch_x)

                loss_iv = iv_criterion(iv_pred, batch_iv) * 0.3
                loss_dir = dir_criterion(dir_pred, batch_dir) * 0.5
                loss_conf = conf_criterion(conf_pred, batch_conf) * 0.2

                val_loss += (loss_iv + loss_dir + loss_conf).item()

                _, predicted = torch.max(dir_pred, 1)
                val_total += batch_dir.size(0)
                val_correct += (predicted == batch_dir).sum().item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total

        scheduler.step(val_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1:3d}: Train Loss={train_loss:.4f} Acc={train_acc:.1f}% | Val Loss={val_loss:.4f} Acc={val_acc:.1f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0

            # Save model
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            logger.info(f"  -> New best model saved! Val Acc: {val_acc:.1f}%")
        else:
            patience_counter += 1
            if patience_counter >= 20:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    logger.info(f"\nTraining complete!")
    logger.info(f"Best validation accuracy: {best_val_acc:.1f}%")
    logger.info(f"Model saved to: {save_path}")

    # Save training metadata
    metadata = {
        'epochs_trained': epoch + 1,
        'best_val_accuracy': best_val_acc,
        'best_val_loss': best_val_loss,
        'n_samples': len(X),
        'feature_size': 12,
        'sequence_length': 20,
        'timestamp': datetime.now().isoformat()
    }

    with open(save_path.replace('.pt', '_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    return model, metadata


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train Options LSTM')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--samples', type=int, default=100000)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--output', type=str, default='ml_models/options_lstm.pt')

    args = parser.parse_args()

    train_lstm(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        n_samples=args.samples,
        save_path=args.output
    )
