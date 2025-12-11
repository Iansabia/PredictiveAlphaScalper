#!/usr/bin/env python3
"""
ML MODEL TRAINER
================

Trains and saves ML models for the quant alpha engine.
Uses historical data to pre-train models so they don't start cold.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import pickle
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import SGDClassifier, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib


@dataclass
class TrainedModel:
    """Container for a trained model with metadata"""
    model: any
    scaler: StandardScaler
    feature_names: List[str]
    metrics: Dict[str, float]
    trained_at: datetime
    symbol: str
    model_type: str


class MLModelTrainer:
    """
    Train ML models for each symbol in the quant engine.
    """

    def __init__(self, output_dir: str = "trained_models"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.models = {}

    def prepare_features(self, df: pd.DataFrame, lookback: int = 20) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features and labels for training.

        Features: Technical indicators and microstructure proxies
        Labels: 1 if price goes up in next N bars, 0 otherwise
        """
        df = df.copy()

        # Forward return for labels (predict next 5 bars)
        df['forward_return'] = df['close'].shift(-5) / df['close'] - 1
        df['label'] = (df['forward_return'] > 0.001).astype(int)  # Up more than 0.1%

        # Feature columns
        feature_cols = [
            'rsi', 'macd', 'macd_hist', 'bb_pct',
            'atr_pct', 'volume_ratio', 'ofi_zscore',
            'return_1', 'return_5', 'return_10',
            'volatility_5', 'volatility_20'
        ]

        # Additional lag features
        for col in ['return_1', 'ofi_zscore', 'volume_ratio']:
            for lag in [1, 2, 3, 5]:
                lag_col = f'{col}_lag{lag}'
                if col in df.columns:
                    df[lag_col] = df[col].shift(lag)
                    feature_cols.append(lag_col)

        # Rolling features
        if 'return_1' in df.columns:
            df['return_momentum'] = df['return_1'].rolling(5).sum()
            df['return_volatility'] = df['return_1'].rolling(10).std()
            feature_cols.extend(['return_momentum', 'return_volatility'])

        # Filter to available columns
        available_cols = [c for c in feature_cols if c in df.columns]

        # Drop NaN rows
        df_clean = df.dropna(subset=available_cols + ['label'])

        if len(df_clean) < 100:
            return None, None, []

        X = df_clean[available_cols].values
        y = df_clean['label'].values

        return X, y, available_cols

    def train_symbol_model(self, symbol: str, df: pd.DataFrame,
                           model_type: str = 'sgd') -> Optional[TrainedModel]:
        """
        Train a model for a specific symbol.

        Args:
            symbol: Trading symbol
            df: DataFrame with OHLCV and indicators
            model_type: 'sgd', 'rf', 'gb'

        Returns:
            TrainedModel or None if insufficient data
        """
        print(f"\nTraining model for {symbol}...")

        X, y, feature_names = self.prepare_features(df)

        if X is None or len(X) < 200:
            print(f"  Insufficient data for {symbol} ({len(df)} rows)")
            return None

        print(f"  Data shape: {X.shape}")
        print(f"  Class balance: {y.mean():.2%} positive")

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Time series split for validation
        tscv = TimeSeriesSplit(n_splits=5)

        # Select model
        if model_type == 'sgd':
            model = SGDClassifier(
                loss='log_loss',
                penalty='l2',
                alpha=0.001,
                max_iter=1000,
                tol=1e-4,
                random_state=42,
                warm_start=True  # Important for online learning
            )
        elif model_type == 'rf':
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=20,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gb':
            model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        else:
            model = SGDClassifier(loss='log_loss', random_state=42)

        # Cross-validation scores
        cv_scores = cross_val_score(model, X_scaled, y, cv=tscv, scoring='accuracy')
        print(f"  CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

        # Final training on all data
        model.fit(X_scaled, y)

        # Final evaluation
        y_pred = model.predict(X_scaled)
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'cv_accuracy_mean': cv_scores.mean(),
            'cv_accuracy_std': cv_scores.std(),
        }

        print(f"  Final Accuracy: {metrics['accuracy']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}, Recall: {metrics['recall']:.3f}")

        return TrainedModel(
            model=model,
            scaler=scaler,
            feature_names=feature_names,
            metrics=metrics,
            trained_at=datetime.now(),
            symbol=symbol,
            model_type=model_type
        )

    def train_all_models(self, data: Dict[str, pd.DataFrame],
                         model_type: str = 'sgd') -> Dict[str, TrainedModel]:
        """
        Train models for all symbols in the dataset.
        """
        print("=" * 60)
        print("TRAINING ML MODELS")
        print("=" * 60)

        trained = {}

        for symbol, df in data.items():
            trained_model = self.train_symbol_model(symbol, df, model_type)
            if trained_model:
                trained[symbol] = trained_model
                self.models[symbol] = trained_model

        print(f"\n Successfully trained {len(trained)} models")
        return trained

    def save_models(self, prefix: str = "quant"):
        """Save all trained models to disk"""
        for symbol, trained in self.models.items():
            # Clean symbol for filename
            clean_symbol = symbol.replace("/", "_").replace(" ", "_")
            filepath = os.path.join(self.output_dir, f"{prefix}_{clean_symbol}_model.pkl")

            with open(filepath, 'wb') as f:
                pickle.dump(trained, f)

            print(f"Saved model for {symbol} to {filepath}")

        # Save summary
        summary = {
            'models': list(self.models.keys()),
            'metrics': {s: m.metrics for s, m in self.models.items()},
            'trained_at': datetime.now().isoformat()
        }

        summary_path = os.path.join(self.output_dir, f"{prefix}_models_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nSaved summary to {summary_path}")

    def load_models(self, prefix: str = "quant") -> Dict[str, TrainedModel]:
        """Load trained models from disk"""
        loaded = {}

        for filename in os.listdir(self.output_dir):
            if filename.startswith(prefix) and filename.endswith("_model.pkl"):
                filepath = os.path.join(self.output_dir, filename)

                with open(filepath, 'rb') as f:
                    trained = pickle.load(f)

                loaded[trained.symbol] = trained
                print(f"Loaded model for {trained.symbol}")

        self.models = loaded
        return loaded


class RegimeDetectorTrainer:
    """
    Train a regime detection model.

    Identifies market regimes:
    - Trending up
    - Trending down
    - Mean reverting
    - High volatility
    - Low volatility
    """

    def __init__(self):
        self.model = None
        self.scaler = None

    def prepare_regime_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare features for regime classification.

        We use unsupervised labeling based on subsequent price action.
        """
        df = df.copy()

        # Future regime labels (based on next 20 bars)
        df['future_return'] = df['close'].shift(-20) / df['close'] - 1
        df['future_volatility'] = df['return_1'].shift(-1).rolling(20).std().shift(-20)

        # Label regimes
        def label_regime(row):
            if pd.isna(row['future_return']) or pd.isna(row['future_volatility']):
                return -1  # Unknown

            ret = row['future_return']
            vol = row['future_volatility']

            if vol > 0.03:  # High volatility
                return 3  # High vol regime
            elif abs(ret) > 0.02:  # Strong directional move
                return 0 if ret > 0 else 1  # Trend up or down
            else:
                return 2  # Mean reverting / sideways

        df['regime'] = df.apply(label_regime, axis=1)

        # Features
        feature_cols = [
            'rsi', 'atr_pct', 'bb_pct', 'macd_hist',
            'volatility_5', 'volatility_20', 'volume_ratio',
            'return_5', 'return_10', 'return_20'
        ]

        available = [c for c in feature_cols if c in df.columns]

        df_clean = df[df['regime'] >= 0].dropna(subset=available)

        X = df_clean[available].values
        y = df_clean['regime'].values

        return X, y

    def train(self, data: Dict[str, pd.DataFrame]):
        """Train regime detector on combined data"""
        print("\nTraining Regime Detector...")

        all_X = []
        all_y = []

        for symbol, df in data.items():
            X, y = self.prepare_regime_features(df)
            if len(X) > 0:
                all_X.append(X)
                all_y.append(y)

        if not all_X:
            print("No data for regime training")
            return

        X = np.vstack(all_X)
        y = np.concatenate(all_y)

        print(f"Training data: {X.shape}")
        print(f"Regime distribution: {np.bincount(y.astype(int))}")

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X_scaled, y)

        accuracy = self.model.score(X_scaled, y)
        print(f"Regime detection accuracy: {accuracy:.3f}")

    def save(self, filepath: str = "trained_models/regime_detector.pkl"):
        """Save regime detector"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler
            }, f)

        print(f"Saved regime detector to {filepath}")

    def load(self, filepath: str = "trained_models/regime_detector.pkl"):
        """Load regime detector"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.model = data['model']
        self.scaler = data['scaler']
        print(f"Loaded regime detector from {filepath}")


def train_all_ml_models(data: Dict[str, Dict[str, pd.DataFrame]],
                        output_dir: str = "trained_models"):
    """
    Train all ML models for all strategies.

    Args:
        data: Output from fetch_all_data_for_optimization()
    """
    print("=" * 80)
    print("ML MODEL TRAINING PIPELINE")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)

    # Train models for each asset class
    results = {}

    # Crypto models
    if 'crypto_hft' in data:
        print("\n--- Training Crypto HFT Models ---")
        trainer = MLModelTrainer(output_dir)
        trainer.train_all_models(data['crypto_hft'], model_type='sgd')
        trainer.save_models(prefix='crypto_hft')
        results['crypto_hft'] = trainer.models

    if 'crypto_swing' in data:
        print("\n--- Training Crypto Swing Models ---")
        trainer = MLModelTrainer(output_dir)
        trainer.train_all_models(data['crypto_swing'], model_type='rf')
        trainer.save_models(prefix='crypto_swing')
        results['crypto_swing'] = trainer.models

    # Stock models
    if 'stock_hft' in data:
        print("\n--- Training Stock HFT Models ---")
        trainer = MLModelTrainer(output_dir)
        trainer.train_all_models(data['stock_hft'], model_type='sgd')
        trainer.save_models(prefix='stock_hft')
        results['stock_hft'] = trainer.models

    if 'stock_swing' in data:
        print("\n--- Training Stock Swing Models ---")
        trainer = MLModelTrainer(output_dir)
        trainer.train_all_models(data['stock_swing'], model_type='rf')
        trainer.save_models(prefix='stock_swing')
        results['stock_swing'] = trainer.models

    # Regime detector (train on all data)
    print("\n--- Training Regime Detector ---")
    all_data = {}
    for category_data in data.values():
        all_data.update(category_data)

    regime_trainer = RegimeDetectorTrainer()
    regime_trainer.train(all_data)
    regime_trainer.save(os.path.join(output_dir, "regime_detector.pkl"))

    print("\n" + "=" * 80)
    print("ML TRAINING COMPLETE")
    print("=" * 80)

    return results


if __name__ == "__main__":
    # Test with sample data
    from data_fetcher import fetch_all_data_for_optimization

    data = fetch_all_data_for_optimization(days_back=30)
    train_all_ml_models(data)
