#!/usr/bin/env python3
"""
MODEL LOADER
============

Standalone loader for trained ML models.
Can be used by live trading models without importing the full optimization module.
"""

import os
import sys
import pickle
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from sklearn.preprocessing import StandardScaler

# Add optimization module to path for pickle compatibility
_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _base_dir not in sys.path:
    sys.path.insert(0, _base_dir)


@dataclass
class TrainedModel:
    """Container for a trained model with metadata"""
    model: Any
    scaler: StandardScaler
    feature_names: List[str]
    metrics: Dict[str, float]
    trained_at: datetime
    symbol: str
    model_type: str


# Register as alias for pickle compatibility
try:
    from optimization.ml_trainer import TrainedModel as _OldTrainedModel
    # The old models were saved with this class, so we need it in scope
except ImportError:
    pass


def get_models_dir() -> str:
    """Get the trained models directory"""
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "trained_models")


def get_params_dir() -> str:
    """Get the optimized params directory"""
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "optimized_params")


def load_ml_model(strategy: str, symbol: str) -> Optional[Any]:
    """
    Load a trained ML model for a specific symbol.

    Args:
        strategy: Strategy prefix (e.g., 'crypto_hft', 'stock_swing')
        symbol: Trading symbol (e.g., 'BTC/USD', 'AAPL')

    Returns:
        TrainedModel object or None if not found
    """
    models_dir = get_models_dir()
    clean_symbol = symbol.replace("/", "_")
    filepath = os.path.join(models_dir, f"{strategy}_{clean_symbol}_model.pkl")

    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading model for {symbol}: {e}")
        return None


def load_regime_detector() -> Optional[Dict]:
    """Load the trained regime detector"""
    models_dir = get_models_dir()
    filepath = os.path.join(models_dir, "regime_detector.pkl")

    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading regime detector: {e}")
        return None


def load_optimized_params(strategy: str) -> Dict[str, float]:
    """
    Load optimized parameters for a strategy.

    Args:
        strategy: One of 'crypto_hft', 'crypto_swing', 'stock_hft',
                  'stock_swing', 'options_scalper'

    Returns:
        Dict of parameter name -> value
    """
    params_dir = get_params_dir()
    filepath = os.path.join(params_dir, f"{strategy}_params.json")

    if not os.path.exists(filepath):
        return {}

    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
            return data.get('parameters', {})
    except Exception as e:
        print(f"Error loading params for {strategy}: {e}")
        return {}


def predict_direction(model: Any, features: Dict[str, float]) -> tuple:
    """
    Use a trained model to predict price direction.

    Args:
        model: TrainedModel object
        features: Dict of feature name -> value

    Returns:
        (direction, probability): direction is 1 (up) or 0 (down), probability is confidence
    """
    if model is None:
        return 0, 0.5

    # Build feature vector in correct order
    feature_names = model.feature_names
    X = np.array([[features.get(f, 0.0) for f in feature_names]])

    # Scale features
    X_scaled = model.scaler.transform(X)

    # Predict
    direction = model.model.predict(X_scaled)[0]

    # Get probability if available
    if hasattr(model.model, 'predict_proba'):
        proba = model.model.predict_proba(X_scaled)[0]
        confidence = proba[direction]
    else:
        confidence = 0.6  # Default confidence

    return int(direction), float(confidence)


def detect_regime(detector: Dict, features: Dict[str, float]) -> str:
    """
    Detect market regime using trained regime detector.

    Args:
        detector: Regime detector dict with 'model' and 'scaler'
        features: Dict of feature values

    Returns:
        Regime string: 'trending_up', 'trending_down', 'mean_reverting', 'high_volatility'
    """
    if detector is None:
        return 'normal'

    regime_map = {
        0: 'trending_up',
        1: 'trending_down',
        2: 'mean_reverting',
        3: 'high_volatility'
    }

    # Feature names for regime detection
    feature_names = [
        'rsi', 'atr_pct', 'bb_pct', 'macd_hist',
        'volatility_5', 'volatility_20', 'volume_ratio',
        'return_5', 'return_10', 'return_20'
    ]

    X = np.array([[features.get(f, 0.0) for f in feature_names]])
    X_scaled = detector['scaler'].transform(X)

    regime_id = detector['model'].predict(X_scaled)[0]
    return regime_map.get(int(regime_id), 'normal')


def get_available_models() -> Dict[str, List[str]]:
    """Get list of all available trained models by strategy"""
    models_dir = get_models_dir()

    if not os.path.exists(models_dir):
        return {}

    available = {
        'crypto_hft': [],
        'crypto_swing': [],
        'stock_hft': [],
        'stock_swing': []
    }

    for filename in os.listdir(models_dir):
        if not filename.endswith('_model.pkl'):
            continue

        for strategy in available.keys():
            if filename.startswith(strategy + '_'):
                symbol = filename.replace(strategy + '_', '').replace('_model.pkl', '')
                symbol = symbol.replace('_', '/')  # Convert back BTC_USD to BTC/USD
                available[strategy].append(symbol)

    return available


if __name__ == "__main__":
    print("Available trained models:")
    print("=" * 60)

    available = get_available_models()
    for strategy, symbols in available.items():
        if symbols:
            print(f"\n{strategy}:")
            for s in symbols:
                print(f"  - {s}")

    print("\n\nLoading sample model...")
    model = load_ml_model('crypto_hft', 'BTC/USD')
    if model:
        print(f"Model type: {model.model_type}")
        print(f"Features: {len(model.feature_names)}")
        print(f"Accuracy: {model.metrics['accuracy']*100:.1f}%")

    print("\nLoading regime detector...")
    detector = load_regime_detector()
    if detector:
        print("Regime detector loaded successfully")
