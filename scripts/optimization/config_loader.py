#!/usr/bin/env python3
"""
CONFIG LOADER
=============

Loads optimized parameters and trained models into live trading models.
"""

import os
import json
import pickle
from typing import Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class OptimizedConfig:
    """Container for optimized strategy configuration"""
    strategy: str
    params: Dict[str, float]
    optimized_at: str
    score: float = None


def get_config_dir() -> str:
    """Get the optimized params directory"""
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "optimized_params")


def get_models_dir() -> str:
    """Get the trained models directory"""
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "trained_models")


def load_optimized_params(strategy: str) -> Optional[Dict[str, float]]:
    """
    Load optimized parameters for a strategy.

    Args:
        strategy: One of 'crypto_hft', 'crypto_swing', 'stock_hft',
                  'stock_swing', 'options_scalper'

    Returns:
        Dict of parameter name -> value, or None if not found
    """
    config_dir = get_config_dir()
    filepath = os.path.join(config_dir, f"{strategy}_params.json")

    if not os.path.exists(filepath):
        print(f"No optimized params found for {strategy} at {filepath}")
        return None

    with open(filepath, 'r') as f:
        data = json.load(f)

    return data.get('parameters', {})


def load_trained_model(strategy: str, symbol: str) -> Optional[Any]:
    """
    Load a trained ML model for a specific symbol.

    Args:
        strategy: Strategy type prefix
        symbol: Trading symbol

    Returns:
        TrainedModel object or None
    """
    models_dir = get_models_dir()
    clean_symbol = symbol.replace("/", "_")
    filepath = os.path.join(models_dir, f"{strategy}_{clean_symbol}_model.pkl")

    if not os.path.exists(filepath):
        return None

    with open(filepath, 'rb') as f:
        return pickle.load(f)


def load_regime_detector():
    """Load the trained regime detector"""
    models_dir = get_models_dir()
    filepath = os.path.join(models_dir, "regime_detector.pkl")

    if not os.path.exists(filepath):
        return None

    with open(filepath, 'rb') as f:
        return pickle.load(f)


def load_all_configs() -> Dict[str, OptimizedConfig]:
    """Load all optimized configurations"""
    config_dir = get_config_dir()
    configs = {}

    strategies = ['crypto_hft', 'crypto_swing', 'stock_hft', 'stock_swing', 'options_scalper']

    for strategy in strategies:
        params = load_optimized_params(strategy)
        if params:
            configs[strategy] = OptimizedConfig(
                strategy=strategy,
                params=params,
                optimized_at="unknown"
            )

    # Load summary if available
    summary_path = os.path.join(config_dir, 'optimization_summary.json')
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            summary = json.load(f)

        for strategy, result in summary.get('results', {}).items():
            if strategy in configs:
                configs[strategy].optimized_at = summary.get('optimized_at', 'unknown')
                configs[strategy].score = result.get('score', None)

    return configs


# Default parameters (fallback if no optimization has been run)
DEFAULT_PARAMS = {
    'crypto_hft': {
        'signal_threshold': 0.4,
        'take_profit': 0.015,
        'stop_loss': 0.0075,
        'trailing_pct': 0.003,
        'ofi_window': 50,
        'rsi_oversold': 30,
        'rsi_overbought': 70,
        'volume_multiplier': 1.5,
    },
    'crypto_swing': {
        'signal_threshold': 0.5,
        'take_profit': 0.04,
        'stop_loss': 0.02,
        'trailing_pct': 0.015,
        'rsi_oversold': 35,
        'rsi_overbought': 65,
        'macd_weight': 0.3,
        'bb_weight': 0.3,
    },
    'stock_hft': {
        'signal_threshold': 0.35,
        'take_profit': 0.008,
        'stop_loss': 0.004,
        'trailing_pct': 0.002,
        'ofi_threshold': 1.5,
        'momentum_weight': 0.4,
    },
    'stock_swing': {
        'signal_threshold': 0.5,
        'take_profit': 0.05,
        'stop_loss': 0.025,
        'trailing_pct': 0.02,
        'rsi_oversold': 30,
        'rsi_overbought': 70,
    },
    'options_scalper': {
        'signal_threshold': 0.5,
        'take_profit': 0.30,
        'stop_loss': 0.20,
        'trailing_pct': 0.15,
        'target_delta': 0.35,
        'rsi_threshold': 40,
        'momentum_lookback': 10,
    },
}


def get_params(strategy: str) -> Dict[str, float]:
    """
    Get parameters for a strategy, using optimized if available,
    otherwise falling back to defaults.
    """
    optimized = load_optimized_params(strategy)

    if optimized:
        print(f"Loaded optimized params for {strategy}")
        return optimized

    print(f"Using default params for {strategy}")
    return DEFAULT_PARAMS.get(strategy, {})


def print_config_summary():
    """Print summary of all loaded configurations"""
    print("=" * 60)
    print("LOADED CONFIGURATIONS")
    print("=" * 60)

    configs = load_all_configs()

    if not configs:
        print("No optimized configurations found.")
        print("Run optimization first: python run_full_optimization.py")
        return

    for strategy, config in configs.items():
        print(f"\n{strategy.upper()}:")
        if config.score:
            print(f"  Score: {config.score:.4f}")
        print(f"  Optimized at: {config.optimized_at}")
        print("  Parameters:")
        for k, v in config.params.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.6f}")
            else:
                print(f"    {k}: {v}")


if __name__ == "__main__":
    print_config_summary()
