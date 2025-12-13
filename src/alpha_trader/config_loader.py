#!/usr/bin/env python3
"""
LIVE CONFIG LOADER WITH FILE WATCHING
=====================================
Loads strategy parameters from JSON file and auto-reloads on changes.
This enables true hot-reload of ALL parameters without restart.

Usage:
    from src.alpha_trader.config_loader import get_strategy_params, start_config_watcher

    # Get params (always returns latest from file)
    params = get_strategy_params('crypto_hft')

    # Start background watcher (optional - for logging changes)
    start_config_watcher()

How it works:
- Config file: config/strategy_params.json
- Checks file modification time on every access
- Reloads if file changed since last read
- Thread-safe with lock
- Falls back to hardcoded defaults if file missing
"""

import os
import json
import threading
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from loguru import logger

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIG_FILE = PROJECT_ROOT / "config" / "strategy_params.json"

# Thread safety
_config_lock = threading.Lock()
_cached_config: Optional[Dict[str, Any]] = None
_last_mtime: float = 0
_watcher_thread: Optional[threading.Thread] = None
_watcher_running = False

# Hardcoded fallbacks (used if JSON file missing)
_FALLBACK_DEFAULTS = {
    'crypto_hft': {
        'take_profit': 0.0008,
        'stop_loss': 0.0012,
        'trailing_pct': 0.0004,
        'trailing_activation': 0.0005,
        'z_score_threshold': 1.8,
        'breakout_z_threshold': 3.0,
        'min_momentum': -1.0,
        'max_spread': 0.002,
        'max_sma_distance': 0.005,
        'timeout_seconds': 90,
        'scratch_threshold': 0.0002,
    },
    'stock_hft': {
        'take_profit': 0.0010,
        'stop_loss': 0.0015,
        'trailing_pct': 0.0005,
        'trailing_activation': 0.0006,
        'z_score_threshold': 1.8,
        'breakout_z_threshold': 3.0,
        'min_momentum': -1.0,
        'max_spread': 0.002,
        'max_sma_distance': 0.003,
        'timeout_seconds': 120,
        'scratch_threshold': 0.0003,
    },
    'options_scalper': {
        'take_profit': 0.025,
        'stop_loss': 0.04,
        'trailing_pct': 0.015,
        'trailing_activation': 0.02,
        'z_score_threshold': 2.0,
        'breakout_z_threshold': 3.5,
        'min_momentum': -1.2,
        'max_spread': 0.02,
        'max_sma_distance': 0.01,
        'timeout_seconds': 600,
        'scratch_threshold': 0.005,
    },
}


def _load_config() -> Dict[str, Any]:
    """Load config from JSON file."""
    global _cached_config, _last_mtime

    try:
        if not CONFIG_FILE.exists():
            logger.warning(f"Config file not found: {CONFIG_FILE}, using fallbacks")
            return _FALLBACK_DEFAULTS.copy()

        current_mtime = CONFIG_FILE.stat().st_mtime

        # Return cached if file hasn't changed
        if _cached_config is not None and current_mtime == _last_mtime:
            return _cached_config

        # Load fresh config
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)

        # Remove comment fields
        config = {k: v for k, v in config.items() if not k.startswith('_')}

        # Log if this was a reload (not first load)
        if _cached_config is not None:
            _log_config_changes(_cached_config, config)

        _cached_config = config
        _last_mtime = current_mtime

        return config

    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in config file: {e}")
        if _cached_config is not None:
            logger.warning("Using previously cached config")
            return _cached_config
        return _FALLBACK_DEFAULTS.copy()

    except Exception as e:
        logger.error(f"Error loading config: {e}")
        if _cached_config is not None:
            return _cached_config
        return _FALLBACK_DEFAULTS.copy()


def _log_config_changes(old: Dict, new: Dict):
    """Log what changed between config versions."""
    changes = []
    for strategy in set(list(old.keys()) + list(new.keys())):
        old_params = old.get(strategy, {})
        new_params = new.get(strategy, {})

        for key in set(list(old_params.keys()) + list(new_params.keys())):
            old_val = old_params.get(key)
            new_val = new_params.get(key)
            if old_val != new_val:
                changes.append(f"  {strategy}.{key}: {old_val} -> {new_val}")

    if changes:
        logger.info("=" * 60)
        logger.info("CONFIG RELOADED - Changes detected:")
        for change in changes:
            logger.info(change)
        logger.info("=" * 60)


def get_strategy_params(strategy_name: str) -> Dict[str, Any]:
    """
    Get parameters for a strategy. Always returns latest from file.

    Args:
        strategy_name: Name of strategy (e.g., 'crypto_hft', 'options_scalper')

    Returns:
        Dict of strategy parameters
    """
    with _config_lock:
        config = _load_config()

    # Try exact match first
    if strategy_name in config:
        return config[strategy_name].copy()

    # Try partial match (e.g., 'crypto' matches 'crypto_hft')
    for key in config:
        if strategy_name in key or key in strategy_name:
            return config[key].copy()

    # Fallback to crypto_hft
    logger.warning(f"Unknown strategy '{strategy_name}', using crypto_hft defaults")
    return config.get('crypto_hft', _FALLBACK_DEFAULTS['crypto_hft']).copy()


def get_all_strategies() -> Dict[str, Dict[str, Any]]:
    """Get all strategy configurations."""
    with _config_lock:
        config = _load_config()
    return {k: v.copy() for k, v in config.items() if not k.startswith('_')}


def update_strategy_param(strategy_name: str, param_name: str, value: Any) -> bool:
    """
    Update a single parameter in the config file.
    This is a convenience method for programmatic updates.

    Args:
        strategy_name: Strategy to update
        param_name: Parameter name
        value: New value

    Returns:
        True if successful
    """
    try:
        with _config_lock:
            # Load current config
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, 'r') as f:
                    config = json.load(f)
            else:
                config = _FALLBACK_DEFAULTS.copy()

            # Update
            if strategy_name not in config:
                config[strategy_name] = {}
            config[strategy_name][param_name] = value
            config['_last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            # Write back
            with open(CONFIG_FILE, 'w') as f:
                json.dump(config, f, indent=4)

            # Force reload
            global _last_mtime
            _last_mtime = 0

        logger.info(f"Updated {strategy_name}.{param_name} = {value}")
        return True

    except Exception as e:
        logger.error(f"Failed to update config: {e}")
        return False


def _watcher_loop(interval: float = 2.0):
    """Background thread that watches for config changes."""
    global _watcher_running, _last_mtime

    logger.info(f"Config watcher started (checking every {interval}s)")

    while _watcher_running:
        try:
            if CONFIG_FILE.exists():
                current_mtime = CONFIG_FILE.stat().st_mtime
                if current_mtime != _last_mtime:
                    # Trigger reload
                    with _config_lock:
                        _load_config()
        except Exception as e:
            logger.error(f"Config watcher error: {e}")

        time.sleep(interval)

    logger.info("Config watcher stopped")


def start_config_watcher(interval: float = 2.0):
    """
    Start background thread that watches for config file changes.
    Optional - config is also reloaded on every get_strategy_params() call.
    This just provides logging when changes are detected.
    """
    global _watcher_thread, _watcher_running

    if _watcher_running:
        logger.warning("Config watcher already running")
        return

    _watcher_running = True
    _watcher_thread = threading.Thread(target=_watcher_loop, args=(interval,), daemon=True)
    _watcher_thread.start()


def stop_config_watcher():
    """Stop the config watcher thread."""
    global _watcher_running
    _watcher_running = False


def reload_config():
    """Force reload of config file."""
    global _last_mtime
    with _config_lock:
        _last_mtime = 0
        return _load_config()


# Convenience: Export the config file path
CONFIG_PATH = CONFIG_FILE


if __name__ == "__main__":
    # Test the config loader
    print(f"Config file: {CONFIG_FILE}")
    print(f"Exists: {CONFIG_FILE.exists()}")

    params = get_strategy_params('crypto_hft')
    print(f"\ncrypto_hft params:")
    for k, v in params.items():
        print(f"  {k}: {v}")

    print("\nAll strategies:")
    for name in get_all_strategies():
        print(f"  - {name}")
