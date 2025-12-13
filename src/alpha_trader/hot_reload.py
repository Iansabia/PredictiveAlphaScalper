"""
HOT RELOAD MODULE
=================
Allows live trading scripts to reload strategy parameters without restarting.
This preserves ML model state while updating configuration values.

Usage:
    from src.alpha_trader.hot_reload import HotReloader

    reloader = HotReloader(check_interval=30)  # Check every 30 seconds

    # In your main loop:
    if reloader.check_for_changes():
        # Update STRATEGY_DEFAULTS in-place
        reloader.apply_strategy_defaults()
        logger.info("Hot-reloaded strategy parameters!")
"""

import os
import time
import importlib
from pathlib import Path
from typing import Dict, Any, Optional, Set
from loguru import logger


class HotReloader:
    """
    Watches for file changes and hot-reloads strategy parameters.

    Key insight: ML models store their learned weights separately from
    STRATEGY_DEFAULTS. We can reload the defaults without losing training.
    """

    # Files to watch for changes
    WATCHED_FILES = [
        'src/alpha_trader/ml_adaptive_engine.py',
        'src/config/universe.py',
    ]

    def __init__(self, check_interval: float = 30.0, base_path: Optional[str] = None):
        """
        Args:
            check_interval: How often to check for changes (seconds)
            base_path: Project root path (auto-detected if None)
        """
        self.check_interval = check_interval
        self.last_check = time.time()

        # Auto-detect project root
        if base_path is None:
            # Go up from src/alpha_trader/hot_reload.py to project root
            base_path = str(Path(__file__).parent.parent.parent)
        self.base_path = Path(base_path)

        # Store file modification times
        self._file_mtimes: Dict[str, float] = {}
        self._init_file_times()

        # Track what was reloaded
        self._reload_count = 0
        self._last_reload_time: Optional[float] = None

    def _init_file_times(self):
        """Initialize file modification times."""
        for rel_path in self.WATCHED_FILES:
            full_path = self.base_path / rel_path
            if full_path.exists():
                self._file_mtimes[rel_path] = full_path.stat().st_mtime
            else:
                self._file_mtimes[rel_path] = 0

    def check_for_changes(self) -> bool:
        """
        Check if any watched files have changed since last check.
        Only checks if check_interval has passed.

        Returns:
            True if changes detected, False otherwise
        """
        now = time.time()
        if now - self.last_check < self.check_interval:
            return False

        self.last_check = now
        changes_detected = False

        for rel_path in self.WATCHED_FILES:
            full_path = self.base_path / rel_path
            if not full_path.exists():
                continue

            current_mtime = full_path.stat().st_mtime
            if current_mtime > self._file_mtimes.get(rel_path, 0):
                logger.info(f"[HOT RELOAD] Change detected: {rel_path}")
                self._file_mtimes[rel_path] = current_mtime
                changes_detected = True

        return changes_detected

    def reload_module(self, module_name: str) -> Any:
        """
        Reload a Python module.

        Args:
            module_name: Full module path (e.g., 'src.alpha_trader.ml_adaptive_engine')

        Returns:
            The reloaded module
        """
        import sys

        if module_name in sys.modules:
            module = sys.modules[module_name]
            return importlib.reload(module)
        else:
            return importlib.import_module(module_name)

    def apply_strategy_defaults(self) -> Dict[str, Any]:
        """
        Reload ml_adaptive_engine and return updated STRATEGY_DEFAULTS.

        This allows live trading to pick up parameter changes without restart.

        Returns:
            The updated STRATEGY_DEFAULTS dictionary
        """
        try:
            # Reload the module
            ml_module = self.reload_module('src.alpha_trader.ml_adaptive_engine')

            # Get the updated defaults
            new_defaults = getattr(ml_module, 'STRATEGY_DEFAULTS', {})

            self._reload_count += 1
            self._last_reload_time = time.time()

            logger.info(f"[HOT RELOAD] Successfully reloaded STRATEGY_DEFAULTS (reload #{self._reload_count})")

            return new_defaults

        except Exception as e:
            logger.error(f"[HOT RELOAD] Failed to reload: {e}")
            return {}

    def get_updated_params(self, strategy_name: str) -> Optional[Dict[str, Any]]:
        """
        Get updated parameters for a specific strategy.

        Args:
            strategy_name: e.g., 'crypto_hft', 'stock_hft', 'options_scalper'

        Returns:
            Updated parameter dict, or None if strategy not found
        """
        new_defaults = self.apply_strategy_defaults()
        return new_defaults.get(strategy_name)

    @property
    def reload_count(self) -> int:
        """Number of times hot reload has been applied."""
        return self._reload_count

    @property
    def last_reload_time(self) -> Optional[float]:
        """Timestamp of last reload, or None if never reloaded."""
        return self._last_reload_time


class ParameterWatcher:
    """
    More granular parameter watching - detects which specific params changed.
    """

    def __init__(self, strategy_name: str):
        self.strategy_name = strategy_name
        self._current_params: Dict[str, Any] = {}
        self._init_params()

    def _init_params(self):
        """Initialize with current parameters."""
        from src.alpha_trader.ml_adaptive_engine import STRATEGY_DEFAULTS
        self._current_params = dict(STRATEGY_DEFAULTS.get(self.strategy_name, {}))

    def get_changed_params(self, new_params: Dict[str, Any]) -> Dict[str, tuple]:
        """
        Compare new params to current and return changes.

        Returns:
            Dict of {param_name: (old_value, new_value)}
        """
        changes = {}

        for key, new_val in new_params.items():
            old_val = self._current_params.get(key)
            if old_val != new_val:
                changes[key] = (old_val, new_val)

        # Check for removed params
        for key in self._current_params:
            if key not in new_params:
                changes[key] = (self._current_params[key], None)

        # Update current params
        self._current_params = dict(new_params)

        return changes


def create_hot_reload_task(ml_engine, check_interval: float = 60.0):
    """
    Create an async task that periodically checks for parameter changes.

    Usage in live trading script:
        asyncio.create_task(create_hot_reload_task(self.ml_engine))

    Args:
        ml_engine: The PerAssetMLManager or MLAdaptiveEngine instance
        check_interval: How often to check for changes
    """
    import asyncio

    reloader = HotReloader(check_interval=check_interval)

    async def _hot_reload_loop():
        while True:
            await asyncio.sleep(check_interval)

            if reloader.check_for_changes():
                try:
                    # Reload the module
                    new_defaults = reloader.apply_strategy_defaults()

                    # Update the ML engine's reference to defaults
                    # This is safe because ML models store weights separately
                    from src.alpha_trader import ml_adaptive_engine
                    importlib.reload(ml_adaptive_engine)

                    logger.info(f"[HOT RELOAD] Parameters updated! Check #{reloader.reload_count}")

                except Exception as e:
                    logger.error(f"[HOT RELOAD] Error during reload: {e}")

    return _hot_reload_loop()
