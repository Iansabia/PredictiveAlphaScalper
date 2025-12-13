#!/usr/bin/env python3
"""
AUTO-RELOAD RUNNER
==================
Wrapper that monitors for code changes and automatically restarts trading scripts
while preserving ML model state and position data.

Usage:
    python scripts/auto_reload_runner.py --script live_crypto_hft
    python scripts/auto_reload_runner.py --script live_options_scalper

Features:
- Watches src/ and scripts/models/ for changes
- On change: signals graceful shutdown, waits, restarts
- ML models auto-save/load from ml_models/ directory
- Positions sync from Alpaca on startup (already implemented)

This gives you "full hot-reload" capabilities without complex subprocess IPC.
"""

import os
import sys
import time
import signal
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger


class AutoReloadRunner:
    """
    Watches for code changes and restarts trading scripts with state preservation.
    """

    # Files/directories to watch
    WATCH_PATHS = [
        'src/alpha_trader/',
        'src/config/',
        'scripts/models/',
    ]

    # File extensions to watch
    WATCH_EXTENSIONS = {'.py'}

    # Scripts available to run
    AVAILABLE_SCRIPTS = {
        'live_crypto_hft': 'scripts/models/live_crypto_hft.py',
        'live_options_scalper': 'scripts/models/live_options_scalper.py',
        'live_crypto_options': 'scripts/models/live_crypto_options.py',
    }

    def __init__(self, script_name: str, check_interval: float = 2.0,
                 restart_delay: float = 3.0, debounce: float = 1.0):
        """
        Args:
            script_name: Name of script to run (e.g., 'live_crypto_hft')
            check_interval: How often to check for changes (seconds)
            restart_delay: Wait time after shutdown before restart (seconds)
            debounce: Ignore changes within this window (prevents rapid restarts)
        """
        if script_name not in self.AVAILABLE_SCRIPTS:
            raise ValueError(f"Unknown script: {script_name}. Available: {list(self.AVAILABLE_SCRIPTS.keys())}")

        self.script_name = script_name
        self.script_path = PROJECT_ROOT / self.AVAILABLE_SCRIPTS[script_name]
        self.check_interval = check_interval
        self.restart_delay = restart_delay
        self.debounce = debounce

        self.process: subprocess.Popen = None
        self.file_mtimes: dict = {}
        self.last_restart = 0
        self.restart_count = 0
        self.is_running = True

        # Initialize file modification times
        self._scan_files()

        logger.info(f"AutoReloadRunner initialized for: {script_name}")
        logger.info(f"Watching: {self.WATCH_PATHS}")

    def _scan_files(self) -> dict:
        """Scan watched directories and record file modification times."""
        mtimes = {}
        for rel_path in self.WATCH_PATHS:
            full_path = PROJECT_ROOT / rel_path
            if full_path.is_dir():
                for file_path in full_path.rglob('*'):
                    if file_path.suffix in self.WATCH_EXTENSIONS:
                        try:
                            mtimes[str(file_path)] = file_path.stat().st_mtime
                        except OSError:
                            pass
            elif full_path.is_file() and full_path.suffix in self.WATCH_EXTENSIONS:
                try:
                    mtimes[str(full_path)] = full_path.stat().st_mtime
                except OSError:
                    pass
        return mtimes

    def _check_for_changes(self) -> list:
        """Check if any watched files have changed."""
        current_mtimes = self._scan_files()
        changed_files = []

        # Check for modified or new files
        for path, mtime in current_mtimes.items():
            old_mtime = self.file_mtimes.get(path, 0)
            if mtime > old_mtime:
                changed_files.append(path)

        # Update stored times
        self.file_mtimes = current_mtimes

        return changed_files

    def _start_process(self):
        """Start the trading script as a subprocess."""
        logger.info(f"Starting {self.script_name}...")

        # Use the same Python interpreter and activate venv
        python_path = sys.executable

        self.process = subprocess.Popen(
            [python_path, str(self.script_path)],
            cwd=str(PROJECT_ROOT),
            # Let output go directly to terminal
            stdout=None,
            stderr=None,
        )

        self.restart_count += 1
        self.last_restart = time.time()
        logger.info(f"Process started (PID: {self.process.pid}, restart #{self.restart_count})")

    def _stop_process(self, timeout: float = 10.0):
        """Gracefully stop the subprocess."""
        if self.process is None:
            return

        if self.process.poll() is not None:
            # Already stopped
            self.process = None
            return

        logger.info(f"Stopping process (PID: {self.process.pid})...")

        # Send SIGINT for graceful shutdown (triggers cleanup)
        self.process.send_signal(signal.SIGINT)

        try:
            # Wait for graceful shutdown
            self.process.wait(timeout=timeout)
            logger.info("Process stopped gracefully")
        except subprocess.TimeoutExpired:
            # Force kill if it doesn't stop
            logger.warning("Process didn't stop gracefully, killing...")
            self.process.kill()
            self.process.wait()

        self.process = None

    def _restart(self, changed_files: list):
        """Restart the trading script after changes detected."""
        # Debounce - don't restart too frequently
        if time.time() - self.last_restart < self.debounce:
            return

        logger.info("=" * 60)
        logger.info(f"CODE CHANGE DETECTED - RESTARTING")
        logger.info(f"Changed files:")
        for f in changed_files[:5]:  # Show first 5
            logger.info(f"  - {Path(f).name}")
        if len(changed_files) > 5:
            logger.info(f"  ... and {len(changed_files) - 5} more")
        logger.info("=" * 60)

        # Stop current process
        self._stop_process()

        # Wait for cleanup
        logger.info(f"Waiting {self.restart_delay}s for cleanup...")
        time.sleep(self.restart_delay)

        # Start new process
        self._start_process()

    def run(self):
        """Main run loop - watch for changes and manage subprocess."""
        # Set up signal handlers
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

        # Start the trading script
        self._start_process()

        logger.info("AutoReloadRunner active - watching for changes...")
        logger.info("Press Ctrl+C to stop")

        try:
            while self.is_running:
                time.sleep(self.check_interval)

                # Check if subprocess died unexpectedly
                if self.process and self.process.poll() is not None:
                    exit_code = self.process.returncode
                    logger.warning(f"Process exited unexpectedly (code: {exit_code})")

                    # Wait a bit and restart
                    time.sleep(self.restart_delay)
                    if self.is_running:
                        self._start_process()

                # Check for file changes
                changed = self._check_for_changes()
                if changed:
                    self._restart(changed)

        finally:
            self._stop_process()
            logger.info("AutoReloadRunner stopped")

    def _handle_signal(self, signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, shutting down...")
        self.is_running = False


def main():
    parser = argparse.ArgumentParser(description="Auto-reload runner for trading scripts")
    parser.add_argument(
        '--script', '-s',
        required=True,
        choices=list(AutoReloadRunner.AVAILABLE_SCRIPTS.keys()),
        help="Script to run"
    )
    parser.add_argument(
        '--interval', '-i',
        type=float,
        default=2.0,
        help="Check interval in seconds (default: 2.0)"
    )
    parser.add_argument(
        '--delay', '-d',
        type=float,
        default=3.0,
        help="Restart delay in seconds (default: 3.0)"
    )

    args = parser.parse_args()

    # Configure logger
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>AutoReload</cyan> | {message}",
        level="INFO"
    )

    runner = AutoReloadRunner(
        script_name=args.script,
        check_interval=args.interval,
        restart_delay=args.delay,
    )

    runner.run()


if __name__ == "__main__":
    main()
