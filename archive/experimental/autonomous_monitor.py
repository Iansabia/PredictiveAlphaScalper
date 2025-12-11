"""
Autonomous 24/7 Trading System Monitor

This script continuously monitors the live trading algorithm and invokes
Claude Code to analyze performance and make improvements autonomously.

Features:
- Performance tracking and analysis
- Automatic parameter tuning
- Strategy improvements via Claude Code
- Safety limits and kill switches
- Notification system for major changes
"""

import os
import sys
import time
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, asdict
import yaml
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.trading.alpaca_client import AlpacaClient
from src.utils.performance_tracker import PerformanceTracker
from scripts.claude_code_wrapper import invoke_claude_code
from scripts.gemini_wrapper import invoke_gemini


@dataclass
class PerformanceMetrics:
    """Track algorithm performance over time."""
    timestamp: str
    total_trades: int
    win_rate: float
    avg_pnl: float
    total_pnl: float
    current_equity: float
    sharpe_ratio: float
    max_drawdown: float
    recent_losses: int  # Consecutive losses
    avg_hold_time: float  # Average bars held


@dataclass
class SafetyLimits:
    """Safety limits to prevent catastrophic changes."""
    max_risk_per_trade: float = 0.05  # Never risk more than 5% per trade
    min_risk_per_trade: float = 0.005  # Never risk less than 0.5% per trade
    max_daily_loss: float = 0.15  # Max 15% daily loss
    min_adx_threshold: int = 10
    max_adx_threshold: int = 40
    min_profit_target: float = 0.005  # 0.5%
    max_profit_target: float = 0.05  # 5%
    max_consecutive_losses: int = 10  # Emergency stop after 10 losses
    min_win_rate_threshold: float = 0.30  # Emergency stop if win rate < 30%


class AutonomousMonitor:
    """24/7 monitoring and autonomous improvement system."""

    def __init__(
        self,
        symbol: str = "SPY",
        check_interval_minutes: int = 60,
        analysis_interval_hours: int = 4,
        enable_auto_changes: bool = True,
        llm_provider: str = "gemini"  # "gemini" or "claude"
    ):
        self.symbol = symbol
        self.check_interval = check_interval_minutes * 60  # Convert to seconds
        self.analysis_interval = analysis_interval_hours * 3600
        self.enable_auto_changes = enable_auto_changes
        self.llm_provider = llm_provider.lower()

        self.client = AlpacaClient()
        self.project_root = Path(__file__).parent.parent
        self.config_path = self.project_root / "config" / "settings.yaml"
        self.history_path = self.project_root / "data" / "performance_history.json"
        self.safety = SafetyLimits()

        # Create data directory if needed
        self.history_path.parent.mkdir(exist_ok=True)

        # Load performance tracker
        trades_file = f"trades_{symbol.replace('/', '_')}.json"
        self.performance = PerformanceTracker(persist_path=f"data/{trades_file}")

        # Load performance history
        self.performance_history = self._load_history()
        self.last_analysis_time = time.time()

        logger.info("Autonomous Monitor initialized")
        logger.info(f"Symbol: {symbol}")
        logger.info(f"LLM Provider: {self.llm_provider.upper()}")
        logger.info(f"Check interval: {check_interval_minutes} minutes")
        logger.info(f"Analysis interval: {analysis_interval_hours} hours")
        logger.info(f"Auto-changes enabled: {enable_auto_changes}")

    def _load_history(self) -> list:
        """Load performance history from disk."""
        if self.history_path.exists():
            with open(self.history_path) as f:
                return json.load(f)
        return []

    def _save_history(self):
        """Save performance history to disk."""
        with open(self.history_path, 'w') as f:
            json.dump(self.performance_history, f, indent=2)

    def _load_config(self) -> dict:
        """Load current strategy config."""
        with open(self.config_path) as f:
            return yaml.safe_load(f)

    def _get_current_metrics(self) -> PerformanceMetrics:
        """Collect current performance metrics from performance tracker."""
        account = self.client.get_account()

        # Get metrics from performance tracker
        perf_metrics = self.performance.get_metrics()

        metrics = PerformanceMetrics(
            timestamp=datetime.now().isoformat(),
            total_trades=perf_metrics['total_trades'],
            win_rate=perf_metrics['win_rate'],
            avg_pnl=perf_metrics['avg_pnl'],
            total_pnl=perf_metrics['total_pnl'],
            current_equity=account['equity'],
            sharpe_ratio=perf_metrics['sharpe_ratio'],
            max_drawdown=perf_metrics['max_drawdown'],
            recent_losses=perf_metrics['consecutive_losses'],
            avg_hold_time=perf_metrics['avg_hold_time']
        )

        return metrics

    def _check_safety_limits(self, metrics: PerformanceMetrics) -> tuple[bool, list[str]]:
        """
        Check if current performance violates safety limits.

        Returns:
            (is_safe, list_of_violations)
        """
        violations = []

        # Check consecutive losses
        if metrics.recent_losses >= self.safety.max_consecutive_losses:
            violations.append(
                f"EMERGENCY: {metrics.recent_losses} consecutive losses "
                f"(max: {self.safety.max_consecutive_losses})"
            )

        # Check win rate
        if metrics.total_trades >= 10 and metrics.win_rate < self.safety.min_win_rate_threshold:
            violations.append(
                f"EMERGENCY: Win rate {metrics.win_rate:.1%} below threshold "
                f"({self.safety.min_win_rate_threshold:.1%})"
            )

        # Check drawdown
        if metrics.max_drawdown < -self.safety.max_daily_loss:
            violations.append(
                f"EMERGENCY: Drawdown {metrics.max_drawdown:.1%} exceeds limit "
                f"({self.safety.max_daily_loss:.1%})"
            )

        return len(violations) == 0, violations

    def _invoke_llm_analysis(self, metrics: PerformanceMetrics) -> dict:
        """
        Invoke LLM (Gemini or Claude) to analyze performance and suggest improvements.

        This runs the selected LLM with a detailed prompt.
        """
        logger.info(f"Invoking {self.llm_provider.upper()} for analysis...")

        # Prepare analysis prompt
        config = self._load_config()
        recent_history = self.performance_history[-10:] if self.performance_history else []

        prompt_file = self.project_root / "data" / "claude_analysis_prompt.txt"
        with open(prompt_file, 'w') as f:
            f.write(f"""
Analyze the trading algorithm's recent performance and suggest improvements.

CURRENT PERFORMANCE:
{json.dumps(asdict(metrics), indent=2)}

RECENT HISTORY (last 10 data points):
{json.dumps(recent_history, indent=2)}

CURRENT CONFIGURATION:
{yaml.dump(config, default_flow_style=False)}

SAFETY LIMITS:
{json.dumps(asdict(self.safety), indent=2)}

INSTRUCTIONS:
1. Analyze the performance trends
2. Identify issues (overtrading, poor win rate, large drawdowns, etc.)
3. Suggest specific parameter changes within safety limits
4. If performance is good, suggest optimizations to maximize returns
5. Write your suggestions to: data/claude_suggestions.json

The JSON should have this format:
{{
    "analysis": "Your detailed analysis here",
    "suggested_changes": {{
        "config_file": "config/settings.yaml",
        "changes": [
            {{"path": "strategy.adx_threshold", "old_value": 25, "new_value": 30, "reason": "..."}},
            {{"path": "risk.risk_per_trade", "old_value": 0.02, "new_value": 0.015, "reason": "..."}}
        ]
    }},
    "urgency": "low|medium|high",
    "requires_human_approval": false
}}

IMPORTANT: Only suggest changes if they are within these safety limits:
- risk_per_trade: {self.safety.min_risk_per_trade} to {self.safety.max_risk_per_trade}
- adx_threshold: {self.safety.min_adx_threshold} to {self.safety.max_adx_threshold}
- min_profit_pct: {self.safety.min_profit_target} to {self.safety.max_profit_target}
""")

        # Invoke selected LLM
        try:
            prompt_text = open(prompt_file).read()

            if self.llm_provider == "gemini":
                result = invoke_gemini(prompt_text, self.project_root)
            elif self.llm_provider == "claude":
                result = invoke_claude_code(prompt_text, self.project_root)
            else:
                raise ValueError(f"Unknown LLM provider: {self.llm_provider}")

            logger.success(f"{self.llm_provider.upper()} analysis completed successfully")
            return result
        except Exception as e:
            logger.error(f"Failed to invoke {self.llm_provider.upper()}: {e}")
            return {
                "analysis": f"Error during analysis: {str(e)}",
                "suggested_changes": {"changes": []},
                "urgency": "low",
                "requires_human_approval": False
            }

    def _apply_suggestions(self, suggestions: dict) -> bool:
        """
        Apply suggested changes to the strategy configuration.

        Returns True if changes were applied successfully.
        """
        if not self.enable_auto_changes:
            logger.info("Auto-changes disabled, skipping application")
            return False

        changes = suggestions.get("suggested_changes", {}).get("changes", [])
        if not changes:
            logger.info("No changes suggested")
            return False

        # Check if human approval required
        if suggestions.get("requires_human_approval", False):
            logger.warning("Changes require human approval - sending notification")
            self._send_notification(
                "Trading System: Manual Approval Required",
                f"Suggested changes require your approval:\n\n{json.dumps(suggestions, indent=2)}"
            )
            return False

        # Load config
        config = self._load_config()

        # Apply changes
        applied = []
        for change in changes:
            path_parts = change["path"].split(".")

            # Navigate to the correct location in config
            current = config
            for part in path_parts[:-1]:
                current = current[part]

            # Apply change
            old_value = current[path_parts[-1]]
            new_value = change["new_value"]

            # Validate against safety limits
            if not self._validate_change(change["path"], new_value):
                logger.warning(f"Skipping unsafe change: {change['path']} = {new_value}")
                continue

            current[path_parts[-1]] = new_value
            applied.append({
                "path": change["path"],
                "old": old_value,
                "new": new_value,
                "reason": change["reason"]
            })
            logger.info(f"Applied: {change['path']}: {old_value} -> {new_value}")

        if applied:
            # Save updated config
            with open(self.config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)

            logger.success(f"Applied {len(applied)} changes to config")

            # Send notification
            self._send_notification(
                "Trading System: Auto-Update Applied",
                f"The following changes were automatically applied:\n\n{json.dumps(applied, indent=2)}"
            )

            return True

        return False

    def _validate_change(self, path: str, value: any) -> bool:
        """Validate that a change is within safety limits."""
        if path == "risk.risk_per_trade":
            return self.safety.min_risk_per_trade <= value <= self.safety.max_risk_per_trade
        elif path == "strategy.adx_threshold":
            return self.safety.min_adx_threshold <= value <= self.safety.max_adx_threshold
        elif path == "strategy.min_profit_pct":
            return self.safety.min_profit_target <= value <= self.safety.max_profit_target

        # Default: allow change
        return True

    def _send_notification(self, subject: str, message: str):
        """Send notification (email, SMS, Slack, etc.)."""
        logger.info(f"NOTIFICATION: {subject}")
        logger.info(message)

        # TODO: Implement actual notifications
        # - Email via SMTP
        # - SMS via Twilio
        # - Slack webhook
        # - Discord webhook
        # - Push notification

    def _emergency_stop(self, reason: str):
        """Emergency stop - halt all trading."""
        logger.critical(f"EMERGENCY STOP: {reason}")

        # Close all positions
        positions = self.client.get_all_positions()
        for pos in positions:
            logger.warning(f"Closing position: {pos['symbol']}")
            self.client.close_position(pos['symbol'])

        # Send urgent notification
        self._send_notification(
            "URGENT: Trading System Emergency Stop",
            f"Trading has been halted due to:\n\n{reason}\n\n"
            f"All positions have been closed. Manual intervention required."
        )

        # Exit the monitoring loop
        sys.exit(1)

    def run(self):
        """Main monitoring loop - runs 24/7."""
        logger.info("Starting 24/7 autonomous monitoring...")

        iteration = 0

        while True:
            try:
                iteration += 1
                logger.info(f"=== Monitoring Check #{iteration} ===")

                # Collect current metrics
                metrics = self._get_current_metrics()

                # Check safety limits
                is_safe, violations = self._check_safety_limits(metrics)

                if not is_safe:
                    # EMERGENCY STOP
                    violation_text = "\n".join(violations)
                    self._emergency_stop(violation_text)
                    return

                # Save metrics to history
                self.performance_history.append(asdict(metrics))
                self._save_history()

                # Periodic analysis
                time_since_analysis = time.time() - self.last_analysis_time
                if time_since_analysis >= self.analysis_interval:
                    logger.info("Running periodic analysis...")

                    # Invoke LLM for analysis
                    suggestions = self._invoke_llm_analysis(metrics)

                    # Apply suggestions if appropriate
                    if suggestions.get("urgency") in ["medium", "high"]:
                        self._apply_suggestions(suggestions)

                    self.last_analysis_time = time.time()

                # Log current status
                logger.info(f"Equity: ${metrics.current_equity:,.2f}")
                logger.info(f"Total trades: {metrics.total_trades}")
                if metrics.total_trades > 0:
                    logger.info(f"Win rate: {metrics.win_rate:.1%}")
                    logger.info(f"Avg P&L: ${metrics.avg_pnl:.2f}")

                # Sleep until next check
                logger.info(f"Next check in {self.check_interval/60:.0f} minutes...")
                time.sleep(self.check_interval)

            except KeyboardInterrupt:
                logger.info("Shutting down gracefully...")
                break
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                logger.exception(e)
                time.sleep(60)  # Wait 1 minute before retrying



if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(override=True)
    
    import argparse


    parser = argparse.ArgumentParser(description="Autonomous 24/7 Trading Monitor")
    parser.add_argument(
        "--symbol",
        type=str,
        default="SPY",
        help="Symbol to monitor (default: SPY)"
    )
    parser.add_argument(
        "--check-interval",
        type=int,
        default=60,
        help="Minutes between status checks (default: 60)"
    )
    parser.add_argument(
        "--analysis-interval",
        type=int,
        default=4,
        help="Hours between deep analysis (default: 4)"
    )
    parser.add_argument(
        "--disable-auto-changes",
        action="store_true",
        help="Disable automatic parameter changes (monitoring only)"
    )
    parser.add_argument(
        "--llm",
        type=str,
        default="gemini",
        choices=["gemini", "claude"],
        help="LLM provider to use (default: gemini)"
    )

    args = parser.parse_args()

    monitor = AutonomousMonitor(
        symbol=args.symbol,
        check_interval_minutes=args.check_interval,
        analysis_interval_hours=args.analysis_interval,
        enable_auto_changes=not args.disable_auto_changes,
        llm_provider=args.llm
    )

    monitor.run()
