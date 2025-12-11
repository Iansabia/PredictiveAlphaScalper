#!/usr/bin/env python3
"""
ADAPTIVE SELF-TUNING MONITOR
============================

Universal adaptive monitoring system for all trading algorithms.
Supports: Options, Crypto HFT, Crypto Swing, Stock HFT, Stock Swing

Features:
- Tracks errors, fill times, exit types, P&L distribution
- Auto-adjusts MIN_HOLD_SECONDS/MIN_TRADE_INTERVAL based on real performance
- Generates dashboard displays and periodic reports
- Persists learned parameters to JSON for continuity

Auto-Tuning Rules:
- Error rate > 5% (last 50 trades): Increase cooldown by strategy-specific amount
- Zero errors for 50+ trades: Decrease cooldown (bounded by minimum)
- Timeout exits > 50%: Alert for potential price estimation issue
- Win rate deviation > 10% from target: Alert for strategy drift
"""

import os
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Deque
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
from loguru import logger


class StrategyType(Enum):
    """Supported strategy types with different tuning profiles"""
    OPTIONS_SCALPER = "options_scalper"
    CRYPTO_HFT = "crypto_hft"
    CRYPTO_SWING = "crypto_swing"
    STOCK_HFT = "stock_hft"
    STOCK_SWING = "stock_swing"


# Strategy-specific tuning profiles
STRATEGY_PROFILES = {
    StrategyType.OPTIONS_SCALPER: {
        "default_min_hold": 15,
        "min_hold_floor": 10,
        "hold_increment": 5,
        "hold_decrement": 2,
        "target_win_rate": 0.50,
        "timeout_threshold": 0.50,
    },
    StrategyType.CRYPTO_HFT: {
        "default_min_hold": 30,  # 30s cooldown between trades
        "min_hold_floor": 15,
        "hold_increment": 10,
        "hold_decrement": 5,
        "target_win_rate": 0.52,
        "timeout_threshold": 0.40,  # HFT should rarely timeout
    },
    StrategyType.CRYPTO_SWING: {
        "default_min_hold": 300,  # 5 min minimum (swing is slower)
        "min_hold_floor": 60,
        "hold_increment": 60,
        "hold_decrement": 30,
        "target_win_rate": 0.55,
        "timeout_threshold": 0.30,
    },
    StrategyType.STOCK_HFT: {
        "default_min_hold": 10,  # 10s between trades
        "min_hold_floor": 5,
        "hold_increment": 5,
        "hold_decrement": 2,
        "target_win_rate": 0.50,
        "timeout_threshold": 0.35,
    },
    StrategyType.STOCK_SWING: {
        "default_min_hold": 600,  # 10 min minimum for daily swings
        "min_hold_floor": 300,
        "hold_increment": 120,
        "hold_decrement": 60,
        "target_win_rate": 0.56,
        "timeout_threshold": 0.25,
    },
}


@dataclass
class TradeOutcome:
    """Complete record of a single trade for analysis"""
    trade_id: str
    symbol: str
    contract_symbol: str  # Same as symbol for non-options
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    pnl: float
    pnl_pct: float
    exit_reason: str  # 'TP', 'SL', 'TRAIL', 'TIMEOUT', 'EOD'
    hold_time_seconds: float
    position_not_found_error: bool = False
    wash_trade_warning: bool = False
    fill_time_ms: Optional[float] = None
    side: str = "long"  # 'long' or 'short'


@dataclass
class MonitoringStats:
    """Aggregated statistics for adaptive tuning"""
    total_trades: int = 0
    successful_exits: int = 0
    failed_exits: int = 0
    position_not_found_errors: int = 0
    wash_trade_warnings: int = 0

    # Exit reason breakdown
    tp_hits: int = 0
    sl_hits: int = 0
    trail_exits: int = 0
    timeout_exits: int = 0
    eod_exits: int = 0

    # Performance
    total_pnl: float = 0.0
    winning_trades: int = 0
    losing_trades: int = 0

    # Timing
    avg_fill_time_ms: float = 0.0
    fill_time_samples: int = 0
    avg_hold_time_seconds: float = 0.0


@dataclass
class AdaptiveParams:
    """Parameters that auto-tune during runtime"""
    min_hold_seconds: int = 15  # Start with research-backed optimal
    min_trade_interval_seconds: int = 30  # Cooldown between trades
    last_updated: datetime = field(default_factory=datetime.now)
    update_reason: str = "initial"
    update_history: List[Dict] = field(default_factory=list)

    # Thresholds for tuning
    error_rate_threshold: float = 0.05  # 5%
    zero_error_trade_threshold: int = 50
    timeout_rate_threshold: float = 0.50  # 50%
    win_rate_deviation_threshold: float = 0.10  # 10%
    target_win_rate: float = 0.50
    min_hold_floor: int = 10  # Never go below 10 seconds
    hold_increment: int = 5
    hold_decrement: int = 2


class AdaptiveMonitor:
    """
    Universal self-tuning monitoring system for all trading strategies.

    Supports:
    - Options Scalper
    - Crypto HFT
    - Crypto Swing
    - Stock HFT
    - Stock Swing

    Responsibilities:
    1. Track all trade outcomes and errors
    2. Auto-adjust MIN_HOLD_SECONDS/MIN_TRADE_INTERVAL based on error rates
    3. Generate alerts for anomalous conditions
    4. Provide dashboard integration
    5. Persist learned parameters
    """

    def __init__(
        self,
        strategy_type: StrategyType = StrategyType.OPTIONS_SCALPER,
        params_path: Optional[str] = None,
        report_interval_minutes: int = 30
    ):
        self.strategy_type = strategy_type
        self.profile = STRATEGY_PROFILES[strategy_type]

        # Set default params path based on strategy if not provided
        if params_path is None:
            params_path = f"optimized_params/adaptive_{strategy_type.value}_params.json"
        self.params_path = params_path
        self.report_interval = timedelta(minutes=report_interval_minutes)

        # Load persisted parameters or use defaults from strategy profile
        self.adaptive_params = self._load_params()
        self.stats = MonitoringStats()
        self.trade_history: Deque[TradeOutcome] = deque(maxlen=1000)
        self.last_50_trades: List[TradeOutcome] = []

        # Timing
        self.start_time = datetime.now()
        self.last_report_time = datetime.now()
        self.last_param_change_time: Optional[datetime] = None

        # Pending order tracking (for fill time measurement)
        self.pending_orders: Dict[str, datetime] = {}

        # Alert state
        self.active_alerts: List[str] = []

        logger.info(f"AdaptiveMonitor initialized for {strategy_type.value}")
        logger.info(f"  MIN_HOLD_SECONDS={self.adaptive_params.min_hold_seconds}")
        logger.info(f"  MIN_TRADE_INTERVAL={self.adaptive_params.min_trade_interval_seconds}")

    # ========================================================================
    # TRACKING METHODS
    # ========================================================================

    def record_order_submitted(self, contract_symbol: str):
        """Record when an order is submitted (for fill time tracking)"""
        self.pending_orders[contract_symbol] = datetime.now()

    def record_position_opened(self, contract_symbol: str) -> Optional[float]:
        """Record when position appears (completes fill time measurement)"""
        if contract_symbol in self.pending_orders:
            submit_time = self.pending_orders.pop(contract_symbol)
            fill_time_ms = (datetime.now() - submit_time).total_seconds() * 1000
            self._update_avg_fill_time(fill_time_ms)
            return fill_time_ms
        return None

    def _update_avg_fill_time(self, fill_time_ms: float):
        """Update running average fill time"""
        self.stats.fill_time_samples += 1
        n = self.stats.fill_time_samples
        self.stats.avg_fill_time_ms = (
            (self.stats.avg_fill_time_ms * (n - 1) + fill_time_ms) / n
        )

    def record_trade_outcome(self, outcome: TradeOutcome):
        """Record completed trade for analysis"""
        self.trade_history.append(outcome)
        self.stats.total_trades += 1

        # Update exit reason counts
        if outcome.exit_reason == 'TP':
            self.stats.tp_hits += 1
        elif outcome.exit_reason == 'SL':
            self.stats.sl_hits += 1
        elif outcome.exit_reason == 'TRAIL':
            self.stats.trail_exits += 1
        elif outcome.exit_reason == 'TIMEOUT':
            self.stats.timeout_exits += 1
        elif outcome.exit_reason == 'EOD':
            self.stats.eod_exits += 1

        # Update error counts
        if outcome.position_not_found_error:
            self.stats.position_not_found_errors += 1
            self.stats.failed_exits += 1
        else:
            self.stats.successful_exits += 1

        if outcome.wash_trade_warning:
            self.stats.wash_trade_warnings += 1

        # Update P&L
        self.stats.total_pnl += outcome.pnl
        if outcome.pnl > 0:
            self.stats.winning_trades += 1
        else:
            self.stats.losing_trades += 1

        # Update hold time average
        n = self.stats.total_trades
        self.stats.avg_hold_time_seconds = (
            (self.stats.avg_hold_time_seconds * (n - 1) + outcome.hold_time_seconds) / n
        )

        # Maintain rolling window for tuning
        self.last_50_trades.append(outcome)
        if len(self.last_50_trades) > 50:
            self.last_50_trades.pop(0)

        # Trigger adaptive tuning check
        self._check_and_tune()

        # Check if report is due
        if datetime.now() - self.last_report_time >= self.report_interval:
            self._generate_periodic_report()

    def record_error(self, error_type: str, contract_symbol: str, details: str = ""):
        """Record specific error events"""
        if error_type == "position_not_found":
            self.stats.position_not_found_errors += 1
            self.stats.failed_exits += 1
            logger.warning(f"MONITOR: Position not found for {contract_symbol}. {details}")
        elif error_type == "wash_trade":
            self.stats.wash_trade_warnings += 1
            logger.warning(f"MONITOR: Wash trade warning for {contract_symbol}. {details}")

    # ========================================================================
    # AUTO-TUNING METHODS
    # ========================================================================

    def get_current_min_hold_seconds(self) -> int:
        """Get current adaptive MIN_HOLD_SECONDS value"""
        return self.adaptive_params.min_hold_seconds

    def get_current_trade_interval_seconds(self) -> int:
        """Get current adaptive MIN_TRADE_INTERVAL_SECONDS value"""
        return self.adaptive_params.min_trade_interval_seconds

    def get_min_trade_interval(self) -> timedelta:
        """Get current trade interval as timedelta"""
        return timedelta(seconds=self.adaptive_params.min_trade_interval_seconds)

    def _check_and_tune(self):
        """Check metrics and auto-adjust parameters using strategy profile"""
        if self.stats.total_trades < 10:
            return  # Not enough data

        recent = self.last_50_trades
        if len(recent) < 10:
            return

        error_count = sum(1 for t in recent if t.position_not_found_error)
        error_rate = error_count / len(recent)

        # Use strategy-specific tuning values
        hold_increment = self.profile.get("hold_increment", 5)
        hold_decrement = self.profile.get("hold_decrement", 2)
        min_hold_floor = self.profile.get("min_hold_floor", 10)
        target_win_rate = self.profile.get("target_win_rate", 0.50)
        timeout_threshold = self.profile.get("timeout_threshold", 0.50)

        # Rule 1: If "position not found" errors > 5%: increase MIN_HOLD_SECONDS
        if error_rate > self.adaptive_params.error_rate_threshold:
            old_val = self.adaptive_params.min_hold_seconds
            self.adaptive_params.min_hold_seconds += hold_increment
            self._log_param_change(
                "min_hold_seconds",
                old_val,
                self.adaptive_params.min_hold_seconds,
                f"Error rate {error_rate:.1%} > {self.adaptive_params.error_rate_threshold:.1%}"
            )

        # Rule 2: If errors = 0% for 50+ trades: decrease MIN_HOLD_SECONDS
        elif len(recent) >= 50 and error_count == 0:
            old_val = self.adaptive_params.min_hold_seconds
            new_val = max(min_hold_floor, old_val - hold_decrement)
            if new_val != old_val:
                self.adaptive_params.min_hold_seconds = new_val
                self._log_param_change(
                    "min_hold_seconds",
                    old_val,
                    new_val,
                    f"Zero errors for {len(recent)} trades"
                )

        # Rule 3: If timeout exits > threshold: flag potential price estimation issue
        timeout_count = sum(1 for t in recent if t.exit_reason == 'TIMEOUT')
        timeout_rate = timeout_count / len(recent)
        if timeout_rate > timeout_threshold:
            alert = f"HIGH TIMEOUT RATE: {timeout_rate:.1%} of exits are timeouts (threshold: {timeout_threshold:.1%})"
            self._add_alert(alert)

        # Rule 4: If win rate deviates from target by >10%: alert
        win_count = sum(1 for t in recent if t.pnl > 0)
        win_rate = win_count / len(recent)
        deviation = abs(win_rate - target_win_rate)
        if deviation > self.adaptive_params.win_rate_deviation_threshold:
            alert = f"WIN RATE DEVIATION: {win_rate:.1%} (target: {target_win_rate:.1%}, deviation: {deviation:.1%})"
            self._add_alert(alert)

        # Save parameters after any change
        self._save_params()

    def _log_param_change(self, param_name: str, old_val: Any, new_val: Any, reason: str):
        """Log parameter change with timestamp and reason"""
        change_record = {
            "timestamp": datetime.now().isoformat(),
            "param": param_name,
            "old_value": old_val,
            "new_value": new_val,
            "reason": reason
        }
        self.adaptive_params.update_history.append(change_record)
        self.adaptive_params.last_updated = datetime.now()
        self.adaptive_params.update_reason = reason
        self.last_param_change_time = datetime.now()

        logger.info(f"ADAPTIVE TUNING: {param_name} changed from {old_val} to {new_val}")
        logger.info(f"  Reason: {reason}")

    def _add_alert(self, alert: str):
        """Add alert if not already present"""
        if alert not in self.active_alerts:
            self.active_alerts.append(alert)
            logger.warning(f"ALERT: {alert}")
            # Keep only last 5 alerts
            if len(self.active_alerts) > 5:
                self.active_alerts.pop(0)

    # ========================================================================
    # REPORTING METHODS
    # ========================================================================

    def _calculate_error_rate(self) -> float:
        """Calculate current error rate"""
        if self.stats.total_trades == 0:
            return 0.0
        return self.stats.position_not_found_errors / self.stats.total_trades

    def _calculate_win_rate(self) -> float:
        """Calculate current win rate"""
        if self.stats.total_trades == 0:
            return 0.0
        return self.stats.winning_trades / self.stats.total_trades

    def _calculate_timeout_rate(self) -> float:
        """Calculate timeout exit rate"""
        if self.stats.total_trades == 0:
            return 0.0
        return self.stats.timeout_exits / self.stats.total_trades

    def _get_exit_breakdown(self) -> Dict[str, float]:
        """Get percentage breakdown of exit types"""
        total = self.stats.total_trades or 1
        return {
            'tp': self.stats.tp_hits / total,
            'sl': self.stats.sl_hits / total,
            'trail': self.stats.trail_exits / total,
            'timeout': self.stats.timeout_exits / total,
            'eod': self.stats.eod_exits / total
        }

    def _generate_periodic_report(self):
        """Generate 30-minute summary report"""
        self.last_report_time = datetime.now()

        report = self._build_summary_report()
        logger.info("\n" + "=" * 70)
        logger.info("ADAPTIVE MONITOR - PERIODIC REPORT")
        logger.info("=" * 70)
        logger.info(report)
        logger.info("=" * 70 + "\n")

    def _build_summary_report(self) -> str:
        """Build text summary report"""
        runtime = datetime.now() - self.start_time

        error_rate = self._calculate_error_rate()
        win_rate = self._calculate_win_rate()
        timeout_rate = self._calculate_timeout_rate()

        exit_breakdown = self._get_exit_breakdown()

        report = f"""
Runtime: {str(runtime).split('.')[0]}
Total Trades: {self.stats.total_trades}

ERROR METRICS:
  Position Not Found Errors: {self.stats.position_not_found_errors} ({error_rate:.1%})
  Wash Trade Warnings: {self.stats.wash_trade_warnings}
  Successful Exits: {self.stats.successful_exits}
  Failed Exits: {self.stats.failed_exits}

EXIT DISTRIBUTION:
  TP Hits: {self.stats.tp_hits} ({exit_breakdown['tp']:.1%})
  SL Hits: {self.stats.sl_hits} ({exit_breakdown['sl']:.1%})
  Trail Exits: {self.stats.trail_exits} ({exit_breakdown['trail']:.1%})
  Timeout Exits: {self.stats.timeout_exits} ({exit_breakdown['timeout']:.1%})
  EOD Exits: {self.stats.eod_exits} ({exit_breakdown['eod']:.1%})

PERFORMANCE:
  Win Rate: {win_rate:.1%} (target: 50%)
  Total P&L: ${self.stats.total_pnl:.2f}
  Avg Fill Time: {self.stats.avg_fill_time_ms:.1f}ms
  Avg Hold Time: {self.stats.avg_hold_time_seconds:.1f}s

ADAPTIVE PARAMETERS:
  MIN_HOLD_SECONDS: {self.adaptive_params.min_hold_seconds}
  Last Update: {self.adaptive_params.last_updated.strftime('%H:%M:%S') if self.adaptive_params.last_updated else 'Never'}
  Update Reason: {self.adaptive_params.update_reason}

ACTIVE ALERTS:
{chr(10).join('  - ' + a for a in self.active_alerts) if self.active_alerts else '  None'}
"""
        return report

    def render_dashboard_section(self) -> str:
        """Render dashboard section for TerminalDashboard integration"""
        error_rate = self._calculate_error_rate()
        win_rate = self._calculate_win_rate()
        timeout_rate = self._calculate_timeout_rate()

        # Status indicators
        error_status = "+" if error_rate < 0.03 else "~" if error_rate < 0.05 else "!"
        win_status = "+" if abs(win_rate - 0.5) < 0.05 else "~" if abs(win_rate - 0.5) < 0.10 else "!"
        timeout_status = "+" if timeout_rate < 0.30 else "~" if timeout_rate < 0.50 else "!"

        section = f"""
+------------------------------------------------------------------------------+
|                           ADAPTIVE MONITOR                                    |
+------------------------------------------------------------------------------+
| [{error_status}] Error: {error_rate*100:>5.1f}% | [{win_status}] Win: {win_rate*100:>5.1f}% | [{timeout_status}] Timeout: {timeout_rate*100:>5.1f}% | MIN_HOLD: {self.adaptive_params.min_hold_seconds:>3}s |
| TP:{self.stats.tp_hits:>3} | SL:{self.stats.sl_hits:>3} | Trail:{self.stats.trail_exits:>3} | Timeout:{self.stats.timeout_exits:>3} | Fill: {self.stats.avg_fill_time_ms:>5.0f}ms        |
+------------------------------------------------------------------------------+
"""
        return section

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        """Get metrics dict for dashboard integration"""
        return {
            'error_rate': self._calculate_error_rate(),
            'win_rate': self._calculate_win_rate(),
            'timeout_rate': self._calculate_timeout_rate(),
            'min_hold_seconds': self.adaptive_params.min_hold_seconds,
            'total_trades': self.stats.total_trades,
            'tp_hits': self.stats.tp_hits,
            'sl_hits': self.stats.sl_hits,
            'trail_exits': self.stats.trail_exits,
            'timeout_exits': self.stats.timeout_exits,
            'avg_fill_time_ms': self.stats.avg_fill_time_ms,
            'total_pnl': self.stats.total_pnl,
            'active_alerts': self.active_alerts.copy()
        }

    # ========================================================================
    # PERSISTENCE METHODS
    # ========================================================================

    def _get_full_path(self) -> str:
        """Get full path to params file"""
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(base, self.params_path)

    def _load_params(self) -> AdaptiveParams:
        """Load parameters from JSON file or use strategy-specific defaults"""
        full_path = self._get_full_path()

        # Get defaults from strategy profile
        default_min_hold = self.profile.get("default_min_hold", 15)
        min_hold_floor = self.profile.get("min_hold_floor", 10)
        hold_increment = self.profile.get("hold_increment", 5)
        hold_decrement = self.profile.get("hold_decrement", 2)
        target_win_rate = self.profile.get("target_win_rate", 0.50)
        timeout_threshold = self.profile.get("timeout_threshold", 0.50)

        if os.path.exists(full_path):
            try:
                with open(full_path, 'r') as f:
                    data = json.load(f)
                    params = AdaptiveParams(
                        min_hold_seconds=data.get('min_hold_seconds', default_min_hold),
                        min_trade_interval_seconds=data.get('min_trade_interval_seconds', default_min_hold),
                        update_reason=data.get('update_reason', 'loaded_from_file'),
                        update_history=data.get('update_history', []),
                        target_win_rate=target_win_rate,
                        timeout_rate_threshold=timeout_threshold,
                        min_hold_floor=min_hold_floor,
                        hold_increment=hold_increment,
                        hold_decrement=hold_decrement,
                    )
                    logger.info(f"Loaded adaptive params: MIN_HOLD_SECONDS={params.min_hold_seconds}")
                    return params
            except Exception as e:
                logger.warning(f"Failed to load adaptive params: {e}")

        # Return defaults from strategy profile
        return AdaptiveParams(
            min_hold_seconds=default_min_hold,
            min_trade_interval_seconds=default_min_hold,
            target_win_rate=target_win_rate,
            timeout_rate_threshold=timeout_threshold,
            min_hold_floor=min_hold_floor,
            hold_increment=hold_increment,
            hold_decrement=hold_decrement,
        )

    def _save_params(self):
        """Save current parameters to JSON file"""
        full_path = self._get_full_path()

        data = {
            "strategy_type": self.strategy_type.value,
            "saved_at": datetime.now().isoformat(),
            "min_hold_seconds": self.adaptive_params.min_hold_seconds,
            "min_trade_interval_seconds": self.adaptive_params.min_trade_interval_seconds,
            "update_reason": self.adaptive_params.update_reason,
            "update_history": self.adaptive_params.update_history[-20:],  # Keep last 20 changes
            "stats_summary": {
                "total_trades": self.stats.total_trades,
                "error_rate": self._calculate_error_rate(),
                "win_rate": self._calculate_win_rate(),
                "timeout_rate": self._calculate_timeout_rate(),
                "total_pnl": self.stats.total_pnl
            }
        }

        try:
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, 'w') as f:
                json.dump(data, f, indent=2)
            logger.debug(f"Saved adaptive params to {full_path}")
        except Exception as e:
            logger.error(f"Failed to save adaptive params: {e}")

    def force_save(self):
        """Force save current state (call before shutdown)"""
        self._save_params()
        logger.info("Adaptive params saved on shutdown")
