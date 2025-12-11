#!/usr/bin/env python3
"""
RISK CONTROLS & CIRCUIT BREAKERS
=================================
Institutional-grade risk management to protect capital
"""

from datetime import datetime, timedelta
from typing import Optional
from dataclasses import dataclass
from loguru import logger


@dataclass
class RiskLimits:
    """Risk limit configuration"""
    max_daily_loss: float = 500.0          # Maximum daily loss ($)
    max_position_size: float = 400.0       # Maximum per position ($)
    max_total_exposure: float = 2000.0     # Maximum total capital at risk ($)
    max_positions: int = 5                  # Maximum concurrent positions
    max_trades_per_hour: int = 30           # Rate limiting
    min_account_equity: float = 2000.0      # Minimum account balance to trade
    daily_profit_target: float = 200.0      # Stop trading after hitting target


class RiskManager:
    """
    Circuit breaker and risk control system.
    Monitors and enforces risk limits in real-time.
    """

    def __init__(self, limits: RiskLimits):
        self.limits = limits

        # Daily tracking
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.trades_this_hour = 0
        self.last_trade_time = None
        self.last_hour_reset = datetime.now()

        # Circuit breaker state
        self.circuit_breaker_active = False
        self.circuit_breaker_reason = None
        self.circuit_breaker_time = None

        # Session tracking
        self.session_start = datetime.now()
        self.total_positions_opened = 0

        logger.info("Risk Manager initialized with limits:")
        logger.info(f"  Max Daily Loss: ${limits.max_daily_loss}")
        logger.info(f"  Max Position Size: ${limits.max_position_size}")
        logger.info(f"  Max Total Exposure: ${limits.max_total_exposure}")
        logger.info(f"  Max Positions: {limits.max_positions}")

    def reset_daily_counters(self):
        """Reset daily counters at midnight"""
        now = datetime.now()
        if self.session_start.date() < now.date():
            logger.info(f"Daily reset - Previous P&L: ${self.daily_pnl:.2f}, Trades: {self.daily_trades}")
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.session_start = now

            # Clear circuit breaker if it was from previous day
            if self.circuit_breaker_active:
                self.clear_circuit_breaker()

    def reset_hourly_counters(self):
        """Reset hourly trade counter"""
        now = datetime.now()
        if (now - self.last_hour_reset).total_seconds() >= 3600:
            self.trades_this_hour = 0
            self.last_hour_reset = now

    def can_open_position(
        self,
        position_value: float,
        current_positions: int,
        account_equity: float
    ) -> tuple[bool, Optional[str]]:
        """
        Check if a new position can be opened.
        Returns (can_trade, reason_if_not)
        """
        self.reset_daily_counters()
        self.reset_hourly_counters()

        # Circuit breaker check
        if self.circuit_breaker_active:
            return False, f"Circuit breaker active: {self.circuit_breaker_reason}"

        # Account equity check
        if account_equity < self.limits.min_account_equity:
            reason = f"Account equity ${account_equity:.2f} below minimum ${self.limits.min_account_equity}"
            self._trigger_circuit_breaker(reason)
            return False, reason

        # Daily loss limit
        if self.daily_pnl <= -self.limits.max_daily_loss:
            reason = f"Daily loss limit hit: ${self.daily_pnl:.2f}"
            self._trigger_circuit_breaker(reason)
            return False, reason

        # Daily profit target (optional kill switch)
        if self.daily_pnl >= self.limits.daily_profit_target:
            reason = f"Daily profit target achieved: ${self.daily_pnl:.2f}"
            logger.success(reason)
            return False, reason

        # Position count limit
        if current_positions >= self.limits.max_positions:
            return False, f"Max positions reached: {current_positions}/{self.limits.max_positions}"

        # Position size limit
        if position_value > self.limits.max_position_size:
            return False, f"Position size ${position_value:.2f} exceeds limit ${self.limits.max_position_size}"

        # Rate limiting
        if self.trades_this_hour >= self.limits.max_trades_per_hour:
            return False, f"Hourly trade limit reached: {self.trades_this_hour}/{self.limits.max_trades_per_hour}"

        # Calculate total exposure
        total_exposure = position_value + (current_positions * self.limits.max_position_size)
        if total_exposure > self.limits.max_total_exposure:
            return False, f"Total exposure ${total_exposure:.2f} exceeds limit ${self.limits.max_total_exposure}"

        return True, None

    def record_trade(self, pnl: float):
        """Record a completed trade"""
        self.daily_pnl += pnl
        self.daily_trades += 1
        self.trades_this_hour += 1
        self.total_positions_opened += 1
        self.last_trade_time = datetime.now()

        # Check if we've hit loss limit
        if self.daily_pnl <= -self.limits.max_daily_loss:
            self._trigger_circuit_breaker(f"Daily loss limit breached: ${self.daily_pnl:.2f}")

    def _trigger_circuit_breaker(self, reason: str):
        """Activate circuit breaker"""
        if not self.circuit_breaker_active:
            self.circuit_breaker_active = True
            self.circuit_breaker_reason = reason
            self.circuit_breaker_time = datetime.now()

            logger.critical("=" * 70)
            logger.critical("🚨 CIRCUIT BREAKER ACTIVATED 🚨")
            logger.critical(f"Reason: {reason}")
            logger.critical(f"Time: {self.circuit_breaker_time.strftime('%Y-%m-%d %H:%M:%S')}")
            logger.critical("All trading halted until manual reset")
            logger.critical("=" * 70)

    def clear_circuit_breaker(self):
        """Manually clear circuit breaker"""
        if self.circuit_breaker_active:
            logger.warning("Circuit breaker cleared manually")
            self.circuit_breaker_active = False
            self.circuit_breaker_reason = None
            self.circuit_breaker_time = None

    def get_risk_summary(self) -> dict:
        """Get current risk metrics"""
        return {
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'trades_this_hour': self.trades_this_hour,
            'circuit_breaker_active': self.circuit_breaker_active,
            'circuit_breaker_reason': self.circuit_breaker_reason,
            'daily_loss_limit': self.limits.max_daily_loss,
            'daily_profit_target': self.limits.daily_profit_target,
            'pnl_vs_loss_limit_pct': (self.daily_pnl / -self.limits.max_daily_loss) * 100 if self.daily_pnl < 0 else 0,
            'pnl_vs_profit_target_pct': (self.daily_pnl / self.limits.daily_profit_target) * 100
        }

    def render_risk_status(self) -> str:
        """Render risk status display"""
        summary = self.get_risk_summary()

        status = "🔴 HALTED" if self.circuit_breaker_active else "🟢 ACTIVE"

        output = f"""
╔══════════════════════════════════════════════════════════════╗
║  🛡️  RISK CONTROLS {status:>42}  ║
╠══════════════════════════════════════════════════════════════╣
║  Daily P&L:        ${summary['daily_pnl']:>10.2f} / ${self.limits.daily_profit_target:>10.2f} target  ║
║  Loss Limit:       ${-self.limits.max_daily_loss:>10.2f} (used {summary['pnl_vs_loss_limit_pct']:>4.1f}%)        ║
║  Daily Trades:     {summary['daily_trades']:>4d} / {self.limits.max_trades_per_hour * 6.5:>4.0f} max                 ║
║  Trades This Hour: {summary['trades_this_hour']:>4d} / {self.limits.max_trades_per_hour:>4d}                        ║
╚══════════════════════════════════════════════════════════════╝
"""

        if self.circuit_breaker_active:
            output += f"""
╔══════════════════════════════════════════════════════════════╗
║  🚨 CIRCUIT BREAKER ACTIVE                                   ║
╠══════════════════════════════════════════════════════════════╣
║  Reason: {self.circuit_breaker_reason[:52]:<52}  ║
║  Time:   {self.circuit_breaker_time.strftime('%Y-%m-%d %H:%M:%S'):<52}  ║
╚══════════════════════════════════════════════════════════════╝
"""

        return output


class PositionSizer:
    """
    Calculate optimal position sizes based on account equity and risk limits.
    """

    def __init__(self, max_risk_per_trade: float = 400.0):
        self.max_risk_per_trade = max_risk_per_trade

    def calculate_position_size(
        self,
        account_equity: float,
        option_price: float,
        risk_pct: float = 0.02  # Risk 2% of account per trade
    ) -> int:
        """
        Calculate number of contracts to trade.

        Args:
            account_equity: Total account value
            option_price: Price per option contract
            risk_pct: Percentage of account to risk

        Returns:
            Number of contracts (1-10)
        """
        # Calculate risk amount (2% of account or max risk, whichever is lower)
        risk_amount = min(account_equity * risk_pct, self.max_risk_per_trade)

        # Calculate contracts (each contract = 100 shares)
        contract_value = option_price * 100

        if contract_value == 0:
            return 1

        num_contracts = int(risk_amount / contract_value)

        # Clamp to reasonable range
        return max(1, min(num_contracts, 10))

    def get_position_value(self, num_contracts: int, option_price: float) -> float:
        """Calculate total position value"""
        return num_contracts * option_price * 100
