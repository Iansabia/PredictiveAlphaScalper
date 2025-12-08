"""
Performance tracking module for live trading.

Tracks all trades and calculates real-time metrics for autonomous monitoring.
"""

import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List
import numpy as np
from loguru import logger


@dataclass
class Trade:
    """Individual trade record."""
    timestamp: str
    symbol: str
    side: str  # 'long' or 'short'
    entry_price: float
    exit_price: float
    qty: float
    pnl: float
    pnl_pct: float
    bars_held: int
    exit_reason: str
    entry_signal: str = ""
    confidence: float = 1.0


class PerformanceTracker:
    """Track and analyze trading performance in real-time."""

    def __init__(self, persist_path: str = "data/trades.json"):
        self.persist_path = Path(persist_path)
        self.persist_path.parent.mkdir(exist_ok=True)

        self.trades: List[Trade] = []
        self.initial_equity = 0
        self.current_equity = 0

        # Load existing trades
        self._load_trades()

    def _load_trades(self):
        """Load trades from disk."""
        if self.persist_path.exists():
            with open(self.persist_path) as f:
                data = json.load(f)
                self.trades = [Trade(**t) for t in data.get("trades", [])]
                self.initial_equity = data.get("initial_equity", 0)
                logger.info(f"Loaded {len(self.trades)} historical trades")

    def _save_trades(self):
        """Save trades to disk."""
        with open(self.persist_path, 'w') as f:
            json.dump({
                "initial_equity": self.initial_equity,
                "trades": [asdict(t) for t in self.trades]
            }, f, indent=2)

    def set_initial_equity(self, equity: float):
        """Set the starting equity."""
        if self.initial_equity == 0:
            self.initial_equity = equity
            logger.info(f"Initial equity set: ${equity:,.2f}")

    def record_trade(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: float,
        bars_held: int,
        exit_reason: str,
        entry_signal: str = "",
        confidence: float = 1.0
    ):
        """Record a completed trade."""
        # Calculate P&L
        if side == 'long':
            pnl = (exit_price - entry_price) * qty
        else:  # short
            pnl = (entry_price - exit_price) * qty

        pnl_pct = pnl / (entry_price * qty)

        trade = Trade(
            timestamp=datetime.now().isoformat(),
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            exit_price=exit_price,
            qty=qty,
            pnl=pnl,
            pnl_pct=pnl_pct,
            bars_held=bars_held,
            exit_reason=exit_reason,
            entry_signal=entry_signal,
            confidence=confidence
        )

        self.trades.append(trade)
        self._save_trades()

        logger.info(f"Trade recorded: {side} {symbol} P&L=${pnl:+.2f} ({pnl_pct:+.2%})")

    def get_recent_trades(self, n: int = 10) -> List[Trade]:
        """Get the N most recent trades."""
        return self.trades[-n:] if self.trades else []

    def get_metrics(self, lookback: int = None) -> dict:
        """
        Calculate comprehensive performance metrics.

        Args:
            lookback: Number of recent trades to analyze (None = all trades)
        """
        trades = self.trades[-lookback:] if lookback else self.trades

        if not trades:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "avg_pnl": 0.0,
                "avg_winner": 0.0,
                "avg_loser": 0.0,
                "profit_factor": 0.0,
                "total_pnl": 0.0,
                "avg_hold_time": 0.0,
                "consecutive_losses": 0,
                "max_consecutive_losses": 0,
                "max_consecutive_wins": 0,
                "sharpe_ratio": 0.0,
                "max_drawdown": 0.0,
            }

        pnls = [t.pnl for t in trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p <= 0]

        # Calculate consecutive losses (from most recent)
        consecutive_losses = 0
        for trade in reversed(trades):
            if trade.pnl <= 0:
                consecutive_losses += 1
            else:
                break

        # Calculate max consecutive wins/losses
        max_consec_wins = 0
        max_consec_losses = 0
        current_wins = 0
        current_losses = 0

        for trade in trades:
            if trade.pnl > 0:
                current_wins += 1
                current_losses = 0
                max_consec_wins = max(max_consec_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_consec_losses = max(max_consec_losses, current_losses)

        # Sharpe ratio (annualized, assuming 252 trading days)
        if len(pnls) > 1:
            returns = np.array([t.pnl_pct for t in trades])
            sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
        else:
            sharpe = 0

        # Max drawdown
        cumulative_pnl = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cumulative_pnl)
        drawdown = cumulative_pnl - running_max
        max_drawdown = drawdown.min() if len(drawdown) > 0 else 0

        return {
            "total_trades": len(trades),
            "win_rate": len(winners) / len(trades) if trades else 0,
            "avg_pnl": np.mean(pnls),
            "avg_winner": np.mean(winners) if winners else 0,
            "avg_loser": np.mean(losers) if losers else 0,
            "profit_factor": sum(winners) / abs(sum(losers)) if losers and sum(losers) != 0 else float('inf'),
            "total_pnl": sum(pnls),
            "avg_hold_time": np.mean([t.bars_held for t in trades]),
            "consecutive_losses": consecutive_losses,
            "max_consecutive_losses": max_consec_losses,
            "max_consecutive_wins": max_consec_wins,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
        }

    def get_summary(self, lookback: int = None) -> str:
        """Get a formatted summary of performance."""
        metrics = self.get_metrics(lookback)

        summary = f"""
=== PERFORMANCE SUMMARY ===
Total Trades:        {metrics['total_trades']}
Win Rate:            {metrics['win_rate']:.1%}
Profit Factor:       {metrics['profit_factor']:.2f}
Total P&L:           ${metrics['total_pnl']:+,.2f}
Avg P&L:             ${metrics['avg_pnl']:+.2f}
Avg Winner:          ${metrics['avg_winner']:+.2f}
Avg Loser:           ${metrics['avg_loser']:+.2f}
Avg Hold Time:       {metrics['avg_hold_time']:.1f} bars
Sharpe Ratio:        {metrics['sharpe_ratio']:.2f}
Max Drawdown:        ${metrics['max_drawdown']:+,.2f}
Consecutive Losses:  {metrics['consecutive_losses']}
Max Consec Losses:   {metrics['max_consecutive_losses']}
Max Consec Wins:     {metrics['max_consecutive_wins']}
===========================
"""
        return summary

    def export_to_csv(self, output_path: str = "data/trades.csv"):
        """Export trades to CSV for analysis."""
        import csv

        with open(output_path, 'w', newline='') as f:
            if not self.trades:
                return

            fieldnames = asdict(self.trades[0]).keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for trade in self.trades:
                writer.writerow(asdict(trade))

        logger.info(f"Exported {len(self.trades)} trades to {output_path}")
