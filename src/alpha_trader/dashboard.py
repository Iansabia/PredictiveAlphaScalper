#!/usr/bin/env python3
"""
ENHANCED PERFORMANCE DASHBOARD
==============================
Real-time trading metrics with advanced analytics
"""

import os
from datetime import datetime, timedelta
from typing import Dict, Optional
from collections import deque
import numpy as np


class PerformanceDashboard:
    """
    Enhanced dashboard with live performance metrics
    """

    def __init__(self, title: str, symbols: list):
        self.title = title
        self.symbols = symbols

        # Performance tracking
        self.trades_log = []
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        self.winning_trades = 0
        self.losing_trades = 0
        self.largest_win = 0.0
        self.largest_loss = 0.0

        # Real-time metrics
        self.equity_curve = deque(maxlen=1000)
        self.sharpe_window = deque(maxlen=100)
        self.start_time = datetime.now()
        self.last_trade_time = None

        # Risk metrics
        self.peak_equity = 0.0
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

    def log_trade(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: int,
        pnl: float,
        reason: str
    ):
        """Log a completed trade"""
        trade = {
            'timestamp': datetime.now(),
            'symbol': symbol,
            'side': side,
            'entry': entry_price,
            'exit': exit_price,
            'qty': qty,
            'pnl': pnl,
            'reason': reason
        }

        self.trades_log.append(trade)
        self.daily_pnl += pnl
        self.total_pnl += pnl

        if pnl > 0:
            self.winning_trades += 1
            if pnl > self.largest_win:
                self.largest_win = pnl
        else:
            self.losing_trades += 1
            if pnl < self.largest_loss:
                self.largest_loss = pnl

        # Update equity curve
        self.equity_curve.append(self.total_pnl)

        # Update drawdown
        if self.total_pnl > self.peak_equity:
            self.peak_equity = self.total_pnl

        self.current_drawdown = (self.peak_equity - self.total_pnl) / max(self.peak_equity, 1.0)
        if self.current_drawdown > self.max_drawdown:
            self.max_drawdown = self.current_drawdown

        # Update Sharpe calculation
        if len(self.trades_log) > 1:
            returns = [t['pnl'] / 100 for t in self.trades_log[-100:]]
            self.sharpe_window.extend(returns)

        self.last_trade_time = datetime.now()

    def get_win_rate(self) -> float:
        """Calculate win rate"""
        total = self.winning_trades + self.losing_trades
        return self.winning_trades / total if total > 0 else 0.0

    def get_profit_factor(self) -> float:
        """Calculate profit factor"""
        wins = sum(t['pnl'] for t in self.trades_log if t['pnl'] > 0)
        losses = abs(sum(t['pnl'] for t in self.trades_log if t['pnl'] < 0))
        return wins / losses if losses > 0 else float('inf')

    def get_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio"""
        if len(self.sharpe_window) < 10:
            return 0.0

        returns = list(self.sharpe_window)
        mean_return = np.mean(returns)
        std_return = np.std(returns)

        if std_return == 0:
            return 0.0

        # Annualized Sharpe (assuming 252 trading days, 20 trades per day)
        sharpe = (mean_return / std_return) * np.sqrt(252 * 20)
        return sharpe

    def get_avg_trade_duration(self) -> float:
        """Calculate average trade duration in minutes"""
        if len(self.trades_log) < 2:
            return 0.0

        durations = []
        for i in range(1, len(self.trades_log)):
            duration = (self.trades_log[i]['timestamp'] - self.trades_log[i-1]['timestamp']).total_seconds() / 60
            durations.append(duration)

        return np.mean(durations) if durations else 0.0

    def get_trades_per_hour(self) -> float:
        """Calculate trades per hour"""
        elapsed = (datetime.now() - self.start_time).total_seconds() / 3600
        return len(self.trades_log) / elapsed if elapsed > 0 else 0.0

    def render_summary(self) -> str:
        """Render performance summary"""
        total_trades = self.winning_trades + self.losing_trades
        win_rate = self.get_win_rate()
        profit_factor = self.get_profit_factor()
        sharpe = self.get_sharpe_ratio()

        uptime = datetime.now() - self.start_time
        uptime_str = str(uptime).split('.')[0]  # Remove microseconds

        summary = f"""
╔══════════════════════════════════════════════════════════════╗
║  {self.title:^58}  ║
╠══════════════════════════════════════════════════════════════╣
║  📊 PERFORMANCE METRICS                                      ║
╠══════════════════════════════════════════════════════════════╣
║  Daily P&L:        ${self.daily_pnl:>10.2f}                        ║
║  Total P&L:        ${self.total_pnl:>10.2f}                        ║
║  Total Trades:     {total_trades:>4d}                                   ║
╠══════════════════════════════════════════════════════════════╣
║  💰 PROFITABILITY                                            ║
╠══════════════════════════════════════════════════════════════╣
║  Win Rate:         {win_rate*100:>5.1f}%                              ║
║  Profit Factor:    {profit_factor:>6.2f}                               ║
║  Sharpe Ratio:     {sharpe:>6.2f}                               ║
║  Winning Trades:   {self.winning_trades:>4d}                                   ║
║  Losing Trades:    {self.losing_trades:>4d}                                   ║
╠══════════════════════════════════════════════════════════════╣
║  📈 TRADE STATISTICS                                         ║
╠══════════════════════════════════════════════════════════════╣
║  Largest Win:      ${self.largest_win:>10.2f}                        ║
║  Largest Loss:     ${self.largest_loss:>10.2f}                        ║
║  Avg Trade Time:   {self.get_avg_trade_duration():>5.1f} min                       ║
║  Trades/Hour:      {self.get_trades_per_hour():>5.1f}                             ║
╠══════════════════════════════════════════════════════════════╣
║  🛡️  RISK METRICS                                            ║
╠══════════════════════════════════════════════════════════════╣
║  Current DD:       {self.current_drawdown*100:>5.1f}%                              ║
║  Max Drawdown:     {self.max_drawdown*100:>5.1f}%                              ║
║  Peak Equity:      ${self.peak_equity:>10.2f}                        ║
╠══════════════════════════════════════════════════════════════╣
║  ⏱️  SYSTEM STATUS                                           ║
╠══════════════════════════════════════════════════════════════╣
║  Uptime:           {uptime_str:<40}  ║
║  Last Trade:       {self.last_trade_time.strftime('%H:%M:%S') if self.last_trade_time else 'N/A':<40}  ║
╚══════════════════════════════════════════════════════════════╝
"""
        return summary

    def get_recent_trades(self, n: int = 10) -> str:
        """Get recent N trades"""
        if not self.trades_log:
            return "No trades yet"

        recent = self.trades_log[-n:]
        output = "\n📝 RECENT TRADES:\n"
        output += "─" * 70 + "\n"

        for trade in reversed(recent):
            time_str = trade['timestamp'].strftime('%H:%M:%S')
            symbol = trade['symbol']
            side = trade['side']
            pnl = trade['pnl']
            reason = trade['reason']

            pnl_str = f"+${pnl:.2f}" if pnl > 0 else f"-${abs(pnl):.2f}"
            emoji = "✅" if pnl > 0 else "❌"

            output += f"{time_str} | {emoji} {symbol:6} {side:4} | {pnl_str:>10} | {reason}\n"

        return output
