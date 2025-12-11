import os
import sys
import shutil
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import deque

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

class TerminalDashboard:
    """
    ML-OPTIMIZED INSTITUTIONAL-GRADE TUI DASHBOARD v3.0
    ==================================================
    Real-time performance tracking with ML metrics, Sharpe ratio,
    drawdown monitoring, and circuit breaker status.
    """
    def __init__(self, title: str, symbols: List[str]):
        self.title = title
        self.symbols = symbols
        self.metrics: Dict[str, Dict[str, Any]] = {
            s: {'price': 0.0, 'metric': 0.0, 'metric_name': 'METRIC', 'status': 'WAITING', 'pnl': 0.0}
            for s in symbols
        }
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.logs: List[str] = []
        self.active = True

        # ML Performance Tracking
        self.start_time = datetime.now()
        self.total_pnl = 0.0
        self.daily_pnl = 0.0
        self.winning_trades = 0
        self.losing_trades = 0
        self.largest_win = 0.0
        self.largest_loss = 0.0
        self.trade_history = deque(maxlen=100)  # Last 100 trades for Sharpe
        self.equity_curve = deque(maxlen=1000)

        # Risk Metrics
        self.peak_equity = 0.0
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

        # ML Optimization Info
        self.ml_params = {
            'profit_target': 17.1,
            'stop_loss': 9.5,
            'hold_time': 19,
            'profit_factor': 1.19,
            'sharpe_target': 21.36,
            'win_rate_target': 50.0
        }

    def update(self, symbol: str, price: float, metric: float, metric_name: str = "METRIC", status: str = "WAITING"):
        """Update market data for a symbol"""
        if symbol in self.metrics:
            self.metrics[symbol]['price'] = price
            self.metrics[symbol]['metric'] = metric
            self.metrics[symbol]['metric_name'] = metric_name
            self.metrics[symbol]['status'] = status

    def update_position(self, symbol: str, qty: float, entry_price: float, current_price: float, side: str):
        """Update or add a position"""
        if qty == 0:
            if symbol in self.positions:
                del self.positions[symbol]
        else:
            pnl = (current_price - entry_price) * qty if side.lower() == 'long' else (entry_price - current_price) * qty
            self.positions[symbol] = {
                'qty': qty, 'entry': entry_price, 'current': current_price, 
                'side': side.upper(), 'pnl': pnl
            }

    def log(self, message: str):
        """Add a log message to the rolling window"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"{timestamp} | {message}")
        if len(self.logs) > 10:
            self.logs.pop(0)

    def record_trade(self, symbol: str, pnl: float, exit_reason: str):
        """Record a completed trade for performance metrics"""
        self.trade_history.append(pnl)
        self.total_pnl += pnl
        self.daily_pnl += pnl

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

        self.current_drawdown = (self.peak_equity - self.total_pnl) / max(abs(self.peak_equity), 1.0)
        if self.current_drawdown > self.max_drawdown:
            self.max_drawdown = self.current_drawdown

    def get_win_rate(self) -> float:
        """Calculate current win rate"""
        total = self.winning_trades + self.losing_trades
        return (self.winning_trades / total * 100) if total > 0 else 0.0

    def get_profit_factor(self) -> float:
        """Calculate profit factor"""
        wins = sum(t for t in self.trade_history if t > 0)
        losses = abs(sum(t for t in self.trade_history if t < 0))
        return wins / losses if losses > 0 else float('inf')

    def get_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio from recent trades"""
        if len(self.trade_history) < 10:
            return 0.0

        returns = list(self.trade_history)

        if HAS_NUMPY:
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            sqrt_factor = np.sqrt(252 * 20)
        else:
            # Fallback to Python builtins
            mean_return = sum(returns) / len(returns)
            variance = sum((x - mean_return) ** 2 for x in returns) / len(returns)
            std_return = variance ** 0.5
            sqrt_factor = (252 * 20) ** 0.5

        if std_return == 0:
            return 0.0

        # Annualized Sharpe (252 trading days, ~20 trades/day expected)
        sharpe = (mean_return / std_return) * sqrt_factor
        return sharpe

    def get_trades_per_hour(self) -> float:
        """Calculate current trading frequency"""
        elapsed_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        total_trades = self.winning_trades + self.losing_trades
        return total_trades / elapsed_hours if elapsed_hours > 0 else 0.0

    def display(self):
        """Render the ML-optimized dashboard with institutional metrics"""
        # Clear Screen
        print("\033c", end="")

        # Calculate live metrics
        win_rate = self.get_win_rate()
        profit_factor = self.get_profit_factor()
        sharpe = self.get_sharpe_ratio()
        trades_per_hour = self.get_trades_per_hour()
        total_trades = self.winning_trades + self.losing_trades
        uptime = datetime.now() - self.start_time
        uptime_str = str(uptime).split('.')[0]

        # Header with ML branding
        print("\n" + "=" * 120)
        print(f"⚡ {self.title} | ML-OPTIMIZED v3.0 | {datetime.now().strftime('%H:%M:%S')} ⚡".center(120))
        print("=" * 120)

        # ML Performance Dashboard (Top Section)
        print("\n╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗")
        print("║                                          🤖 ML PERFORMANCE METRICS                                                    ║")
        print("╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣")

        # Row 1: P&L and Trade Stats
        pnl_color = "+" if self.total_pnl >= 0 else ""
        pnl_emoji = "🟢" if self.total_pnl >= 0 else "🔴"
        print(f"║  Daily P&L: {pnl_emoji} ${self.daily_pnl:>+10.2f}  |  Total P&L: ${self.total_pnl:>+10.2f}  |  Trades: {total_trades:>4}  ({self.winning_trades}W/{self.losing_trades}L)                    ║")

        # Row 2: Performance Metrics vs ML Targets
        win_rate_status = "✅" if win_rate >= self.ml_params['win_rate_target'] - 5 else "⚠️"
        pf_status = "✅" if profit_factor >= self.ml_params['profit_factor'] - 0.1 else "⚠️"
        sharpe_status = "✅" if sharpe >= self.ml_params['sharpe_target'] - 5 else "⚠️"

        print(f"║  {win_rate_status} Win Rate: {win_rate:>5.1f}% (target: {self.ml_params['win_rate_target']:.0f}%)  |  {pf_status} Profit Factor: {profit_factor:>5.2f} (target: {self.ml_params['profit_factor']:.2f})  |  {sharpe_status} Sharpe: {sharpe:>6.2f} (target: {self.ml_params['sharpe_target']:.1f})      ║")

        # Row 3: Risk Metrics
        dd_emoji = "🟢" if self.current_drawdown < 0.05 else "🟡" if self.current_drawdown < 0.10 else "🔴"
        print(f"║  {dd_emoji} Drawdown: {self.current_drawdown*100:>5.1f}% (Max: {self.max_drawdown*100:>5.1f}%)  |  Peak Equity: ${self.peak_equity:>+10.2f}  |  Frequency: {trades_per_hour:>5.1f} trades/hr                ║")

        # Row 4: ML Parameters in Use
        print(f"║  🎯 ML Params: {self.ml_params['profit_target']:.1f}% TP / {self.ml_params['stop_loss']:.1f}% SL / {self.ml_params['hold_time']}min Hold  |  Uptime: {uptime_str:<30}  ║")

        print("╚══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝\n")

        # Market Watchlist
        print("╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗")
        print("║                                              📊 MARKET WATCHLIST                                                      ║")
        print("╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣")
        print(f"║  {'SYMBOL':<8} │ {'PRICE':<10} │ {'MOMENTUM':<12} │ {'STATUS':<15} │ {'POSITION PnL':<40}  ║")
        print("╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣")

        # Show positions first, then watchlist
        priority_syms = list(self.positions.keys())
        remaining = [s for s in self.symbols if s not in priority_syms]
        display_list = priority_syms + remaining[:15-len(priority_syms)]

        for s in display_list:
            if s not in self.metrics: continue
            m = self.metrics[s]

            val_str = f"{m['metric']:>+6.2f}%"

            # Status with emojis
            status = m['status']
            if "SIGNAL" in status:
                status = f"🚨 {status}"
            elif "NEAR" in status:
                status = f"⚠️  {status}"
            elif "HOLDING" in status:
                status = f"📍 {status}"
            else:
                status = f"👀 {status}"

            # PnL display
            pnl_str = "-"
            if s in self.positions:
                p = self.positions[s]
                pnl = p['pnl']
                icon = "🟢" if pnl >= 0 else "🔴"
                pnl_str = f"{icon} ${pnl:>+8.2f} │ {p['side']:<4} {p['qty']:>3} @ ${p['entry']:>6.2f} → ${p['current']:>6.2f}"

            print(f"║  {s:<8} │ ${m['price']:<9.2f} │ {val_str:<12} │ {status:<25} │ {pnl_str:<40}  ║")

        print("╚══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝\n")

        # Activity Log
        print("╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗")
        print("║                                              📝 RECENT ACTIVITY                                                       ║")
        print("╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣")
        for log in self.logs:
            print(f"║  {log:<114}  ║")
        if not self.logs:
            print(f"║  {'No activity yet...':<114}  ║")
        print("╚══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝\n")
