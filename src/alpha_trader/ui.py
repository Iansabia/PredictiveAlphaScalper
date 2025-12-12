"""
RICH-BASED TERMINAL DASHBOARD v4.0
==================================
Professional trading dashboard with in-place updates (no scrolling).
Uses Rich library's Live display for flicker-free rendering.

Features:
- In-place terminal updates (no screen clearing)
- Pattern recognition metrics (signal bars, proximity gauges)
- Strategy-specific layouts (HFT vs Swing)
- Win/loss streak tracking
- AdaptiveMonitor integration
"""

import os
import sys
import shutil
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import deque
from enum import Enum

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.console import Console, Group
from rich.style import Style
from rich import box


class StrategyType(Enum):
    """Strategy types for dashboard layout customization"""
    OPTIONS_SCALPER = "OPTIONS"
    CRYPTO_HFT = "CRYPTO_HFT"
    STOCK_HFT = "STOCK_HFT"
    CRYPTO_SWING = "CRYPTO_SWING"
    STOCK_SWING = "STOCK_SWING"


class TerminalDashboard:
    """
    Rich-based terminal dashboard with in-place updates.
    No more screen clearing or scrolling!
    """

    def __init__(self, title: str, symbols: List[str], strategy_type: str = "HFT"):
        self.title = title
        self.symbols = symbols
        self.strategy_type = strategy_type

        # Determine if HFT or Swing based on strategy_type string
        self.is_hft = "HFT" in strategy_type.upper() or "SCALP" in strategy_type.upper() or "OPTIONS" in strategy_type.upper()

        # Market data tracking
        self.metrics: Dict[str, Dict[str, Any]] = {
            s: {
                'price': 0.0,
                'metric': 0.0,
                'metric_name': 'METRIC',
                'status': 'WAITING',
                'volume_ratio': 1.0,
                'momentum': 0.0,
                'signal_strength': 0.0,
                'entry_proximity': 0.0,
            }
            for s in symbols
        }

        # Position tracking
        self.positions: Dict[str, Dict[str, Any]] = {}

        # Activity log
        self.logs: deque = deque(maxlen=10)

        # Performance tracking
        self.start_time = datetime.now()
        self.total_pnl = 0.0
        self.daily_pnl = 0.0
        self.winning_trades = 0
        self.losing_trades = 0
        self.largest_win = 0.0
        self.largest_loss = 0.0
        self.trade_history = deque(maxlen=100)
        self.equity_curve = deque(maxlen=1000)

        # Streak tracking
        self.current_streak = 0  # Positive = wins, negative = losses
        self.max_win_streak = 0
        self.max_loss_streak = 0
        self.last_trade_time: Optional[datetime] = None

        # Risk metrics
        self.peak_equity = 0.0
        self.current_drawdown = 0.0
        self.max_drawdown = 0.0

        # ML params display
        self.ml_params = {
            'profit_target': 17.1,
            'stop_loss': 9.5,
            'hold_time': 19,
            'profit_factor': 1.19,
            'sharpe_target': 21.36,
            'win_rate_target': 50.0
        }

        # Adaptive monitor reference
        self.monitor = None

        # Rich console and live display
        self.console = Console()
        self.live: Optional[Live] = None
        self.active = True

    def __enter__(self):
        """Context manager start - begins Live display"""
        self.live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=2,
            transient=False
        )
        self.live.start()
        return self

    def __exit__(self, *args):
        """Context manager end - stops Live display"""
        if self.live:
            self.live.stop()

    def start(self):
        """Start the live display (alternative to context manager)"""
        self.live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=2,
            transient=False
        )
        self.live.start()

    def stop(self):
        """Stop the live display"""
        if self.live:
            self.live.stop()

    def set_monitor(self, monitor):
        """Attach adaptive monitor for metrics display"""
        self.monitor = monitor

    def update(self, symbol: str, price: float, metric: float, metric_name: str = "METRIC", status: str = "WAITING"):
        """Update market data for a symbol"""
        if symbol in self.metrics:
            self.metrics[symbol]['price'] = price
            self.metrics[symbol]['metric'] = metric
            self.metrics[symbol]['metric_name'] = metric_name
            self.metrics[symbol]['status'] = status

    def update_extended(self, symbol: str, **kwargs):
        """Update extended metrics for pattern recognition"""
        if symbol in self.metrics:
            for key, value in kwargs.items():
                if key in self.metrics[symbol]:
                    self.metrics[symbol][key] = value

    def update_position(self, symbol: str, qty: float, entry_price: float, current_price: float, side: str):
        """Update or add a position"""
        if qty == 0:
            if symbol in self.positions:
                del self.positions[symbol]
        else:
            pnl = (current_price - entry_price) * qty if side.lower() == 'long' else (entry_price - current_price) * qty
            pnl_pct = ((current_price / entry_price) - 1) * 100 if side.lower() == 'long' else ((entry_price / current_price) - 1) * 100

            self.positions[symbol] = {
                'qty': qty,
                'entry': entry_price,
                'current': current_price,
                'side': side.upper(),
                'pnl': pnl,
                'pnl_pct': pnl_pct,
                'entry_time': self.positions.get(symbol, {}).get('entry_time', datetime.now()),
                'tp_proximity': 0.0,
                'sl_proximity': 0.0,
            }

    def update_position_proximity(self, symbol: str, tp_proximity: float, sl_proximity: float):
        """Update position exit proximity gauges"""
        if symbol in self.positions:
            self.positions[symbol]['tp_proximity'] = tp_proximity
            self.positions[symbol]['sl_proximity'] = sl_proximity

    def log(self, message: str):
        """Add a log message to the rolling window"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"{timestamp} | {message}")

    def record_trade(self, symbol: str, pnl: float, exit_reason: str):
        """Record a completed trade for performance metrics"""
        self.trade_history.append(pnl)
        self.total_pnl += pnl
        self.daily_pnl += pnl
        self.last_trade_time = datetime.now()

        if pnl > 0:
            self.winning_trades += 1
            if pnl > self.largest_win:
                self.largest_win = pnl
            # Update streak
            if self.current_streak >= 0:
                self.current_streak += 1
            else:
                self.current_streak = 1
            self.max_win_streak = max(self.max_win_streak, self.current_streak)
        else:
            self.losing_trades += 1
            if pnl < self.largest_loss:
                self.largest_loss = pnl
            # Update streak
            if self.current_streak <= 0:
                self.current_streak -= 1
            else:
                self.current_streak = -1
            self.max_loss_streak = max(self.max_loss_streak, abs(self.current_streak))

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
            mean_return = sum(returns) / len(returns)
            variance = sum((x - mean_return) ** 2 for x in returns) / len(returns)
            std_return = variance ** 0.5
            sqrt_factor = (252 * 20) ** 0.5

        if std_return == 0:
            return 0.0

        sharpe = (mean_return / std_return) * sqrt_factor
        return sharpe

    def get_trades_per_hour(self) -> float:
        """Calculate current trading frequency"""
        elapsed_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        total_trades = self.winning_trades + self.losing_trades
        return total_trades / elapsed_hours if elapsed_hours > 0 else 0.0

    def display(self):
        """Update the live display"""
        if self.live:
            self.live.update(self._render())

    def _render(self) -> Layout:
        """Render the complete dashboard layout"""
        layout = Layout()

        # Main structure: header, body, footer
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=8)
        )

        # Body split: watchlist | positions + performance
        layout["body"].split_row(
            Layout(name="watchlist", ratio=3),
            Layout(name="right_panel", ratio=2)
        )

        layout["right_panel"].split_column(
            Layout(name="positions", ratio=1),
            Layout(name="performance", ratio=1)
        )

        # Render each section
        layout["header"].update(self._render_header())
        layout["watchlist"].update(self._render_watchlist())
        layout["positions"].update(self._render_positions())
        layout["performance"].update(self._render_performance())
        layout["footer"].update(self._render_activity())

        return layout

    def _render_header(self) -> Panel:
        """Render dashboard header"""
        now = datetime.now()
        uptime = now - self.start_time
        uptime_str = str(uptime).split('.')[0]

        header = Text()
        header.append(f" {self.title} ", style="bold white on blue")
        header.append(f" | ")
        header.append(f"{now.strftime('%H:%M:%S')}", style="cyan")
        header.append(f" | P&L: ")

        pnl_style = "bold green" if self.total_pnl >= 0 else "bold red"
        header.append(f"${self.total_pnl:+.2f}", style=pnl_style)

        header.append(f" | Trades: {self.winning_trades + self.losing_trades}")
        header.append(f" ({self.winning_trades}W/{self.losing_trades}L)")

        header.append(f" | WR: ")
        wr = self.get_win_rate()
        wr_style = "green" if wr >= 50 else "red"
        header.append(f"{wr:.1f}%", style=wr_style)

        # Streak indicator
        if self.current_streak > 0:
            header.append(f" | ")
            header.append(f"W{self.current_streak}", style="bold green")
        elif self.current_streak < 0:
            header.append(f" | ")
            header.append(f"L{abs(self.current_streak)}", style="bold red")

        # Time since last trade
        if self.last_trade_time:
            since_trade = (now - self.last_trade_time).total_seconds()
            if since_trade < 60:
                header.append(f" | Last: {since_trade:.0f}s ago")
            elif since_trade < 3600:
                header.append(f" | Last: {since_trade/60:.1f}m ago")
            else:
                header.append(f" | Last: {since_trade/3600:.1f}h ago")

        header.append(f" | Up: {uptime_str}")

        return Panel(header, box=box.MINIMAL, style="white")

    def _render_watchlist(self) -> Panel:
        """Render market watchlist with pattern recognition metrics"""
        table = Table(
            box=box.ROUNDED,
            expand=True,
            header_style="bold cyan",
            border_style="blue"
        )

        # Columns based on strategy type
        table.add_column("Symbol", width=8, style="bold")
        table.add_column("Price", width=10, justify="right")
        table.add_column("Signal", width=7, justify="center")

        if self.is_hft:
            table.add_column("Z/Mom", width=8, justify="right")
        else:
            table.add_column("RSI", width=6, justify="right")

        table.add_column("Vol", width=5, justify="right")
        table.add_column("Mom", width=8, justify="right")
        table.add_column("Status", width=12)
        table.add_column("Prox", width=5)

        # Sort: positions first, then by signal strength
        sorted_symbols = sorted(
            self.symbols,
            key=lambda s: (
                s not in self.positions,
                -abs(self.metrics.get(s, {}).get('signal_strength', 0))
            )
        )

        for symbol in sorted_symbols[:15]:
            if symbol not in self.metrics:
                continue
            m = self.metrics[symbol]

            # Price with styling
            price_str = f"${m['price']:.2f}" if m['price'] < 1000 else f"${m['price']:.0f}"

            # Signal strength bar
            signal_bar = self._signal_bar(m.get('signal_strength', 0))

            # Primary indicator (Z-score or RSI)
            metric_val = m['metric']
            if self.is_hft:
                # Z-score coloring
                if metric_val > 2:
                    metric_style = "bold green"
                elif metric_val > 1.5:
                    metric_style = "green"
                elif metric_val < -2:
                    metric_style = "bold red"
                elif metric_val < -1.5:
                    metric_style = "red"
                else:
                    metric_style = "white"
                metric_str = f"[{metric_style}]{metric_val:+.2f}[/]"
            else:
                # RSI coloring
                if metric_val < 30:
                    metric_style = "bold green"
                elif metric_val < 40:
                    metric_style = "green"
                elif metric_val > 70:
                    metric_style = "bold red"
                elif metric_val > 60:
                    metric_style = "red"
                else:
                    metric_style = "white"
                metric_str = f"[{metric_style}]{metric_val:.0f}[/]"

            # Volume ratio
            vol_ratio = m.get('volume_ratio', 1.0)
            vol_style = "yellow" if vol_ratio > 1.5 else "white"
            vol_str = f"[{vol_style}]{vol_ratio:.1f}x[/]"

            # Momentum with arrow
            mom = m.get('momentum', 0)
            if mom > 0:
                mom_str = f"[green]^{mom:+.2f}%[/]"
            elif mom < 0:
                mom_str = f"[red]v{mom:+.2f}%[/]"
            else:
                mom_str = f"[dim]{mom:+.2f}%[/]"

            # Status styling
            status = m['status']
            status_text = self._style_status(status)

            # Entry proximity
            prox = m.get('entry_proximity', 0)
            prox_bar = self._proximity_bar(prox)

            # Highlight if has position
            sym_style = "bold cyan" if symbol in self.positions else ""

            table.add_row(
                f"[{sym_style}]{symbol}[/]" if sym_style else symbol,
                price_str,
                signal_bar,
                metric_str,
                vol_str,
                mom_str,
                status_text,
                prox_bar
            )

        return Panel(table, title="Market Watchlist", box=box.ROUNDED, border_style="blue")

    def _render_positions(self) -> Panel:
        """Render active positions with exit proximity"""
        if not self.positions:
            return Panel(
                Text("No active positions", style="dim", justify="center"),
                title="Positions",
                box=box.ROUNDED,
                border_style="cyan"
            )

        table = Table(box=box.SIMPLE, expand=True, header_style="bold")
        table.add_column("Sym", width=6)
        table.add_column("Side", width=5)
        table.add_column("P&L", width=14, justify="right")
        table.add_column("Hold", width=6, justify="right")
        table.add_column("TP", width=5)
        table.add_column("SL", width=5)

        for symbol, pos in self.positions.items():
            pnl_style = "green" if pos['pnl'] >= 0 else "red"
            pnl_str = f"[{pnl_style}]${pos['pnl']:+.2f} ({pos['pnl_pct']:+.1f}%)[/]"

            # Hold time
            entry_time = pos.get('entry_time', datetime.now())
            hold_secs = (datetime.now() - entry_time).total_seconds()
            if hold_secs < 60:
                hold_str = f"{hold_secs:.0f}s"
            elif hold_secs < 3600:
                hold_str = f"{hold_secs/60:.1f}m"
            else:
                hold_str = f"{hold_secs/3600:.1f}h"

            # TP/SL proximity bars
            tp_bar = self._exit_bar(pos.get('tp_proximity', 0), "green")
            sl_bar = self._exit_bar(pos.get('sl_proximity', 0), "red")

            side_style = "green" if pos['side'] == 'LONG' else "red"

            table.add_row(
                f"[bold]{symbol}[/]",
                f"[{side_style}]{pos['side'][:4]}[/]",
                pnl_str,
                hold_str,
                tp_bar,
                sl_bar
            )

        return Panel(table, title="Positions", box=box.ROUNDED, border_style="cyan")

    def _render_performance(self) -> Panel:
        """Render performance metrics and adaptive monitor"""
        lines = []

        # Performance metrics
        pf = self.get_profit_factor()
        sharpe = self.get_sharpe_ratio()
        tph = self.get_trades_per_hour()

        # Row 1: Key metrics
        line1 = Text()
        line1.append("PF: ")
        pf_style = "green" if pf >= 1.0 else "red"
        line1.append(f"{pf:.2f}", style=pf_style)
        line1.append(" | Sharpe: ")
        sharpe_style = "green" if sharpe >= 1.0 else "yellow" if sharpe >= 0 else "red"
        line1.append(f"{sharpe:.1f}", style=sharpe_style)
        line1.append(f" | {tph:.1f}/hr")
        lines.append(line1)

        # Row 2: Drawdown
        line2 = Text()
        dd_style = "green" if self.current_drawdown < 0.03 else "yellow" if self.current_drawdown < 0.05 else "red"
        line2.append("DD: ")
        line2.append(f"{self.current_drawdown*100:.1f}%", style=dd_style)
        line2.append(f" (max: {self.max_drawdown*100:.1f}%)")
        lines.append(line2)

        # Row 3: Streaks
        line3 = Text()
        line3.append(f"Best W: {self.max_win_streak} | Worst L: {self.max_loss_streak}")
        lines.append(line3)

        # Adaptive monitor metrics if available
        if self.monitor:
            lines.append(Text(""))
            lines.append(Text("--- Adaptive ---", style="dim"))

            try:
                stats = self.monitor.stats

                err_line = Text()
                err_rate = stats.error_rate if hasattr(stats, 'error_rate') else 0
                err_style = "green" if err_rate < 0.03 else "red"
                err_line.append("Err: ")
                err_line.append(f"{err_rate*100:.1f}%", style=err_style)

                timeout_rate = stats.timeout_rate if hasattr(stats, 'timeout_rate') else 0
                timeout_style = "green" if timeout_rate < 0.30 else "yellow"
                err_line.append(" | TO: ")
                err_line.append(f"{timeout_rate*100:.0f}%", style=timeout_style)
                lines.append(err_line)

                hold_line = Text()
                min_hold = self.monitor.get_current_min_hold_seconds() if hasattr(self.monitor, 'get_current_min_hold_seconds') else 15
                hold_line.append(f"MinHold: {min_hold}s")
                lines.append(hold_line)
            except Exception:
                pass

        content = Group(*lines)
        return Panel(content, title="Performance", box=box.ROUNDED, border_style="green")

    def _render_activity(self) -> Panel:
        """Render activity log"""
        log_text = Text()
        for entry in list(self.logs)[-6:]:
            log_text.append(entry + "\n", style="dim")

        if not self.logs:
            log_text.append("No activity yet...", style="dim")

        return Panel(log_text, title="Activity Log", box=box.ROUNDED, border_style="dim")

    def _signal_bar(self, strength: float) -> Text:
        """Create visual signal strength bar (-1 to +1)"""
        text = Text()

        # Normalize to 0-5 range
        normalized = int((strength + 1) / 2 * 5)
        normalized = max(0, min(5, normalized))

        if strength > 0.5:
            style = "bold green"
            char = ">"
        elif strength > 0:
            style = "green"
            char = ">"
        elif strength > -0.5:
            style = "yellow"
            char = "-"
        else:
            style = "red"
            char = "<"

        text.append(char * normalized, style=style)
        text.append("-" * (5 - normalized), style="dim")
        return text

    def _proximity_bar(self, proximity: float) -> Text:
        """Create entry proximity bar (0 to 1)"""
        text = Text()
        filled = int(proximity * 4)
        filled = max(0, min(4, filled))

        if proximity >= 0.8:
            style = "bold yellow"
        elif proximity >= 0.5:
            style = "yellow"
        else:
            style = "dim"

        text.append("*" * filled, style=style)
        text.append("." * (4 - filled), style="dim")
        return text

    def _exit_bar(self, proximity: float, color: str) -> Text:
        """Create exit proximity bar for TP/SL"""
        text = Text()
        filled = int(proximity * 4)
        filled = max(0, min(4, filled))

        text.append("|" * filled, style=f"bold {color}")
        text.append("." * (4 - filled), style="dim")
        return text

    def _style_status(self, status: str) -> Text:
        """Style status text with appropriate colors"""
        text = Text()
        status_upper = status.upper()

        if "SIGNAL" in status_upper:
            text.append(status, style="bold green reverse")
        elif "NEAR" in status_upper:
            text.append(status, style="yellow")
        elif "HOLD" in status_upper:
            text.append(status, style="cyan")
        elif "OVER" in status_upper and "SOLD" in status_upper:
            text.append(status, style="bold green")
        elif "OVER" in status_upper and "BOUGHT" in status_upper:
            text.append(status, style="bold red")
        else:
            text.append(status, style="dim")

        return text
