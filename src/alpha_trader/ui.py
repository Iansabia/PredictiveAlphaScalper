import os
import sys
import shutil
from datetime import datetime
from typing import Dict, List, Any

class TerminalDashboard:
    """
    Institutional-Grade TUI Dashboard.
    Renders real-time market data, signals, and positions in a clean table.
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

    def display(self):
        """Render the dashboard frame"""
        # Clear Screen using ANSI escape code (faster/smoother than os.system)
        print("\033c", end="")
        
        # Header
        print(f"\n⚡ {self.title} | {datetime.now().strftime('%H:%M:%S')} ⚡")
        print("=" * 100)
        
        # Main Table
        print(f"{'SYMBOL':<10} | {'PRICE':<10} | {'METRIC':<10} | {'STATUS':<15} | {'POSITION PnL':<15}")
        print("-" * 100)
        
        sorted_syms = sorted(self.symbols) # Sort specifically? or Keep order?
        # Let's keep original order if possible, or filtered by active
        
        # Filter: Only show active if universe is huge? 
        # For Top 50, we might want to paginate or only show active/hot.
        # For now, let's show ALL if < 20, else show top 20 by activity?
        # Simpler: Just show Top 15 + Active Positions
        
        priority_syms = list(self.positions.keys())
        remaining = [s for s in self.symbols if s not in priority_syms]
        display_list = priority_syms + remaining[:20-len(priority_syms)] # Show max 20 rows
        
        for s in display_list:
            if s not in self.metrics: continue
            m = self.metrics[s]
            
            # Format Metric (e.g. Z-Score or RSI)
            val = m['metric']
            val_str = f"{val:+.2f}"
            
            # Color Status
            status = m['status']
            if "SIGNAL" in status: status = f"🚨 {status}"
            elif "NEAR" in status: status = f"⚠️  {status}"
            
            # PnL
            pnl_str = "-"
            if s in self.positions:
                p = self.positions[s]
                icon = "🟢" if p['pnl'] >= 0 else "🔴"
                pnl_str = f"{icon} ${p['pnl']:+.2f}"
            
            print(f"{s:<10} | ${m['price']:<9.2f} | {val_str:<10} | {status:<15} | {pnl_str:<15}")
            
        print("=" * 100)
        
        # Active Positions Detail
        if self.positions:
            print(f"ACTIVE POSITIONS ({len(self.positions)})")
            for s, p in self.positions.items():
                print(f"  {s:<10} {p['side']:<5} {p['qty']:<8} @ ${p['entry']:.2f} -> ${p['current']:.2f}")
            print("-" * 100)

        # Recent Logs
        print("RECENT LOGS:")
        for log in self.logs:
            print(f"  {log}")
        print("=" * 100)
