#!/usr/bin/env python3
"""
LIVE QUANT HFT TRADING - STOCK MARKET (INSTITUTIONAL)
Running "Jane Street" Logic:
1. Adaptive Order Flow Imbalance (OFI).
2. Volatility-Adjusted Position Sizing.
3. Market Hours Execution.
"""

import sys
import os
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Deque
from dataclasses import dataclass
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.execution import AsyncExecutor
from src.alpha_trader.stream import DataStream
from src.alpha_trader.ui import TerminalDashboard
from src.config.universe import STOCKS

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

# Config
# NOTE: Sliced to Top 10 to avoid Alpaca Free Plan API limits (405 error).
SYMBOLS = STOCKS[:10] 
MAX_POSITIONS = 5
TARGET_RISK_PER_TRADE = 50.0 # Higher risk for stocks
MAX_POSITION_USD = 5000.0
OFI_WINDOW = 50             
Z_SCORE_THRESH = 2.0        # Stricter for stocks

# Logging
logger.remove()
logger.add("logs/stock_hft.log", rotation="10 MB", level="INFO")

@dataclass
class Position:
    symbol: str
    qty: float
    entry_price: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0

class AsyncQuantHFT:
    def __init__(self, paper: bool = True):
        self.executor = AsyncExecutor(paper=paper)
        # Only open Stock stream to avoid connection limits
        self.stream = DataStream(paper=True, active_channels=['stock'])
        self.dashboard = TerminalDashboard("PRO STOCK HFT ENGINE", SYMBOLS)
        
        # Sync client for ATR lookup
        self.data_client = StockHistoricalDataClient(
            os.getenv('ALPACA_API_KEY'), 
            os.getenv('ALPACA_SECRET_KEY')
        )
        
        self.positions: Dict[str, Position] = {}
        self.latest_quotes: Dict[str, dict] = {}
        
        # Adaptive State
        self.order_flow_history: Dict[str, Deque[float]] = {s: deque(maxlen=OFI_WINDOW) for s in SYMBOLS}
        self.volatility_atr: Dict[str, float] = {s: 2.0 for s in SYMBOLS} 
        
        self.is_running = True

    async def update_volatility_map(self):
        while self.is_running:
            for symbol in SYMBOLS:
                try:
                    # Run sync blocking call in thread
                    loop = asyncio.get_event_loop()
                    bars = await loop.run_in_executor(None, self._fetch_daily_bars, symbol)
                    
                    if not bars.empty:
                        # Simple ATR(14) calculation
                        high_low = bars['high'] - bars['low']
                        high_close = np.abs(bars['high'] - bars['close'].shift())
                        low_close = np.abs(bars['low'] - bars['close'].shift())
                        ranges = pd.concat([high_low, high_close, low_close], axis=1)
                        true_range = np.max(ranges, axis=1)
                        atr = true_range.rolling(14).mean().iloc[-1]
                        
                        self.volatility_atr[symbol] = max(0.01, atr)
                        
                except Exception:
                    pass
            
            await asyncio.sleep(3600)

    def _fetch_daily_bars(self, symbol) -> pd.DataFrame:
        end = datetime.now()
        start = end - timedelta(days=30)
        req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
        return self.data_client.get_stock_bars(req).df

    def get_position_size(self, symbol: str, price: float) -> int:
        """
        Kelly-Lite: Volatility Adjusted Sizing.
        Risk $50 per trade based on ATR.
        Example: ATR=$2.00 -> Stop roughly ~2.00 away. 
        Size = $50 / $2.00 = 25 shares.
        Value = 25 * Price. Cap at MAX_POSITION_USD.
        """
        atr = self.volatility_atr.get(symbol, 2.0)
        estimated_stop_dist = atr * 1.5 # 1.5 ATR Stop
        
        qty = TARGET_RISK_PER_TRADE / estimated_stop_dist
        
        # Clip max size
        total_val = qty * price
        if total_val > MAX_POSITION_USD:
            qty = MAX_POSITION_USD / price
            
        return max(1, int(qty)) # Stocks must be int usually, unless fractional allowed. HFT implies frequent, int is safer for simple logic.

    async def handle_quote(self, quote):
        """Handle real-time quote updates - Build Order Flow History"""
        symbol = quote.symbol
        self.latest_quotes[symbol] = {
            'bid': quote.bid_price, 'ask': quote.ask_price, 'time': quote.timestamp
        }

        # Calculate Spot Imbalance
        total_size = quote.bid_size + quote.ask_size
        if total_size > 0:
            # Normalized (-1 to 1) Imbalance
            # (Bid - Ask) / Total
            imbalance = (quote.bid_size - quote.ask_size) / total_size
            self.order_flow_history[symbol].append(imbalance)

    async def handle_trade(self, trade):
        """Handle Tick - Trigger Adaptive Logic"""
        symbol = trade.symbol
        price = trade.price
        
        # Metrics
        z_score = 0.0
        ofi = 0.0
        history = self.order_flow_history[symbol]
        if len(history) >= OFI_WINDOW:
            vals = np.array(history)
            mean = np.mean(vals)
            std = np.std(vals)
            ofi = vals[-1]
            if std > 0:
                z_score = (ofi - mean) / std

        # Status Logic
        status = "WAITING"
        if abs(z_score) > Z_SCORE_THRESH: status = "SIGNAL"
        elif abs(z_score) > Z_SCORE_THRESH * 0.8: status = "NEAR"

        # Update Dashboard
        self.dashboard.update(symbol, price, z_score, "Z-SCORE", status)
        
        # 1. Manage Positions (Stop Loss / Take Profit via AsyncExecutor)
        if symbol in self.positions:
            pos = self.positions[symbol]
            pos.current_price = price
            pos.unrealized_pnl = (price - pos.entry_price) * pos.qty if pos.side == 'long' else (pos.entry_price - price) * pos.qty
            self.dashboard.update_position(symbol, pos.qty, pos.entry_price, pos.current_price, pos.side)
            await self.manage_position(symbol, price)
            return
            
        # 2. Check Signals (If we have room)
        if len(self.positions) < MAX_POSITIONS:
            await self.check_adaptive_entry(symbol, price, z_score)

    async def check_adaptive_entry(self, symbol: str, price: float, z_score: float):
        """Z-Score Adaptive Entry Logic"""
        if abs(z_score) > Z_SCORE_THRESH:
            quote = self.latest_quotes.get(symbol)
            if not quote: return
            
            # Additional Filter: Spread check (Tight for Stocks: 5bps)
            spread_pct = (quote['ask'] - quote['bid']) / quote['bid']
            if spread_pct > 0.0005: return 
            
            qty = self.get_position_size(symbol, price)
            
            trigger_time = datetime.now() # Capture Trigger Time for Latency check
            if z_score > Z_SCORE_THRESH: # Buy Signal
                await self.entry_order(symbol, OrderSide.BUY, qty, price, trigger_time, z_score)
            elif z_score < -Z_SCORE_THRESH: # Sell Signal
                await self.entry_order(symbol, OrderSide.SELL, qty, price, trigger_time, z_score)

    async def entry_order(self, symbol: str, side: OrderSide, qty: int, price: float, trigger_time: datetime, score: float):
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
        order = await self.executor.submit_order(req, trigger_time=trigger_time)
        
        if order:
            new_pos = Position(
                symbol=symbol, qty=qty, entry_price=price, 
                side='long' if side == OrderSide.BUY else 'short',
                entry_time=datetime.now(), current_price=price
            )
            self.positions[symbol] = new_pos
            self.dashboard.update_position(symbol, qty, price, price, side.value)
            self.dashboard.log(f"OPEN {symbol} {side} @ {price}")

    async def manage_position(self, symbol: str, current_price: float):
        """Risk Management"""
        pos = self.positions[symbol]
        atr = self.volatility_atr.get(symbol, 2.0)
        
        # Dynamic Targets based on ATR
        # Stop = 1.5 ATR (calculated at sizing)
        # Target = 2.0 ATR (Scalp)
        # Convert ATR to % of price
        atr_pct = atr / pos.entry_price
        
        take_profit = atr_pct * 0.5  # Quick Scalp (0.5 ATR)
        stop_loss = atr_pct * 0.3    # Tight Stop (0.3 ATR) - HFT style
        
        # Or enforce absolute min/max
        take_profit = max(0.003, take_profit) # Min 0.3%
        stop_loss = max(0.0015, stop_loss)    # Min 0.15%
        
        if pos.side == 'long':
            pnl_pct = (current_price - pos.entry_price) / pos.entry_price
        else:
            pnl_pct = (pos.entry_price - current_price) / pos.entry_price
            
        if pnl_pct >= take_profit:
            await self.executor.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "") 
            self.dashboard.log(f"TP {symbol} +{pnl_pct:.2%}")
        elif pnl_pct <= -stop_loss:
            await self.executor.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "")
            self.dashboard.log(f"SL {symbol} {pnl_pct:.2%}")
        elif (datetime.now() - pos.entry_time).total_seconds() > 180: # 3 min max hold
            await self.executor.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "")
            self.dashboard.log(f"TIMEOUT {symbol}")

    async def run(self):
        asyncio.create_task(self.update_volatility_map())
        
        # Connect Streams
        await self.stream.subscribe_stock_quotes(SYMBOLS, self.handle_quote)
        await self.stream.subscribe_stock_trades(SYMBOLS, self.handle_trade)
        
        await self.stream.start()
        
        while self.is_running:
            self.dashboard.display()
            await asyncio.sleep(0.5)

def main():
    trader = AsyncQuantHFT(paper=True)
    try:
        asyncio.run(trader.run())
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
