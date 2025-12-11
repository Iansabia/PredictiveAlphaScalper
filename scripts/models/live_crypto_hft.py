#!/usr/bin/env python3
"""
LIVE CRYPTO HFT TRADING - 24/7 INSTITUTIONAL ENGINE
Adapts "Jane Street" Logic for Bitcoin/Ethereum:
1. Adaptive Order Flow Imbalance (OFI) on Tick Data.
2. Volatility-Adjusted Position Sizing (ATR).
3. 24/7 Execution Loop.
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
import alpha_core 

from src.alpha_trader.execution import AsyncExecutor
from src.alpha_trader.stream import DataStream
from src.alpha_trader.ui import TerminalDashboard
from src.config.universe import CRYPTO

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

# Config
# NOTE: Alpaca Free Plan has symbol limits (max 30 channels). 
# We slice to Top 5 Liquid Pairs to prevent "symbol limit exceeded (405)" errors.
SYMBOLS = CRYPTO[:5] 
MAX_POSITIONS = 5
TARGET_RISK_PER_TRADE = 25.0
MAX_POSITION_USD = 2500.0
OFI_WINDOW = 12             
Z_SCORE_THRESH = 2.5        

# Minimal logging to file, use Dashboard for stdout
logger.remove()
logger.add("logs/crypto_hft.log", rotation="10 MB", level="INFO")

@dataclass
class Position:
    symbol: str
    qty: float
    entry_price: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    unrealized_pnl: float = 0.0

class AsyncCryptoHFT:
    def __init__(self, paper: bool = True):
        self.executor = AsyncExecutor(paper=paper)
        self.stream = DataStream(paper=paper, active_channels=['crypto'])
        
        # Unified Dashboard
        self.dashboard = TerminalDashboard("RUST CORE HFT", SYMBOLS)
        
        self.data_client = CryptoHistoricalDataClient(
            os.getenv('ALPACA_API_KEY'), 
            os.getenv('ALPACA_SECRET_KEY')
        )

        # Initialize Rust Engines (One per symbol)
        self.rust_engines = {
            s: alpha_core.RustEngine(OFI_WINDOW, Z_SCORE_THRESH) 
            for s in SYMBOLS
        }
        
        self.positions: Dict[str, Position] = {}
        self.latest_quotes: Dict[str, dict] = {}
        self.order_flow_history: Dict[str, Deque[float]] = {s: deque(maxlen=OFI_WINDOW) for s in SYMBOLS}
        self.volatility_atr: Dict[str, float] = {s: 100.0 for s in SYMBOLS} 
        self.is_running = True

    async def update_volatility_map(self):
        while self.is_running:
            for symbol in SYMBOLS:
                try:
                    loop = asyncio.get_event_loop()
                    bars = await loop.run_in_executor(None, self._fetch_daily_bars, symbol)
                    if not bars.empty:
                        # ATR Calc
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
        req = CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end)
        return self.data_client.get_crypto_bars(req).df

    def get_position_size(self, symbol: str, price: float) -> float:
        atr = self.volatility_atr.get(symbol, 100.0)
        stop_dist = atr * 1.5
        qty = TARGET_RISK_PER_TRADE / stop_dist
        if qty * price > MAX_POSITION_USD:
            qty = MAX_POSITION_USD / price
        return round(qty, 4)

    async def handle_quote(self, quote):
        symbol = quote.symbol
        self.latest_quotes[symbol] = {'bid': quote.bid_price, 'ask': quote.ask_price, 'time': quote.timestamp}
        
        # RUST CORE EXECUTION (Microseconds)
        engine = self.rust_engines[symbol]
        
        # update state & get signal in one fast call
        signal = engine.process_quote(quote.bid_size, quote.ask_size)
        
        # update dashboard metrics
        mid_price = (quote.bid_price + quote.ask_price) / 2
        (ofi, z_score) = engine.get_metrics()
        
        status = "WATCHING"
        if signal != 0: status = "SIGNAL 🚀"
        elif abs(z_score) > Z_SCORE_THRESH * 0.8: status = "NEAR"
        
        self.dashboard.update(symbol, mid_price, z_score, "Z-SCORE", status)

        # Execute Signal if Valid
        if signal != 0:
            # We still do safety checks in Python (Spread, Position Limits)
            # but the Heavy Math is done.
            await self.check_adaptive_entry(symbol, mid_price, z_score, signal)

    async def handle_trade(self, trade):
        # We process signals on QUOTES now (faster), so trade updates are just for PnL tracking
        symbol = trade.symbol
        price = trade.price
        
        if symbol in self.positions:
            pos = self.positions[symbol]
            pos.current_price = price
            pos.unrealized_pnl = (price - pos.entry_price) * pos.qty if pos.side == 'long' else (pos.entry_price - price) * pos.qty
            self.dashboard.update_position(symbol, pos.qty, pos.entry_price, pos.current_price, pos.side)
            await self.manage_position(symbol, price)

    async def check_adaptive_entry(self, symbol, price, z_score, signal):
        # Signal is already computed by Rust (1: BUY, -1: SELL)
        if signal != 0:
            quote = self.latest_quotes.get(symbol)
            if not quote: return
            
            # Python Safety Checks (Spread, etc.)
            spread_pct = (quote['ask'] - quote['bid']) / quote['bid']
            if spread_pct > 0.002: return 
            
            qty = self.get_position_size(symbol, price)
            trigger_time = datetime.now()
            
            if signal == 1: # BUY
                await self.entry_order(symbol, OrderSide.BUY, qty, price, trigger_time, z_score)
            elif signal == -1: # SELL
                await self.entry_order(symbol, OrderSide.SELL, qty, price, trigger_time, z_score)

    async def entry_order(self, symbol, side, qty, price, trigger_time, score):
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.GTC)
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

    async def manage_position(self, symbol, current_price):
        pos = self.positions[symbol]
        atr = self.volatility_atr.get(symbol, 100.0)
        atr_pct = atr / pos.entry_price
        
        tp = max(0.004, atr_pct * 0.6)
        sl = max(0.002, atr_pct * 0.4)
        
        pnl_pct = (current_price - pos.entry_price) / pos.entry_price if pos.side == 'long' else (pos.entry_price - current_price) / pos.entry_price
            
        if pnl_pct >= tp:
            await self.executor.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "") # Remove
            self.dashboard.log(f"TP {symbol} +{pnl_pct:.2%}")
        elif pnl_pct <= -sl:
            await self.executor.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "")
            self.dashboard.log(f"SL {symbol} {pnl_pct:.2%}")
        elif (datetime.now() - pos.entry_time).total_seconds() > 600:
            await self.executor.close_position(symbol)
            del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "")
            self.dashboard.log(f"TIMEOUT {symbol}")

    async def initialize_prices(self):
        """Fetch initial snapshot so dashboard isn't empty"""
        self.dashboard.log("Fetching Initial Market Data...")
        try:
            # We can't fetch snapshot for ALL symbols at once easily in some SDK versions, 
            # but let's try or loop.
            # Alpaca CryptoSnapshot supports list of symbols? Yes usually.
            # But the SDK method is `get_crypto_snapshot(request)`
            from alpaca.data.requests import CryptoSnapshotRequest
            req = CryptoSnapshotRequest(symbol_or_symbols=SYMBOLS)
            
            # This is a synchronous call, run in executor to not block
            loop = asyncio.get_event_loop()
            snapshots = await loop.run_in_executor(None, self.data_client.get_crypto_snapshot, req)
            
            for symbol, snapshot in snapshots.items():
                if snapshot.latest_quote:
                    price = (snapshot.latest_quote.bid_price + snapshot.latest_quote.ask_price) / 2
                    self.dashboard.update(symbol, price, 0.0, "Z-SCORE", "CONNECTED")
                    # Seed Rust Engine? No, needs history.
            
            self.dashboard.log("Initial Data Loaded.")
            
        except Exception as e:
            self.dashboard.log(f"Init Data Failed: {e}")

    async def run(self):
        asyncio.create_task(self.update_volatility_map())
        await self.initialize_prices() # Pre-fill UI
        
        await self.stream.subscribe_crypto_quotes(SYMBOLS, self.handle_quote)
        await self.stream.subscribe_crypto_trades(SYMBOLS, self.handle_trade)
        await self.stream.start()
        
        while self.is_running:
            self.dashboard.display()
            await asyncio.sleep(0.5)

def main():
    trader = AsyncCryptoHFT(paper=True)
    try:
        asyncio.run(trader.run())
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
