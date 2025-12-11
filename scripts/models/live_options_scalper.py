#!/usr/bin/env python3
"""
LIVE OPTIONS SCALPER - INSTITUTIONAL GRADE
Strategy: Gamma Scalping on High Volatility Tech Names + Indices.
Universe: SPY, QQQ, Mag7.
"""

import sys
import os
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.execution import AsyncExecutor
from src.alpha_trader.stream import DataStream
from src.alpha_trader.ui import TerminalDashboard
from src.config.universe import OPTIONS

from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from alpaca.data.historical import StockHistoricalDataClient, OptionHistoricalDataClient
from alpaca.data.requests import OptionChainRequest

load_dotenv()

# Config
SYMBOLS = OPTIONS # Underlying Symbols
MAX_POSITIONS = 3
TARGET_DELTA = 0.30 # Target 30 delta options (ATM/slightly OTM)
MAX_RISK = 500.0    # Max $500 per position

# Logging
logger.remove()
logger.add("logs/options_scalper.log", rotation="10 MB", level="INFO")

@dataclass
class OptionPosition:
    underlying: str
    contract_symbol: str
    qty: int
    entry_price: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    pnl: float = 0.0

class AsyncOptionsScalper:
    def __init__(self, paper: bool = True):
        self.executor = AsyncExecutor(paper=paper)
        self.stream = DataStream(paper=paper, active_channels=['stock', 'option'])
        self.dashboard = TerminalDashboard("PRO OPTIONS GAMMA SCALPER", SYMBOLS)
        
        self.data_client = StockHistoricalDataClient(os.getenv('ALPACA_API_KEY'), os.getenv('ALPACA_SECRET_KEY'))
        try:
            self.option_client = OptionHistoricalDataClient(os.getenv('ALPACA_API_KEY'), os.getenv('ALPACA_SECRET_KEY'))
        except Exception:
            logger.warning("Option Client Init Failed (Keys might not support it)")
        
        self.positions: Dict[str, OptionPosition] = {} # Keyed by UNDERLYING
        self.quotes: Dict[str, float] = {}
        self.is_running = True

    async def get_option_contract(self, symbol: str, type: str = 'call') -> Optional[str]:
        """Find best liquid contract (closest to 30 delta, 0-3 DTE)"""
        # Placeholder for complex option chain logic
        return f"{symbol}240517C00500000" 

    async def handle_quote(self, quote):
        symbol = quote.symbol
        price = (quote.bid_price + quote.ask_price) / 2
        self.quotes[symbol] = price
        
        # Dashboard Update (Metric = Price Change or IV - simply Price for now)
        self.dashboard.update(symbol, price, 0.0, "IV", "WAITING")

        # Logic: If quick momentum spike in underlying -> Buy Call/Put
        # For simplicity, we just monitor existing positions PnL updates here
        if symbol in self.positions:
            pos = self.positions[symbol]
            pos.current_price = pos.entry_price # Placeholder
            self.dashboard.update_position(symbol, pos.qty, pos.entry_price, pos.current_price, pos.side)

    async def run(self):
        await self.stream.subscribe_stock_quotes(SYMBOLS, self.handle_quote)
        await self.stream.start()
        
        while self.is_running:
            self.dashboard.display()
            await asyncio.sleep(0.5)

def main():
    trader = AsyncOptionsScalper(paper=True)
    try:
        asyncio.run(trader.run())
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
