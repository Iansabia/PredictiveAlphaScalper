#!/usr/bin/env python3
"""
LIVE CRYPTO SWING TRADER - INSTITUTIONAL GRADE
Strategy: 4H/Daily swing trading with RSI + Reversal logic.
Universe: Top 20 Liquid Crypto Pairs.
"""

import sys
import os
import argparse
import time
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'scripts', 'tools'))

from loguru import logger
from dotenv import load_dotenv

from src.alpha_trader.ui import TerminalDashboard
from src.config.universe import CRYPTO

import pandas as pd
import numpy as np

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

# Config
SYMBOLS = CRYPTO[:5]
CONFIG = {
    'target': 0.03,
    'stop': 0.02,
    'max_hours': 48,
    'rsi_oversold': 30,
    'rsi_overbought': 70
}

# Logging
logger.remove()
logger.add("logs/crypto_swing.log", rotation="10 MB", level="INFO")

@dataclass
class CryptoSignal:
    symbol: str
    confidence: float
    entry_reason: str
    price: float
    side: str
    target_pct: float
    stop_pct: float

@dataclass
class Position:
    symbol: str
    entry_price: float
    quantity: float
    side: str
    entry_time: datetime
    current_price: float = 0.0
    pnl: float = 0.0

class LiveCryptoSwingTrader:
    def __init__(self, paper: bool = True):
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper = paper
        
        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=paper)
        self.data_client = CryptoHistoricalDataClient(self.api_key, self.secret_key)
        
        self.dashboard = TerminalDashboard("PRO CRYPTO SWING TRADER", SYMBOLS)
        self.positions: Dict[str, Position] = {}
        self.cooldowns: Dict[str, datetime] = {}
        self.is_running = True

    def fetch_bars(self, symbol: str, hours: int = 200) -> pd.DataFrame:
        try:
            end = datetime.now()
            start = end - timedelta(hours=hours)
            req = CryptoBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Hour, start=start, end=end)
            df = self.data_client.get_crypto_bars(req).df
            if isinstance(df.index, pd.MultiIndex):
                # Handle multi-index if returned by Alpaca
                df = df.xs(symbol, level='symbol')
            return df.reset_index()
        except:
            return pd.DataFrame()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        close = df['close']
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        return df.fillna(0)

    def check_signal(self, df: pd.DataFrame, symbol: str) -> Optional[CryptoSignal]:
        if len(df) < 50: return None
        df = self.calculate_indicators(df)
        last = df.iloc[-1]
        
        rsi = last['rsi']
        price = last['close']
        
        # Dashboard Update
        status = "WAITING"
        if rsi < 30: status = "OVERSOLD"
        elif rsi > 70: status = "OVERBOUGHT"
        self.dashboard.update(symbol, price, rsi, "RSI", status)

        # 1. Long Reversal
        if rsi < CONFIG['rsi_oversold']:
            return CryptoSignal(symbol, 0.8, f"Oversold RSI {rsi:.0f}", price, 'long', CONFIG['target'], CONFIG['stop'])

        return None

    def enter_position(self, signal: CryptoSignal, position_size_usd: float) -> bool:
        qty = position_size_usd / signal.price
        try:
            req = MarketOrderRequest(symbol=signal.symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC)
            self.trading_client.submit_order(req)
            
            self.positions[signal.symbol] = Position(
                symbol=signal.symbol, entry_price=signal.price, quantity=qty, side='long',
                entry_time=datetime.now(), current_price=signal.price
            )
            self.dashboard.update_position(signal.symbol, qty, signal.price, signal.price, 'LONG')
            self.dashboard.log(f"OPEN {signal.symbol} LONG @ {signal.price}")
            return True
        except Exception as e:
            self.dashboard.log(f"Entry Failed {signal.symbol}: {e}")
            return False

    def check_exit(self, symbol: str, current_price: float):
        pos = self.positions[symbol]
        pnl_pct = (current_price - pos.entry_price) / pos.entry_price
        
        pos.current_price = current_price
        pos.pnl = (current_price - pos.entry_price) * pos.quantity
        self.dashboard.update_position(symbol, pos.quantity, pos.entry_price, current_price, 'LONG')

        if pnl_pct >= CONFIG['target']:
            self.close_position(symbol, "TARGET")
        elif pnl_pct <= -CONFIG['stop']:
            self.close_position(symbol, "STOP")
        elif (datetime.now() - pos.entry_time).total_seconds() >= CONFIG['max_hours'] * 3600:
             self.close_position(symbol, "TIMEOUT")

    def close_position(self, symbol: str, reason: str):
        try:
            self.trading_client.close_position(symbol)
            if symbol in self.positions:
                del self.positions[symbol]
            self.dashboard.update_position(symbol, 0, 0, 0, "")
            self.dashboard.log(f"{reason} {symbol}")
        except Exception as e:
            self.dashboard.log(f"Exit Failed {symbol}: {e}")

    def run(self, max_positions=5, position_size=500):
        while self.is_running:
            for symbol in SYMBOLS:
                df = self.fetch_bars(symbol, hours=100)
                if not df.empty:
                    # Update Price/RSI on Dashboard
                    signal = self.check_signal(df, symbol)
                    
                    # Manage existing
                    if symbol in self.positions:
                        self.check_exit(symbol, df.iloc[-1]['close'])
                        continue

                    # Enter new
                    if signal and len(self.positions) < max_positions:
                        if symbol not in self.cooldowns or datetime.now() > self.cooldowns[symbol]:
                            self.enter_position(signal, position_size)

            self.dashboard.display()
            time.sleep(10)

def main():
    trader = LiveCryptoSwingTrader(paper=True)
    try:
        trader.run()
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
