#!/usr/bin/env python3
"""
HFT TICK-LEVEL BACKTESTER
Replays historical Trades & Quotes to validate Order Flow Imbalance logic.
"""

import sys
import os
import asyncio
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Deque
from collections import deque
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from loguru import logger
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockTradesRequest, StockQuotesRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

# Simulation Config
SPREAD_PENALTY = 0.0001 # $0.01 slippage/spread per trade
LATENCY_MS = 50         # 50ms simulated latency
OFI_WINDOW = 50
Z_SCORE_THRESH = 2.0

logger.remove()
logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>", level="INFO")

@dataclass
class TradeResult:
    entry_time: datetime
    exit_time: datetime
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    qty: int
    pnl: float

class HFTBacktester:
    def __init__(self, symbol: str, days: int = 1):
        self.symbol = symbol
        self.client = StockHistoricalDataClient(
            os.getenv('ALPACA_API_KEY'),
            os.getenv('ALPACA_SECRET_KEY')
        )
        self.start_dt = datetime.now() - timedelta(days=days)
        self.end_dt = datetime.now() - timedelta(minutes=15) # Delay for data availability
        
        # State
        self.order_flow = deque(maxlen=OFI_WINDOW)
        self.position = None # Current position
        self.trades: List[TradeResult] = []
        self.equity = 10000.0
        
        # Data
        self.quotes = []
        self.trades_data = []

    def load_data(self):
        logger.info(f"📥 Loading Data for {self.symbol}...")
        
        # 1. Quotes (for Order Flow)
        req_q = StockQuotesRequest(symbol_or_symbols=self.symbol, start=self.start_dt, end=self.end_dt, limit=10000)
        self.quotes = self.client.get_stock_quotes(req_q).df
        if self.quotes.empty:
            logger.error("No Quote Data Found")
            return
        self.quotes = self.quotes.reset_index().set_index('timestamp')
            
        # 2. Trades (for Price/Execution)
        req_t = StockTradesRequest(symbol_or_symbols=self.symbol, start=self.start_dt, end=self.end_dt, limit=10000)
        self.trades_data = self.client.get_stock_trades(req_t).df.reset_index().set_index('timestamp')
        
        # Merge and Sort by time
        self.quotes['type'] = 'Q'
        self.trades_data['type'] = 'T'
        
        # Normalize columns for merge
        q_cols = self.quotes[['ask_price', 'ask_size', 'bid_price', 'bid_size', 'type']]
        t_cols = self.trades_data[['price', 'size', 'type']]
        
        self.events = pd.concat([q_cols, t_cols]).sort_index()
        logger.info(f"Loaded {len(self.events)} events")

    def run(self):
        if hasattr(self, 'events') and self.events.empty: return

        logger.info("▶️ Starting Replay...")
        latest_quote = None
        
        for time, event in self.events.iterrows():
            if event['type'] == 'Q':
                # Update Order Flow
                latest_quote = event
                total_size = event['bid_size'] + event['ask_size']
                if total_size > 0:
                    ofi = (event['bid_size'] - event['ask_size']) / total_size
                    self.order_flow.append(ofi)
                    
            elif event['type'] == 'T':
                if latest_quote is None: continue
                price = event['price']
                
                # Check Exits via Price
                if self.position:
                    self.check_exit(price, time)
                
                # Check Entries via Logic
                elif len(self.order_flow) == OFI_WINDOW:
                    self.check_entry(latest_quote, price, time)

    def check_entry(self, quote, price, time):
        # Calculate Z-Score
        vals = np.array(self.order_flow)
        mean = np.mean(vals)
        std = np.std(vals)
        if std < 0.05: return 
        
        z_score = (vals[-1] - mean) / std
        
        # Entry Logic
        if abs(z_score) > Z_SCORE_THRESH:
            # Spread Filter
            spread = (quote['ask_price'] - quote['bid_price']) / quote['bid_price']
            if spread > 0.0005: return 
            
            qty = int(2000 / price) # Fixed $2k for backtest simplicity
            
            if z_score > Z_SCORE_THRESH: # Buy
                # Slippage: Pay Ask + Penalty
                exec_price = quote['ask_price'] + SPREAD_PENALTY
                self.position = {'side': 'long', 'price': exec_price, 'qty': qty, 'time': time}
                
            elif z_score < -Z_SCORE_THRESH: # Sell
                # Slippage: Sell Bid - Penalty
                exec_price = quote['bid_price'] - SPREAD_PENALTY
                self.position = {'side': 'short', 'price': exec_price, 'qty': qty, 'time': time}

    def check_exit(self, price, time):
        pos = self.position
        pnl = 0
        close_price = price
        
        # Simple TP/SL logic replay
        if pos['side'] == 'long':
            pnl_pct = (price - pos['price']) / pos['price']
            if pnl_pct > 0.004 or pnl_pct < -0.002: # Target hit
                close_price = price - SPREAD_PENALTY # Sell at Bid equivalent
                pnl = (close_price - pos['price']) * pos['qty']
                self._record_trade(pos, close_price, time, pnl)
                self.position = None
                
        else: # Short
            pnl_pct = (pos['price'] - price) / pos['price']
            if pnl_pct > 0.004 or pnl_pct < -0.002:
                close_price = price + SPREAD_PENALTY # Buy at Ask equivalent
                pnl = (pos['price'] - close_price) * pos['qty']
                self._record_trade(pos, close_price, time, pnl)
                self.position = None
                
        # Timeout (3 mins)
        if self.position and (time - pos['time']).total_seconds() > 180:
             # Force Close
             if pos['side'] == 'long':
                 close_price = price - SPREAD_PENALTY
                 pnl = (close_price - pos['price']) * pos['qty']
             else:
                 close_price = price + SPREAD_PENALTY
                 pnl = (pos['price'] - close_price) * pos['qty']
             self._record_trade(pos, close_price, time, pnl)
             self.position = None

    def _record_trade(self, pos, exit_price, time, pnl):
        self.trades.append(TradeResult(
            pos['time'], time, self.symbol, pos['side'], pos['price'], exit_price, pos['qty'], pnl
        ))
        self.equity += pnl

    def report(self):
        if not self.trades:
            print("No trades generated.")
            return
            
        df = pd.DataFrame([t.__dict__ for t in self.trades])
        print("\n" + "="*50)
        print(f"BACKTEST REPORT: {self.symbol} (Adaptive OFI)")
        print("="*50)
        print(f"Total Trades: {len(df)}")
        print(f"Win Rate:     {len(df[df.pnl > 0]) / len(df) * 100:.2f}%")
        print(f"Total PnL:    ${df.pnl.sum():.2f}")
        print(f"Avg PnL:      ${df.pnl.mean():.2f}")
        print(f"Profit Factor: {df[df.pnl > 0].pnl.sum() / abs(df[df.pnl < 0].pnl.sum()):.2f}")
        print("="*50 + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HFT Backtester')
    parser.add_argument('--symbols', type=str, default='NVDA', help='Comma separated symbols (e.g. NVDA,SPY)')
    parser.add_argument('--days', type=int, default=1, help='Days to backtest')
    args = parser.parse_args()
    
    symbols = args.symbols.split(',')
    total_trades = []
    
    print("\n" + "="*60)
    print(f"🚀 STARTING HFT BACKTEST BATCH: {len(symbols)} SYMBOLS")
    print("="*60 + "\n")
    
    for symbol in symbols:
        bt = HFTBacktester(symbol, days=args.days)
        bt.load_data()
        bt.run()
        bt.report()
        total_trades.extend(bt.trades)
        
    # Aggregate Report
    if len(symbols) > 1 and total_trades:
        df = pd.DataFrame([t.__dict__ for t in total_trades])
        print("\n" + "="*60)
        print("📊 AGGREGATE PORTFOLIO REPORT")
        print("="*60)
        print(f"Total Trades: {len(df)}")
        print(f"Win Rate:     {len(df[df.pnl > 0]) / len(df) * 100:.2f}%")
        print(f"Total PnL:    ${df.pnl.sum():.2f}")
        print(f"Profit Factor: {df[df.pnl > 0].pnl.sum() / abs(df[df.pnl < 0].pnl.sum()):.2f}")
        print("="*60 + "\n")
