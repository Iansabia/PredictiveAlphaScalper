import asyncio
import os
from typing import Dict, Any, Optional
from datetime import datetime
from loguru import logger
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

class AsyncExecutor:
    """
    Asynchronous Execution Engine for High-Frequency Trading.
    Non-blocking order placement and management.
    """
    def __init__(self, paper: bool = True):
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper = paper
        
        # We use the sync client for now but run methods in a thread pool
        # until Alpaca provides a fully native async client in their SDK
        self.client = TradingClient(self.api_key, self.secret_key, paper=paper)
        
        logger.info(f"Initialized AsyncExecutor (Paper: {paper})")

    async def submit_order(self, request: Any, trigger_time: Optional[datetime] = None) -> Optional[Any]:
        """Submit an order asynchronously"""
        try:
            loop = asyncio.get_event_loop()
            submission_start = datetime.now()
            
            # Run the synchronous API call in a thread to avoid blocking the loop
            order = await loop.run_in_executor(None, self.client.submit_order, request)
            
            # Calculate Latencies
            submit_time = (datetime.now() - submission_start).total_seconds() * 1000
            total_latency = 0.0
            if trigger_time:
                # Handle timezone naive/aware if needed, but assuming simple diff for now if generic
                try:
                    total_latency = (datetime.now() - trigger_time.replace(tzinfo=None)).total_seconds() * 1000
                except:
                    total_latency = (datetime.now() - trigger_time).total_seconds() * 1000
                
            logger.info(f"⚡ ORDER: {order.symbol} {order.side} | API: {submit_time:.1f}ms | Tick-to-Trade: {total_latency:.1f}ms")
            return order
        except Exception as e:
            logger.error(f"Failed to submit order: {e}")
            return None

    async def get_position(self, symbol: str) -> Optional[Any]:
        """Get position asynchronously"""
        try:
            loop = asyncio.get_event_loop()
            position = await loop.run_in_executor(None, self.client.get_open_position, symbol)
            return position
        except Exception:
            return None

    async def close_position(self, symbol: str) -> bool:
        """Close position asynchronously"""
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self.client.close_position, symbol)
            logger.info(f"Closed position for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Failed to close position for {symbol}: {e}")
            return False
