import asyncio
import os
from typing import Dict, List, Callable, Awaitable, Any
from loguru import logger
from dotenv import load_dotenv

# Force use .env file (override shell environment)
load_dotenv(override=True)

from alpaca.data.live.stock import StockDataStream
from alpaca.data.live.crypto import CryptoDataStream
from alpaca.data.live.option import OptionDataStream

class DataStream:
    """
    Unified Data Stream for High-Frequency Trading.
    aggregates streams for Stocks, Crypto, and Options.
    """
    def __init__(self, paper: bool = True, active_channels: List[str] = None):
        if active_channels is None:
            active_channels = ['stock', 'crypto', 'option']
            
        self.active_channels = [c.lower() for c in active_channels]
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if not self.api_key or not self.secret_key:
            raise ValueError("API Keys not found")

        self.stock_stream = None
        self.crypto_stream = None
        self.option_stream = None

        if 'stock' in self.active_channels:
            try:
                self.stock_stream = StockDataStream(self.api_key, self.secret_key)
            except Exception as e:
                logger.warning(f"Failed to init Stock Stream: {e}")

        if 'crypto' in self.active_channels:
            try:
                self.crypto_stream = CryptoDataStream(self.api_key, self.secret_key)
            except Exception as e:
                logger.warning(f"Failed to init Crypto Stream: {e}")
        
        if 'option' in self.active_channels:
            try:
                self.option_stream = OptionDataStream(self.api_key, self.secret_key)
            except Exception as e:
                logger.warning(f"Option stream not available or not requested: {e}")

    async def subscribe_stock_quotes(self, symbols: List[str], handler: Callable[[Any], Awaitable[None]]):
        """Subscribe to stock quotes (bid/ask)"""
        if not symbols: return
        logger.info(f"Subscribing to stock quotes: {symbols}")
        self.stock_stream.subscribe_quotes(handler, *symbols)

    async def subscribe_stock_trades(self, symbols: List[str], handler: Callable[[Any], Awaitable[None]]):
        """Subscribe to stock trades"""
        if not symbols: return
        logger.info(f"Subscribing to stock trades: {symbols}")
        self.stock_stream.subscribe_trades(handler, *symbols)

    async def subscribe_crypto_bars(self, symbols: List[str], handler: Callable[[Any], Awaitable[None]]):
        """Subscribe to crypto minutes bars"""
        if not symbols: return
        logger.info(f"Subscribing to crypto bars: {symbols}")
        self.crypto_stream.subscribe_bars(handler, *symbols)

    async def subscribe_crypto_quotes(self, symbols: List[str], handler: Callable[[Any], Awaitable[None]]):
        """Subscribe to crypto quotes (bid/ask)"""
        if not symbols: return
        logger.info(f"Subscribing to crypto quotes: {symbols}")
        self.crypto_stream.subscribe_quotes(handler, *symbols)

    async def subscribe_crypto_trades(self, symbols: List[str], handler: Callable[[Any], Awaitable[None]]):
        """Subscribe to crypto trades"""
        if not symbols: return
        logger.info(f"Subscribing to crypto trades: {symbols}")
        self.crypto_stream.subscribe_trades(handler, *symbols)

    async def subscribe_option_trades(self, symbols: List[str], handler: Callable[[Any], Awaitable[None]]):
        """Subscribe to option trades"""
        if not self.option_stream or not symbols: return
        logger.info(f"Subscribing to option trades: {symbols}")
        self.option_stream.subscribe_trades(handler, *symbols)

    async def start(self):
        """Start ONLY streams with active subscriptions to save connections"""
        logger.info("Starting Data Streams...")
        
        tasks = []
        
        # Free Plan Limit: Alpaca often limits to 1 connection total.
        # We must ensure we don't start streams we aren't using.
        
        # Check internal subscription maps (private attributes in SDK)
        # Or simpler: track locally if we subscribed
        
        # Assuming usage pattern: caller subscribes then calls start.
        # We will try to start them, but we need to be careful.
        # Ideally, we should check if they have handlers registered.
        
        # Accessing protected _handlers to check if we should start
        if self.stock_stream and self.stock_stream._handlers:
             logger.info("Starting Stock Stream...")
             tasks.append(asyncio.create_task(self._run_stream(self.stock_stream, "Stock")))
             
        if self.crypto_stream and self.crypto_stream._handlers:
             logger.info("Starting Crypto Stream...")
             tasks.append(asyncio.create_task(self._run_stream(self.crypto_stream, "Crypto")))
             
        if self.option_stream and self.option_stream._handlers:
             logger.info("Starting Option Stream...")
             tasks.append(asyncio.create_task(self._run_stream(self.option_stream, "Option")))
            
        if not tasks:
            logger.warning("No subscriptions found. No streams started.")
            return

        # START IN BACKGROUND
        # Do not await gather() because that blocks the UI loop!
        self._tasks = tasks
        logger.info("Streams started in background.")
        return

    async def _run_stream(self, stream, name):
        """Run a stream and handle potential disconnects"""
        try:
            logger.info(f"{name} stream started")
            await stream._run_forever()
        except Exception as e:
            logger.error(f"{name} stream error: {e}")

    async def stop(self):
        """Gracefully stop all active streams"""
        logger.info("Stopping data streams...")

        # Cancel all running stream tasks
        if hasattr(self, '_tasks'):
            for task in self._tasks:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        # Close each stream's websocket connection
        streams = [
            (self.stock_stream, "Stock"),
            (self.crypto_stream, "Crypto"),
            (self.option_stream, "Option")
        ]

        for stream, name in streams:
            if stream:
                try:
                    # The Alpaca SDK streams have a close() method
                    if hasattr(stream, 'close'):
                        await stream.close()
                    elif hasattr(stream, '_ws') and stream._ws:
                        await stream._ws.close()
                    logger.debug(f"{name} stream closed")
                except Exception as e:
                    logger.debug(f"Error closing {name} stream: {e}")

        logger.info("All data streams stopped")
