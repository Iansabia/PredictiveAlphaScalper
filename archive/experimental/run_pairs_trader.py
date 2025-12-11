"""
Main runner for the advanced Pairs Trading Strategy.

This script initializes all the necessary components and runs the main trading loop.
"""

import os
import sys
import time
from dotenv import load_dotenv
from loguru import logger

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.utils.performance_tracker import PerformanceTracker
from src.trading.executor import PortfolioExecutor
from src.strategy.pairs_trading_strategy import PairsTradingStrategy

# --- Configuration ---
TICK_INTERVAL_SECONDS = 60  # Time to wait between each trading loop iteration

def run():
    """Initializes and runs the main trading loop."""
    
    # --- Setup ---
    load_dotenv(override=True)
    logger.remove()
    logger.add(sys.stdout, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>")
    logger.info("🚀 Launching Advanced Pairs Trading Bot...")

    # --- Initialization ---
    try:
        config = {
            "pairs_trading": {
                "pairs_json_path": "cointegrated_pairs.json",
                "z_score_entry": 2.0,
                "z_score_exit": 0.5,
                "spread_window": 100
            },
            "executor": {
                "risk_per_trade_usd": 100.0
            }
        }
        
        client = AlpacaClient()
        tracker = PerformanceTracker(persist_path="data/pairs_trades.json")
        executor = PortfolioExecutor(client, tracker, config)
        strategy = PairsTradingStrategy(config)
        
        # Collect all unique symbols we need to track
        all_symbols = set()
        for pair in strategy.pair_states.keys():
            all_symbols.add(pair[0])
            all_symbols.add(pair[1])
        
        if not all_symbols:
            logger.error("No pairs loaded from cointegrated_pairs.json. Exiting.")
            return

        logger.info(f"Trading with {len(strategy.pair_states)} pairs.")
        logger.info(f"Tracking {len(all_symbols)} unique symbols.")

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        logger.exception(e)
        return

    # --- Main Trading Loop ---
    while True:
        try:
            logger.info("--- New Tick ---")

            # 1. Fetch latest market data for all required symbols
            market_data = {}
            for symbol in all_symbols:
                price = client.get_latest_trade(symbol)
                if price:
                    # Strategy expects a dict-like object with a 'close' key
                    market_data[symbol] = {'close': price}
                else:
                    logger.warning(f"Could not fetch price for {symbol}")
            
            if len(market_data) != len(all_symbols):
                logger.error("Failed to fetch market data for all symbols. Skipping this tick.")
                time.sleep(TICK_INTERVAL_SECONDS)
                continue
            
            # 2. Get current open positions from the executor
            open_positions = executor.get_open_positions()
            
            # 3. Calculate signals based on the new data
            signals = strategy.calculate_signals(market_data, open_positions)

            # 4. Execute signals
            if signals:
                logger.success(f"Generated {len(signals)} new signal(s)!")
                for signal in signals:
                    executor.execute_signal(signal)
            else:
                logger.info("No new signals generated on this tick.")

            logger.info(f"Sleeping for {TICK_INTERVAL_SECONDS} seconds...")
            time.sleep(TICK_INTERVAL_SECONDS)

        except KeyboardInterrupt:
            logger.info("Gracefully shutting down...")
            # TODO: Add logic here to close all open positions if desired
            break
        except Exception as e:
            logger.error(f"An error occurred in the main loop: {e}")
            logger.exception(e)
            logger.info("Pausing for 60 seconds before retrying...")
            time.sleep(60)

    logger.info("Bot has been shut down.")


if __name__ == "__main__":
    run()
