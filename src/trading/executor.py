"""
Portfolio Executor for handling single-asset and multi-leg (pairs) trades.
"""
from dataclasses import dataclass, field
import time
from datetime import datetime
from loguru import logger
import numpy as np

from src.strategy.signals import Signal, SignalType
from src.trading.alpaca_client import AlpacaClient
from src.utils.performance_tracker import PerformanceTracker

@dataclass
class Position:
    """Represents an open position in the portfolio."""
    position_key: str | tuple  # e.g., 'BTC/USD' or ('DOGE/USD', 'SHIB/USD')
    side: SignalType  # e.g., LONG, SHORT, LONG_PAIR, SHORT_PAIR
    entry_time: datetime
    
    # For multi-leg positions, this will store details about each leg
    legs: dict = field(default_factory=dict)
    
    # For single positions
    qty: float = 0.0
    entry_price: float = 0.0
    
    # Metadata
    meta: dict = field(default_factory=dict)

class PortfolioExecutor:
    """
    Handles order execution and position management for a portfolio of strategies.
    """
    def __init__(self, client: AlpacaClient, performance_tracker: PerformanceTracker, config: dict):
        self.client = client
        self.tracker = performance_tracker
        self.config = config.get('executor', {})
        
        # Dollar amount to risk per trade (can be configured)
        self.risk_per_trade = self.config.get('risk_per_trade_usd', 100.0)

        # In-memory store for open positions
        self.positions: dict[str | tuple, Position] = {}

    def execute_signal(self, signal: Signal):
        """
        Main entry point to execute a trading signal. Routes to the correct handler.
        """
        # For now, we focus on the new pairs trading logic.
        # The old single-asset logic would need to be re-integrated here.
        
        if signal.type == SignalType.LONG_PAIR:
            self._open_pair_position(signal, 'long')
        elif signal.type == SignalType.SHORT_PAIR:
            self._open_pair_position(signal, 'short')
        elif signal.type == SignalType.EXIT_PAIR:
            self._close_pair_position(signal)
        else:
            logger.warning(f"Executor does not currently handle signal type: {signal.type}")

    def _open_pair_position(self, signal: Signal, side: str):
        """
        Opens a pair trade by submitting two simultaneous market orders.

        Args:
            signal: The LONG_PAIR or SHORT_PAIR signal from the strategy.
            side: 'long' (buy spread) or 'short' (sell spread).
        """
        pair = signal.symbols
        if pair in self.positions:
            logger.warning(f"Cannot open pair position for {pair}: position already exists.")
            return

        logger.info(f"Received {side.upper()}_PAIR signal for {pair}. Preparing orders...")

        sym1, sym2 = pair
        hedge_ratio = signal.meta.get('hedge_ratio')

        if hedge_ratio is None:
            logger.error(f"Cannot execute pair trade for {pair}: Missing hedge_ratio in signal meta.")
            return

        # Determine which legs need to sell (Alpaca doesn't support crypto shorting)
        side1, side2 = ('buy', 'sell') if side == 'long' else ('sell', 'buy')

        # Check for crypto short restriction
        is_crypto1 = '/' in sym1
        is_crypto2 = '/' in sym2

        if (is_crypto1 and side1 == 'sell') or (is_crypto2 and side2 == 'sell'):
            # For crypto pairs, we can only "short" if we already hold the asset
            # Check if we have existing positions to sell
            if is_crypto1 and side1 == 'sell':
                existing_pos = self.client.get_position(sym1)
                if not existing_pos or existing_pos.get('qty', 0) <= 0:
                    logger.warning(f"Cannot short {sym1} (crypto). Alpaca doesn't support crypto shorting. Skipping trade.")
                    return
            if is_crypto2 and side2 == 'sell':
                existing_pos = self.client.get_position(sym2)
                if not existing_pos or existing_pos.get('qty', 0) <= 0:
                    logger.warning(f"Cannot short {sym2} (crypto). Alpaca doesn't support crypto shorting. Skipping trade.")
                    return

        try:
            # Get latest prices for accurate sizing
            price1 = self.client.get_latest_trade(sym1)
            price2 = self.client.get_latest_trade(sym2)

            if not price1 or not price2:
                logger.error(f"Could not get latest prices for {pair}. Skipping trade.")
                return

            # --- Calculate Quantities ---
            # We risk a fixed dollar amount, split between the two legs.
            # Here we will size based on leg1 and calculate leg2 size from hedge ratio.
            qty1 = self.risk_per_trade / price1
            qty2 = abs(qty1 * hedge_ratio)  # Ensure positive quantity

            # --- Submit Orders ---
            logger.info(f"Submitting {side1} order for {qty1:.6f} of {sym1}")
            order1_id = self.client.submit_market_order(sym1, qty1, side1)
            
            logger.info(f"Submitting {side2} order for {qty2:.6f} of {sym2}")
            order2_id = self.client.submit_market_order(sym2, qty2, side2)

            # NOTE: In a production system, we'd need robust order status checking.
            # For now, we assume orders fill quickly.

            # --- Create Position Record ---
            position = Position(
                position_key=pair,
                side=signal.type,
                entry_time=datetime.now(),
                meta={
                    'hedge_ratio': hedge_ratio,
                    'z_score': signal.meta.get('z_score', 0.0),
                },
                legs={
                    sym1: {'side': side1, 'qty': qty1, 'entry_price': price1, 'order_id': order1_id},
                    sym2: {'side': side2, 'qty': qty2, 'entry_price': price2, 'order_id': order2_id},
                }
            )
            self.positions[pair] = position
            logger.success(f"Successfully opened {side.upper()}_PAIR position for {pair}.")

        except Exception as e:
            logger.error(f"Failed to open pair position for {pair}: {e}")

    def _close_pair_position(self, signal: Signal):
        """
        Closes an open pair position by submitting opposing market orders.
        """
        pair = signal.symbols
        position = self.positions.get(pair)

        if not position:
            logger.warning(f"Received EXIT_PAIR for {pair}, but no open position found.")
            return

        logger.info(f"Received EXIT_PAIR for {pair}. Closing position...")

        sym1, sym2 = pair
        leg1 = position.legs[sym1]
        leg2 = position.legs[sym2]

        try:
            # Submit opposing orders to close each leg
            close_side1 = 'sell' if leg1['side'] == 'buy' else 'buy'
            logger.info(f"Submitting {close_side1} order to close {leg1['qty']:.6f} of {sym1}")
            self.client.submit_market_order(sym1, leg1['qty'], close_side1)

            close_side2 = 'sell' if leg2['side'] == 'buy' else 'buy'
            logger.info(f"Submitting {close_side2} order to close {leg2['qty']:.6f} of {sym2}")
            self.client.submit_market_order(sym2, leg2['qty'], close_side2)

            # --- Record the completed trade for performance tracking ---
            exit_price1 = self.client.get_latest_trade(sym1)
            exit_price2 = self.client.get_latest_trade(sym2)

            # Calculate PnL for each leg
            pnl1 = (exit_price1 - leg1['entry_price']) * leg1['qty'] if leg1['side'] == 'buy' else (leg1['entry_price'] - exit_price1) * leg1['qty']
            pnl2 = (exit_price2 - leg2['entry_price']) * leg2['qty'] if leg2['side'] == 'buy' else (leg2['entry_price'] - exit_price2) * leg2['qty']
            total_pnl = pnl1 + pnl2
            
            # Use the PerformanceTracker
            # Note: We may need a more sophisticated trade recorder for pairs.
            # For now, we record the PnL of the entire pair trade against the first symbol.
            entry_notional = leg1['entry_price'] * leg1['qty']
            self.tracker.record_trade(
                symbol=f"{sym1}-{sym2}",
                side=position.side.name,
                entry_price=entry_notional,
                exit_price=entry_notional + total_pnl, # Represent PnL change
                qty=1, # Representing 1 unit of the pair trade
                bars_held=0, # TODO: Need to track candles held for pairs
                exit_reason=signal.reason,
                entry_signal=f"Z-Score: {position.meta.get('z_score', 0.0):.2f}"
            )
            
            logger.success(f"Pair position for {pair} closed. Total PnL: ${total_pnl:+.2f}")
            
            # Remove from open positions
            del self.positions[pair]

        except Exception as e:
            logger.error(f"Failed to close pair position for {pair}: {e}")

    def get_open_positions(self) -> dict:
        """
        Returns a simplified view of open positions for the strategy object.
        Maps pair tuples to 'long' or 'short' strings for strategy consumption.
        """
        result = {}
        for key, pos in self.positions.items():
            # Convert SignalType to the string the strategy expects
            if pos.side == SignalType.LONG_PAIR:
                result[key] = 'long'
            elif pos.side == SignalType.SHORT_PAIR:
                result[key] = 'short'
            else:
                result[key] = pos.side.name.lower()
        return result
