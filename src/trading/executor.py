from dataclasses import dataclass, field
from datetime import datetime
from src.strategy.signals import Signal, SignalType
from src.trading.alpaca_client import AlpacaClient
from loguru import logger
import time

@dataclass
class Position:
    symbol: str
    side: SignalType
    qty: int
    entry_price: float
    stop_loss: float
    entry_time: datetime
    candles_held: int = 0

@dataclass
class Trade:
    symbol: str
    side: str
    qty: int
    entry_price: float
    exit_price: float
    pnl: float
    entry_time: datetime
    exit_time: datetime
    reason: str

class OrderExecutor:
    """Handles order execution and position tracking."""

    def __init__(self, client: AlpacaClient, symbol: str, max_spread_pct: float = 0.0075):
        self.client = client
        self.symbol = symbol
        self.position: Position | None = None
        self.trades: list[Trade] = []
        self.max_spread_pct = max_spread_pct  # Maximum acceptable bid/ask spread
    
    def execute_signal(self, signal: Signal, qty: int) -> bool:
        """Execute a trading signal."""
        if signal.type == SignalType.LONG:
            return self._open_long(signal, qty)
        elif signal.type == SignalType.SHORT:
            return self._open_short(signal, qty)
        elif signal.type in (SignalType.EXIT_LONG, SignalType.EXIT_SHORT):
            return self._close_position(signal)
        return False
    
    def _check_spread(self) -> tuple[float, float, bool]:
        """
        Check current bid/ask spread and return (bid, ask, acceptable).
        Returns (0, 0, False) if quote unavailable or spread too wide.
        """
        quote = self.client.get_latest_quote(self.symbol)
        if not quote:
            logger.warning(f"No quote available for {self.symbol}")
            return (0, 0, False)

        bid = quote['bid']
        ask = quote['ask']
        mid = (bid + ask) / 2
        spread_pct = (ask - bid) / mid

        if spread_pct > self.max_spread_pct:
            logger.warning(f"Spread too wide: {spread_pct*100:.2f}% > {self.max_spread_pct*100:.2f}%")
            return (bid, ask, False)

        return (bid, ask, True)

    def _open_long(self, signal: Signal, qty: int) -> bool:
        if self.position is not None:
            logger.warning("Cannot open long: position already exists")
            return False

        # Check spread before entering
        bid, ask, spread_ok = self._check_spread()
        if not spread_ok:
            logger.warning("Skipping long entry due to wide spread")
            return False

        # Use limit order at ask price (or slightly better)
        # For crypto, use ask. For stocks, can try ask - $0.01
        is_crypto = '/' in self.symbol
        limit_price = ask if is_crypto else round(ask - 0.01, 2)

        try:
            order_id = self.client.submit_limit_order(self.symbol, qty, 'buy', limit_price)

            # Wait briefly for fill (up to 5 seconds)
            filled = False
            for _ in range(10):
                time.sleep(0.5)
                status = self.client.get_order_status(order_id)
                if status in ['filled', 'partially_filled']:
                    filled = True
                    break

            if not filled:
                logger.warning(f"Limit order not filled after 5s, canceling")
                # Cancel and fall back to market if needed
                # For now, just skip
                return False

            # Get actual fill price from position or order
            actual_price = ask  # Approximate, should query order fill price

            self.position = Position(
                symbol=self.symbol,
                side=SignalType.LONG,
                qty=qty,
                entry_price=actual_price,
                stop_loss=signal.stop_loss,
                entry_time=datetime.now()
            )

            logger.info(f"LONG opened: {qty} @ {actual_price:.4f} (limit={limit_price:.4f}), SL={signal.stop_loss:.4f}")
            return True

        except Exception as e:
            logger.error(f"Failed to open long: {e}")
            return False
    
    def _open_short(self, signal: Signal, qty: int) -> bool:
        if self.position is not None:
            logger.warning("Cannot open short: position already exists")
            return False

        # Check spread before entering
        bid, ask, spread_ok = self._check_spread()
        if not spread_ok:
            logger.warning("Skipping short entry due to wide spread")
            return False

        # Use limit order at bid price (or slightly better)
        is_crypto = '/' in self.symbol
        limit_price = bid if is_crypto else round(bid + 0.01, 2)

        try:
            order_id = self.client.submit_limit_order(self.symbol, qty, 'sell', limit_price)

            # Wait briefly for fill (up to 5 seconds)
            filled = False
            for _ in range(10):
                time.sleep(0.5)
                status = self.client.get_order_status(order_id)
                if status in ['filled', 'partially_filled']:
                    filled = True
                    break

            if not filled:
                logger.warning(f"Limit order not filled after 5s, canceling")
                return False

            actual_price = bid  # Approximate

            self.position = Position(
                symbol=self.symbol,
                side=SignalType.SHORT,
                qty=qty,
                entry_price=actual_price,
                stop_loss=signal.stop_loss,
                entry_time=datetime.now()
            )

            logger.info(f"SHORT opened: {qty} @ {actual_price:.4f} (limit={limit_price:.4f}), SL={signal.stop_loss:.4f}")
            return True

        except Exception as e:
            logger.error(f"Failed to open short: {e}")
            return False
    
    def _close_position(self, signal: Signal) -> bool:
        if self.position is None:
            logger.warning("Cannot close: no position")
            return False
        
        self.client.close_position(self.symbol)
        
        # Calculate P&L
        if self.position.side == SignalType.LONG:
            pnl = (signal.price - self.position.entry_price) * self.position.qty
        else:
            pnl = (self.position.entry_price - signal.price) * self.position.qty
        
        trade = Trade(
            symbol=self.symbol,
            side='long' if self.position.side == SignalType.LONG else 'short',
            qty=self.position.qty,
            entry_price=self.position.entry_price,
            exit_price=signal.price,
            pnl=pnl,
            entry_time=self.position.entry_time,
            exit_time=datetime.now(),
            reason=signal.reason
        )
        self.trades.append(trade)
        
        logger.info(f"Position closed: PnL=${pnl:.2f} | {signal.reason}")
        
        self.position = None
        return True
    
    def check_stop_loss(self, current_price: float) -> bool:
        """Check if stop loss hit."""
        if self.position is None:
            return False
        
        if self.position.side == SignalType.LONG:
            if current_price <= self.position.stop_loss:
                signal = Signal(
                    type=SignalType.EXIT_LONG,
                    price=current_price,
                    reason=f"Stop loss hit: {current_price:.2f} <= {self.position.stop_loss:.2f}"
                )
                return self._close_position(signal)
        else:
            if current_price >= self.position.stop_loss:
                signal = Signal(
                    type=SignalType.EXIT_SHORT,
                    price=current_price,
                    reason=f"Stop loss hit: {current_price:.2f} >= {self.position.stop_loss:.2f}"
                )
                return self._close_position(signal)
        
        return False
    
    def increment_candles_held(self):
        """Increment candles held counter."""
        if self.position:
            self.position.candles_held += 1