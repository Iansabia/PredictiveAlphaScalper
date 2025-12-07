from dataclasses import dataclass, field
from datetime import datetime
from src.strategy.signals import Signal, SignalType
from src.trading.alpaca_client import AlpacaClient
from loguru import logger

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
    
    def __init__(self, client: AlpacaClient, symbol: str):
        self.client = client
        self.symbol = symbol
        self.position: Position | None = None
        self.trades: list[Trade] = []
    
    def execute_signal(self, signal: Signal, qty: int) -> bool:
        """Execute a trading signal."""
        if signal.type == SignalType.LONG:
            return self._open_long(signal, qty)
        elif signal.type == SignalType.SHORT:
            return self._open_short(signal, qty)
        elif signal.type in (SignalType.EXIT_LONG, SignalType.EXIT_SHORT):
            return self._close_position(signal)
        return False
    
    def _open_long(self, signal: Signal, qty: int) -> bool:
        if self.position is not None:
            logger.warning("Cannot open long: position already exists")
            return False
        
        order_id = self.client.submit_market_order(self.symbol, qty, 'buy')
        
        self.position = Position(
            symbol=self.symbol,
            side=SignalType.LONG,
            qty=qty,
            entry_price=signal.price,
            stop_loss=signal.stop_loss,
            entry_time=datetime.now()
        )
        
        logger.info(f"LONG opened: {qty} @ {signal.price:.2f}, SL={signal.stop_loss:.2f}")
        return True
    
    def _open_short(self, signal: Signal, qty: int) -> bool:
        if self.position is not None:
            logger.warning("Cannot open short: position already exists")
            return False
        
        order_id = self.client.submit_market_order(self.symbol, qty, 'sell')
        
        self.position = Position(
            symbol=self.symbol,
            side=SignalType.SHORT,
            qty=qty,
            entry_price=signal.price,
            stop_loss=signal.stop_loss,
            entry_time=datetime.now()
        )
        
        logger.info(f"SHORT opened: {qty} @ {signal.price:.2f}, SL={signal.stop_loss:.2f}")
        return True
    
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