"""
Base Exchange Client Interface
Provides abstraction for different trading exchanges (Alpaca, Kraken, etc.)
"""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from dataclasses import dataclass


@dataclass
class Position:
    """Standardized position representation across exchanges."""
    symbol: str
    qty: float
    side: str  # 'long' or 'short'
    entry_price: float
    current_price: Optional[float] = None
    unrealized_pl: Optional[float] = None
    unrealized_pl_pct: Optional[float] = None


@dataclass
class OrderResult:
    """Standardized order result."""
    order_id: str
    symbol: str
    qty: float
    side: str  # 'buy' or 'sell'
    order_type: str  # 'market', 'limit', etc.
    filled_qty: Optional[float] = None
    avg_fill_price: Optional[float] = None
    status: str = 'pending'  # 'pending', 'filled', 'rejected', etc.


class BaseExchangeClient(ABC):
    """Abstract base class for exchange clients."""
    
    @abstractmethod
    def get_account(self) -> Dict[str, Any]:
        """Get account information (equity, buying power, etc.)."""
        pass
    
    @abstractmethod
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a specific symbol."""
        pass
    
    @abstractmethod
    def get_all_positions(self) -> List[Position]:
        """Get all open positions."""
        pass
    
    @abstractmethod
    def submit_market_order(self, symbol: str, qty: float, side: str) -> OrderResult:
        """Submit a market order.
        
        Args:
            symbol: Trading symbol (e.g., 'BTC/USD', 'BTCUSD')
            qty: Quantity to trade
            side: 'buy' or 'sell'
            
        Returns:
            OrderResult with order details
        """
        pass
    
    @abstractmethod
    def close_position(self, symbol: str) -> bool:
        """Close an existing position.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def get_latest_trade(self, symbol: str) -> Optional[float]:
        """Get latest trade price for a symbol."""
        pass
    
    @abstractmethod
    def get_latest_quote(self, symbol: str) -> Optional[Dict[str, float]]:
        """Get latest quote (bid/ask) for a symbol.
        
        Returns:
            Dict with 'bid' and 'ask' keys, or None
        """
        pass
    
    @abstractmethod
    def supports_shorting(self, symbol: str) -> bool:
        """Check if exchange supports shorting for this symbol."""
        pass
    
    @property
    @abstractmethod
    def exchange_name(self) -> str:
        """Name of the exchange (e.g., 'alpaca', 'kraken')."""
        pass
