"""
Execution Simulator
===================

Simulates realistic trade execution for backtesting.

Models:
- Spread crossing (market orders pay the spread)
- Slippage based on order size vs liquidity
- Partial fills for large orders
- Execution latency
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger

from .options_parser import ParsedOptionTick


class OrderSide(Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order type."""
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class OrderEvent:
    """Order to be executed."""
    order_id: str
    timestamp: datetime
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None

    # For tracking
    strategy_name: str = ""
    reason: str = ""


@dataclass
class FillEvent:
    """Executed fill."""
    order_id: str
    fill_id: str
    timestamp: datetime
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    fees: float = 0.0

    # Slippage tracking
    theoretical_price: float = 0.0  # Price without slippage
    slippage: float = 0.0           # Actual slippage incurred

    # Greeks at fill
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    iv: float = 0.0

    @property
    def total_cost(self) -> float:
        """Total cost including fees."""
        if self.side == OrderSide.BUY:
            return self.price * self.quantity + self.fees
        else:
            return -self.price * self.quantity + self.fees

    @property
    def slippage_pct(self) -> float:
        """Slippage as percentage."""
        if self.theoretical_price <= 0:
            return 0
        return self.slippage / self.theoretical_price


@dataclass
class ExecutionConfig:
    """Configuration for execution simulation."""

    # Slippage model
    slippage_model: str = 'fixed'  # 'fixed', 'volatility_scaled', 'volume_based'
    fixed_slippage_pct: float = 0.10  # 10% of spread as baseline slippage

    # Spread handling
    cross_spread: bool = True  # Market orders cross the spread
    spread_multiplier: float = 1.0  # Multiplier on actual spread

    # Partial fills
    enable_partial_fills: bool = False
    partial_fill_probability: float = 0.0  # 0 = always full fill

    # Latency
    latency_ms: int = 100  # Execution latency in milliseconds

    # Fees (Deribit taker fees)
    maker_fee_pct: float = 0.0003  # 0.03%
    taker_fee_pct: float = 0.0005  # 0.05%

    # Liquidity constraints
    max_order_size: float = 100.0  # Max contracts per order
    min_liquidity_ratio: float = 0.1  # Min available liquidity / order size


class ExecutionSimulator:
    """
    Simulates realistic options trade execution.

    Handles:
    - Spread crossing for market orders
    - Slippage based on various models
    - Fee calculation
    - Partial fills (optional)
    - Execution latency simulation

    Usage:
        config = ExecutionConfig(slippage_model='volatility_scaled')
        sim = ExecutionSimulator(config)

        order = OrderEvent(...)
        fill = sim.execute(order, tick)

        if fill:
            process_fill(fill)
    """

    def __init__(self, config: ExecutionConfig = None):
        """
        Initialize the simulator.

        Args:
            config: Execution configuration (uses defaults if None)
        """
        self.config = config or ExecutionConfig()
        self._fill_counter = 0
        self._random = np.random.RandomState(42)  # Reproducible randomness

    def execute(
        self,
        order: OrderEvent,
        tick: ParsedOptionTick
    ) -> Optional[FillEvent]:
        """
        Execute an order against current market data.

        Args:
            order: Order to execute
            tick: Current market tick for the instrument

        Returns:
            FillEvent if executed, None if rejected
        """
        # Validate tick data
        if not self._validate_tick(tick):
            logger.debug(f"Order {order.order_id} rejected: Invalid tick data")
            return None

        # Check liquidity
        if not self._check_liquidity(order, tick):
            logger.debug(f"Order {order.order_id} rejected: Insufficient liquidity")
            return None

        # Calculate execution price
        fill_price, theoretical_price, slippage = self._calculate_fill_price(order, tick)

        # Handle partial fills
        fill_qty = order.quantity
        if self.config.enable_partial_fills and self._random.random() < self.config.partial_fill_probability:
            fill_qty = order.quantity * self._random.uniform(0.5, 1.0)

        # Calculate fees
        fees = self._calculate_fees(fill_price, fill_qty, order.order_type)

        # Apply latency
        fill_time = order.timestamp + timedelta(milliseconds=self.config.latency_ms)

        # Create fill
        self._fill_counter += 1
        fill = FillEvent(
            order_id=order.order_id,
            fill_id=f"fill_{self._fill_counter}",
            timestamp=fill_time,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            price=fill_price,
            fees=fees,
            theoretical_price=theoretical_price,
            slippage=slippage,
            delta=tick.delta,
            gamma=tick.gamma,
            theta=tick.theta,
            vega=tick.vega,
            iv=tick.mark_iv
        )

        return fill

    def _validate_tick(self, tick: ParsedOptionTick) -> bool:
        """Validate tick data is suitable for execution."""
        if tick.bid <= 0 or tick.ask <= 0:
            return False
        if tick.ask <= tick.bid:
            return False
        if tick.spread_pct > 0.5:  # >50% spread is too wide
            return False
        return True

    def _check_liquidity(self, order: OrderEvent, tick: ParsedOptionTick) -> bool:
        """Check if there's enough liquidity to execute."""
        # Check available size on the relevant side
        if order.side == OrderSide.BUY:
            available = tick.ask_size
        else:
            available = tick.bid_size

        if available <= 0:
            return False

        # Check liquidity ratio
        ratio = available / order.quantity
        if ratio < self.config.min_liquidity_ratio:
            return False

        # Check max order size
        if order.quantity > self.config.max_order_size:
            return False

        return True

    def _calculate_fill_price(
        self,
        order: OrderEvent,
        tick: ParsedOptionTick
    ) -> Tuple[float, float, float]:
        """
        Calculate the fill price with slippage.

        Returns:
            Tuple of (fill_price, theoretical_price, slippage)
        """
        # Base price (cross spread for market orders)
        if order.side == OrderSide.BUY:
            theoretical_price = tick.ask
            base_price = tick.ask
        else:
            theoretical_price = tick.bid
            base_price = tick.bid

        # For limit orders, use limit price if better
        if order.order_type == OrderType.LIMIT and order.limit_price:
            if order.side == OrderSide.BUY:
                base_price = min(tick.ask, order.limit_price)
            else:
                base_price = max(tick.bid, order.limit_price)

        # Calculate slippage
        slippage = self._calculate_slippage(order, tick)

        # Apply slippage (adverse for the order)
        if order.side == OrderSide.BUY:
            fill_price = base_price + slippage
        else:
            fill_price = base_price - slippage

        # Ensure price is reasonable
        fill_price = max(0.0001, fill_price)

        return fill_price, theoretical_price, slippage

    def _calculate_slippage(self, order: OrderEvent, tick: ParsedOptionTick) -> float:
        """
        Calculate slippage based on the configured model.

        Models:
        - fixed: Fixed percentage of spread
        - volatility_scaled: Higher slippage when IV is high
        - volume_based: Higher slippage when order is large vs liquidity
        """
        spread = tick.ask - tick.bid

        if self.config.slippage_model == 'fixed':
            return spread * self.config.fixed_slippage_pct

        elif self.config.slippage_model == 'volatility_scaled':
            # Higher IV = wider effective spread
            iv_factor = 1 + (tick.mark_iv - 0.5)  # 0.5 = 50% IV baseline
            iv_factor = max(0.5, min(2.0, iv_factor))  # Clamp to [0.5, 2.0]
            return spread * self.config.fixed_slippage_pct * iv_factor

        elif self.config.slippage_model == 'volume_based':
            # Larger orders relative to liquidity = more slippage
            if order.side == OrderSide.BUY:
                available = tick.ask_size
            else:
                available = tick.bid_size

            size_ratio = order.quantity / max(available, 0.01)
            size_factor = 1 + size_ratio * 0.5  # 0.5 extra slippage per 100% of book
            size_factor = min(3.0, size_factor)  # Cap at 3x

            return spread * self.config.fixed_slippage_pct * size_factor

        else:
            # Default to fixed
            return spread * self.config.fixed_slippage_pct

    def _calculate_fees(
        self,
        price: float,
        quantity: float,
        order_type: OrderType
    ) -> float:
        """Calculate trading fees."""
        notional = price * quantity

        if order_type == OrderType.LIMIT:
            fee_pct = self.config.maker_fee_pct
        else:
            fee_pct = self.config.taker_fee_pct

        return notional * fee_pct

    def estimate_execution_cost(
        self,
        side: OrderSide,
        quantity: float,
        tick: ParsedOptionTick
    ) -> Dict[str, float]:
        """
        Estimate execution cost without actually executing.

        Returns:
            Dict with 'spread_cost', 'slippage_cost', 'fee_cost', 'total_cost'
        """
        # Spread cost
        mid = (tick.bid + tick.ask) / 2
        if side == OrderSide.BUY:
            spread_cost = (tick.ask - mid) * quantity
        else:
            spread_cost = (mid - tick.bid) * quantity

        # Slippage estimate
        dummy_order = OrderEvent(
            order_id="estimate",
            timestamp=datetime.now(),
            symbol=tick.symbol,
            side=side,
            quantity=quantity
        )
        slippage = self._calculate_slippage(dummy_order, tick)
        slippage_cost = slippage * quantity

        # Fees
        fill_price = tick.ask if side == OrderSide.BUY else tick.bid
        fee_cost = self._calculate_fees(fill_price, quantity, OrderType.MARKET)

        return {
            'spread_cost': spread_cost,
            'slippage_cost': slippage_cost,
            'fee_cost': fee_cost,
            'total_cost': spread_cost + slippage_cost + fee_cost
        }


# Factory function for common configurations
def create_realistic_simulator() -> ExecutionSimulator:
    """Create a simulator with realistic Deribit-like settings."""
    config = ExecutionConfig(
        slippage_model='volatility_scaled',
        fixed_slippage_pct=0.10,
        cross_spread=True,
        maker_fee_pct=0.0003,
        taker_fee_pct=0.0005,
        latency_ms=100,
        max_order_size=100,
        min_liquidity_ratio=0.1
    )
    return ExecutionSimulator(config)


def create_conservative_simulator() -> ExecutionSimulator:
    """Create a simulator with conservative (higher cost) settings."""
    config = ExecutionConfig(
        slippage_model='volume_based',
        fixed_slippage_pct=0.20,  # Higher baseline slippage
        cross_spread=True,
        maker_fee_pct=0.0005,
        taker_fee_pct=0.001,
        latency_ms=200,
        max_order_size=50,
        min_liquidity_ratio=0.2
    )
    return ExecutionSimulator(config)


def create_optimistic_simulator() -> ExecutionSimulator:
    """Create a simulator with optimistic (lower cost) settings."""
    config = ExecutionConfig(
        slippage_model='fixed',
        fixed_slippage_pct=0.05,
        cross_spread=True,
        maker_fee_pct=0.0002,
        taker_fee_pct=0.0003,
        latency_ms=50,
        max_order_size=200,
        min_liquidity_ratio=0.05
    )
    return ExecutionSimulator(config)
