"""
Fee-aware trading calculator to ensure trades are profitable after fees.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FeeCalculation:
    """Result of fee calculation for a trade."""
    entry_fee: float
    exit_fee: float
    total_fee: float
    min_profit_needed: float
    min_price_move_pct: float
    is_profitable: bool
    expected_profit: float
    net_profit: float


class FeeAwareCalculator:
    """
    Calculator to determine if a trade will be profitable after fees.

    Only allows trades where expected profit > total fees.
    """

    def __init__(
        self,
        fee_rate: float = 0.003,  # 0.30% taker fee (typical crypto)
        min_profit_multiplier: float = 2.0  # Profit must be 2x fees minimum
    ):
        """
        Args:
            fee_rate: Fee percentage per trade side (e.g., 0.003 = 0.30%)
            min_profit_multiplier: Minimum profit as multiple of fees (e.g., 2.0 = 2x fees)
        """
        self.fee_rate = fee_rate
        self.min_profit_multiplier = min_profit_multiplier

    def calculate_trade_fees(
        self,
        entry_price: float,
        position_size: float,
        expected_profit_pct: Optional[float] = None,
        take_profit_price: Optional[float] = None,
        stop_loss_price: Optional[float] = None,
        trade_side: str = 'long'
    ) -> FeeCalculation:
        """
        Calculate if a trade will be profitable after fees.

        Args:
            entry_price: Entry price per unit
            position_size: Number of units to trade
            expected_profit_pct: Expected profit as percentage (e.g., 0.01 = 1%)
            take_profit_price: Target exit price (alternative to expected_profit_pct)
            stop_loss_price: Stop loss price (for risk calculation)
            trade_side: 'long' or 'short'

        Returns:
            FeeCalculation with profitability analysis
        """
        # Calculate notional value
        notional_value = entry_price * position_size

        # Calculate fees (entry + exit)
        entry_fee = notional_value * self.fee_rate
        exit_fee = notional_value * self.fee_rate  # Approximate, assumes similar exit value
        total_fee = entry_fee + exit_fee

        # Calculate minimum profit needed to break even + target
        min_profit_needed = total_fee * self.min_profit_multiplier

        # Calculate minimum price move percentage needed
        min_price_move_pct = (total_fee * self.min_profit_multiplier) / notional_value

        # Calculate expected profit if provided
        if expected_profit_pct is not None:
            expected_profit = notional_value * expected_profit_pct
        elif take_profit_price is not None:
            if trade_side == 'long':
                expected_profit = (take_profit_price - entry_price) * position_size
            else:
                expected_profit = (entry_price - take_profit_price) * position_size
        else:
            # Use minimum required profit as default
            expected_profit = min_profit_needed

        # Determine if trade is profitable
        net_profit = expected_profit - total_fee
        is_profitable = net_profit > 0

        return FeeCalculation(
            entry_fee=entry_fee,
            exit_fee=exit_fee,
            total_fee=total_fee,
            min_profit_needed=min_profit_needed,
            min_price_move_pct=min_price_move_pct,
            is_profitable=is_profitable,
            expected_profit=expected_profit,
            net_profit=net_profit
        )

    def get_min_take_profit_price(
        self,
        entry_price: float,
        position_size: float,
        trade_side: str = 'long'
    ) -> float:
        """
        Calculate minimum take profit price to exceed fees.

        Args:
            entry_price: Entry price per unit
            position_size: Number of units
            trade_side: 'long' or 'short'

        Returns:
            Minimum take profit price needed
        """
        notional_value = entry_price * position_size
        total_fee = notional_value * self.fee_rate * 2  # Entry + exit
        min_profit_needed = total_fee * self.min_profit_multiplier

        profit_per_unit = min_profit_needed / position_size

        if trade_side == 'long':
            return entry_price + profit_per_unit
        else:
            return entry_price - profit_per_unit

    def should_take_trade(
        self,
        entry_price: float,
        take_profit_price: float,
        stop_loss_price: float,
        position_size: float,
        trade_side: str = 'long',
        win_probability: float = 0.5
    ) -> tuple[bool, FeeCalculation]:
        """
        Determine if a trade should be taken based on risk/reward and fees.

        Args:
            entry_price: Entry price
            take_profit_price: Target profit price
            stop_loss_price: Stop loss price
            position_size: Position size
            trade_side: 'long' or 'short'
            win_probability: Probability of hitting take profit (0-1)

        Returns:
            (should_take, fee_calculation)
        """
        # Calculate fees
        fee_calc = self.calculate_trade_fees(
            entry_price=entry_price,
            position_size=position_size,
            take_profit_price=take_profit_price,
            stop_loss_price=stop_loss_price,
            trade_side=trade_side
        )

        # Calculate risk/reward
        if trade_side == 'long':
            potential_profit = (take_profit_price - entry_price) * position_size
            potential_loss = (entry_price - stop_loss_price) * position_size
        else:
            potential_profit = (entry_price - take_profit_price) * position_size
            potential_loss = (take_profit_price - entry_price) * position_size

        # Net profit/loss after fees
        net_profit = potential_profit - fee_calc.total_fee
        net_loss = potential_loss + fee_calc.total_fee

        # Expected value
        expected_value = (win_probability * net_profit) - ((1 - win_probability) * net_loss)

        # Take trade if:
        # 1. Expected profit exceeds fees
        # 2. Expected value is positive
        # 3. Net profit is positive
        should_take = (
            fee_calc.is_profitable and
            expected_value > 0 and
            net_profit > 0
        )

        return should_take, fee_calc

    def get_min_position_size(
        self,
        entry_price: float,
        expected_profit_pct: float
    ) -> float:
        """
        Calculate minimum position size to make trade worthwhile.

        Args:
            entry_price: Entry price
            expected_profit_pct: Expected profit percentage

        Returns:
            Minimum position size in units
        """
        # We need: (expected_profit_pct * notional) > (fee_rate * 2 * notional * multiplier)
        # Solving for minimum notional:
        # notional > (fee_rate * 2 * multiplier) / expected_profit_pct

        min_notional = (self.fee_rate * 2 * self.min_profit_multiplier) / expected_profit_pct
        min_position_size = min_notional / entry_price

        return min_position_size
