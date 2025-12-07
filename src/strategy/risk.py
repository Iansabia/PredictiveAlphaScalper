from dataclasses import dataclass, field
from datetime import date

@dataclass
class RiskManager:
    """Manages position sizing and daily loss limits."""
    
    risk_per_trade: float = 0.01      # 1% per trade
    max_daily_loss: float = 0.03      # 3% daily max
    
    daily_pnl: float = field(default=0.0, init=False)
    trade_date: date = field(default=None, init=False)
    
    def calculate_position_size(
        self,
        equity: float,
        entry_price: float,
        stop_loss: float,
        max_order_value: float = None,  # Auto-cap based on equity
        min_order_value: float = 10.0    # Minimum $10 for crypto
    ) -> float:
        """Size position so stop loss = risk_per_trade * equity."""
        risk_amount = equity * self.risk_per_trade
        price_risk = abs(entry_price - stop_loss)

        if price_risk == 0:
            return 0

        # Calculate shares based on risk
        shares = risk_amount / price_risk

        # Don't let order size exceed available equity
        # Use 95% of equity max to leave buffer for fees
        if max_order_value is None:
            max_order_value = equity * 0.95

        # Cap order value to max
        order_value = shares * entry_price
        if order_value > max_order_value:
            shares = max_order_value / entry_price

        # Ensure minimum order value (Alpaca crypto requirement)
        order_value = shares * entry_price
        if order_value < min_order_value:
            shares = min_order_value / entry_price

        # Final check: ensure we can afford it
        final_order_value = shares * entry_price
        if final_order_value > equity * 0.95:
            return 0  # Can't afford even minimum order

        return shares  # Return fractional shares for crypto
    
    def update_daily_pnl(self, pnl: float):
        """Track daily P&L."""
        today = date.today()
        if self.trade_date != today:
            self.daily_pnl = 0
            self.trade_date = today
        self.daily_pnl += pnl
    
    def can_trade(self, equity: float) -> bool:
        """Check if daily loss limit allows trading."""
        if self.daily_pnl < 0:
            loss_pct = abs(self.daily_pnl) / equity
            if loss_pct >= self.max_daily_loss:
                return False
        return True
    
    def get_daily_pnl_pct(self, equity: float) -> float:
        """Get daily P&L as percentage."""
        return self.daily_pnl / equity if equity > 0 else 0