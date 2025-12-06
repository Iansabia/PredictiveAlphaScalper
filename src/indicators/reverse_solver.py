class ReverseMACDSolver:
    """Calculates the price needed for MACD to cross signal.

    This solver uses the standard EMA-based MACD formulas to predict
    at what price the MACD line will cross the signal line.
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal
        self.alpha_fast = 2 / (fast + 1)
        self.alpha_slow = 2 / (slow + 1)
        self.alpha_signal = 2 / (signal + 1)

    def solve_crossover_price(
        self,
        current_macd: float,
        current_signal: float,
        ema_fast: float,
        ema_slow: float
    ) -> float | None:
        """
        Solve for price P where MACD(P) = Signal(P).

        Given current EMA values, this calculates what price would cause
        the MACD line to equal the signal line after one update.

        The math:
        - New EMA_fast = alpha_fast * P + (1 - alpha_fast) * ema_fast
        - New EMA_slow = alpha_slow * P + (1 - alpha_slow) * ema_slow
        - New MACD = New_EMA_fast - New_EMA_slow
        - New Signal = alpha_signal * New_MACD + (1 - alpha_signal) * current_signal

        Setting New_MACD = New_Signal and solving for P:

        Let a = alpha_fast - alpha_slow
        Let b = (1 - alpha_fast) * ema_fast - (1 - alpha_slow) * ema_slow

        Then: New_MACD = a * P + b

        And: New_Signal = alpha_signal * (a * P + b) + (1 - alpha_signal) * current_signal

        Setting New_MACD = New_Signal:
        a * P + b = alpha_signal * (a * P + b) + (1 - alpha_signal) * current_signal
        a * P + b = alpha_signal * a * P + alpha_signal * b + (1 - alpha_signal) * current_signal
        a * P - alpha_signal * a * P = alpha_signal * b - b + (1 - alpha_signal) * current_signal
        a * P * (1 - alpha_signal) = b * (alpha_signal - 1) + (1 - alpha_signal) * current_signal
        P = [b * (alpha_signal - 1) + (1 - alpha_signal) * current_signal] / [a * (1 - alpha_signal)]
        P = [-(1 - alpha_signal) * b + (1 - alpha_signal) * current_signal] / [a * (1 - alpha_signal)]
        P = (current_signal - b) / a

        Returns None if no valid solution exists.
        """
        a = self.alpha_fast - self.alpha_slow
        b = (1 - self.alpha_fast) * ema_fast - (1 - self.alpha_slow) * ema_slow

        # Avoid division by zero
        if abs(a) < 1e-10:
            return None

        # Simplified formula: P = (current_signal - b) / a
        price = (current_signal - b) / a

        # Sanity check: reject negative prices
        if price <= 0:
            return None

        return price

    def verify_crossover(
        self,
        price: float,
        ema_fast: float,
        ema_slow: float,
        current_signal: float
    ) -> tuple[float, float]:
        """
        Verify the solver by computing the new MACD and signal values
        after updating with the given price.

        Returns (new_macd, new_signal) so callers can verify they're equal.
        """
        new_ema_fast = self.alpha_fast * price + (1 - self.alpha_fast) * ema_fast
        new_ema_slow = self.alpha_slow * price + (1 - self.alpha_slow) * ema_slow
        new_macd = new_ema_fast - new_ema_slow
        new_signal = self.alpha_signal * new_macd + (1 - self.alpha_signal) * current_signal
        return new_macd, new_signal

    def proximity_to_crossover(
        self,
        current_price: float,
        crossover_price: float | None
    ) -> float:
        """Returns percentage distance to crossover price."""
        if crossover_price is None:
            return float('inf')
        return abs(current_price - crossover_price) / current_price
