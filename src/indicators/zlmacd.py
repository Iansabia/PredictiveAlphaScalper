import pandas as pd


def dema(series: pd.Series, period: int) -> pd.Series:
    """Double Exponential Moving Average: 2*EMA - EMA(EMA)"""
    ema1 = series.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    return 2 * ema1 - ema2


class ZeroLagMACD:
    """Zero-Lag MACD using DEMA instead of EMA."""

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def calculate(self, prices: pd.Series) -> pd.DataFrame:
        """Calculate ZL-MACD components."""
        dema_fast = dema(prices, self.fast)
        dema_slow = dema(prices, self.slow)

        macd_line = dema_fast - dema_slow
        signal_line = dema(macd_line, self.signal)
        histogram = macd_line - signal_line

        return pd.DataFrame({
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram,
            'histogram_rising': histogram > histogram.shift(1),
            'histogram_falling': histogram < histogram.shift(1),
            # Store internals for reverse solver
            '_ema_fast_1': prices.ewm(span=self.fast, adjust=False).mean(),
            '_ema_slow_1': prices.ewm(span=self.slow, adjust=False).mean(),
        }, index=prices.index)
