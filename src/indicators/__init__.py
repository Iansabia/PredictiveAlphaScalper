import pandas as pd
import pandas_ta as ta
from .kalman import KalmanFilter
from .zlmacd import ZeroLagMACD
from .reverse_solver import ReverseMACDSolver


class IndicatorEngine:
    """Calculates all indicators for the strategy."""

    def __init__(self, config: dict):
        self.kalman = KalmanFilter(
            R=config['kalman']['R'],
            Q=config['kalman']['Q']
        )
        self.zlmacd = ZeroLagMACD(
            fast=config['zlmacd']['fast'],
            slow=config['zlmacd']['slow'],
            signal=config['zlmacd']['signal']
        )
        self.solver = ReverseMACDSolver(
            fast=config['zlmacd']['fast'],
            slow=config['zlmacd']['slow'],
            signal=config['zlmacd']['signal']
        )
        self.bb_length = config['bollinger']['length']
        self.bb_std = config['bollinger']['std']
        self.stoch_k = config['stochastic']['k']
        self.stoch_d = config['stochastic']['d']
        self.stoch_smooth = config['stochastic']['smooth']

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all indicators to dataframe."""
        result = df.copy()

        # Kalman Filter
        kalman_df = self.kalman.filter_series(df['close'])
        result['kalman_price'] = kalman_df['kalman_price']
        result['kalman_slope'] = kalman_df['kalman_slope']

        # ZL-MACD (on Kalman-filtered prices)
        macd_df = self.zlmacd.calculate(result['kalman_price'])
        for col in macd_df.columns:
            result[col] = macd_df[col]

        # VWAP (requires high, low, close, volume and DatetimeIndex)
        has_ohlcv = all(col in df.columns for col in ['high', 'low', 'close', 'volume'])
        has_datetime_index = isinstance(df.index, pd.DatetimeIndex)
        if has_ohlcv and has_datetime_index:
            vwap_result = ta.vwap(df['high'], df['low'], df['close'], df['volume'])
            result['vwap'] = vwap_result if vwap_result is not None else df['close']
        else:
            # Fallback: use close as VWAP if OHLCV not available or no datetime index
            result['vwap'] = df['close']

        # Bollinger Bands
        bb = ta.bbands(df['close'], length=self.bb_length, std=self.bb_std)
        if bb is not None:
            # Find the upper and lower band columns dynamically
            # pandas_ta can use different naming conventions
            bb_upper_col = [c for c in bb.columns if c.startswith('BBU_')]
            bb_lower_col = [c for c in bb.columns if c.startswith('BBL_')]
            if bb_upper_col and bb_lower_col:
                result['bb_upper'] = bb[bb_upper_col[0]]
                result['bb_lower'] = bb[bb_lower_col[0]]
            else:
                result['bb_upper'] = df['close']
                result['bb_lower'] = df['close']
        else:
            result['bb_upper'] = df['close']
            result['bb_lower'] = df['close']

        # Stochastic (requires high, low, close)
        if all(col in df.columns for col in ['high', 'low', 'close']):
            stoch = ta.stoch(df['high'], df['low'], df['close'],
                            k=self.stoch_k, d=self.stoch_d, smooth_k=self.stoch_smooth)
            if stoch is not None:
                result['stoch_k'] = stoch[f'STOCHk_{self.stoch_k}_{self.stoch_d}_{self.stoch_smooth}']
                result['stoch_d'] = stoch[f'STOCHd_{self.stoch_k}_{self.stoch_d}_{self.stoch_smooth}']
            else:
                result['stoch_k'] = 50.0
                result['stoch_d'] = 50.0
        else:
            result['stoch_k'] = 50.0
            result['stoch_d'] = 50.0

        # ATR (requires high, low, close)
        if all(col in df.columns for col in ['high', 'low', 'close']):
            result['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
        else:
            # Fallback: estimate ATR from close price volatility
            result['atr'] = df['close'].rolling(14).std()

        # Crossover price prediction
        result['crossover_price'] = result.apply(
            lambda row: self.solver.solve_crossover_price(
                row['macd'], row['signal'],
                row['_ema_fast_1'], row['_ema_slow_1']
            ) if pd.notna(row['macd']) and pd.notna(row['signal']) else None,
            axis=1
        )

        return result


__all__ = ['KalmanFilter', 'ZeroLagMACD', 'ReverseMACDSolver', 'IndicatorEngine']
