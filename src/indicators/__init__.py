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

        # VWAP (only if we have the required columns)
        if all(col in df.columns for col in ['high', 'low', 'volume']):
            result['vwap'] = ta.vwap(df['high'], df['low'], df['close'], df['volume'])
        else:
            result['vwap'] = None

        # Bollinger Bands
        bb = ta.bbands(df['close'], length=self.bb_length, std=self.bb_std)
        result['bb_upper'] = bb[f'BBU_{self.bb_length}_{self.bb_std}_{self.bb_std}']
        result['bb_lower'] = bb[f'BBL_{self.bb_length}_{self.bb_std}_{self.bb_std}']

        # Stochastic (only if we have the required columns)
        if all(col in df.columns for col in ['high', 'low']):
            stoch = ta.stoch(df['high'], df['low'], df['close'],
                            k=self.stoch_k, d=self.stoch_d, smooth_k=self.stoch_smooth)
            result['stoch_k'] = stoch[f'STOCHk_{self.stoch_k}_{self.stoch_d}_{self.stoch_smooth}']
            result['stoch_d'] = stoch[f'STOCHd_{self.stoch_k}_{self.stoch_d}_{self.stoch_smooth}']
        else:
            result['stoch_k'] = None
            result['stoch_d'] = None

        # ATR (only if we have the required columns)
        if all(col in df.columns for col in ['high', 'low']):
            result['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
        else:
            result['atr'] = None

        # Crossover price
        result['crossover_price'] = result.apply(
            lambda row: self.solver.solve_crossover_price(
                row['macd'], row['signal'],
                row['_ema_fast_1'], row['_ema_slow_1']
            ), axis=1
        )

        return result