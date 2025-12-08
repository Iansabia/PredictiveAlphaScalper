import pandas as pd
import pandas_ta as ta
import numpy as np
from .kalman import KalmanFilter
from .zlmacd import ZeroLagMACD
from .reverse_solver import ReverseMACDSolver

class IndicatorEngine:
    """Calculates all indicators for the strategy."""

    def __init__(self, config: dict):
        self.config = config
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
        
        # New: Regime detection settings
        self.regime_lookback = config.get('strategy', {}).get('regime_lookback', 100)
        self.regime_threshold = config.get('strategy', {}).get('regime_threshold', 0.02)
        
        # New: RSI settings
        self.rsi_period = config.get('strategy', {}).get('rsi_period', 14)
        
        # New: Volume settings
        self.volume_lookback = config.get('strategy', {}).get('volume_lookback', 20)
    
    def detect_regime(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect market regime: BULL, BEAR, or SIDEWAYS.
        - BULL: Price > SMA by threshold (don't scalp, ride trend)
        - BEAR: Price < SMA by threshold (scalp shorts)
        - SIDEWAYS: Neutral zone (scalping works best here)
        """
        sma = df['close'].rolling(self.regime_lookback).mean()
        
        def classify(close, sma_val):
            if pd.isna(sma_val):
                return 'SIDEWAYS'
            pct_diff = (close - sma_val) / sma_val
            if pct_diff > self.regime_threshold:
                return 'BULL'
            elif pct_diff < -self.regime_threshold:
                return 'BEAR'
            else:
                return 'SIDEWAYS'
        
        return pd.Series([classify(c, s) for c, s in zip(df['close'], sma)], index=df.index)
    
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
            atr_period = self.config.get('risk', {}).get('atr_period', 14)
            result['atr'] = ta.atr(df['high'], df['low'], df['close'], length=atr_period)
            # Normalize ATR as percentage of price (fixes BTC vs ETH disparity)
            result['atr_pct'] = result['atr'] / df['close']
            
            # ADX (Trend Strength) - Standard length 14
            adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
            if adx_df is not None:
                # pandas_ta returns columns like ADX_14, DMP_14, DMN_14
                result['adx'] = adx_df['ADX_14']
            else:
                result['adx'] = 0
        else:
            result['atr'] = None
            result['atr_pct'] = None
            result['adx'] = 0

        # NEW: RSI for momentum confirmation
        rsi = ta.rsi(df['close'], length=self.rsi_period)
        result['rsi'] = rsi
        # RSI momentum: rising from oversold is bullish
        result['rsi_rising'] = rsi > rsi.shift(1)
        
        # NEW: Volume normalization (volume relative to recent average)
        if 'volume' in df.columns:
            avg_volume = df['volume'].rolling(self.volume_lookback).mean()
            result['volume_ratio'] = df['volume'] / avg_volume
            result['volume_above_avg'] = result['volume_ratio'] > 1.0
        else:
            result['volume_ratio'] = 1.0
            result['volume_above_avg'] = True
        
        # NEW: Market Regime Detection
        result['regime'] = self.detect_regime(df)
        
        # Regime SMA for dashboard display
        result['regime_sma'] = df['close'].rolling(self.regime_lookback).mean()

        # Crossover price
        result['crossover_price'] = result.apply(
            lambda row: self.solver.solve_crossover_price(
                row['macd'], row['signal'],
                row['_ema_fast_1'], row['_ema_slow_1']
            ), axis=1
        )

        # Add prev_histogram for easier access in signals
        result['prev_histogram'] = result['histogram'].shift(1)

        return result