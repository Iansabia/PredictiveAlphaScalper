import pandas as pd
import numpy as np
import yaml
from datetime import datetime
from dotenv import load_dotenv

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.backtest import Backtester
from src.strategy.signals import SignalGenerator, SignalType, Signal
from src.indicators import IndicatorEngine
from src.trading.alpaca_client import AlpacaClient

# Mock SignalGenerator to allow monkey-patching for tests
class OptimizedSignalGenerator(SignalGenerator):
    def __init__(self, config, strategy_mode='STRICT', adx_threshold=20):
        super().__init__(config)
        self.strategy_mode = strategy_mode
        self.adx_threshold = adx_threshold

    def check_long_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        # Volatility filter
        atr_pct = row.get('atr_pct')
        if atr_pct is not None and not pd.isna(atr_pct):
            if atr_pct < self.min_atr_pct or atr_pct > self.max_atr_pct:
                return None

        # Basic validity checks
        if pd.isna(row['histogram']) or pd.isna(prev_row['histogram']): return None
        if pd.isna(row['macd']) or pd.isna(prev_row['macd']): return None
        if pd.isna(row['signal']): return None

        # LOGIC VARIANTS
        hist_cross = prev_row['histogram'] <= 0 and row['histogram'] > 0
        hist_rising = row['histogram'] > prev_row['histogram'] and row['histogram'] > 0
        
        macd_confirmed = row['macd'] > row['signal']
        kalman_aligned = row.get('kalman_slope', 0) > 0
        adx_ok = row.get('adx', 0) > self.adx_threshold

        entry_signal = False
        
        if self.strategy_mode == 'STRICT':
            # Original: Zero Cross + Conf
            if hist_cross and macd_confirmed and kalman_aligned and adx_ok:
                entry_signal = True
        
        elif self.strategy_mode == 'RELAXED':
            # New: Zero Cross OR (Positive & Rising)
            # This allows entering mid-trend
            if (hist_cross or hist_rising) and macd_confirmed and kalman_aligned and adx_ok:
                entry_signal = True

        if entry_signal:
            stop_loss = row['close'] * (1 - self.atr_multiplier * row.get('atr_pct', 0.01))
            return Signal(SignalType.LONG, row['close'], stop_loss, "Optimized Long")
        return None

    def check_short_entry(self, row: pd.Series, prev_row: pd.Series) -> Signal | None:
        # Volatility filter
        atr_pct = row.get('atr_pct')
        if atr_pct is not None and not pd.isna(atr_pct):
            if atr_pct < self.min_atr_pct or atr_pct > self.max_atr_pct:
                return None

        if pd.isna(row['histogram']) or pd.isna(prev_row['histogram']): return None
        
        hist_cross = prev_row['histogram'] >= 0 and row['histogram'] < 0
        hist_falling = row['histogram'] < prev_row['histogram'] and row['histogram'] < 0
        
        macd_confirmed = row['macd'] < row['signal']
        kalman_aligned = row.get('kalman_slope', 0) < 0
        adx_ok = row.get('adx', 0) > self.adx_threshold

        entry_signal = False
        
        if self.strategy_mode == 'STRICT':
            if hist_cross and macd_confirmed and kalman_aligned and adx_ok:
                entry_signal = True
        
        elif self.strategy_mode == 'RELAXED':
            if (hist_cross or hist_falling) and macd_confirmed and kalman_aligned and adx_ok:
                entry_signal = True

        if entry_signal:
            stop_loss = row['close'] * (1 + self.atr_multiplier * row.get('atr_pct', 0.01))
            return Signal(
                SignalType.SHORT, row['close'], stop_loss, "Optimized Short"
            )
        return None

from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient

def run_optimization():
    load_dotenv()
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Assets to test
    symbols = ['BCH/USD', 'UNI/USD', 'DOGE/USD', 'BTC/USD']
    
    # Scenarios
    scenarios = [
        {'name': 'BASELINE', 'mode': 'STRICT', 'adx': 20},
        {'name': 'RELAXED_ADX20', 'mode': 'RELAXED', 'adx': 20},
        {'name': 'RELAXED_ADX15', 'mode': 'RELAXED', 'adx': 15},
    ]

    print(f"{'SCENARIO':<15} | {'SYMBOL':<8} | {'TRADES':<6} | {'PnL %':<8} | {'WIN RATE':<8}")
    print("-" * 65)

    client = AlpacaClient()

    for symbol in symbols:
        # Fetch data once per symbol
        try:
            df = client.get_bars(symbol, timeframe="1Min", limit=1000) # Get enough data
        except Exception as e:
            print(f"Failed to fetch data for {symbol}: {e}")
            continue

        for sc in scenarios:
            # Init backtester with data
            bt = Backtester(df, config)
            # OVERWRITE the generator
            bt.signals = OptimizedSignalGenerator(config, sc['mode'], sc['adx'])
            
            try:
                # Backtester.run() takes no args in this version
                results = bt.run() 
                trades = results.trades
                pnl = results.total_return * 100
                win_rate = results.win_rate * 100
                
                print(f"{sc['name']:<15} | {symbol:<8} | {len(trades):<6} | {pnl:>7.2f}% | {win_rate:>7.1f}%")
            except Exception as e:
                print(f"Error {symbol} {sc['name']}: {e}")

if __name__ == "__main__":
    run_optimization()
