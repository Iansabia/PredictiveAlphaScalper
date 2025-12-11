#!/usr/bin/env python3
"""
Debug version of alpha scanner to see what's happening
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

from src.strategy.universal_alpha_engine import (
    UniversalAlphaEngine,
    FeatureEngine,
    AssetProfile,
    AlphaSignal,
    SignalDirection,
    AlphaType
)

# Fetch some data
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame

print("Fetching BTC/USD data...")
client = CryptoHistoricalDataClient()
request = CryptoBarsRequest(
    symbol_or_symbols='BTC/USD',
    timeframe=TimeFrame.Hour,
    start=datetime.now() - timedelta(days=30),
    end=datetime.now()
)
bars = client.get_crypto_bars(request)

df = pd.DataFrame([{
    'timestamp': bar.timestamp,
    'open': bar.open,
    'high': bar.high,
    'low': bar.low,
    'close': bar.close,
    'volume': bar.volume
} for bar in bars.data['BTC/USD']])
df.set_index('timestamp', inplace=True)

print(f"Got {len(df)} bars")
print(f"Latest close: ${df['close'].iloc[-1]:,.2f}")

# Calculate features
print("\nCalculating features...")
fe = FeatureEngine()
df_features = fe.calculate_all_features(df, 'BTC/USD')

# Check latest values
latest = df_features.iloc[-1]
prev = df_features.iloc[-2]

print("\n" + "=" * 60)
print("LATEST INDICATOR VALUES FOR BTC/USD")
print("=" * 60)

print(f"\nPRICE:")
print(f"  Close: ${latest['close']:,.2f}")
print(f"  Price to SMA20: {latest['price_to_sma_20']*100:+.2f}%")
print(f"  Price to SMA50: {latest['price_to_sma_50']*100:+.2f}%")

print(f"\nMOMENTUM:")
print(f"  RSI(14): {latest['rsi_14']:.1f}")
print(f"  MACD Hist: {latest['macd_hist']:.2f}")
print(f"  ZL-MACD Hist: {latest['zl_macd_hist']:.2f}")
print(f"  ADX: {latest['adx']:.1f}")
print(f"  +DI - -DI: {latest['di_diff']:.1f}")

print(f"\nMEAN REVERSION:")
print(f"  Z-Score(20): {latest['z_score_20']:.2f}")
print(f"  BB Position(20): {latest['bb_position_20']:.2f}")
print(f"  Stoch K(14): {latest['stoch_k_14']:.1f}")

print(f"\nVOLATILITY:")
print(f"  ATR(14): ${latest['atr_14']:.2f}")
print(f"  ATR %: {latest['atr_pct_14']*100:.2f}%")
print(f"  Volatility(20): {latest['volatility_20']*100:.1f}%")

print(f"\nMICROSTRUCTURE:")
print(f"  Volume Ratio(20): {latest['volume_ratio_20']:.2f}")
print(f"  Efficiency(20): {latest['efficiency_20']:.2f}")
print(f"  Bar Momentum: {latest['bar_momentum']:.2f}")

print(f"\nREGIME:")
print(f"  Regime: {latest['regime']}")
print(f"  Trend Strength: {latest['trend_strength']*100:.2f}%")

# Now check momentum conditions manually
print("\n" + "=" * 60)
print("CHECKING MOMENTUM LONG CONDITIONS")
print("=" * 60)

conditions = {
    'ADX > 25': latest['adx'] > 25,
    'DI Diff > 0': latest['di_diff'] > 0,
    'ZL-MACD Hist > 0': latest['zl_macd_hist'] > 0,
    'ZL-MACD Hist Rising': latest['zl_macd_hist'] > prev['zl_macd_hist'],
    'RSI 50-70': 50 < latest['rsi_14'] < 70,
    'Close > EMA21': latest['close'] > latest['ema_21'],
    'Efficiency > 0.3': latest['efficiency_20'] > 0.3,
}

for name, result in conditions.items():
    status = "✅" if result else "❌"
    print(f"  {status} {name}: {result}")

print(f"\n  Conditions met: {sum(conditions.values())}/{len(conditions)}")
print(f"  Need 5+ for signal")

# Check mean reversion conditions
print("\n" + "=" * 60)
print("CHECKING MEAN REVERSION (OVERSOLD) CONDITIONS")
print("=" * 60)

oversold = {
    'RSI < 30': latest['rsi_14'] < 30,
    'Z-Score < -2': latest['z_score_20'] < -2.0,
    'BB Position < 0.1': latest['bb_position_20'] < 0.1,
    'Stoch K < 20': latest['stoch_k_14'] < 20,
    'Lower Shadow > 0.5': latest['lower_shadow'] > 0.5,
    'ADX < 25': latest['adx'] < 25,
}

for name, result in oversold.items():
    status = "✅" if result else "❌"
    print(f"  {status} {name}: {result}")

print(f"\n  Conditions met: {sum(oversold.values())}/{len(oversold)}")
print(f"  Need 4+ for signal")

# Check overbought
print("\n" + "=" * 60)
print("CHECKING MEAN REVERSION (OVERBOUGHT) CONDITIONS")
print("=" * 60)

overbought = {
    'RSI > 70': latest['rsi_14'] > 70,
    'Z-Score > 2': latest['z_score_20'] > 2.0,
    'BB Position > 0.9': latest['bb_position_20'] > 0.9,
    'Stoch K > 80': latest['stoch_k_14'] > 80,
    'Upper Shadow > 0.5': latest['upper_shadow'] > 0.5,
    'ADX < 25': latest['adx'] < 25,
}

for name, result in overbought.items():
    status = "✅" if result else "❌"
    print(f"  {status} {name}: {result}")

print(f"\n  Conditions met: {sum(overbought.values())}/{len(overbought)}")

# Check breakout
print("\n" + "=" * 60)
print("CHECKING BREAKOUT CONDITIONS")
print("=" * 60)

breakout = {
    'Breakout Up 20': latest['breakout_up_20'],
    'Squeeze Released': prev.get('squeeze', False) and not latest.get('squeeze', True),
    'Volume Surge': latest.get('volume_ratio_20', 1) > 1.5,
    'ADX > 20': latest['adx'] > 20,
    'Close > Resistance': latest['close'] > latest['resistance_20'],
}

for name, result in breakout.items():
    status = "✅" if result else "❌"
    print(f"  {status} {name}: {result}")

print(f"\n  Conditions met: {sum(breakout.values())}/{len(breakout)}")

# Summary
print("\n" + "=" * 60)
print("DIAGNOSIS")
print("=" * 60)

if sum(conditions.values()) >= 5:
    print("  ✅ MOMENTUM LONG signal would fire")
else:
    print(f"  ❌ MOMENTUM LONG needs {5 - sum(conditions.values())} more conditions")

if sum(oversold.values()) >= 4:
    print("  ✅ MEAN REVERSION LONG signal would fire")
else:
    print(f"  ❌ MEAN REVERSION LONG needs {4 - sum(oversold.values())} more conditions")

if sum(overbought.values()) >= 4:
    print("  ✅ MEAN REVERSION SHORT signal would fire (but can't short crypto)")
else:
    print(f"  ❌ MEAN REVERSION SHORT needs {4 - sum(overbought.values())} more conditions")

if sum(breakout.values()) >= 3:
    print("  ✅ BREAKOUT signal would fire")
else:
    print(f"  ❌ BREAKOUT needs {3 - sum(breakout.values())} more conditions")

print("\n" + "=" * 60)
print("MARKET INTERPRETATION")
print("=" * 60)

if latest['adx'] > 25:
    if latest['di_diff'] > 0:
        print("  📈 Market is in a STRONG UPTREND")
    else:
        print("  📉 Market is in a STRONG DOWNTREND")
else:
    print("  ↔️ Market is RANGING/CONSOLIDATING")

if latest['rsi_14'] > 70:
    print("  ⚠️ RSI is OVERBOUGHT - potential pullback")
elif latest['rsi_14'] < 30:
    print("  ⚠️ RSI is OVERSOLD - potential bounce")
else:
    print("  ✅ RSI is neutral")

if latest['z_score_20'] > 2:
    print("  ⚠️ Price is 2+ std devs ABOVE mean - extended")
elif latest['z_score_20'] < -2:
    print("  ⚠️ Price is 2+ std devs BELOW mean - oversold")
else:
    print("  ✅ Price is within normal range")
