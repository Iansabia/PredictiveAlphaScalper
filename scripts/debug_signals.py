"""
Debug script to check why trades aren't triggering.
"""
import yaml
from dotenv import load_dotenv
from src.trading.alpaca_client import AlpacaClient
from src.indicators import IndicatorEngine
from src.strategy.signals import SignalGenerator

load_dotenv()

with open('config/settings.yaml') as f:
    config = yaml.safe_load(f)

client = AlpacaClient()
indicators = IndicatorEngine(config)
signals = SignalGenerator(config)

assets = ['SOL/USD', 'BTC/USD', 'ETH/USD', 'AVAX/USD', 'DOGE/USD']

print("\n" + "="*80)
print("SIGNAL DEBUG - Why No Trades?")
print("="*80)

for symbol in assets:
    print(f"\n{'='*40}")
    print(f"  {symbol}")
    print(f"{'='*40}")
    
    try:
        df = client.get_bars(symbol, timeframe="1Min", limit=100)
        df = indicators.calculate(df)
        
        row = df.iloc[-1]
        prev_row = df.iloc[-2]
        
        # Check each filter
        print(f"\n  📊 Raw Indicators:")
        print(f"     Price:     ${row['close']:.4f}")
        print(f"     ADX:       {row.get('adx', 'N/A'):.1f} (threshold: {config['strategy']['adx_threshold']})")
        print(f"     RSI:       {row.get('rsi', 'N/A'):.1f} (bounds: {config['strategy']['rsi_oversold']}-{config['strategy']['rsi_overbought']})")
        print(f"     ATR %:     {row.get('atr_pct', 0)*100:.3f}% (min: {config['strategy']['min_atr_pct']*100}%, max: {config['strategy']['max_atr_pct']*100}%)")
        print(f"     Vol Ratio: {row.get('volume_ratio', 'N/A'):.2f}x (min: {config['strategy']['min_volume_ratio']}x)")
        print(f"     Regime:    {row.get('regime', 'N/A')}")
        print(f"     Histogram: {row.get('histogram', 'N/A'):.4f}")
        print(f"     Kalman:    {row.get('kalman_slope', 'N/A'):.6f}")
        
        # Check conditions
        print(f"\n  ✓/✗ Entry Conditions:")
        
        adx = row.get('adx', 0)
        adx_ok = adx > config['strategy']['adx_threshold']
        print(f"     ADX > {config['strategy']['adx_threshold']}: {'✓' if adx_ok else '✗'} ({adx:.1f})")
        
        atr_pct = row.get('atr_pct', 0)
        atr_ok = config['strategy']['min_atr_pct'] <= atr_pct <= config['strategy']['max_atr_pct']
        print(f"     ATR in range: {'✓' if atr_ok else '✗'} ({atr_pct*100:.3f}%)")
        
        vol = row.get('volume_ratio', 0)
        vol_ok = vol >= config['strategy']['min_volume_ratio']
        print(f"     Volume OK: {'✓' if vol_ok else '✗'} ({vol:.2f}x)")
        
        regime = row.get('regime', 'SIDEWAYS')
        regime_ok = not config['strategy'].get('use_regime_filter', True) or regime == 'SIDEWAYS'
        print(f"     Regime OK: {'✓' if regime_ok else '✗'} ({regime})")
        
        rsi = row.get('rsi', 50)
        rsi_rising = row.get('rsi_rising', False)
        print(f"     RSI Rising: {'✓' if rsi_rising else '✗'} ({rsi:.1f})")
        
        # Try to generate signal
        long_signal = signals.check_long_entry(row, prev_row)
        short_signal = signals.check_short_entry(row, prev_row)
        
        if long_signal:
            print(f"\n  🟢 LONG SIGNAL: {long_signal.reason}")
        elif short_signal:
            print(f"\n  🔴 SHORT SIGNAL: {short_signal.reason}")
        else:
            print(f"\n  ⚪ NO SIGNAL - Blocked by one or more conditions above")
            
    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "="*80)
