"""
Multi-Symbol Backtest Runner with New Model Fixes
Runs backtests on multiple symbols to validate the updated strategy.
"""

import yaml
import sys
import os
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester

load_dotenv()

SYMBOLS = ['BTC/USD', 'ETH/USD', 'DOGE/USD', 'XRP/USD', 'SOL/USD']
BARS = 2000  # ~33 hours of 1-min data
INITIAL_CAPITAL = 10000

def main():
    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    client = AlpacaClient()
    
    print("=" * 80)
    print("MULTI-SYMBOL BACKTEST - NEW MODEL VALIDATION")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print(f"\nConfig Summary:")
    print(f"  MACD: {config['zlmacd']['fast']}/{config['zlmacd']['slow']}/{config['zlmacd']['signal']}")
    print(f"  ADX Threshold: {config['strategy'].get('adx_threshold', 20)}")
    print(f"  Max Candles: {config['risk']['max_candles_open']}")
    print(f"  ATR Multiplier: {config['risk']['atr_multiplier']}")
    print(f"  Reversal Exit Profit: {config['strategy'].get('reversal_exit_profit_pct', 0.002)*100:.1f}%")
    print()
    
    results = []
    
    for symbol in SYMBOLS:
        print(f"\n{'─'*60}")
        print(f"Testing: {symbol}")
        print(f"{'─'*60}")
        
        try:
            # Fetch data
            df = client.get_bars(symbol, timeframe="1Min", limit=BARS)
            if len(df) < config['trading']['warmup_bars'] + 50:
                print(f"  ⚠️ Not enough data ({len(df)} bars)")
                continue
                
            print(f"  📊 Loaded {len(df)} bars")
            print(f"  📅 Date range: {df.index[0]} to {df.index[-1]}")
            
            # Calculate buy-and-hold benchmark
            bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
            
            # Run backtest
            bt = Backtester(df, config, initial_capital=INITIAL_CAPITAL)
            result = bt.run()
            
            strategy_return = result.total_return * 100
            alpha = strategy_return - bh_return
            
            results.append({
                'symbol': symbol,
                'strategy_return': strategy_return,
                'bh_return': bh_return,
                'alpha': alpha,
                'sharpe': result.sharpe_ratio,
                'max_dd': result.max_drawdown * 100,
                'win_rate': result.win_rate * 100,
                'profit_factor': result.profit_factor,
                'trades': result.total_trades,
                'avg_bars': result.avg_bars_held
            })
            
            # Print results
            color_strat = '\033[92m' if strategy_return > 0 else '\033[91m'
            color_alpha = '\033[92m' if alpha > 0 else '\033[91m'
            reset = '\033[0m'
            
            print(f"  ✅ Strategy Return: {color_strat}{strategy_return:+.2f}%{reset}")
            print(f"  📈 Buy & Hold:      {bh_return:+.2f}%")
            print(f"  🎯 Alpha:           {color_alpha}{alpha:+.2f}%{reset}")
            print(f"  📉 Max Drawdown:    {result.max_drawdown*100:.2f}%")
            print(f"  🏆 Win Rate:        {result.win_rate*100:.1f}%")
            print(f"  📊 Profit Factor:   {result.profit_factor:.2f}")
            print(f"  🔢 Total Trades:    {result.total_trades}")
            print(f"  ⏱️ Avg Bars Held:   {result.avg_bars_held:.1f}")
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
    
    # Summary
    if results:
        print("\n" + "=" * 80)
        print("AGGREGATE RESULTS")
        print("=" * 80)
        
        avg_return = sum(r['strategy_return'] for r in results) / len(results)
        avg_alpha = sum(r['alpha'] for r in results) / len(results)
        avg_wr = sum(r['win_rate'] for r in results) / len(results)
        total_trades = sum(r['trades'] for r in results)
        profitable = sum(1 for r in results if r['strategy_return'] > 0)
        beat_bh = sum(1 for r in results if r['alpha'] > 0)
        
        print(f"\n  Symbols Tested:      {len(results)}")
        print(f"  Profitable:          {profitable}/{len(results)} ({profitable/len(results)*100:.0f}%)")
        print(f"  Beat Buy & Hold:     {beat_bh}/{len(results)} ({beat_bh/len(results)*100:.0f}%)")
        print(f"  Avg Strategy Return: {avg_return:+.2f}%")
        print(f"  Avg Alpha vs B&H:    {avg_alpha:+.2f}%")
        print(f"  Avg Win Rate:        {avg_wr:.1f}%")
        print(f"  Total Trades:        {total_trades}")
        
        # Per-symbol table
        print(f"\n{'─'*80}")
        print(f"{'Symbol':<10} {'Return':>10} {'B&H':>10} {'Alpha':>10} {'WinRate':>10} {'Trades':>8}")
        print(f"{'─'*80}")
        for r in results:
            print(f"{r['symbol']:<10} {r['strategy_return']:>+9.2f}% {r['bh_return']:>+9.2f}% {r['alpha']:>+9.2f}% {r['win_rate']:>9.1f}% {r['trades']:>8}")
        print(f"{'─'*80}")
        
    print("\n✅ Backtest Complete\n")

if __name__ == "__main__":
    main()
