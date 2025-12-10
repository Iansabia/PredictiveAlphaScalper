"""
Test MACD Convergence Entry Timing
Compares performance with and without MACD convergence filter.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
import time
import json

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester


def test_with_and_without_convergence(symbol: str, bars: int = 20000):
    """Test same symbol with and without MACD convergence filter."""
    load_dotenv()
    
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    client = AlpacaClient()
    
    print(f"\n{'='*80}")
    print(f"Testing {symbol} - MACD Convergence Filter Comparison")
    print(f"{'='*80}\n")
    
    # Get data
    try:
        df = client.get_bars(symbol, timeframe="1Min", limit=bars)
        if len(df) < config['trading']['warmup_bars']:
            print(f"❌ Insufficient data: {len(df)} bars")
            return None
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return None
    
    results = {}
    
    # Test 1: WITHOUT convergence filter (original)
    print("📊 Test 1: WITHOUT MACD Convergence Filter (Original)")
    print("-" * 80)
    config_no_conv = config.copy()
    config_no_conv['strategy']['require_macd_convergence'] = False
    
    bt1 = Backtester(df, config_no_conv, initial_capital=100000)
    res1 = bt1.run()
    
    # Analyze entry timing
    trades1 = res1.trades
    entry_histograms = []
    entry_histogram_changes = []
    
    for trade in trades1:
        entry_idx = trade['entry_idx']
        if entry_idx > 0:
            # Get histogram at entry
            indicators_df = bt1.indicators.calculate(df)
            hist_at_entry = indicators_df.iloc[entry_idx].get('histogram', 0)
            hist_prev = indicators_df.iloc[entry_idx - 1].get('histogram', 0)
            hist_change = hist_at_entry - hist_prev
            
            entry_histograms.append(hist_at_entry)
            entry_histogram_changes.append(hist_change)
    
    results['without_convergence'] = {
        'total_return': res1.total_return,
        'sharpe': res1.sharpe_ratio,
        'win_rate': res1.win_rate,
        'profit_factor': res1.profit_factor,
        'max_dd': res1.max_drawdown,
        'total_trades': res1.total_trades,
        'avg_entry_histogram': np.mean(entry_histograms) if entry_histograms else 0,
        'avg_entry_hist_change': np.mean(entry_histogram_changes) if entry_histogram_changes else 0,
    }
    
    print(f"  Return:     {res1.total_return*100:+.2f}%")
    print(f"  Sharpe:     {res1.sharpe_ratio:.2f}")
    print(f"  Win Rate:   {res1.win_rate*100:.1f}%")
    print(f"  Trades:     {res1.total_trades}")
    print(f"  Avg Entry Hist: {np.mean(entry_histograms):.4f}" if entry_histograms else "  Avg Entry Hist: N/A")
    print(f"  Avg Hist Change: {np.mean(entry_histogram_changes):.4f}" if entry_histogram_changes else "  Avg Hist Change: N/A")
    
    # Test 2: WITH convergence filter (new)
    print(f"\n📊 Test 2: WITH MACD Convergence Filter (Improved)")
    print("-" * 80)
    config_with_conv = config.copy()
    config_with_conv['strategy']['require_macd_convergence'] = True
    
    bt2 = Backtester(df, config_with_conv, initial_capital=100000)
    res2 = bt2.run()
    
    # Analyze entry timing
    trades2 = res2.trades
    entry_histograms2 = []
    entry_histogram_changes2 = []
    
    for trade in trades2:
        entry_idx = trade['entry_idx']
        if entry_idx > 0:
            indicators_df = bt2.indicators.calculate(df)
            hist_at_entry = indicators_df.iloc[entry_idx].get('histogram', 0)
            hist_prev = indicators_df.iloc[entry_idx - 1].get('histogram', 0)
            hist_change = hist_at_entry - hist_prev
            
            entry_histograms2.append(hist_at_entry)
            entry_histogram_changes2.append(hist_change)
    
    results['with_convergence'] = {
        'total_return': res2.total_return,
        'sharpe': res2.sharpe_ratio,
        'win_rate': res2.win_rate,
        'profit_factor': res2.profit_factor,
        'max_dd': res2.max_drawdown,
        'total_trades': res2.total_trades,
        'avg_entry_histogram': np.mean(entry_histograms2) if entry_histograms2 else 0,
        'avg_entry_hist_change': np.mean(entry_histogram_changes2) if entry_histogram_changes2 else 0,
    }
    
    print(f"  Return:     {res2.total_return*100:+.2f}%")
    print(f"  Sharpe:     {res2.sharpe_ratio:.2f}")
    print(f"  Win Rate:   {res2.win_rate*100:.1f}%")
    print(f"  Trades:     {res2.total_trades}")
    print(f"  Avg Entry Hist: {np.mean(entry_histograms2):.4f}" if entry_histograms2 else "  Avg Entry Hist: N/A")
    print(f"  Avg Hist Change: {np.mean(entry_histogram_changes2):.4f}" if entry_histogram_changes2 else "  Avg Hist Change: N/A")
    
    # Comparison
    print(f"\n📈 Comparison")
    print("-" * 80)
    ret_improvement = (res2.total_return - res1.total_return) * 100
    sharpe_improvement = res2.sharpe_ratio - res1.sharpe_ratio
    wr_improvement = (res2.win_rate - res1.win_rate) * 100
    
    print(f"  Return Change:    {ret_improvement:+.2f}%")
    print(f"  Sharpe Change:    {sharpe_improvement:+.2f}")
    print(f"  Win Rate Change:  {wr_improvement:+.1f}%")
    print(f"  Trade Count:      {res2.total_trades} vs {res1.total_trades} ({res2.total_trades - res1.total_trades:+d})")
    
    if res2.total_return > res1.total_return and res2.sharpe_ratio > res1.sharpe_ratio:
        print(f"\n✅ MACD Convergence filter IMPROVES performance!")
    elif res2.total_return > res1.total_return:
        print(f"\n⚠️  MACD Convergence filter improves return but reduces Sharpe")
    else:
        print(f"\n❌ MACD Convergence filter reduces performance")
    
    results['improvement'] = {
        'return_change_pct': ret_improvement,
        'sharpe_change': sharpe_improvement,
        'win_rate_change_pct': wr_improvement,
        'trade_count_change': res2.total_trades - res1.total_trades
    }
    
    return results


def run_comprehensive_test():
    """Test multiple symbols."""
    symbols = ['DOGE/USD', 'BTC/USD', 'ETH/USD', 'SOL/USD', 'XOM', 'HD', 'MSFT']
    
    print("\n" + "="*80)
    print("MACD CONVERGENCE FILTER - COMPREHENSIVE TEST")
    print("="*80)
    
    all_results = {}
    
    for symbol in symbols:
        time.sleep(0.5)  # Rate limiting
        result = test_with_and_without_convergence(symbol, bars=15000)
        if result:
            all_results[symbol] = result
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY ACROSS ALL SYMBOLS")
    print("="*80)
    
    improvements = []
    for symbol, result in all_results.items():
        imp = result.get('improvement', {})
        improvements.append({
            'symbol': symbol,
            'return_change': imp.get('return_change_pct', 0),
            'sharpe_change': imp.get('sharpe_change', 0),
            'win_rate_change': imp.get('win_rate_change_pct', 0),
        })
    
    if improvements:
        df_imp = pd.DataFrame(improvements)
        
        print(f"\nAverage Improvements:")
        print(f"  Return:    {df_imp['return_change'].mean():+.2f}%")
        print(f"  Sharpe:    {df_imp['sharpe_change'].mean():+.2f}")
        print(f"  Win Rate:  {df_imp['win_rate_change'].mean():+.1f}%")
        
        print(f"\nSymbols Improved: {(df_imp['return_change'] > 0).sum()}/{len(df_imp)}")
        print(f"Symbols with Better Sharpe: {(df_imp['sharpe_change'] > 0).sum()}/{len(df_imp)}")
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'macd_convergence_test_{timestamp}.json'
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\n📁 Results saved to: {output_file}")
    
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test MACD convergence filter")
    parser.add_argument('--symbol', help='Single symbol to test')
    parser.add_argument('--bars', type=int, default=15000, help='Number of bars')
    parser.add_argument('--all', action='store_true', help='Test all recommended symbols')
    
    args = parser.parse_args()
    
    if args.all:
        run_comprehensive_test()
    elif args.symbol:
        test_with_and_without_convergence(args.symbol, args.bars)
    else:
        run_comprehensive_test()



