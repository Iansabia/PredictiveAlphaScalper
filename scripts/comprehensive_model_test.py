"""
Comprehensive Model Evaluation: Backtests + Monte Carlo Simulations
Tests the Predictive Alpha Scalper across multiple assets and market conditions.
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
from monte_carlo_sim import MonteCarloSimulator

def run_comprehensive_tests():
    """Run full suite of backtests and Monte Carlo simulations."""
    load_dotenv()
    
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    client = AlpacaClient()
    
    # Broad crypto portfolio test
    assets = ['BTC/USD', 'ETH/USD', 'DOGE/USD', 'SOL/USD', 'XRP/USD', 'LINK/USD', 
              'LTC/USD', 'AVAX/USD', 'SHIB/USD', 'ADA/USD', 'DOT/USD', 'MATIC/USD']
    
    # Test parameters - EXTENDED for longer backtest
    BARS = 50000  # Max available (~35 days of 1-min data)
    MC_SIMULATIONS = 30  # Reduced for speed
    INITIAL_CAPITAL = 100000
    
    results = {
        'backtests': [],
        'monte_carlo': [],
        'stress_tests': {'bull': [], 'bear': []},
        'summary': {}
    }
    
    print("\n" + "="*80)
    print("🔬 COMPREHENSIVE MODEL EVALUATION")
    print(f"Assets: {len(assets)} | Bars: {BARS} | MC Sims: {MC_SIMULATIONS}")
    print("="*80 + "\n")
    
    # =====================================================
    # PHASE 1: Standard Backtests
    # =====================================================
    print("\n" + "-"*60)
    print("📊 PHASE 1: STANDARD BACKTESTS")
    print("-"*60)
    
    for symbol in assets:
        print(f"\n  Testing {symbol}...")
        try:
            time.sleep(0.5)  # Rate limit
            df = client.get_bars(symbol, timeframe="1Min", limit=BARS)
            
            if len(df) < config['trading']['warmup_bars']:
                print(f"    ⚠️ Insufficient data ({len(df)} bars). Skipping.")
                continue
            
            bt = Backtester(df, config, initial_capital=INITIAL_CAPITAL)
            res = bt.run()
            
            # Buy & hold benchmark
            bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1)
            
            results['backtests'].append({
                'symbol': symbol,
                'bars': len(df),
                'total_return': res.total_return,
                'sharpe': res.sharpe_ratio,
                'max_dd': res.max_drawdown,
                'win_rate': res.win_rate,
                'profit_factor': res.profit_factor,
                'total_trades': res.total_trades,
                'buy_hold_return': bh_return,
                'alpha': res.total_return - bh_return
            })
            
            status = "✅" if res.total_return > 0 else "⚠️"
            print(f"    {status} Return: {res.total_return*100:+.2f}% | Sharpe: {res.sharpe_ratio:.2f} | Trades: {res.total_trades}")
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
    
    # =====================================================
    # PHASE 2: Monte Carlo Simulations
    # =====================================================
    print("\n" + "-"*60)
    print("🎲 PHASE 2: MONTE CARLO SIMULATIONS")
    print("-"*60)
    
    for symbol in assets[:4]:  # Top 4 assets for MC (time constraint)
        print(f"\n  Simulating {symbol} ({MC_SIMULATIONS} runs)...")
        try:
            time.sleep(0.5)
            df = client.get_bars(symbol, timeframe="1Min", limit=BARS)
            
            if len(df) < 500:
                print(f"    ⚠️ Insufficient data. Skipping.")
                continue
            
            mc = MonteCarloSimulator(df, config, num_simulations=MC_SIMULATIONS, initial_capital=INITIAL_CAPITAL)
            mc_results = mc.run()
            
            results['monte_carlo'].append({
                'symbol': symbol,
                'mean_return': mc_results['total_return'].mean(),
                'median_return': mc_results['total_return'].median(),
                'std_return': mc_results['total_return'].std(),
                'worst_return': mc_results['total_return'].min(),
                'best_return': mc_results['total_return'].max(),
                'prob_profit': (mc_results['total_return'] > 0).sum() / len(mc_results) * 100,
                'mean_sharpe': mc_results['sharpe_ratio'].mean(),
                'mean_dd': mc_results['max_drawdown'].mean(),
                'mean_wr': mc_results['win_rate'].mean()
            })
            
            prob = (mc_results['total_return'] > 0).sum() / len(mc_results) * 100
            print(f"    📈 Prob Profit: {prob:.1f}% | Mean Return: {mc_results['total_return'].mean()*100:+.2f}%")
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
    
    # =====================================================
    # PHASE 3: Bull Market Stress Test
    # =====================================================
    print("\n" + "-"*60)
    print("🐂 PHASE 3: BULL MARKET STRESS TEST")
    print("-"*60)
    
    symbol = 'BTC/USD'
    window_size = 1000
    
    try:
        start_date = datetime.now() - timedelta(days=30)
        df = client.get_bars(symbol, timeframe="1Min", limit=10000, start_date=start_date)
        
        if len(df) >= window_size:
            best_return = -1.0
            best_idx = 0
            
            for i in range(0, len(df) - window_size, 50):
                window = df.iloc[i:i+window_size]
                ret = (window.iloc[-1]['close'] - window.iloc[0]['close']) / window.iloc[0]['close']
                if ret > best_return:
                    best_return = ret
                    best_idx = i
            
            bull_window = df.iloc[best_idx:best_idx+window_size]
            bt = Backtester(bull_window, config)
            res = bt.run()
            
            capture = res.total_return / best_return if best_return > 0 else 0
            
            results['stress_tests']['bull'] = {
                'buy_hold_return': best_return,
                'bot_return': res.total_return,
                'capture_ratio': capture,
                'trades': res.total_trades,
                'win_rate': res.win_rate,
                'period': f"{bull_window.index[0]} to {bull_window.index[-1]}"
            }
            
            status = "✅" if capture > 0.3 else "⚠️"
            print(f"  {status} Bull Period B&H: +{best_return*100:.2f}% | Bot: +{res.total_return*100:.2f}% | Capture: {capture*100:.1f}%")
    except Exception as e:
        print(f"  ❌ Bull test error: {e}")
    
    # =====================================================
    # PHASE 4: Bear Market Stress Test
    # =====================================================
    print("\n" + "-"*60)
    print("🐻 PHASE 4: BEAR MARKET STRESS TEST")
    print("-"*60)
    
    try:
        if len(df) >= window_size:
            worst_return = 1.0
            worst_idx = 0
            
            for i in range(0, len(df) - window_size, 50):
                window = df.iloc[i:i+window_size]
                ret = (window.iloc[-1]['close'] - window.iloc[0]['close']) / window.iloc[0]['close']
                if ret < worst_return:
                    worst_return = ret
                    worst_idx = i
            
            bear_window = df.iloc[worst_idx:worst_idx+window_size]
            bt = Backtester(bear_window, config)
            res = bt.run()
            
            alpha = res.total_return - worst_return
            
            results['stress_tests']['bear'] = {
                'buy_hold_return': worst_return,
                'bot_return': res.total_return,
                'alpha_generated': alpha,
                'max_dd': res.max_drawdown,
                'trades': res.total_trades,
                'win_rate': res.win_rate,
                'period': f"{bear_window.index[0]} to {bear_window.index[-1]}"
            }
            
            status = "✅" if res.total_return > worst_return else "⚠️"
            print(f"  {status} Bear Period B&H: {worst_return*100:.2f}% | Bot: {res.total_return*100:+.2f}% | Alpha: +{alpha*100:.2f}%")
    except Exception as e:
        print(f"  ❌ Bear test error: {e}")
    
    # =====================================================
    # FINAL SUMMARY
    # =====================================================
    print("\n" + "="*80)
    print("📋 FINAL EVALUATION SUMMARY")
    print("="*80)
    
    if results['backtests']:
        bt_df = pd.DataFrame(results['backtests'])
        avg_return = bt_df['total_return'].mean() * 100
        avg_sharpe = bt_df['sharpe'].mean()
        avg_wr = bt_df['win_rate'].mean() * 100
        total_trades = bt_df['total_trades'].sum()
        profitable_assets = (bt_df['total_return'] > 0).sum()
        beat_bh = (bt_df['alpha'] > 0).sum()
        
        results['summary'] = {
            'avg_return': avg_return,
            'avg_sharpe': avg_sharpe,
            'avg_win_rate': avg_wr,
            'total_trades': total_trades,
            'profitable_assets': f"{profitable_assets}/{len(bt_df)}",
            'beat_buy_hold': f"{beat_bh}/{len(bt_df)}"
        }
        
        print(f"\n  📊 BACKTEST RESULTS ({len(bt_df)} assets)")
        print(f"     Avg Return:     {avg_return:+.2f}%")
        print(f"     Avg Sharpe:     {avg_sharpe:.2f}")
        print(f"     Avg Win Rate:   {avg_wr:.1f}%")
        print(f"     Total Trades:   {total_trades}")
        print(f"     Profitable:     {profitable_assets}/{len(bt_df)} assets")
        print(f"     Beat B&H:       {beat_bh}/{len(bt_df)} assets")
    
    if results['monte_carlo']:
        mc_df = pd.DataFrame(results['monte_carlo'])
        avg_prob = mc_df['prob_profit'].mean()
        avg_mc_return = mc_df['mean_return'].mean() * 100
        
        print(f"\n  🎲 MONTE CARLO ({len(mc_df)} assets, {MC_SIMULATIONS} sims each)")
        print(f"     Avg Prob Profit: {avg_prob:.1f}%")
        print(f"     Avg Mean Return: {avg_mc_return:+.2f}%")
    
    if results['stress_tests']['bull']:
        bull = results['stress_tests']['bull']
        print(f"\n  🐂 BULL STRESS TEST")
        print(f"     Trend Capture: {bull['capture_ratio']*100:.1f}%")
    
    if results['stress_tests']['bear']:
        bear = results['stress_tests']['bear']
        print(f"\n  🐻 BEAR STRESS TEST")
        print(f"     Alpha Generated: +{bear['alpha_generated']*100:.2f}%")
    
    # Grade the model
    print("\n" + "-"*60)
    grade = "A" if avg_return > 1 and avg_sharpe > 1 and avg_prob > 60 else \
            "B" if avg_return > 0 and avg_sharpe > 0.5 and avg_prob > 50 else \
            "C" if avg_return > -1 else "D"
    
    grade_emoji = {"A": "🏆", "B": "✅", "C": "⚠️", "D": "❌"}
    print(f"  {grade_emoji.get(grade, '?')} OVERALL MODEL GRADE: {grade}")
    print("-"*60)
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'comprehensive_results_{timestamp}.json'
    
    # Convert non-serializable items
    save_results = {
        'backtests': results['backtests'],
        'monte_carlo': results['monte_carlo'],
        'stress_tests': results['stress_tests'],
        'summary': results['summary'],
        'timestamp': timestamp
    }
    
    with open(output_file, 'w') as f:
        json.dump(save_results, f, indent=2, default=str)
    
    print(f"\n  📁 Results saved to: {output_file}")
    print("="*80 + "\n")
    
    return results


if __name__ == "__main__":
    run_comprehensive_tests()
