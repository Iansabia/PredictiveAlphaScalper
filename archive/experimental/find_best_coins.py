"""
Find Best Coins for Predictive Alpha Scalper
Tests a large list of crypto coins and ranks them by performance metrics.
"""
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
import time
import json
from typing import List, Dict

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester


# Comprehensive list of crypto coins available on Alpaca
CRYPTO_COINS = [
    # Major coins
    'BTC/USD', 'ETH/USD', 'SOL/USD', 'BNB/USD', 'XRP/USD', 'ADA/USD',
    'DOGE/USD', 'AVAX/USD', 'SHIB/USD', 'DOT/USD', 'MATIC/USD', 'LINK/USD',
    'LTC/USD', 'UNI/USD', 'ATOM/USD', 'ETC/USD', 'XLM/USD', 'ALGO/USD',
    'VET/USD', 'FIL/USD', 'TRX/USD', 'EOS/USD', 'AAVE/USD', 'GRT/USD',
    'SAND/USD', 'MANA/USD', 'AXS/USD', 'THETA/USD', 'FLOW/USD', 'NEAR/USD',
    'ICP/USD', 'APT/USD', 'ARB/USD', 'OP/USD', 'SUI/USD', 'SEI/USD',
    'INJ/USD', 'TIA/USD', 'STX/USD', 'IMX/USD', 'HBAR/USD', 'QNT/USD',
    'EGLD/USD', 'FTM/USD', 'RUNE/USD', 'KLAY/USD', 'CHZ/USD', 'ENJ/USD',
    'BAT/USD', 'ZEC/USD', 'ZEN/USD', 'DASH/USD', 'XMR/USD', 'BCH/USD',
    'LRC/USD', 'CRV/USD', 'COMP/USD', 'MKR/USD', 'SNX/USD', 'SUSHI/USD',
    'YFI/USD', '1INCH/USD', 'BAL/USD', 'ZRX/USD', 'UMA/USD', 'BAND/USD',
    'KNC/USD', 'REN/USD', 'STORJ/USD', 'SKL/USD', 'ANKR/USD', 'OCEAN/USD',
    'GALA/USD', 'APE/USD', 'GMT/USD', 'ROSE/USD', 'WAVES/USD', 'DYDX/USD',
    'HNT/USD', 'ENS/USD', 'LDO/USD', 'RPL/USD', 'GMX/USD', 'MAGIC/USD',
    'AR/USD', 'RNDR/USD', 'FET/USD', 'AGIX/USD', 'RENDER/USD', 'LPT/USD',
]


def calculate_composite_score(result: Dict, min_trades: int = 5) -> float:
    """
    Calculate composite score for ranking coins.
    
    Scoring factors:
    - Total Return (40%): Higher is better
    - Sharpe Ratio (25%): Risk-adjusted returns
    - Win Rate (15%): Consistency
    - Profit Factor (10%): Profitability
    - Max Drawdown (10%): Risk control (lower is better, so inverted)
    
    Returns composite score (0-100)
    """
    if result['total_trades'] < min_trades:
        return -999  # Penalize insufficient trades
    
    # Normalize metrics to 0-1 scale
    # Return: assume range -50% to +50%
    return_score = max(0, min(1, (result['total_return'] + 0.5) / 1.0))
    
    # Sharpe: assume range -2 to +5
    sharpe_score = max(0, min(1, (result['sharpe'] + 2) / 7.0))
    
    # Win rate: already 0-1
    win_rate_score = result['win_rate']
    
    # Profit factor: assume range 0 to 5
    pf_score = max(0, min(1, result['profit_factor'] / 5.0))
    
    # Max drawdown: invert (lower is better), assume range 0 to -50%
    dd_score = max(0, min(1, 1 + (result['max_dd'] / -0.5)))
    
    # Weighted composite score
    composite = (
        return_score * 0.40 +
        sharpe_score * 0.25 +
        win_rate_score * 0.15 +
        pf_score * 0.10 +
        dd_score * 0.10
    ) * 100
    
    return composite


def test_coin(client: AlpacaClient, symbol: str, config: dict, bars: int = 20000) -> Dict:
    """
    Test a single coin with backtest.
    
    Returns dict with results or None if failed.
    """
    try:
        time.sleep(0.3)  # Rate limiting
        
        # Get historical data
        df = client.get_bars(symbol, timeframe="1Min", limit=bars)
        
        if len(df) < config['trading']['warmup_bars']:
            return None
        
        # Run backtest
        bt = Backtester(df, config, initial_capital=100000)
        res = bt.run()
        
        # Calculate buy & hold benchmark
        bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1)
        
        # Calculate volatility metrics
        returns = df['close'].pct_change().dropna()
        volatility = returns.std() * np.sqrt(390 * 252)  # Annualized
        
        # Calculate ATR percentage (average volatility)
        atr_pct = df['close'].diff().abs().rolling(14).mean() / df['close']
        avg_atr_pct = atr_pct.mean()
        
        result = {
            'symbol': symbol,
            'bars': len(df),
            'total_return': res.total_return,
            'sharpe': res.sharpe_ratio,
            'max_dd': res.max_drawdown,
            'win_rate': res.win_rate,
            'profit_factor': res.profit_factor,
            'total_trades': res.total_trades,
            'avg_trade_pnl': res.avg_trade_pnl,
            'buy_hold_return': bh_return,
            'alpha': res.total_return - bh_return,
            'volatility': volatility,
            'avg_atr_pct': avg_atr_pct,
            'avg_bars_held': res.avg_bars_held,
        }
        
        # Calculate composite score
        result['composite_score'] = calculate_composite_score(result)
        
        return result
        
    except Exception as e:
        print(f"    ❌ Error testing {symbol}: {e}")
        return None


def run_coin_screening(
    coins: List[str] = None,
    bars: int = 20000,
    min_trades: int = 5,
    top_n: int = 20
) -> pd.DataFrame:
    """
    Screen coins and return ranked results.
    
    Args:
        coins: List of coin symbols to test (default: all in CRYPTO_COINS)
        bars: Number of bars to use for backtest
        min_trades: Minimum trades required for valid result
        top_n: Number of top coins to return
    
    Returns:
        DataFrame with ranked results
    """
    load_dotenv()
    
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    client = AlpacaClient()
    
    if coins is None:
        coins = CRYPTO_COINS
    
    print("\n" + "="*80)
    print("🔍 CRYPTO COIN SCREENING FOR PREDICTIVE ALPHA SCALPER")
    print(f"Testing {len(coins)} coins | Bars: {bars} | Min Trades: {min_trades}")
    print("="*80 + "\n")
    
    results = []
    successful = 0
    failed = 0
    
    for i, symbol in enumerate(coins, 1):
        print(f"[{i}/{len(coins)}] Testing {symbol}...", end=" ", flush=True)
        
        result = test_coin(client, symbol, config, bars)
        
        if result:
            results.append(result)
            successful += 1
            
            # Print quick summary
            status = "✅" if result['total_return'] > 0 else "⚠️"
            print(f"{status} Return: {result['total_return']*100:+.2f}% | "
                  f"Sharpe: {result['sharpe']:.2f} | "
                  f"Trades: {result['total_trades']} | "
                  f"Score: {result['composite_score']:.1f}")
        else:
            failed += 1
            print("❌ Skipped (insufficient data or error)")
    
    print("\n" + "-"*80)
    print(f"✅ Successful: {successful} | ❌ Failed: {failed}")
    print("-"*80)
    
    if not results:
        print("\n❌ No valid results! Check data availability.")
        return pd.DataFrame()
    
    # Convert to DataFrame and rank
    df_results = pd.DataFrame(results)
    
    # Filter by minimum trades
    df_results = df_results[df_results['total_trades'] >= min_trades].copy()
    
    # Sort by composite score (descending)
    df_results = df_results.sort_values('composite_score', ascending=False)
    
    # Add rank
    df_results['rank'] = range(1, len(df_results) + 1)
    
    # Reorder columns
    cols = ['rank', 'symbol', 'composite_score', 'total_return', 'sharpe', 
            'win_rate', 'profit_factor', 'max_dd', 'total_trades', 
            'buy_hold_return', 'alpha', 'volatility', 'avg_atr_pct']
    df_results = df_results[cols]
    
    # Display top results
    print("\n" + "="*80)
    print(f"🏆 TOP {min(top_n, len(df_results))} COINS")
    print("="*80)
    print(df_results.head(top_n).to_string(index=False))
    
    # Summary statistics
    print("\n" + "-"*80)
    print("📊 SUMMARY STATISTICS")
    print("-"*80)
    print(f"Total Coins Tested:     {len(coins)}")
    print(f"Successful Tests:       {successful}")
    print(f"Failed Tests:           {failed}")
    print(f"Valid Results:          {len(df_results)}")
    print(f"\nTop {top_n} Average Metrics:")
    top_df = df_results.head(top_n)
    print(f"  Avg Return:           {top_df['total_return'].mean()*100:+.2f}%")
    print(f"  Avg Sharpe:           {top_df['sharpe'].mean():.2f}")
    print(f"  Avg Win Rate:         {top_df['win_rate'].mean()*100:.1f}%")
    print(f"  Avg Profit Factor:    {top_df['profit_factor'].mean():.2f}")
    print(f"  Avg Max Drawdown:     {top_df['max_dd'].mean()*100:.2f}%")
    print(f"  Total Trades:         {top_df['total_trades'].sum()}")
    print(f"  Beat Buy & Hold:      {(top_df['alpha'] > 0).sum()}/{len(top_df)}")
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'coin_screening_results_{timestamp}.csv'
    df_results.to_csv(output_file, index=False)
    print(f"\n📁 Full results saved to: {output_file}")
    
    # Save top N as JSON for easy import
    top_json = df_results.head(top_n)[['symbol', 'composite_score', 'total_return', 
                                       'sharpe', 'win_rate', 'total_trades']].to_dict('records')
    json_file = f'top_{top_n}_coins_{timestamp}.json'
    with open(json_file, 'w') as f:
        json.dump(top_json, f, indent=2, default=str)
    print(f"📁 Top {top_n} coins saved to: {json_file}")
    
    print("="*80 + "\n")
    
    return df_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Screen crypto coins for trading")
    parser.add_argument('--coins', nargs='+', help='Specific coins to test (default: all)')
    parser.add_argument('--bars', type=int, default=20000, help='Number of bars for backtest (default: 20000)')
    parser.add_argument('--min-trades', type=int, default=5, help='Minimum trades required (default: 5)')
    parser.add_argument('--top-n', type=int, default=20, help='Number of top coins to return (default: 20)')
    
    args = parser.parse_args()
    
    results = run_coin_screening(
        coins=args.coins,
        bars=args.bars,
        min_trades=args.min_trades,
        top_n=args.top_n
    )
    
    # Print recommended portfolio
    if len(results) > 0:
        print("\n" + "="*80)
        print("💡 RECOMMENDED PORTFOLIO (Top 15-20 Coins)")
        print("="*80)
        top_coins = results.head(20)['symbol'].tolist()
        print(f"Recommended symbols: {', '.join(top_coins)}")
        print("\nTo use these coins, run:")
        print(f"python dashboard_trader.py --symbols {' '.join(top_coins[:10])}")
        print("="*80 + "\n")



