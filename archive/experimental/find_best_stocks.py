"""
Find Best Stocks for Predictive Alpha Scalper
Tests stocks for both long and short trading opportunities.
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


# Comprehensive list of stocks to test
# Focus on liquid, volatile stocks good for scalping
STOCKS = [
    # Tech Giants
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'AMD', 'INTC',
    
    # High Volatility Tech
    'PLTR', 'RBLX', 'SOFI', 'HOOD', 'COIN', 'MARA', 'RIOT', 'HUT', 'BITF',
    
    # ETFs (for diversification)
    'SPY', 'QQQ', 'IWM', 'DIA', 'TQQQ', 'SQQQ', 'SPXL', 'SPXS',
    
    # Meme/High Volatility
    'GME', 'AMC', 'BBBY', 'NIO', 'LCID', 'RIVN', 'F', 'PLUG',
    
    # Financials
    'JPM', 'BAC', 'GS', 'MS', 'C', 'WFC',
    
    # Energy
    'XOM', 'CVX', 'SLB', 'COP', 'EOG',
    
    # Semiconductors
    'AVGO', 'TXN', 'QCOM', 'MU', 'LRCX', 'KLAC',
    
    # Consumer
    'NKE', 'SBUX', 'MCD', 'WMT', 'TGT', 'HD',
    
    # Biotech/Pharma
    'MRNA', 'BNTX', 'PFE', 'JNJ', 'UNH',
    
    # Crypto-related stocks
    'MSTR', 'SQ', 'PYPL', 'NU', 'AFRM',
    
    # Growth/ARK favorites
    'ARKK', 'ARKQ', 'ARKG', 'ARKF', 'ARKW',
    
    # Volatile small caps
    'SNDL', 'TLRY', 'ACB', 'CGC', 'APHA',
]


def calculate_composite_score(result: Dict, min_trades: int = 5) -> float:
    """
    Calculate composite score for ranking stocks.
    Same scoring as coins.
    """
    if result['total_trades'] < min_trades:
        return -999
    
    # Normalize metrics to 0-1 scale
    return_score = max(0, min(1, (result['total_return'] + 0.5) / 1.0))
    sharpe_score = max(0, min(1, (result['sharpe'] + 2) / 7.0))
    win_rate_score = result['win_rate']
    pf_score = max(0, min(1, result['profit_factor'] / 5.0))
    dd_score = max(0, min(1, 1 + (result['max_dd'] / -0.5)))
    
    composite = (
        return_score * 0.40 +
        sharpe_score * 0.25 +
        win_rate_score * 0.15 +
        pf_score * 0.10 +
        dd_score * 0.10
    ) * 100
    
    return composite


def test_stock(client: AlpacaClient, symbol: str, config: dict, bars: int = 20000) -> Dict:
    """
    Test a single stock with backtest (supports both long and short).
    """
    try:
        time.sleep(0.3)  # Rate limiting
        
        # Get historical data
        # Stocks need longer lookback due to market hours
        start_date = datetime.now() - timedelta(days=30)
        df = client.get_bars(symbol, timeframe="1Min", limit=bars, start_date=start_date)
        
        if len(df) < config['trading']['warmup_bars']:
            return None
        
        # Run backtest
        bt = Backtester(df, config, initial_capital=100000)
        res = bt.run()
        
        # Calculate buy & hold benchmark
        bh_return = (df['close'].iloc[-1] / df['close'].iloc[0] - 1)
        
        # Calculate volatility metrics
        returns = df['close'].pct_change().dropna()
        volatility = returns.std() * np.sqrt(390 * 252)  # Annualized (390 bars/day for stocks)
        
        # Calculate ATR percentage
        atr_pct = df['close'].diff().abs().rolling(14).mean() / df['close']
        avg_atr_pct = atr_pct.mean()
        
        # Analyze long vs short performance
        long_trades = [t for t in res.trades if t['side'] == 'LONG']
        short_trades = [t for t in res.trades if t['side'] == 'SHORT']
        
        long_pnl = sum(t['pnl'] for t in long_trades) if long_trades else 0
        short_pnl = sum(t['pnl'] for t in short_trades) if short_trades else 0
        
        result = {
            'symbol': symbol,
            'bars': len(df),
            'total_return': res.total_return,
            'sharpe': res.sharpe_ratio,
            'max_dd': res.max_drawdown,
            'win_rate': res.win_rate,
            'profit_factor': res.profit_factor,
            'total_trades': res.total_trades,
            'long_trades': len(long_trades),
            'short_trades': len(short_trades),
            'long_pnl': long_pnl,
            'short_pnl': short_pnl,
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


def run_stock_screening(
    stocks: List[str] = None,
    bars: int = 20000,
    min_trades: int = 5,
    top_n: int = 20
) -> pd.DataFrame:
    """
    Screen stocks and return ranked results.
    """
    load_dotenv()
    
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)
    
    client = AlpacaClient()
    
    if stocks is None:
        stocks = STOCKS
    
    print("\n" + "="*80)
    print("🔍 STOCK SCREENING FOR PREDICTIVE ALPHA SCALPER")
    print(f"Testing {len(stocks)} stocks | Bars: {bars} | Min Trades: {min_trades}")
    print("Supports both LONG and SHORT trading")
    print("="*80 + "\n")
    
    results = []
    successful = 0
    failed = 0
    
    for i, symbol in enumerate(stocks, 1):
        print(f"[{i}/{len(stocks)}] Testing {symbol}...", end=" ", flush=True)
        
        result = test_stock(client, symbol, config, bars)
        
        if result:
            results.append(result)
            successful += 1
            
            # Print quick summary
            status = "✅" if result['total_return'] > 0 else "⚠️"
            long_short = f"L:{result['long_trades']} S:{result['short_trades']}"
            print(f"{status} Return: {result['total_return']*100:+.2f}% | "
                  f"Sharpe: {result['sharpe']:.2f} | "
                  f"Trades: {result['total_trades']} ({long_short}) | "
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
            'long_trades', 'short_trades', 'long_pnl', 'short_pnl',
            'buy_hold_return', 'alpha', 'volatility', 'avg_atr_pct']
    df_results = df_results[cols]
    
    # Display top results
    print("\n" + "="*80)
    print(f"🏆 TOP {min(top_n, len(df_results))} STOCKS")
    print("="*80)
    print(df_results.head(top_n).to_string(index=False))
    
    # Summary statistics
    print("\n" + "-"*80)
    print("📊 SUMMARY STATISTICS")
    print("-"*80)
    print(f"Total Stocks Tested:     {len(stocks)}")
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
    print(f"  Long Trades:          {top_df['long_trades'].sum()}")
    print(f"  Short Trades:         {top_df['short_trades'].sum()}")
    print(f"  Beat Buy & Hold:      {(top_df['alpha'] > 0).sum()}/{len(top_df)}")
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f'stock_screening_results_{timestamp}.csv'
    df_results.to_csv(output_file, index=False)
    print(f"\n📁 Full results saved to: {output_file}")
    
    # Save top N as JSON
    top_json = df_results.head(top_n)[['symbol', 'composite_score', 'total_return', 
                                       'sharpe', 'win_rate', 'total_trades',
                                       'long_trades', 'short_trades']].to_dict('records')
    json_file = f'top_{top_n}_stocks_{timestamp}.json'
    with open(json_file, 'w') as f:
        json.dump(top_json, f, indent=2, default=str)
    print(f"📁 Top {top_n} stocks saved to: {json_file}")
    
    print("="*80 + "\n")
    
    return df_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Screen stocks for trading")
    parser.add_argument('--stocks', nargs='+', help='Specific stocks to test (default: all)')
    parser.add_argument('--bars', type=int, default=20000, help='Number of bars for backtest (default: 20000)')
    parser.add_argument('--min-trades', type=int, default=5, help='Minimum trades required (default: 5)')
    parser.add_argument('--top-n', type=int, default=20, help='Number of top stocks to return (default: 20)')
    
    args = parser.parse_args()
    
    results = run_stock_screening(
        stocks=args.stocks,
        bars=args.bars,
        min_trades=args.min_trades,
        top_n=args.top_n
    )
    
    # Print recommended portfolio
    if len(results) > 0:
        print("\n" + "="*80)
        print("💡 RECOMMENDED STOCK PORTFOLIO (Top 15-20 Stocks)")
        print("="*80)
        top_stocks = results.head(20)['symbol'].tolist()
        print(f"Recommended symbols: {', '.join(top_stocks)}")
        print("\nTo use these stocks, run:")
        print(f"python dashboard_trader.py --symbols {' '.join(top_stocks[:10])}")
        print("="*80 + "\n")



