"""
Run detailed backtest with trade-by-trade analysis.
"""
import yaml
from dotenv import load_dotenv
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.trading.alpaca_client import AlpacaClient
from src.backtest import Backtester
from src.utils.logger import setup_logger

if __name__ == "__main__":
    load_dotenv()
    logger = setup_logger()

    # Load config
    with open('config/settings.yaml') as f:
        config = yaml.safe_load(f)

    # Get historical data
    client = AlpacaClient()
    # Run backtest for multiple assets
    symbols = ['LTC/USD', 'UNI/USD', 'AAVE/USD', 'SHIB/USD', 'BCH/USD']
    
    for symbol in symbols:
        print(f"\n{'='*70}")
        print(f"Running Backtest for {symbol}")
        print(f"{'='*70}")
        
        try:
            # Random sleep to avoid rate limits
            import time
            time.sleep(1)
            
            df = client.get_bars(symbol, timeframe="1Min", limit=1000)
            
            logger.info(f"Loaded {len(df)} bars for {symbol}")

            # Run backtest
            logger.info("Running backtest...")
            bt = Backtester(df, config, initial_capital=100000, commission=1.0)
            result = bt.run()

            # Print detailed results
            print("\n" + "-"*70)
            print(f"RESULTS: {symbol}")
            print("-"*70)
            print(f"Data Period:     {df.index[0].strftime('%Y-%m-%d %H:%M')} to {df.index[-1].strftime('%Y-%m-%d %H:%M')}")
            print(f"Total Return:    {result.total_return*100:>8.2f}%")
            print(f"Sharpe Ratio:    {result.sharpe_ratio:>8.2f}")
            print(f"Max Drawdown:    {result.max_drawdown*100:>8.2f}%")
            print(f"Win Rate:        {result.win_rate*100:>8.1f}%")
            print(f"Profit Factor:   {result.profit_factor:>8.2f}" if result.profit_factor != float('inf') else f"Profit Factor:   N/A")
            print(f"Total Trades:    {result.total_trades:>8}")
            print(f"Final Equity:    ${result.equity_curve.iloc[-1]:>7.2f}")

            # Show all trades with details
            if result.trades:
                print(f"\n📊 TRADE BREAKDOWN ({len(result.trades)} trades):")
                for i, trade in enumerate(result.trades):
                    pnl_symbol = "✅" if trade['pnl'] > 0 else "❌"
                    side_emoji = "🟢" if trade['side'].name == 'LONG' else "🔴"
                    exit_time = df.index[trade['exit_idx']].strftime('%Y-%m-%d %H:%M')
                    print(f"   {pnl_symbol} {side_emoji} {trade['side'].name} -> P&L: ${trade['pnl']:+.2f} ({trade['reason']})")

                # Statistics
                pnls = [t['pnl'] for t in result.trades]
                winners = [p for p in pnls if p > 0]
                losers = [p for p in pnls if p <= 0]

                print("\n   STATS:")
                print(f"   Avg Win:  ${sum(winners)/len(winners):.2f}" if winners else "   Avg Win: $0.00")
                print(f"   Avg Loss: ${sum(losers)/len(losers):.2f}" if losers else "   Avg Loss: $0.00")
                print(f"   Total P&L: ${sum(pnls):.2f}")
            else:
                print("\n⚠️  No trades generated during backtest period")

        except Exception as e:
            logger.error(f"Failed to backtest {symbol}: {e}")

    print("\n" + "="*70)
